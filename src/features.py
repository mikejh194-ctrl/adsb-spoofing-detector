#!/usr/bin/env python3
"""
features.py - Step 3: compute per-message detection features.

Input:   <in>/positions_labeled.parquet from spoof_generator.py
Output:  <out>/features.parquet      one row per airborne position report: META columns
                                     (ids, position, labels; never used for training) and
                                     FEATURE columns (the only columns a model sees)
         <out>/feature_report.json   feature list and single-feature ROC-AUC per attack type

Main functions
  build_features()      computes every feature group below (sections marked "# ----")
  Seg                   segment-aware helpers: previous/next value and rolling windows
                        within one ICAO address, never across addresses
  single_feature_auc()  how well each feature alone separates each attack type (sanity check)

Features are computed per ICAO address in time order, using only earlier reports, the
way a live receiver sees the stream. A segment is a run of reports from one address
with no gap longer than --gap seconds.

Feature groups (paper Table III)
  kinematic  implied ground speed from consecutive positions vs reported speed (paper
             Eqs. 1-2), track error, acceleration, turn rate, vertical-rate error,
             altitude jumps, baro-vs-GNSS altitude difference
  rolling    the same residuals averaged over the last --roll reports, plus a 60-s
             dead-reckoning check (predicted vs reported position; catches slow drift)
  timing     interval since the previous report, reports from the same address within
             +-5 s, implied speed to the previous/next report (> 750 kt is impossible)
  signal     own receiver only: RSSI, range-corrected RSSI (paper Eq. 3), slope of RSSI
             vs log-range over 20 reports, RSSI jumps
  density    aircraft in the same ~15 nm cell per minute; new tracks in a ~30 nm cell
             per 10 min (flooding)
  popup      track age and the altitude/range where the track first appeared

One feature (implied speed to the next report) uses one report of look-ahead, so the
detector answers about 5 s late. --no-lookahead removes it.

Usage
  python src/features.py data/labeled/local_nov08-17 -o data/features/local_nov08-17
  python src/features.py data/labeled/opensky_20261105 -o data/features/opensky_20261105 --rssi off
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from receiver_location import RECEIVER  # noqa: E402  (same folder)


META_COLS = ["flight_id", "icao", "ts", "lat", "lon", "alt_baro_ft", "split_group",
             "label", "attack_type", "attack_id"]

NaN = np.nan


@dataclass
class FeatureConfig:
    gap_s: float = 600.0           # silence that starts a new segment (matches the loader)
    roll_n: int = 10               # messages in rolling windows
    dr_lag: int = 12               # messages back for the dead-reckoning check (~60 s at 5 s)
    rssi_roll_n: int = 20          # messages for the RSSI-vs-distance slope
    min_dt_s: float = 1.0          # floor on time steps when dividing (avoid /0 blow-ups)
    min_move_nm: float = 0.05      # below this, direction of travel is not measurable
    impossible_kt: float = 750.0   # implied speed no tracked aircraft reaches
    dup_window_s: float = 5.0
    cell_deg: float = 0.25         # density grid (~15 nm)
    density_bin_s: float = 60.0
    newtrack_cell_deg: float = 0.5  # new-track grid (~30 nm)
    newtrack_bin_s: float = 600.0
    receiver: tuple | None = RECEIVER
    rssi: str = "auto"             # auto | on | off
    lookahead: bool = True
    airborne_only: bool = True


# --------------------------------------------------------------------------------------
# Segment-aware array helpers (data sorted by icao, ts)
# --------------------------------------------------------------------------------------

class Seg:
    def __init__(self, icao_codes: np.ndarray, ts: np.ndarray, gap_s: float):
        n = len(ts)
        self.n = n
        new_ac = np.r_[True, icao_codes[1:] != icao_codes[:-1]]
        dt = np.r_[NaN, np.diff(ts)]
        self.start = new_ac | (dt > gap_s)          # first row of a segment
        seg_id = np.cumsum(self.start) - 1
        self.first = np.flatnonzero(self.start)[seg_id]  # index of segment's first row
        self.has_prev = ~self.start
        self.has_next = np.r_[~self.start[1:], False]
        self.idx = np.arange(n)

    def diff(self, x):
        out = np.r_[NaN, np.diff(x)]
        out[self.start] = NaN
        return out

    def prev(self, x):
        out = np.r_[NaN, x[:-1]].astype(float)
        out[self.start] = NaN
        return out

    def next(self, x):
        out = np.r_[x[1:], NaN].astype(float)
        out[~self.has_next] = NaN
        return out

    def _window(self, n):
        lo = np.maximum(self.idx - n + 1, self.first)
        return lo, self.idx + 1

    def roll_sum(self, x, n):
        """Trailing sum over the last n rows of the segment (NaN counts as 0) and the
        number of non-NaN values in the window."""
        v = ~np.isnan(x)
        cs = np.r_[0.0, np.cumsum(np.where(v, x, 0.0))]
        cc = np.r_[0, np.cumsum(v)]
        lo, hi = self._window(n)
        return cs[hi] - cs[lo], cc[hi] - cc[lo]

    def roll_mean(self, x, n, min_count=1):
        s, c = self.roll_sum(x, n)
        return np.where(c >= min_count, s / np.maximum(c, 1), NaN)

    def roll_std(self, x, n, min_count=3):
        m = self.roll_mean(x, n, min_count)
        m2 = self.roll_mean(x * x, n, min_count)
        return np.sqrt(np.clip(m2 - m * m, 0, None))

    def roll_slope(self, x, y, n, min_count=5):
        """Least-squares slope of y on x over the trailing window."""
        ok = ~(np.isnan(x) | np.isnan(y))
        xx, yy = np.where(ok, x, NaN), np.where(ok, y, NaN)
        mx, my = self.roll_mean(xx, n, min_count), self.roll_mean(yy, n, min_count)
        mxy, mxx = self.roll_mean(xx * yy, n, min_count), self.roll_mean(xx * xx, n, min_count)
        var = mxx - mx * mx
        return np.where(var > 1e-4, (mxy - mx * my) / np.where(var > 1e-4, var, 1.0), NaN)

    def lag_index(self, k):
        j = np.maximum(self.idx - k, self.first)
        return j, j < self.idx


def wrap180(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def ne_nm(lat0, lon0, lat1, lon1):
    """North/east displacement in nm from point 0 to point 1 (flat earth, fine < ~200 nm)."""
    north = (lat1 - lat0) * 60.0
    east = (lon1 - lon0) * 60.0 * np.cos(np.radians((lat0 + lat1) / 2.0))
    return north, east


def f32(d: dict) -> dict:
    return {k: np.asarray(v, dtype=np.float32) for k, v in d.items()}


# --------------------------------------------------------------------------------------
# Feature builder
# --------------------------------------------------------------------------------------

def build_features(labeled: pd.DataFrame, cfg: FeatureConfig | None = None):
    """labeled positions -> (DataFrame of META + feature columns, list of feature names)."""
    cfg = cfg or FeatureConfig()
    df = labeled.sort_values(["icao", "ts"], kind="mergesort").reset_index(drop=True)
    icao_codes = pd.factorize(df["icao"].astype(str))[0]

    ts = df["ts"].to_numpy(float)
    lat = df["lat"].to_numpy(float)
    lon = df["lon"].to_numpy(float)
    alt = df["alt_baro_ft"].to_numpy(float)
    alt_g = df["alt_geom_ft"].to_numpy(float)
    gs = df["gs_kt"].to_numpy(float)
    trk = df["track_deg"].to_numpy(float)
    vr = df["baro_rate_fpm"].to_numpy(float)
    if np.isnan(vr).mean() > 0.5 and "geom_rate_fpm" in df:
        vr = np.where(np.isnan(vr), df["geom_rate_fpm"].to_numpy(float), vr)
    rssi = df["rssi"].to_numpy(float) if "rssi" in df else np.full(len(df), NaN)
    use_rssi = cfg.rssi == "on" or (cfg.rssi == "auto" and np.mean(~np.isnan(rssi)) > 0.5)

    S = Seg(icao_codes, ts, cfg.gap_s)
    F: dict[str, np.ndarray] = {}

    # ---- kinematic: consecutive messages ------------------------------------------
    dt = S.diff(ts)
    dt_f = np.maximum(dt, cfg.min_dt_s)
    dn, de = ne_nm(S.prev(lat), S.prev(lon), lat, lon)
    step_nm = np.hypot(dn, de)
    implied_gs = step_nm / dt_f * 3600.0
    F["dt_s"] = dt
    F["implied_gs_kt"] = implied_gs
    F["gs_kt"] = gs
    F["gs_err_kt"] = implied_gs - gs
    F["gs_ratio"] = np.clip(implied_gs / np.maximum(gs, 30.0), 0, 20)
    brg = np.degrees(np.arctan2(de, dn)) % 360.0
    F["track_err_deg"] = np.where(step_nm >= cfg.min_move_nm, np.abs(wrap180(brg - trk)), NaN)
    F["accel_kt_s"] = S.diff(gs) / dt_f
    F["turn_rate_dps"] = wrap180(S.diff(trk)) / dt_f
    dalt = S.diff(alt)
    F["alt_baro_ft"] = alt
    F["alt_jump_ft"] = dalt
    implied_vr = dalt / dt_f * 60.0
    rep_vr = np.where(np.isnan(S.prev(vr)), vr, (vr + S.prev(vr)) / 2.0)
    F["baro_rate_fpm"] = vr
    F["vrate_err_fpm"] = implied_vr - rep_vr
    bgd = alt_g - alt
    F["baro_geom_diff_ft"] = bgd
    F["baro_geom_jump_ft"] = S.diff(bgd)

    # ---- rolling consistency ------------------------------------------------------
    n = cfg.roll_n
    F["roll_gs_err_abs"] = S.roll_mean(np.abs(F["gs_err_kt"]), n, 3)
    F["roll_gs_ratio"] = S.roll_mean(F["gs_ratio"], n, 3)
    F["roll_track_err"] = S.roll_mean(F["track_err_deg"], n, 3)
    F["roll_vrate_err_abs"] = S.roll_mean(np.abs(F["vrate_err_fpm"]), n, 3)
    F["roll_turn_rate_abs"] = S.roll_mean(np.abs(F["turn_rate_dps"]), n, 3)
    F["roll_accel_abs"] = S.roll_mean(np.abs(F["accel_kt_s"]), n, 3)
    F["baro_geom_dev_ft"] = bgd - S.roll_mean(bgd, 3 * n, 3)

    # Dead reckoning: integrate reported velocity over ~dr_lag messages and compare with
    # how far the reported position actually moved.
    vn = gs * np.cos(np.radians(trk)) / 3600.0  # nm/s
    ve = gs * np.sin(np.radians(trk)) / 3600.0
    dt0 = np.where(S.has_prev, ts - np.r_[ts[0], ts[:-1]], 0.0)

    def integ(rate):
        avg = np.where(S.has_prev, (rate + S.prev(rate)) / 2.0, 0.0)
        step = avg * dt0
        bad = np.isnan(step)
        return np.cumsum(np.where(bad, 0.0, step)), np.cumsum(bad)

    j, okj = S.lag_index(cfg.dr_lag)
    elapsed = ts - ts[j]
    Cn, Bn = integ(vn)
    Ce, Be = integ(ve)
    pred_n, pred_e = Cn - Cn[j], Ce - Ce[j]
    act_n, act_e = ne_nm(lat[j], lon[j], lat, lon)
    ok = okj & (elapsed >= 20.0) & ((Bn - Bn[j]) == 0) & ((Be - Be[j]) == 0)
    dr_err = np.where(ok, np.hypot(act_n - pred_n, act_e - pred_e), NaN)
    F["dr_err_nm"] = dr_err
    F["dr_err_nm_per_min"] = dr_err / np.maximum(elapsed, 1.0) * 60.0
    Cv, Bv = integ(vr / 60.0)  # ft/s
    okv = ok & ((Bv - Bv[j]) == 0) & ~np.isnan(alt) & ~np.isnan(alt[j])
    F["dr_alt_err_ft"] = np.where(okv, (alt - alt[j]) - (Cv - Cv[j]), NaN)

    # ---- timing / identity --------------------------------------------------------
    t_rel = ts - ts.min()
    key = icao_codes.astype(np.float64) * 1e8 + t_rel  # sorted, since df is sorted by icao, ts
    w = cfg.dup_window_s
    F["n_msgs_pm5s"] = (np.searchsorted(key, key + w, "right") - np.searchsorted(key, key - w, "left")).astype(float)
    F["roll_dt_s"] = S.roll_mean(dt, n, 3)
    impossible = np.where(np.isnan(implied_gs), NaN, (implied_gs > cfg.impossible_kt).astype(float))
    F["roll_impossible_jumps"] = S.roll_sum(impossible, n)[0]
    if cfg.lookahead:
        dn2, de2 = ne_nm(lat, lon, S.next(lat), S.next(lon))
        implied_next = np.hypot(dn2, de2) / np.maximum(S.next(ts) - ts, cfg.min_dt_s) * 3600.0
        F["implied_gs_next_kt"] = implied_next
        F["conflict_kt"] = np.fmax(implied_gs, implied_next)

    # ---- signal strength (own receiver) -------------------------------------------
    if use_rssi and cfg.receiver is not None:
        rn, re_ = ne_nm(cfg.receiver[0], cfg.receiver[1], lat, lon)
        d_rx = np.hypot(rn, re_)
        logd = np.log10(np.maximum(d_rx, 1.0))
        rssi_norm = rssi + 20.0 * logd
        F["dist_rx_nm"] = d_rx
        F["rssi"] = rssi
        F["rssi_norm"] = rssi_norm
        F["rssi_slope_db_per_dec"] = S.roll_slope(logd, rssi, cfg.rssi_roll_n)
        F["rssi_norm_std"] = S.roll_std(rssi_norm, cfg.rssi_roll_n)
        prev_mean = S.prev(S.roll_mean(rssi, n, 3))
        F["rssi_jump_db"] = rssi - prev_mean
    elif use_rssi:
        F["rssi"] = rssi
        F["rssi_jump_db"] = rssi - S.prev(S.roll_mean(rssi, n, 3))

    # ---- density / flooding -------------------------------------------------------
    grid = pd.DataFrame({
        "tb": np.floor(ts / cfg.density_bin_s).astype(np.int64),
        "cy": np.floor(lat / cfg.cell_deg).astype(np.int64),
        "cx": np.floor(lon / cfg.cell_deg).astype(np.int64),
        "ac": icao_codes,
    })
    F["n_aircraft_cell"] = grid.groupby(["tb", "cy", "cx"])["ac"].transform("nunique").to_numpy(float)
    nt = pd.DataFrame({
        "tb": np.floor(ts / cfg.newtrack_bin_s).astype(np.int64),
        "cy": np.floor(lat / cfg.newtrack_cell_deg).astype(np.int64),
        "cx": np.floor(lon / cfg.newtrack_cell_deg).astype(np.int64),
    })
    # segments that begin after the capture started (everything "starts" at capture start)
    real_start = S.start & (ts > ts.min() + cfg.gap_s)
    counts = nt[real_start].value_counts()
    keys = pd.MultiIndex.from_frame(nt)
    F["n_new_tracks_cell"] = counts.reindex(keys, fill_value=0).to_numpy(float)

    # ---- pop-up (where/when the track first appeared) -----------------------------
    F["track_age_s"] = ts - ts[S.first]
    F["seg_first_alt_ft"] = alt[S.first]
    if cfg.receiver is not None:
        c_lat, c_lon = cfg.receiver
    else:
        c_lat, c_lon = float(np.median(lat)), float(np.median(lon))
    fn, fe = ne_nm(c_lat, c_lon, lat[S.first], lon[S.first])
    F["seg_first_dist_ctr_nm"] = np.hypot(fn, fe)

    feats = pd.DataFrame(f32(F))
    for c in feats.columns:  # inf -> NaN
        feats.loc[~np.isfinite(feats[c]), c] = NaN
    meta = df[[c for c in META_COLS if c in df.columns]].copy()
    meta.columns = [f"meta_{c}" if c == "alt_baro_ft" else c for c in meta.columns]
    out = pd.concat([meta, feats], axis=1)
    if cfg.airborne_only:
        out = out.loc[~df["on_ground"].to_numpy(bool)].reset_index(drop=True)
    return out, list(feats.columns)


POPUP_FEATURES = ["track_age_s", "seg_first_alt_ft", "seg_first_dist_ctr_nm"]


# --------------------------------------------------------------------------------------
# Sanity report: how well does each feature separate each attack type on its own?
# --------------------------------------------------------------------------------------

def single_feature_auc(out: pd.DataFrame, feature_cols, max_rows=300_000, seed=0) -> pd.DataFrame:
    """ROC-AUC of each feature alone (direction-free: max(auc, 1-auc)), overall and per
    attack type vs genuine rows. Near 0.5 = no signal; near 1.0 = separates perfectly
    (check anything at 1.0 on its own for a leak)."""
    from sklearn.metrics import roc_auc_score

    if len(out) > max_rows:
        out = out.sample(max_rows, random_state=seed)
    y = out["label"].to_numpy()
    types = [t for t in out["attack_type"].astype(str).unique() if t != "none"]
    rows = {}
    for c in feature_cols:
        x = out[c].to_numpy(float)
        r = {}
        for name, mask in [("all", np.ones(len(out), bool))] + [
                (t, (y == 0) | (out["attack_type"].astype(str).to_numpy() == t)) for t in sorted(types)]:
            m = mask & ~np.isnan(x)
            yy = y[m]
            if yy.min(initial=1) == yy.max(initial=0):
                r[name] = NaN
                continue
            a = roc_auc_score(yy, x[m])
            r[name] = max(a, 1 - a)
        r["nan_frac"] = float(np.isnan(x).mean())
        rows[c] = r
    return pd.DataFrame(rows).T.sort_values("all", ascending=False)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="Compute spoofing-detection features from labeled ADS-B positions.",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("input", help="spoof_generator output folder (positions_labeled.parquet) or the file itself")
    ap.add_argument("-o", "--out", required=True, help="output folder")
    ap.add_argument("--receiver", nargs=2, type=float, default=list(RECEIVER), metavar=("LAT", "LON"),
                    help="receiver antenna position (for RSSI-vs-distance features)")
    ap.add_argument("--no-receiver", action="store_true",
                    help="data is not from your own receiver (OpenSky / ADS-B Exchange)")
    ap.add_argument("--rssi", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--no-lookahead", action="store_true", help="drop the next-message feature (strict real time)")
    ap.add_argument("--keep-ground", action="store_true", help="keep on-ground rows")
    ap.add_argument("--roll", type=int, default=FeatureConfig.roll_n)
    a = ap.parse_args(argv)

    src = Path(a.input).expanduser()
    if src.is_dir():
        src = src / "positions_labeled.parquet"
    if not src.exists():
        raise SystemExit(f"{src} not found")
    cfg = FeatureConfig(receiver=None if a.no_receiver else tuple(a.receiver), rssi=a.rssi,
                        lookahead=not a.no_lookahead, airborne_only=not a.keep_ground, roll_n=a.roll)

    t0 = time.time()
    print(f"Reading {src} ...")
    lab = pd.read_parquet(src)
    print(f"  {len(lab):,} rows ({int(lab['label'].sum()):,} spoofed). Computing features...")
    out, cols = build_features(lab, cfg)

    dst = Path(a.out).expanduser()
    dst.mkdir(parents=True, exist_ok=True)
    out.to_parquet(dst / "features.parquet", engine="pyarrow", compression="zstd", index=False)

    print("Scoring each feature on its own (sanity check)...")
    auc = single_feature_auc(out, cols)
    auc.to_csv(dst / "feature_auc.csv", float_format="%.3f")
    leaks = auc.index[auc["all"] > 0.99].tolist()
    report = {
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "input": str(src),
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
        "rows": int(len(out)),
        "rows_spoofed": int(out["label"].sum()),
        "rows_by_attack_type": out["attack_type"].astype(str).value_counts().to_dict(),
        "feature_cols": cols,
        "popup_features": [c for c in POPUP_FEATURES if c in cols],
        "meta_cols": [c for c in out.columns if c not in cols],
        "possible_leaks_auc_gt_0.99": leaks,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(dst / "feature_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\nDone in {report['elapsed_s']} s -> {dst}")
    print(f"  {len(out):,} airborne rows, {report['rows_spoofed']:,} spoofed, {len(cols)} features")
    with pd.option_context("display.width", 160, "display.max_rows", 100):
        print("\nSingle-feature AUC (0.5 = no signal, 1.0 = perfect), best first:")
        print(auc.round(3).to_string())
    if leaks:
        print(f"\n  check for leaks (AUC > 0.99 alone): {leaks}")


if __name__ == "__main__":
    main()
