#!/usr/bin/env python3
"""
spoof_generator.py - Step 2: inject labeled spoofing attacks into genuine traffic.

All attacks exist only as rows in a data file. Nothing is transmitted.

Input:   <in>/positions.parquet from adsbx_loader.py or opensky_loader.py (all genuine, label 0)
Output:  <out>/positions_labeled.parquet  genuine + attack rows with label (0/1), attack_type,
                                          attack_id (-1 = genuine) and split_group
         <out>/attacks.csv                one row per attack with its parameters
         <out>/spoof_report.json          counts per attack type, spoofed share, settings

Attack types (Injector method that generates each)
  ghost            Injector.ghost()            non-existent aircraft under a new ICAO address;
                                               half replay a real segment, half are synthetic
  position_offset  Injector.position_offset()  real aircraft's position drifts off its track
  alt_vel          Injector.alt_vel()          altitude step/ramp, ground-speed scaling or
                                               false vertical rate on a real aircraft
  icao_dup         Injector.icao_dup()         second track under a real aircraft's ICAO
                                               address, 20-120 nm away (ID hijack)
  flood            Injector.flood()            15-40 ghosts in one area within minutes

Other main pieces
  SpoofConfig            all attack parameters (ranges, target spoofed share, seed)
  Injector.synth_track() generates a realistic synthetic track (used by ghost and flood)
  Injector.rssi()        signal strength of a fixed ground transmitter
  Injector.run()         picks the attack type furthest below its share until 25% of rows are spoofed
  Groups                 union-find that assigns split_group (see below)
  inject()               end-to-end entry point

Modelling choices
  - position_offset and alt_vel replace the victim's genuine rows in the attack window
    (the spoofer overpowers the real transmitter); ghost, icao_dup and flood add rows.
  - Attacker RSSI comes from one fixed transmitter per attack: its level and scatter are
    drawn from real aircraft, but it does not depend on the claimed distance.
    --rssi off blanks RSSI on every row (for merged multi-receiver data such as OpenSky).
  - Generated tracks copy the genuine data's message spacing, measurement noise, turning
    behaviour, GNSS-minus-baro altitude offset and RSSI scatter, and appear where and when
    real traffic was flying. Victims and donors are picked in proportion to airborne
    reports. This removes generator artifacts so only physical inconsistencies remain.
  - Injected rows copy bookkeeping fields (position age, squawk, integrity categories,
    missing-field patterns) so they cannot be recognized by those columns.
  - split_group links a replayed ghost to its donor flight and an ID-hijack victim to its
    donor. Train/validation/test must be split by split_group, never by row or flight.

Usage
  python src/spoof_generator.py data/processed/local_nov08-17 -o data/labeled/local_nov08-17 --rssi on
  python src/spoof_generator.py data/processed/opensky_20261105 -o data/labeled/opensky_20261105 --rssi off
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ATTACK_TYPES = ("ghost", "position_offset", "alt_vel", "icao_dup", "flood")

# Columns copied from a donor row onto injected records (identity is set separately).
KINEMATIC_COLS = ["lat", "lon", "alt_baro_ft", "alt_geom_ft", "on_ground", "gs_kt", "track_deg",
                  "baro_rate_fpm", "geom_rate_fpm"]
QUALITY_COLS = ["nic", "nac_p", "sil", "version", "category"]
FLOAT32_COLS = ["alt_baro_ft", "alt_geom_ft", "gs_kt", "track_deg", "baro_rate_fpm", "geom_rate_fpm",
                "nic", "nac_p", "sil", "version", "rssi", "pos_age_s"]
CATEGORY_COLS = ["flight_id", "icao", "callsign", "squawk", "category", "src", "registration",
                 "actype", "fmt", "source_file", "attack_type", "split_group"]


@dataclass
class SpoofConfig:
    target_frac: float = 0.25        # stop when this share of rows is spoofed
    seed: int = 303
    weights: dict = field(default_factory=lambda: {t: 1.0 for t in ATTACK_TYPES})
    window_s: tuple = (180.0, 900.0)       # attack length on a victim / ghost track
    ghost_replay_prob: float = 0.5         # share of ghosts that replay a real segment
    ghost_shift_nm: tuple = (20.0, 120.0)  # how far a replayed segment is moved
    offset_nm: tuple = (0.5, 5.0)          # final drift of a position_offset attack
    alt_step_ft: tuple = (500.0, 3000.0)
    gs_scale: tuple = (0.6, 1.5)           # ground speed multiplier range (|1-x| >= 0.15)
    vrate_fpm: tuple = (1000.0, 3000.0)
    dup_dist_nm: tuple = (20.0, 120.0)     # icao_dup: distance from the real aircraft
    flood_n: tuple = (15, 40)              # ghosts per flood
    flood_window_s: tuple = (120.0, 600.0)
    flood_radius_nm: float = 15.0
    attacker_rssi: tuple = (-22.0, -6.0)   # fallback dBFS range if the data has no RSSI to copy
    rssi_mode: str = "auto"                # on (own receiver) | off (merged multi-receiver data, e.g. OpenSky) | auto
    # Measurement realism for generated tracks (calibrated on the Nov 10-11 local capture, so
    # synthetic tracks are no smoother or more regular than genuine ones). Used by synth_track().
    pos_noise_nm: float = 0.001            # ~2 m position noise (CPR resolution)
    ts_jitter_s: float = 0.05              # seen_pos is reported to 0.1 s
    gs_noise_kt: float = 1.0
    trk_noise_deg: float = 0.25
    alt_noise_ft: float = 6.0              # level-flight altitude wobble before 25-ft quantization
    anchor_jitter_nm: float = 3.0          # ghosts are centred near where/when real traffic flies
    max_victim_frac: float = 0.5           # at most this share of real flights get attacked
    max_attacks: int = 20000


# --------------------------------------------------------------------------------------
# Geometry and identity helpers
# --------------------------------------------------------------------------------------

def move(lat, lon, north_nm, east_nm):
    """Shift positions by north/east nautical miles (flat-earth, fine for < ~200 nm)."""
    lat = np.asarray(lat, dtype=float)
    lat2 = lat + np.asarray(north_nm) / 60.0
    lon2 = np.asarray(lon, dtype=float) + np.asarray(east_nm) / (60.0 * np.cos(np.radians(lat)))
    return lat2, lon2


def dist_nm(lat1, lon1, lat2, lon2):
    dn = (np.asarray(lat2) - lat1) * 60.0
    de = (np.asarray(lon2) - lon1) * 60.0 * np.cos(np.radians(lat1))
    return np.hypot(dn, de)


class Ids:
    """Hands out ICAO addresses and callsigns that do not occur in the data."""

    def __init__(self, rng, used_icao, used_callsigns):
        self.rng = rng
        self.icao = set(used_icao)
        self.callsigns = set(c for c in used_callsigns if isinstance(c, str))

    def new_icao(self) -> str:
        while True:  # US civil block a00001-adf7c7, like most traffic in the data
            h = f"{int(self.rng.integers(0xA00001, 0xADF7C8)):06x}"
            if h not in self.icao:
                self.icao.add(h)
                return h

    def new_callsign(self) -> str:
        letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
        while True:
            if self.rng.random() < 0.5:  # N-number
                cs = "N" + str(int(self.rng.integers(100, 9999))) + "".join(
                    self.rng.choice(list(letters), int(self.rng.integers(0, 3))))
            else:  # airline-style
                cs = "".join(self.rng.choice(list(letters), 3)) + str(int(self.rng.integers(1, 9999)))
            if cs not in self.callsigns:
                self.callsigns.add(cs)
                return cs


class Groups:
    """Union-find over flight ids -> split_group."""

    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


# --------------------------------------------------------------------------------------
# The generator
# --------------------------------------------------------------------------------------

class Injector:
    def __init__(self, df: pd.DataFrame, cfg: SpoofConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        df = df.copy()
        for c in df.columns:
            if isinstance(df[c].dtype, pd.CategoricalDtype):
                df[c] = df[c].astype(object)
            elif df[c].dtype == np.float32:  # work in float64; cast back on output
                df[c] = df[c].astype(np.float64)
        df["label"] = df["label"].astype(np.int8) if "label" in df else np.int8(0)
        df["attack_type"] = df["attack_type"] if "attack_type" in df else "none"
        df["attack_id"] = np.int32(-1)
        if cfg.rssi_mode == "off":
            df["rssi"] = np.nan
        self.df = df.reset_index(drop=True)
        # Donor segments are copied from this untouched snapshot, so a flight can be both a
        # donor and (separately) a victim without copying already-spoofed values.
        self.orig = self.df[["ts"] + KINEMATIC_COLS + QUALITY_COLS + ["pos_age_s", "actype"]].copy()
        self.new_frames: list[pd.DataFrame] = []
        self.attacks: list[dict] = []
        self.n_spoofed = 0
        self.n_added = 0

        d = self.df
        self.ts = d["ts"].to_numpy(float)
        self.air = ~d["on_ground"].to_numpy(bool)
        self.flight_rows = {fid: np.asarray(ix) for fid, ix in d.groupby("flight_id", sort=False).indices.items()}
        self.fids = list(self.flight_rows)
        n_air = np.array([self.air[ix].sum() for ix in self.flight_rows.values()], float)
        self.fid_p = n_air / n_air.sum() if n_air.sum() else None
        self.victims_used: set = set()
        self.max_victims = int(cfg.max_victim_frac * len(self.flight_rows))
        self.donors_used: set = set()
        self.ids = Ids(self.rng, d["icao"].unique(), d["callsign"].dropna().unique())
        self.groups = Groups()
        self.has_rssi = cfg.rssi_mode == "on" or (cfg.rssi_mode == "auto" and d["rssi"].notna().mean() > 0.5)
        # Pools of genuine values so injected rows look like the data around them.
        self.pos_age_pool = d["pos_age_s"].dropna().to_numpy()
        self.squawk_pool = d["squawk"].dropna().to_numpy()
        self.geom_rate_common = d["geom_rate_fpm"].notna().mean() > 0.5
        self.t_min, self.t_max = float(self.ts.min()), float(self.ts.max())
        self.lat_rng = (float(d["lat"].quantile(0.02)), float(d["lat"].quantile(0.98)))
        self.lon_rng = (float(d["lon"].quantile(0.02)), float(d["lon"].quantile(0.98)))
        dt = d.groupby("flight_id", sort=False)["ts"].diff()
        self.dt_med = float(np.clip(dt.median(), 0.5, 30.0)) if dt.notna().any() else 5.0
        air_rows = d.loc[self.air]
        self.gs_pool = air_rows["gs_kt"].dropna().to_numpy()
        self.alt_pool = air_rows["alt_baro_ft"].dropna().to_numpy()
        self.quality_pool = air_rows[QUALITY_COLS].dropna(subset=["nic"]).head(200000)
        self.fmt = d["fmt"].mode().iat[0] if len(d) else "readsb-hist"
        # Realism pools, all taken from the genuine data:
        #   dt_pool      gaps between consecutive reports (incl. dropouts) for generated tracks
        #   anchor_pool  airborne positions, so ghosts appear where real traffic flies
        #   rssi_pool    signal levels, so the spoofer is no louder than a typical aircraft
        #   rssi_resid   message-to-message RSSI scatter, so the spoofer is no steadier either
        dt_air = dt[self.air & dt.notna().to_numpy()]
        self.dt_pool = dt_air[(dt_air >= 0.5) & (dt_air <= 120)].to_numpy()
        take = min(len(air_rows), 200000)
        self.anchor_pool = (air_rows[["lat", "lon", "ts", "alt_baro_ft", "gs_kt"]].dropna()
                            .sample(min(take, int(air_rows[["alt_baro_ft", "gs_kt"]].notna().all(axis=1).sum())),
                                    random_state=cfg.seed).to_numpy() if take else None)
        if self.anchor_pool is not None and not len(self.anchor_pool):
            self.anchor_pool = None
        self.anchor_state = None   # (alt, gs) of the last anchor, used by synth_track
        # dt sequences of whole genuine flights (block bootstrap keeps dropouts clustered like real ones)
        self.dt_seqs = [a[(a >= 0.5) & (a <= 120)] for a in
                        (np.diff(self.ts[ix]) for ix in self.flight_rows.values() if len(ix) > 20)]
        self.dt_seqs = [a for a in self.dt_seqs if len(a) > 10]
        # GNSS-minus-baro altitude: grows with altitude in real data (~100 ft low, ~1,700 ft at FL400)
        # and differs per aircraft/weather. Keep the altitude curve and per-flight offsets.
        both = air_rows[["flight_id", "alt_baro_ft", "alt_geom_ft"]].dropna()
        self.bgd_x = self.bgd_y = None
        if len(both) > 1000:
            diff = both["alt_geom_ft"] - both["alt_baro_ft"]
            b = (both["alt_baro_ft"] // 1000) * 1000 + 500
            g = diff.groupby(b).agg(["median", "size"])
            g = g[g["size"] >= 200]
            if len(g) >= 2:
                self.bgd_x, self.bgd_y = g.index.to_numpy(float), g["median"].to_numpy(float)
                resid = diff - np.interp(both["alt_baro_ft"], self.bgd_x, self.bgd_y)
                self.bgd_resid = resid.groupby(both["flight_id"].to_numpy()).mean().clip(-600, 600).to_numpy()
        self.rssi_pool = d["rssi"].dropna().to_numpy()
        if len(self.rssi_pool):
            med = d.groupby("flight_id", sort=False)["rssi"].transform(
                lambda s: s.rolling(5, center=True, min_periods=1).median())
            r = (d["rssi"] - med).dropna().to_numpy()
            self.rssi_resid = r[np.abs(r) < 15]
        else:
            self.rssi_resid = np.zeros(1)

    # ---- bookkeeping -------------------------------------------------------------

    def frac(self) -> float:
        return self.n_spoofed / max(1, len(self.df) + self.n_added)

    def u(self, lo_hi):
        return float(self.rng.uniform(*lo_hi))

    def rssi_base(self) -> float:
        """Signal level of one spoofing transmitter: drawn from the levels real aircraft
        arrive at, so loudness alone gives nothing away."""
        if len(self.rssi_pool):
            return float(self.rng.choice(self.rssi_pool))
        return self.u(self.cfg.attacker_rssi)

    def rssi(self, n, base=None):
        """Per-message RSSI from one fixed ground transmitter: a steady level plus the same
        message-to-message scatter real aircraft show. What it lacks is the dependence on
        claimed distance - that is the physical cue the detector should learn."""
        if not self.has_rssi:
            return np.full(n, np.nan)
        base = self.rssi_base() if base is None else base
        return np.clip(base + self.rng.choice(self.rssi_resid, n), -49.5, -0.5)

    def anchor(self, jitter_nm=None):
        """A random place AND time where genuine traffic was flying (plus a little spatial
        jitter), so ghosts match real traffic's geography, density and time of day."""
        if self.anchor_pool is None:
            return self.u(self.lat_rng), self.u(self.lon_rng), self.u((self.t_min, self.t_max))
        lat, lon, t, alt, gs = self.anchor_pool[int(self.rng.integers(len(self.anchor_pool)))]
        self.anchor_state = (float(alt), float(gs))
        j = self.cfg.anchor_jitter_nm if jitter_nm is None else jitter_nm
        r, b = j * np.sqrt(self.rng.random()), self.u((0, 360))
        lat2, lon2 = move(lat, lon, r * np.cos(np.radians(b)), r * np.sin(np.radians(b)))
        return float(lat2), float(lon2), float(t)

    def clamp_t0(self, t0, dur):
        return float(np.clip(t0, self.t_min, max(self.t_min, self.t_max - dur)))

    def sample_dt(self, n):
        """Message gaps copied in order from a real flight (wrapping around if needed)."""
        if self.dt_seqs:
            seq = self.dt_seqs[int(self.rng.integers(len(self.dt_seqs)))]
            start = int(self.rng.integers(len(seq)))
            return np.resize(np.roll(seq, -start), n)
        if len(self.dt_pool):
            return self.rng.choice(self.dt_pool, n)
        return self.dt_med * np.clip(1 + self.rng.normal(0, 0.15, n), 0.5, 2.0)

    def in_area(self, lat, lon) -> bool:
        return (np.all((lat >= self.lat_rng[0]) & (lat <= self.lat_rng[1]))
                and np.all((lon >= self.lon_rng[0]) & (lon <= self.lon_rng[1])))

    def window(self, fid, length_s, need_alt=False):
        """Rows of flight fid inside a random airborne window of ~length_s seconds."""
        rows = self.flight_rows[fid]
        rows = rows[self.air[rows]]
        if need_alt:
            rows = rows[self.df["alt_baro_ft"].to_numpy()[rows] == self.df["alt_baro_ft"].to_numpy()[rows]]
        if len(rows) < 10:
            return None
        t = self.ts[rows]
        if t[-1] - t[0] < length_s:
            length_s = (t[-1] - t[0]) * 0.8
            if length_s < self.cfg.window_s[0] * 0.5:
                return None
        t0 = float(self.rng.uniform(t[0], t[-1] - length_s))
        sel = rows[(t >= t0) & (t <= t0 + length_s)]
        return sel if len(sel) >= 10 else None

    def pick_victim(self, exclude=()):
        if len(self.victims_used) >= self.max_victims:
            return None
        return self.pick_flight(self.victims_used | set(exclude))

    def pick_donor(self, exclude=()):
        return self.pick_flight(self.donors_used | set(exclude))

    def pick_flight(self, exclude=()):
        """A random flight, weighted by its number of airborne reports, so victims and donors
        look like the traffic a receiver actually sees (picking per flight over-represents
        airliners passing through vs. the local training flights that fill most of the data)."""
        for _ in range(50):
            fid = self.fids[int(self.rng.choice(len(self.fids), p=self.fid_p))]
            if fid not in exclude:
                return fid
        return None

    def new_rows(self, kin: pd.DataFrame, *, icao, callsign, flight_id, attack_id, attack_type,
                 group, identity=None, quality=None, pos_age=None) -> pd.DataFrame:
        n = len(kin)
        out = pd.DataFrame({c: kin[c].to_numpy() for c in ["ts"] + KINEMATIC_COLS})
        out["flight_id"] = flight_id
        out["icao"] = icao
        out["callsign"] = callsign
        ident = identity or {}
        out["registration"] = ident.get("registration")
        out["actype"] = ident.get("actype")
        sq = ident.get("squawk")
        if sq is None and len(self.squawk_pool):
            sq = self.squawk_pool[int(self.rng.integers(len(self.squawk_pool)))]
        out["squawk"] = sq
        if quality is None:
            quality = (self.quality_pool.iloc[int(self.rng.integers(len(self.quality_pool)))]
                       if len(self.quality_pool) else pd.Series({c: np.nan for c in QUALITY_COLS}))
        for c in QUALITY_COLS:
            out[c] = quality[c]
        if ident.get("category") is not None:
            out["category"] = ident["category"]
        out["src"] = "adsb_icao"
        out["rssi"] = self.rssi(n)
        if pos_age is None:
            pos_age = self.rng.choice(self.pos_age_pool, n) if len(self.pos_age_pool) else 0.0
        out["pos_age_s"] = pos_age
        out["after_gap"] = False
        out["fmt"] = self.fmt
        out["source_file"] = "synthetic"
        out["label"] = np.int8(1)
        out["attack_type"] = attack_type
        out["attack_id"] = np.int32(attack_id)
        out["_group"] = group
        self.new_frames.append(out)
        self.n_spoofed += n
        self.n_added += n
        return out

    def synth_track(self, lat0, lon0, t0, dur, alt0=None, gs0=None):
        """Generated track that flies and reports like the genuine traffic around it.

        Truth: straight legs with occasional coordinated turns (1-3 deg/s for 10-60 s),
        slowly drifting speed, level flight or a steady climb/descent.
        Reports: the genuine data's message spacing (including dropouts), ~2 m position
        noise, 0.1-s timestamp rounding, and speed/track/altitude noise - so a detector
        can't tell it apart by being "too clean" or "too regular"."""
        c = self.cfg
        dt = self.sample_dt(max(10, int(3 * dur / self.dt_med) + 10))
        ts_true = t0 + np.concatenate([[0.0], np.cumsum(dt[:-1])])
        keep = ts_true <= t0 + dur
        keep[:10] = True
        ts_true, dt = ts_true[keep], dt[keep]
        n = len(ts_true)

        if gs0 is None:
            gs0 = float(self.rng.choice(self.gs_pool)) if len(self.gs_pool) else 250.0
        gs0 = float(np.clip(gs0, 50, 520))
        if alt0 is None:
            alt0 = float(self.rng.choice(self.alt_pool)) if len(self.alt_pool) else 10000.0
        vr = float(self.rng.choice([0, 0, 0, -1, 1])) * self.u((300, 1800 if alt0 > 5000 else 900))

        # turn-rate profile (deg/s): mostly straight, sometimes a turn
        rate = np.zeros(n)
        i = 0
        while i < n:
            if self.rng.random() < min(1.0, dt[i] / 200.0):   # about one turn every 3 min
                length = self.u((10, 60))
                r = (1 if self.rng.random() < 0.5 else -1) * self.u((1.0, 3.0))
                j = i + int(np.searchsorted(np.cumsum(dt[i:]), length)) + 1
                rate[i:j] = r
                i = j
            else:
                i += 1
        rate += self.rng.normal(0, 0.03, n)
        trk = (self.u((0, 360)) + np.concatenate([[0.0], np.cumsum(rate[:-1] * dt[:-1])])) % 360
        gs = gs0 + np.cumsum(self.rng.normal(0, 0.3, n)).clip(-15, 15)
        step = gs * dt / 3600.0
        hdg = trk + rate * dt / 2.0   # fly each leg on the mid-interval heading (turns stay on the arc)
        north = np.concatenate([[0.0], np.cumsum(step * np.cos(np.radians(hdg)))[:-1]])
        east = np.concatenate([[0.0], np.cumsum(step * np.sin(np.radians(hdg)))[:-1]])
        lat, lon = move(np.full(n, lat0), np.full(n, lon0),
                        north + self.rng.normal(0, c.pos_noise_nm, n),
                        east + self.rng.normal(0, c.pos_noise_nm, n))
        alt = np.clip(alt0 + vr * (ts_true - t0) / 60.0, 300, 45000)
        alt_rep = alt + self.rng.normal(0, c.alt_noise_ft, n)
        ts = ts_true + self.rng.uniform(-c.ts_jitter_s, c.ts_jitter_s, n)
        baro_rate = np.round((vr + self.rng.normal(0, 64, n)) / 64) * 64
        geom_rate = (np.round((baro_rate + self.rng.normal(0, 64, n)) / 32) * 32
                     if self.geom_rate_common else np.full(n, np.nan))
        alt_baro = np.round(alt_rep / 25) * 25
        if self.bgd_x is not None:   # GNSS altitude = baro + (altitude curve + this aircraft's offset), slowly drifting
            off = (np.interp(alt, self.bgd_x, self.bgd_y) + float(self.rng.choice(self.bgd_resid))
                   + np.cumsum(self.rng.normal(0, 6, n)))
            alt_geom = alt_baro + np.round(off / 25) * 25
        else:
            alt_geom = np.round((alt_rep + self.rng.normal(150, 50)) / 25) * 25
        return pd.DataFrame({
            "ts": np.maximum.accumulate(ts), "lat": lat, "lon": lon,
            "alt_baro_ft": alt_baro,
            "alt_geom_ft": alt_geom,
            "on_ground": False, "gs_kt": np.round((gs + self.rng.normal(0, c.gs_noise_kt, n)) * 10) / 10,
            "track_deg": np.round(((trk + self.rng.normal(0, c.trk_noise_deg, n)) % 360) * 100) / 100,
            "baro_rate_fpm": baro_rate, "geom_rate_fpm": geom_rate,
        })

    def record(self, **kw):
        kw["attack_id"] = len(self.attacks)
        self.attacks.append(kw)

    # ---- attacks -------------------------------------------------------------------

    def ghost(self, aid):
        cfg = self.cfg
        icao, cs = self.ids.new_icao(), self.ids.new_callsign()
        if self.rng.random() < cfg.ghost_replay_prob:
            donor = self.pick_donor()
            rows = self.window(donor, self.u(cfg.window_s)) if donor else None
            if rows is None:
                return False
            kin = self.orig.loc[rows, ["ts"] + KINEMATIC_COLS].copy()
            # Centre the copied segment on a place and time where real traffic was flying (not
            # empty airspace), at least ghost_shift_nm[0] away from where the donor really was.
            mid = len(kin) // 2
            la0, lo0 = kin["lat"].iat[mid], kin["lon"].iat[mid]
            for _ in range(20):
                tlat, tlon, t_anchor = self.anchor()
                dn, de = (tlat - la0) * 60.0, (tlon - lo0) * 60.0 * np.cos(np.radians(la0))
                d, brg = float(np.hypot(dn, de)), float(np.degrees(np.arctan2(de, dn)) % 360)
                if d < cfg.ghost_shift_nm[0]:
                    continue
                lat = kin["lat"].to_numpy() - la0 + tlat
                lon = kin["lon"].to_numpy() - lo0 + tlon
                if self.in_area(lat, lon):
                    break
            else:
                return False
            dur = kin["ts"].iat[-1] - kin["ts"].iat[0]
            shift = self.clamp_t0(t_anchor - dur / 2, dur) - kin["ts"].iat[0]
            kin["lat"], kin["lon"], kin["ts"] = lat, lon, kin["ts"] + shift
            q = self.orig.loc[rows[0], QUALITY_COLS]
            fid = f"{icao}_{pd.to_datetime(kin['ts'].iat[0], unit='s', utc=True):%Y%m%dT%H%M%SZ}"
            self.groups.union(fid, donor)
            self.donors_used.add(donor)
            self.new_rows(kin, icao=icao, callsign=cs, flight_id=fid, attack_id=aid, attack_type="ghost",
                          group=fid, quality=q, identity={"actype": self.orig.at[rows[0], "actype"]},
                          pos_age=self.orig.loc[rows, "pos_age_s"].to_numpy())
            self.record(attack_type="ghost", style="replay", donor_flight_id=donor, new_flight_ids=fid,
                        t_start=kin["ts"].iat[0], t_end=kin["ts"].iat[-1], n_rows=len(kin),
                        params=json.dumps({"shift_nm": round(d, 1), "bearing_deg": round(brg)}))
        else:
            alat, alon, t_anchor = self.anchor()
            a_alt, a_gs = self.anchor_state or (None, None)
            dur = self.u(cfg.window_s)
            kin = self.synth_track(alat, alon, self.clamp_t0(t_anchor - dur / 2, dur), dur, alt0=a_alt, gs0=a_gs)
            mid = len(kin) // 2   # slide the track so its middle sits on the anchor
            kin["lat"] = kin["lat"] - kin["lat"].iat[mid] + alat
            kin["lon"] = kin["lon"] - kin["lon"].iat[mid] + alon
            fid = f"{icao}_{pd.to_datetime(kin['ts'].iat[0], unit='s', utc=True):%Y%m%dT%H%M%SZ}"
            self.new_rows(kin, icao=icao, callsign=cs, flight_id=fid, attack_id=aid, attack_type="ghost", group=fid)
            self.record(attack_type="ghost", style="synthetic", new_flight_ids=fid,
                        t_start=kin["ts"].iat[0], t_end=kin["ts"].iat[-1], n_rows=len(kin), params="{}")
        return True

    def position_offset(self, aid):
        cfg = self.cfg
        victim = self.pick_victim()
        rows = self.window(victim, self.u(cfg.window_s)) if victim else None
        if rows is None:
            return False
        t = self.ts[rows]
        D, brg = self.u(cfg.offset_nm), self.u((0, 360))
        ramp = (t - t[0]) / max(1e-9, t[-1] - t[0])
        lat, lon = move(self.df.loc[rows, "lat"], self.df.loc[rows, "lon"],
                        D * ramp * np.cos(np.radians(brg)), D * ramp * np.sin(np.radians(brg)))
        self._mark(rows, aid, "position_offset", lat=lat, lon=lon)
        self.victims_used.add(victim)
        self.record(attack_type="position_offset", style="ramp", victim_flight_id=victim,
                    t_start=t[0], t_end=t[-1], n_rows=len(rows),
                    params=json.dumps({"final_offset_nm": round(D, 2), "bearing_deg": round(brg)}))
        return True

    def alt_vel(self, aid):
        cfg = self.cfg
        style = str(self.rng.choice(["alt_step", "alt_ramp", "gs_scale", "vrate"]))
        victim = self.pick_victim()
        rows = self.window(victim, self.u(cfg.window_s), need_alt=style.startswith("alt")) if victim else None
        if rows is None:
            return False
        d, t = self.df, self.ts[rows]
        sign = 1.0 if self.rng.random() < 0.5 else -1.0
        changes, params = {}, {}
        if style in ("alt_step", "alt_ramp"):
            off = sign * self.u(cfg.alt_step_ft)
            prof = np.ones(len(rows)) if style == "alt_step" else (t - t[0]) / max(1e-9, t[-1] - t[0])
            delta = np.round(off * prof / 25) * 25
            changes["alt_baro_ft"] = d.loc[rows, "alt_baro_ft"].to_numpy() + delta
            both = bool(self.rng.random() < 0.5)  # attacker also forges GNSS altitude?
            if both:
                changes["alt_geom_ft"] = d.loc[rows, "alt_geom_ft"].to_numpy() + delta
            params = {"offset_ft": round(off), "geom_alt_too": both}
        elif style == "gs_scale":
            lo, hi = cfg.gs_scale
            k = self.u((lo, 0.85)) if sign < 0 else self.u((1.15, hi))
            changes["gs_kt"] = d.loc[rows, "gs_kt"].to_numpy() * k
            params = {"scale": round(k, 2)}
        else:
            vr = sign * self.u(cfg.vrate_fpm)
            changes["baro_rate_fpm"] = d.loc[rows, "baro_rate_fpm"].fillna(0).to_numpy() + vr
            params = {"added_fpm": round(vr)}
        self._mark(rows, aid, "alt_vel", **changes)
        self.victims_used.add(victim)
        self.record(attack_type="alt_vel", style=style, victim_flight_id=victim,
                    t_start=t[0], t_end=t[-1], n_rows=len(rows), params=json.dumps(params))
        return True

    def icao_dup(self, aid):
        cfg = self.cfg
        victim = self.pick_victim()
        vrows = self.window(victim, self.u(cfg.window_s)) if victim else None
        if vrows is None:
            return False
        donor = self.pick_donor({victim})
        if donor is None:
            return False
        dur = self.ts[vrows[-1]] - self.ts[vrows[0]]
        drows = self.window(donor, dur)
        if drows is None:
            return False
        kin = self.orig.loc[drows, ["ts"] + KINEMATIC_COLS].copy()
        v0 = self.df.loc[vrows[0]]
        for _ in range(20):
            brg, dd = self.u((0, 360)), self.u(cfg.dup_dist_nm)
            tlat, tlon = move(v0["lat"], v0["lon"], dd * np.cos(np.radians(brg)), dd * np.sin(np.radians(brg)))
            lat = kin["lat"].to_numpy() - kin["lat"].iat[0] + tlat
            lon = kin["lon"].to_numpy() - kin["lon"].iat[0] + tlon
            if self.in_area(lat, lon):
                break
        else:
            return False
        kin["lat"], kin["lon"] = lat, lon
        kin["ts"] = kin["ts"] - kin["ts"].iat[0] + v0["ts"]
        ident = {c: v0[c] for c in ["registration", "actype", "squawk", "category"]}
        self.new_rows(kin, icao=v0["icao"], callsign=v0["callsign"], flight_id=victim, attack_id=aid,
                      attack_type="icao_dup", group=victim, identity=ident,
                      quality=self.df.loc[vrows[0], QUALITY_COLS],
                      pos_age=self.orig.loc[drows, "pos_age_s"].to_numpy())
        self.groups.union(victim, donor)
        self.victims_used.add(victim)
        self.donors_used.add(donor)
        self.record(attack_type="icao_dup", style="hijack", victim_flight_id=victim, donor_flight_id=donor,
                    t_start=kin["ts"].iat[0], t_end=kin["ts"].iat[-1], n_rows=len(kin),
                    params=json.dumps({"start_dist_nm": round(dd, 1), "bearing_deg": round(brg)}))
        return True

    def flood(self, aid):
        cfg = self.cfg
        n = int(self.rng.integers(cfg.flood_n[0], cfg.flood_n[1] + 1))
        W = self.u(cfg.flood_window_s)
        clat, clon, t_anchor = self.anchor(jitter_nm=0.0)
        t0 = self.clamp_t0(t_anchor - W / 2, W)
        base_rssi = self.rssi_base()
        fids, rows = [], 0
        for _ in range(n):
            r, b = cfg.flood_radius_nm * np.sqrt(self.rng.random()), self.u((0, 360))
            lat0, lon0 = move(clat, clon, r * np.cos(np.radians(b)), r * np.sin(np.radians(b)))
            start = t0 + self.u((0, W * 0.3))
            self.anchor()   # each flood ghost borrows the altitude/speed of some real aircraft
            a_alt, a_gs = self.anchor_state or (None, None)
            kin = self.synth_track(float(lat0), float(lon0), start, self.u((W * 0.4, W)), alt0=a_alt, gs0=a_gs)
            icao = self.ids.new_icao()
            fid = f"{icao}_{pd.to_datetime(kin['ts'].iat[0], unit='s', utc=True):%Y%m%dT%H%M%SZ}"
            out = self.new_rows(kin, icao=icao, callsign=self.ids.new_callsign(), flight_id=fid,
                                attack_id=aid, attack_type="flood", group=f"flood_{aid}")
            if self.has_rssi:  # one transmitter for the whole flood
                out["rssi"] = self.rssi(len(out), base=base_rssi)
            fids.append(fid)
            rows += len(kin)
        self.record(attack_type="flood", style=f"{n}_ghosts", new_flight_ids=";".join(fids),
                    t_start=t0, t_end=t0 + W, n_rows=rows,
                    params=json.dumps({"n_ghosts": n, "center": [round(clat, 4), round(clon, 4)]}))
        return True

    def _mark(self, rows, aid, attack_type, **changes):
        """Overwrite genuine rows in place (spoofer overpowers the real transmitter)."""
        for col, vals in changes.items():
            self.df.loc[rows, col] = vals
        self.df.loc[rows, "label"] = np.int8(1)
        self.df.loc[rows, "attack_type"] = attack_type
        self.df.loc[rows, "attack_id"] = np.int32(aid)
        if self.has_rssi:
            self.df.loc[rows, "rssi"] = self.rssi(len(rows))
        self.n_spoofed += len(rows)

    # ---- driver --------------------------------------------------------------------

    def run(self):
        """Row-balanced: always run the attack type that is furthest below its share of
        spoofed rows, so bulky attacks (floods) don't crowd out the others. A type that
        keeps failing (no usable victims or donors left) is retired."""
        w = {k: float(v) for k, v in self.cfg.weights.items() if v > 0}
        rows_by = {k: 0 for k in w}
        fails = {k: 0 for k in w}
        while self.frac() < self.cfg.target_frac and len(self.attacks) < self.cfg.max_attacks and w:
            kind = min(w, key=lambda k: rows_by[k] / w[k])
            before = self.n_spoofed
            if getattr(self, kind)(len(self.attacks)):
                rows_by[kind] += self.n_spoofed - before
                fails[kind] = 0
            else:
                fails[kind] += 1
                if fails[kind] >= 40:
                    print(f"note: no more usable flights for '{kind}' after {rows_by[kind]:,} rows",
                          file=sys.stderr)
                    del w[kind]
        if self.frac() < self.cfg.target_frac:
            print(f"warning: reached {self.frac():.1%} spoofed, below the {self.cfg.target_frac:.0%} target",
                  file=sys.stderr)
        return self.finish()

    def finish(self):
        d = self.df
        d["_group"] = d["flight_id"]
        out = pd.concat([d] + self.new_frames, ignore_index=True)
        out["split_group"] = [self.groups.find(g) for g in out["_group"]]
        out = out.drop(columns="_group").sort_values(["icao", "ts"], kind="mergesort").reset_index(drop=True)
        out["time"] = pd.to_datetime(out["ts"], unit="s", utc=True)
        out["on_ground"] = out["on_ground"].astype(bool)
        out["after_gap"] = out["after_gap"].astype(bool)
        for c in FLOAT32_COLS:
            out[c] = out[c].astype("float32")
        for c in CATEGORY_COLS:
            out[c] = out[c].astype("category")
        out["label"] = out["label"].astype(np.int8)
        out["attack_id"] = out["attack_id"].astype(np.int32)

        attacks = pd.DataFrame(self.attacks)
        if len(attacks):
            for c in ["t_start", "t_end"]:
                attacks[c] = pd.to_datetime(attacks[c], unit="s", utc=True)
        by_type = out[out.label == 1].groupby("attack_type", observed=True).agg(
            rows=("ts", "size"), attacks=("attack_id", "nunique"))
        report = {
            "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self.cfg).items()},
            "rows_total": int(len(out)),
            "rows_genuine": int((out.label == 0).sum()),
            "rows_spoofed": int((out.label == 1).sum()),
            "spoofed_frac": round(float((out.label == 1).mean()), 4),
            "attacks_total": len(self.attacks),
            "by_type": {k: {kk: int(vv) for kk, vv in r.items()} for k, r in by_type.to_dict("index").items()},
            "flights_genuine": int(out.loc[out.label == 0, "flight_id"].nunique()),
            "split_groups": int(out["split_group"].nunique()),
            "rssi_used": bool(self.has_rssi),
            "rssi_mode": self.cfg.rssi_mode,
            "median_dt_s": self.dt_med,
        }
        return out, attacks, report


def inject(positions: pd.DataFrame, cfg: SpoofConfig | None = None):
    """positions DataFrame (from adsbx_loader) -> (labeled positions, attacks table, report dict)."""
    return Injector(positions, cfg or SpoofConfig()).run()


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="Inject labeled ADS-B spoofing attacks into genuine flight data.",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("input", help="loader output folder (with positions.parquet) or a positions .parquet file")
    ap.add_argument("-o", "--out", required=True, help="output folder")
    ap.add_argument("--target-frac", type=float, default=SpoofConfig.target_frac, help="share of rows to spoof")
    ap.add_argument("--seed", type=int, default=SpoofConfig.seed, help="random seed (same seed = same dataset)")
    ap.add_argument("--rssi", choices=["auto", "on", "off"], default="auto",
                    help="attacker RSSI model: 'on' for your own receiver, 'off' for ADS-B Exchange "
                         "(blanks RSSI on all rows so it can't leak the label)")
    ap.add_argument("--weights", nargs=5, type=float, metavar=ATTACK_TYPES, default=None,
                    help="relative frequency of each attack type, in the order listed")
    a = ap.parse_args(argv)

    src = Path(a.input).expanduser()
    if src.is_dir():
        src = src / "positions.parquet"
    if not src.exists():
        raise SystemExit(f"{src} not found")
    cfg = SpoofConfig(target_frac=a.target_frac, seed=a.seed, rssi_mode=a.rssi)
    if a.weights:
        cfg.weights = dict(zip(ATTACK_TYPES, a.weights))

    print(f"Reading {src} ...")
    pos = pd.read_parquet(src)
    if (pos.get("label", pd.Series(0)) != 0).any():
        raise SystemExit("input already contains spoofed rows - run this on loader output only")
    print(f"  {len(pos):,} genuine positions, {pos['flight_id'].nunique():,} flights. Injecting attacks...")
    out, attacks, report = inject(pos, cfg)

    dst = Path(a.out).expanduser()
    dst.mkdir(parents=True, exist_ok=True)
    out.to_parquet(dst / "positions_labeled.parquet", engine="pyarrow", compression="zstd", index=False)
    attacks.to_csv(dst / "attacks.csv", index=False)
    with open(dst / "spoof_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\nDone -> {dst}")
    print(f"  rows: {report['rows_total']:,} total, {report['rows_spoofed']:,} spoofed "
          f"({report['spoofed_frac']:.1%}), {report['attacks_total']:,} attacks")
    for k, v in report["by_type"].items():
        print(f"    {k:16s} {v['attacks']:5,} attacks  {v['rows']:9,} rows")
    print(f"  split by 'split_group' ({report['split_groups']:,} groups), RSSI attacker model: "
          f"{'on' if report['rssi_used'] else 'off (RSSI blanked)' if a.rssi == 'off' else 'off (no RSSI in input)'}")


if __name__ == "__main__":
    main()
