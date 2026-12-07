#!/usr/bin/env python3
"""
opensky_loader.py - Step 1b: load OpenSky Network data (cross-source test only).

Downloads historical state vectors from the OpenSky Trino database and converts them
to the same schema adsbx_loader.py writes, so the rest of the pipeline runs unchanged.

Input:   OpenSky account with historical-data access (configured in pyopensky)
Output:  <out>/positions.parquet, flights.parquet, load_report.json  (as adsbx_loader.py)
         one cached raw download per hour in --cache (re-runs skip cached hours)

Main functions
  download()       query one hour at a time, caching each hour to disk
  to_raw()         map OpenSky columns to the loader's raw row layout
  snapshot_thin()  keep the last position per aircraft per 5-s bin (matches the receiver logger)
  run()            download -> convert -> thin -> adsbx_loader.clean_and_split

Query rules (OpenSky Trino): every query filters on the `hour` partition, one hour per
query, one query at a time, only the needed columns, only inside --bbox.

Column mapping (OpenSky -> project schema)
  lastposupdate -> ts                        baroaltitude, geoaltitude (m) -> alt_baro_ft, alt_geom_ft
  velocity (m/s) -> gs_kt                    heading -> track_deg
  vertrate (m/s) -> baro_rate_fpm            rssi -> NaN (OpenSky has no signal strength)
  `serials` is not downloaded: injected rows would have none, which would leak the label.

Setup
  pip install pyopensky
  OpenSky username/password go in pyopensky's settings.conf
  (macOS: ~/Library/Application Support/pyopensky/settings.conf).

Usage (times are UTC)
  python src/opensky_loader.py --start "2026-11-05 14:00" --hours 6 -o data/processed/opensky_20261105
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adsbx_loader import (  # noqa: E402  (same folder)
    MIN_TS, RAW_COLS, Config, _to_parquet, clean_and_split, require_parquet_engine,
)

M_TO_FT = 3.280839895
MS_TO_KT = 1.943844492
MS_TO_FPM = 196.8503937

COLUMNS = ["time", "icao24", "lat", "lon", "velocity", "heading", "vertrate", "callsign",
           "onground", "squawk", "baroaltitude", "geoaltitude", "lastposupdate", "lastcontact"]

DEFAULT_BBOX = (27.5, 31.0, -83.0, -79.5)  # lat_min, lat_max, lon_min, lon_max (central/north FL)


# --------------------------------------------------------------------------------------
# Download (one hour per query)
# --------------------------------------------------------------------------------------

def _query_hour(trino, hour: pd.Timestamp, bbox) -> pd.DataFrame:
    from sqlalchemy import select
    from pyopensky.schema import StateVectorsData4 as SV

    h0 = hour.strftime("%Y-%m-%d %H:%M:%S")
    h1 = (hour + pd.Timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
    q = (
        select(SV)
        .with_only_columns(*[getattr(SV, c) for c in COLUMNS])
        .where(SV.hour >= h0)            # partition filter: required by OpenSky
        .where(SV.hour < h1)
        .where(SV.lat >= bbox[0]).where(SV.lat <= bbox[1])
        .where(SV.lon >= bbox[2]).where(SV.lon <= bbox[3])
    )
    return trino.query(q)


def download(start: pd.Timestamp, hours: int, bbox, cache_dir: Path) -> list[Path]:
    """Fetch each hour into cache_dir/<YYYYmmddTHH>.parquet; skip hours already cached."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    trino = None
    paths = []
    for i in range(hours):
        hour = start + pd.Timedelta(hours=i)
        tag = hour.strftime("%Y%m%dT%HZ")
        path = cache_dir / f"{tag}_{bbox[0]:g}_{bbox[1]:g}_{bbox[2]:g}_{bbox[3]:g}.parquet"
        if path.exists():
            print(f"  {tag}: cached")
            paths.append(path)
            continue
        if trino is None:
            from pyopensky.trino import Trino
            trino = Trino()
        t0 = time.time()
        print(f"  {tag}: querying OpenSky ...", flush=True)
        df = _query_hour(trino, hour, bbox)
        if df is None or len(df) == 0:
            print(f"  {tag}: no rows")
            continue
        df.to_parquet(path, engine="pyarrow", compression="zstd", index=False)
        print(f"  {tag}: {len(df):,} rows in {time.time() - t0:,.0f} s")
        paths.append(path)
    return paths


# --------------------------------------------------------------------------------------
# Convert OpenSky rows -> the raw row layout adsbx_loader cleans
# --------------------------------------------------------------------------------------

def _epoch(s: pd.Series) -> np.ndarray:
    """Unix seconds from either numbers or datetimes (pyopensky may return either)."""
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype(float).to_numpy()
    t = pd.to_datetime(s, utc=True, errors="coerce")
    return ((t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()).to_numpy(float)


def _clean_str(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    s = s.mask(s == "")
    return s.astype(object).where(s.notna(), None)


def to_raw(sv: pd.DataFrame, cfg: Config, stats: Counter, source: str) -> pd.DataFrame:
    n = len(sv)
    stats["rows_raw"] += n

    icao = sv["icao24"].astype("string").str.strip().str.lower()
    ok_icao = icao.str.fullmatch(r"[0-9a-f]{6}").fillna(False) & ~icao.isin(["000000", "ffffff"])
    stats["drop_bad_icao"] += int((~ok_icao).sum())

    lat = pd.to_numeric(sv["lat"], errors="coerce").to_numpy(float)
    lon = pd.to_numeric(sv["lon"], errors="coerce").to_numpy(float)
    no_pos = np.isnan(lat) | np.isnan(lon)
    bad_pos = ~no_pos & ((np.abs(lat) > 90) | (np.abs(lon) > 180) | ((lat == 0) & (lon == 0)))

    t_msg = _epoch(sv["time"])
    t_pos = _epoch(sv["lastposupdate"])
    t_pos = np.where(np.isnan(t_pos), t_msg, t_pos)
    age = np.clip(t_msg - t_pos, 0, None)
    bad_ts = ~((t_pos >= MIN_TS) & (t_pos <= time.time() + 86400))
    stale = age > cfg.max_pos_age_s

    keep = ok_icao.to_numpy() & ~no_pos & ~bad_pos & ~bad_ts & ~stale
    stats["drop_no_position"] += int((ok_icao.to_numpy() & no_pos).sum())
    stats["drop_position_out_of_range"] += int((ok_icao.to_numpy() & bad_pos).sum())
    stats["drop_bad_timestamp"] += int((ok_icao.to_numpy() & ~no_pos & ~bad_pos & bad_ts).sum())
    stats["drop_stale_position"] += int((ok_icao.to_numpy() & ~no_pos & ~bad_pos & ~bad_ts & stale).sum())
    if cfg.bbox:
        inside = (lat >= cfg.bbox[0]) & (lat <= cfg.bbox[1]) & (lon >= cfg.bbox[2]) & (lon <= cfg.bbox[3])
        stats["outside_bbox"] += int((keep & ~inside).sum())
        keep &= inside

    sv = sv.loc[keep]
    k = keep
    ground = sv["onground"].fillna(False).astype(bool).to_numpy()
    baro = pd.to_numeric(sv["baroaltitude"], errors="coerce").to_numpy(float) * M_TO_FT
    out = pd.DataFrame({
        "icao": icao[k].to_numpy(object),
        "ts": t_pos[k],
        "lat": lat[k],
        "lon": lon[k],
        "alt_baro_ft": np.where(ground, np.nan, baro),
        "alt_geom_ft": pd.to_numeric(sv["geoaltitude"], errors="coerce").to_numpy(float) * M_TO_FT,
        "on_ground": ground,
        "gs_kt": pd.to_numeric(sv["velocity"], errors="coerce").to_numpy(float) * MS_TO_KT,
        "track_deg": pd.to_numeric(sv["heading"], errors="coerce").to_numpy(float),
        "baro_rate_fpm": pd.to_numeric(sv["vertrate"], errors="coerce").to_numpy(float) * MS_TO_FPM,
        "geom_rate_fpm": np.nan,
        "callsign": _clean_str(sv["callsign"]).to_numpy(object),
        "squawk": _clean_str(sv["squawk"]).to_numpy(object),
        "category": None,
        # Same value the spoof generator writes on injected rows, so src can't leak the label.
        "src": "adsb_icao",
        "nic": np.nan, "nac_p": np.nan, "sil": np.nan, "version": np.nan,
        "rssi": np.nan,          # OpenSky state vectors carry no signal strength
        "pos_age_s": age[k],
        "after_gap": False,
        "new_leg": False,
        "registration": None,
        "actype": None,
    })[RAW_COLS]
    out["fmt"] = "opensky-sv"
    out["source_file"] = source
    return out


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------

def snapshot_thin(raw: pd.DataFrame, every_s: float, stats: Counter) -> pd.DataFrame:
    """Emulate the own receiver's snapshot logger: last position per aircraft per every_s-second bin."""
    if not every_s or every_s <= 0:
        return raw
    b = np.floor(raw["ts"].to_numpy(float) / every_s).astype(np.int64)
    keep = ~pd.DataFrame({"icao": raw["icao"].to_numpy(), "b": b}).duplicated(["icao", "b"], keep="last").to_numpy()
    stats["drop_snapshot_thinning"] += int((~keep).sum())
    return raw.loc[keep].reset_index(drop=True)


def run(start, hours, out_dir, cfg: Config, cache_dir, snapshot_s: float = 5.0) -> dict:
    require_parquet_engine()
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"Downloading {hours} hour(s) from {start:%Y-%m-%d %H:%MZ}, bbox {cfg.bbox} ...")
    paths = download(start, hours, cfg.bbox, Path(cache_dir).expanduser())
    if not paths:
        raise SystemExit("Nothing downloaded.")

    stats: Counter = Counter()
    frames = []
    for p in paths:
        frames.append(to_raw(pd.read_parquet(p), cfg, stats, f"opensky/{p.stem}"))
    raw = pd.concat(frames, ignore_index=True)
    raw = raw.sort_values(["icao", "ts"], kind="mergesort").reset_index(drop=True)
    raw = snapshot_thin(raw, snapshot_s, stats)
    stats["rows_parsed"] = len(raw)
    if not len(raw):
        raise SystemExit("No usable positions after row checks.")

    print("Cleaning and splitting into flights...")
    positions, flights = clean_and_split(raw, cfg, stats)
    _to_parquet(positions, out / "positions.parquet")
    _to_parquet(flights, out / "flights.parquet")

    report = {
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "source": "OpenSky Network state_vectors_data4 (Trino)",
        "start_utc": start.isoformat(), "hours": hours, "snapshot_s": snapshot_s,
        "config": asdict(cfg),
        "cache_files": [str(p) for p in paths],
        "counts": dict(sorted(stats.items())),
        "time_range_utc": [str(positions["time"].min()), str(positions["time"].max())] if len(positions) else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(out / "load_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    c = stats
    print(f"\nDone in {report['elapsed_s']:,} s -> {out}")
    print(f"  rows: {c['rows_raw']:,} raw, {c['rows_parsed']:,} after row checks and {snapshot_s:g}-s snapshots, "
          f"{c['rows_final']:,} final "
          f"({c['drop_repeated_position']:,} repeated positions removed)")
    print(f"  flights: {c['flights_found']:,} found, {c['flights_kept']:,} kept "
          f"({c['flights_dropped_short']:,} too short, {c['flights_dropped_ground_only']:,} ground-only)")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Download OpenSky state vectors hour by hour, clean them, split into flights, save Parquet.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--start", required=True, help='first hour, UTC, e.g. "2026-11-02 14:00"')
    ap.add_argument("--hours", type=int, default=1, help="number of hours to pull (start small)")
    ap.add_argument("-o", "--out", required=True, help="output folder")
    ap.add_argument("--bbox", nargs=4, type=float, default=list(DEFAULT_BBOX),
                    metavar=("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX"))
    ap.add_argument("--cache", default="data/raw/opensky", help="where raw hourly downloads are kept")
    ap.add_argument("--snapshot", type=float, default=5.0,
                    help="keep one position per aircraft per this many seconds, like the own receiver's logger (0 = all)")
    ap.add_argument("--max-gap", type=float, default=Config.max_gap_s)
    ap.add_argument("--min-ground", type=float, default=Config.min_ground_s)
    ap.add_argument("--min-points", type=int, default=Config.min_points)
    ap.add_argument("--min-duration", type=float, default=Config.min_duration_s)
    ap.add_argument("--max-pos-age", type=float, default=Config.max_pos_age_s)
    a = ap.parse_args(argv)

    if not (a.bbox[0] < a.bbox[1] and a.bbox[2] < a.bbox[3]):
        ap.error("--bbox must be LAT_MIN LAT_MAX LON_MIN LON_MAX with min < max")
    if not 1 <= a.hours <= 48:
        ap.error("--hours must be 1-48 (pull more in separate runs; cached hours are skipped)")
    start = pd.Timestamp(a.start, tz="UTC").floor("h")
    cfg = Config(bbox=tuple(a.bbox), max_pos_age_s=a.max_pos_age, max_gap_s=a.max_gap,
                 min_ground_s=a.min_ground, min_points=a.min_points, min_duration_s=a.min_duration)
    run(start, a.hours, a.out, cfg, a.cache, a.snapshot)


if __name__ == "__main__":
    main()
