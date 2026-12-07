#!/usr/bin/env python3
"""
adsbx_loader.py - Step 1 of the pipeline: load and clean receiver data.

Reads readsb snapshot files (the format saved by receiver/adsb_logger.py, which is
also the ADS-B Exchange "readsb-hist" format) and writes cleaned, flight-segmented
position reports. This is the loader for the project's own receiver data.

Input:   a folder of snapshot files (*.json / *.json.gz), or ADS-B Exchange trace files
Output:  <out>/positions.parquet   one row per cleaned position report, with flight_id
         <out>/flights.parquet     one row per flight (times, point count, altitudes, bbox)
         <out>/load_report.json    files read, rows dropped and why, flights kept/dropped

Main functions
  parse_file()              parse one snapshot or trace file into rows
  apply_domain_limits()     set physically impossible field values to NaN
  drop_repeated_positions() remove repeated snapshots of an unchanged position
  split_flights()           assign flight_id per ICAO address
  filter_flights()          drop flights that are too short
  clean_and_split()         runs the cleaning steps above in order
  run()                     end-to-end driver (also called by opensky_loader.py)

Cleaning rules
  Rows are dropped only when malformed or not a usable ADS-B position (invalid ICAO
  address, missing or impossible coordinates, stale or repeated position, excluded
  source type such as MLAT or TIS-B). Physically suspicious genuine records (position
  jumps, odd speeds) are kept: they are the hard negatives the detector must not flag.

Flight splitting (per ICAO address, in time order): a new flight starts when
  - the gap between positions exceeds --max-gap (default 600 s),
  - a trace file marks a new leg, or
  - the aircraft takes off after at least --min-ground seconds on the ground
    (default 120 s, so touch-and-goes stay in one flight).

Usage
  python src/adsbx_loader.py data/raw/local/readsb-hist/2026/11 -o data/processed/local_nov08-17

Load either snapshots or traces for a given day, not both: they describe the same
flights at different sample rates.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------

# readsb "type" values. Default keeps direct 1090 ES broadcasts from real ICAO addresses,
# the message stream a spoofer would imitate. MLAT, TIS-B, ADS-C etc. are positions
# computed or relayed by ground systems, not broadcast by the aircraft.
DEFAULT_SOURCES = ("adsb_icao",)
KNOWN_SOURCES = (
    "adsb_icao", "adsb_icao_nt", "adsr_icao", "tisb_icao", "adsc", "mlat", "other",
    "mode_s", "adsb_other", "adsr_other", "tisb_other", "tisb_trackfile",
)

MIN_TS = 1451606400.0  # 2016-01-01 UTC; anything earlier is a bad timestamp

# Field-level physical domain limits. Values outside become NaN; the row itself is kept.
DOMAIN_LIMITS = {
    "alt_baro_ft": (-2000.0, 100000.0),
    "alt_geom_ft": (-2000.0, 100000.0),
    "gs_kt": (0.0, 2000.0),
    "track_deg": (0.0, 360.0),
    "baro_rate_fpm": (-40000.0, 40000.0),
    "geom_rate_fpm": (-40000.0, 40000.0),
    "rssi": (-100.0, 0.0),
}


@dataclass
class Config:
    sources: tuple[str, ...] | None = DEFAULT_SOURCES  # None = keep every source type
    bbox: tuple[float, float, float, float] | None = None  # lat_min, lat_max, lon_min, lon_max
    max_pos_age_s: float = 30.0   # snapshots: drop positions older than this (seen_pos)
    max_gap_s: float = 600.0      # split flights on gaps longer than this
    min_ground_s: float = 120.0   # ground time before a takeoff starts a new flight
    min_points: int = 20          # drop flights with fewer points
    min_duration_s: float = 120.0  # drop flights shorter than this
    keep_ground_only: bool = False  # keep "flights" that never leave the ground


# Columns produced by the parsers, in order.
RAW_COLS = [
    "icao", "ts", "lat", "lon", "alt_baro_ft", "alt_geom_ft", "on_ground", "gs_kt",
    "track_deg", "baro_rate_fpm", "geom_rate_fpm", "callsign", "squawk", "category",
    "src", "nic", "nac_p", "sil", "version", "rssi", "pos_age_s", "after_gap",
    "new_leg", "registration", "actype",
]

FINAL_COLS = [
    "flight_id", "icao", "time", "ts", "lat", "lon", "alt_baro_ft", "alt_geom_ft",
    "on_ground", "gs_kt", "track_deg", "baro_rate_fpm", "geom_rate_fpm", "callsign",
    "squawk", "category", "src", "nic", "nac_p", "sil", "version", "rssi", "pos_age_s",
    "after_gap", "registration", "actype", "fmt", "source_file", "label", "attack_type",
]

FLOAT32_COLS = [
    "alt_baro_ft", "alt_geom_ft", "gs_kt", "track_deg", "baro_rate_fpm", "geom_rate_fpm",
    "nic", "nac_p", "sil", "version", "rssi", "pos_age_s",
]
CATEGORY_COLS = [
    "flight_id", "icao", "callsign", "squawk", "category", "src", "registration",
    "actype", "fmt", "source_file", "attack_type",
]

# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------

_HEX = set("0123456789abcdef")
NaN = float("nan")


def _num(v) -> float:
    """Number -> float, anything else (None, str, bool, dict) -> NaN."""
    if v is None or isinstance(v, bool):
        return NaN
    if isinstance(v, (int, float)):
        return float(v)
    return NaN


def _str(v) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def _check_icao(v) -> tuple[str | None, str | None]:
    """Return (icao, None) if valid, else (None, drop_reason)."""
    if not isinstance(v, str):
        return None, "bad_icao"
    s = v.strip().lower()
    if s.startswith("~"):
        return None, "non_icao_address"  # TIS-B / anonymous track IDs
    if len(s) != 6 or not set(s) <= _HEX or s in ("000000", "ffffff"):
        return None, "bad_icao"
    return s, None


def _position_problem(lat: float, lon: float) -> str | None:
    if lat != lat or lon != lon:  # NaN check
        return "no_position"
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0) or (lat == 0.0 and lon == 0.0):
        return "position_out_of_range"
    return None


def _in_bbox(lat: float, lon: float, bbox) -> bool:
    return bbox[0] <= lat <= bbox[1] and bbox[2] <= lon <= bbox[3]


def _open_json(path: Path):
    """Read JSON, gunzipping if the file starts with the gzip magic bytes."""
    with open(path, "rb") as f:
        magic = f.read(2)
    opener = gzip.open if magic == b"\x1f\x8b" else open
    with opener(path, "rb") as f:
        return json.load(f)


def _short_name(path: Path) -> str:
    """Keep date folders in the name so 000000Z.json.gz from different days stay distinct."""
    return "/".join(path.parts[-4:])


# --------------------------------------------------------------------------------------
# Parsers (run in worker processes)
# --------------------------------------------------------------------------------------

def _parse_snapshot(doc: dict, cfg: Config, stats: Counter, max_ts: float) -> list[tuple]:
    now = _num(doc.get("now"))
    if now > 1e11:  # v2 API reports milliseconds
        now /= 1000.0
    aircraft = doc.get("aircraft")
    if aircraft is None:
        aircraft = doc.get("ac") or []
    if not (MIN_TS <= now <= max_ts):
        stats["rows_raw"] += len(aircraft)
        stats["drop_bad_timestamp"] += len(aircraft)
        return []

    rows = []
    for ac in aircraft:
        stats["rows_raw"] += 1
        if not isinstance(ac, dict):
            stats["drop_malformed_entry"] += 1
            continue
        icao, why = _check_icao(ac.get("hex"))
        if why:
            stats["drop_" + why] += 1
            continue
        src = ac.get("type")
        if cfg.sources is not None and src is not None and src not in cfg.sources:
            stats["drop_excluded_source"] += 1
            continue
        lat, lon = _num(ac.get("lat")), _num(ac.get("lon"))
        why = _position_problem(lat, lon)
        if why:
            stats["drop_" + why] += 1
            continue
        age = _num(ac.get("seen_pos"))
        if age != age:
            age = _num(ac.get("seen"))
        if age != age:
            age = 0.0
        if age > cfg.max_pos_age_s:
            stats["drop_stale_position"] += 1
            continue
        if cfg.bbox and not _in_bbox(lat, lon, cfg.bbox):
            stats["outside_bbox"] += 1
            continue

        alt = ac.get("alt_baro")
        on_ground = alt == "ground"
        rows.append((
            icao, now - age, lat, lon,
            NaN if on_ground else _num(alt), _num(ac.get("alt_geom")), on_ground,
            _num(ac.get("gs")), _num(ac.get("track")),
            _num(ac.get("baro_rate")), _num(ac.get("geom_rate")),
            _str(ac.get("flight")), _str(ac.get("squawk")), _str(ac.get("category")), src,
            _num(ac.get("nic")), _num(ac.get("nac_p")), _num(ac.get("sil")),
            _num(ac.get("version")), _num(ac.get("rssi")), age,
            False, False, _str(ac.get("r")), _str(ac.get("t")),
        ))
    return rows


def _parse_trace(doc: dict, cfg: Config, stats: Counter, max_ts: float) -> list[tuple]:
    entries = doc.get("trace") or []
    icao, why = _check_icao(doc.get("icao"))
    base = _num(doc.get("timestamp"))
    if why or base != base:
        stats["rows_raw"] += len(entries)
        stats["drop_" + (why or "bad_timestamp")] += len(entries)
        return []
    reg, actype = _str(doc.get("r")), _str(doc.get("t"))

    rows = []
    for e in entries:
        stats["rows_raw"] += 1
        if not isinstance(e, list) or len(e) < 8:
            stats["drop_malformed_entry"] += 1
            continue
        src = e[9] if len(e) > 9 else None  # present in files from 2022 on
        if cfg.sources is not None and src is not None and src not in cfg.sources:
            stats["drop_excluded_source"] += 1
            continue
        lat, lon = _num(e[1]), _num(e[2])
        why = _position_problem(lat, lon)
        if why:
            stats["drop_" + why] += 1
            continue
        ts = base + _num(e[0])
        if not (MIN_TS <= ts <= max_ts):
            stats["drop_bad_timestamp"] += 1
            continue
        if cfg.bbox and not _in_bbox(lat, lon, cfg.bbox):
            stats["outside_bbox"] += 1
            continue

        flags = e[6] if isinstance(e[6], int) and not isinstance(e[6], bool) else 0
        alt = e[3]
        on_ground = alt == "ground"
        alt_v = NaN if on_ground else _num(alt)
        if flags & 8:  # altitude field is geometric, not barometric
            alt_baro, alt_geom = NaN, alt_v
        else:
            alt_baro, alt_geom = alt_v, _num(e[10]) if len(e) > 10 else NaN
        vr = _num(e[7])
        if flags & 4:  # vertical rate is geometric
            baro_rate, geom_rate = NaN, vr
        else:
            baro_rate, geom_rate = vr, _num(e[11]) if len(e) > 11 else NaN
        det = e[8] if len(e) > 8 and isinstance(e[8], dict) else {}

        rows.append((
            icao, ts, lat, lon, alt_baro, alt_geom, on_ground,
            _num(e[4]), _num(e[5]), baro_rate, geom_rate,
            _str(det.get("flight")), _str(det.get("squawk")), _str(det.get("category")), src,
            _num(det.get("nic")), _num(det.get("nac_p")), _num(det.get("sil")),
            _num(det.get("version")), _num(det.get("rssi")), NaN,
            bool(flags & 1), bool(flags & 2), reg, actype,
        ))
    return rows


def parse_file(path: Path, cfg: Config):
    """Parse one file. Returns (DataFrame | None, stats Counter, format, error | None)."""
    stats: Counter = Counter()
    max_ts = time.time() + 86400.0
    try:
        doc = _open_json(path)
    except Exception as exc:  # corrupt gzip, truncated download, not JSON
        stats["files_failed"] += 1
        return None, stats, None, f"{type(exc).__name__}: {exc}"

    if isinstance(doc, dict) and ("aircraft" in doc or "ac" in doc):
        fmt, rows = "readsb-hist", _parse_snapshot(doc, cfg, stats, max_ts)
    elif isinstance(doc, dict) and "trace" in doc:
        fmt, rows = "trace", _parse_trace(doc, cfg, stats, max_ts)
    else:
        stats["files_unsupported"] += 1
        hint = " (pre-2020 'acList' format)" if isinstance(doc, dict) and "acList" in doc else ""
        return None, stats, None, "unrecognized JSON layout" + hint

    stats["files_ok"] += 1
    if not rows:
        return None, stats, fmt, None
    df = pd.DataFrame.from_records(rows, columns=RAW_COLS)
    df["fmt"] = fmt
    df["source_file"] = _short_name(path)
    return df, stats, fmt, None


# --------------------------------------------------------------------------------------
# Cleaning and flight splitting (main process)
# --------------------------------------------------------------------------------------

def apply_domain_limits(df: pd.DataFrame, stats: Counter) -> pd.DataFrame:
    for col, (lo, hi) in DOMAIN_LIMITS.items():
        bad = df[col].notna() & ~df[col].between(lo, hi)
        n = int(bad.sum())
        if n:
            df.loc[bad, col] = np.nan
            stats[f"nulled_{col}"] += n
    df.loc[df["track_deg"] == 360.0, "track_deg"] = 0.0
    return df


def drop_repeated_positions(df: pd.DataFrame, stats: Counter) -> pd.DataFrame:
    """Snapshots repeat an unchanged position (same lat/lon, same position time) until a
    new one arrives. Drop those repeats. Two different positions reported at the same
    time under one ICAO are kept - that is what ICAO duplication looks like."""
    same_ac = df["icao"].eq(df["icao"].shift())
    repeat_ = (
        same_ac
        & df["lat"].eq(df["lat"].shift())
        & df["lon"].eq(df["lon"].shift())
        & (df["ts"] - df["ts"].shift()).abs().lt(2.0)
    )
    stats["drop_repeated_position"] += int(repeat_.sum())
    return df.loc[~repeat_].reset_index(drop=True)


def split_flights(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Assign flight_id. df must be sorted by icao, ts."""
    icao, ts, ground = df["icao"], df["ts"], df["on_ground"].astype(bool)
    new_ac = icao.ne(icao.shift())
    gap = ts.diff().gt(cfg.max_gap_s) & ~new_ac
    new_leg = df["new_leg"].astype(bool) & ~new_ac

    # Takeoff after a real ground stop (not a touch-and-go).
    run_id = (new_ac | ground.ne(ground.shift())).cumsum()
    run_start = ts.groupby(run_id).transform("first")
    prev_ground = ground.shift(fill_value=False).astype(bool)
    prev_dwell = ts.shift() - run_start.shift()
    takeoff = ~new_ac & prev_ground & ~ground & prev_dwell.ge(cfg.min_ground_s)

    start = new_ac | gap | new_leg | takeoff
    flight_num = start.cumsum()
    first = df.loc[start, ["icao", "ts"]]
    ids = first["icao"].astype(str) + "_" + pd.to_datetime(first["ts"], unit="s", utc=True).dt.strftime("%Y%m%dT%H%M%SZ")
    id_by_num = pd.Series(ids.to_numpy(), index=flight_num[start].to_numpy())
    df["flight_id"] = flight_num.map(id_by_num).to_numpy()
    df["_split"] = np.select(
        [new_ac, gap, new_leg, takeoff], ["first", "gap", "trace_new_leg", "takeoff"], default=""
    )
    return df


def fill_slow_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Trace files only include callsign/squawk/integrity fields every so often; carry the
    last known value forward within a flight. Identity fields are also filled backward."""
    g = df.groupby("flight_id", sort=False)
    for col in ["callsign", "category", "version", "registration", "actype"]:
        df[col] = g[col].ffill()
        df[col] = df.groupby("flight_id", sort=False)[col].bfill()
    for col in ["squawk", "nic", "nac_p", "sil"]:
        df[col] = g[col].ffill()
    return df


def filter_flights(df: pd.DataFrame, cfg: Config, stats: Counter) -> pd.DataFrame:
    g = df.groupby("flight_id", sort=False)
    n = g["ts"].transform("size")
    dur = g["ts"].transform("max") - g["ts"].transform("min")
    airborne = (~df["on_ground"].astype(bool)).groupby(df["flight_id"], sort=False).transform("sum")

    short = n.lt(cfg.min_points) | dur.lt(cfg.min_duration_s)
    ground_only = airborne.eq(0) & ~short & (not cfg.keep_ground_only)
    stats["flights_dropped_short"] = int(df.loc[short, "flight_id"].nunique())
    stats["flights_dropped_ground_only"] = int(df.loc[ground_only, "flight_id"].nunique())
    stats["rows_in_dropped_flights"] = int((short | ground_only).sum())
    return df.loc[~(short | ground_only)].reset_index(drop=True)


def summarize_flights(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(
        _dt=df.groupby("flight_id", sort=False)["ts"].diff(),
        _air=~df["on_ground"].astype(bool),
    )
    g = df.groupby("flight_id", sort=False, observed=True)
    out = g.agg(
        icao=("icao", "first"),
        callsign=("callsign", "first"),
        registration=("registration", "first"),
        actype=("actype", "first"),
        fmt=("fmt", "first"),
        start_ts=("ts", "min"),
        end_ts=("ts", "max"),
        n_points=("ts", "size"),
        airborne_frac=("_air", "mean"),
        max_alt_baro_ft=("alt_baro_ft", "max"),
        median_dt_s=("_dt", "median"),
        max_gap_s=("_dt", "max"),
        lat_min=("lat", "min"),
        lat_max=("lat", "max"),
        lon_min=("lon", "min"),
        lon_max=("lon", "max"),
    ).reset_index()
    out["duration_s"] = out["end_ts"] - out["start_ts"]
    out["start_time"] = pd.to_datetime(out["start_ts"], unit="s", utc=True)
    out["end_time"] = pd.to_datetime(out["end_ts"], unit="s", utc=True)
    first_cols = ["flight_id", "icao", "callsign", "registration", "actype", "start_time",
                  "end_time", "duration_s", "n_points"]
    return out[first_cols + [c for c in out.columns if c not in first_cols]]


def clean_and_split(raw: pd.DataFrame, cfg: Config, stats: Counter):
    """Raw parsed rows -> (positions, flights)."""
    df = apply_domain_limits(raw, stats)
    df = df.sort_values(["icao", "ts"], kind="mergesort").reset_index(drop=True)
    df = drop_repeated_positions(df, stats)
    df = split_flights(df, cfg)
    stats["flights_found"] = int(df["flight_id"].nunique())
    stats.update({f"splits_{k}": int(v) for k, v in df["_split"].value_counts().items() if k})
    df = fill_slow_fields(df)
    df = filter_flights(df, cfg, stats)

    df["time"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    df["label"] = np.int8(0)          # 0 = genuine; the spoof generator writes 1
    df["attack_type"] = "none"
    for col in FLOAT32_COLS:
        df[col] = df[col].astype("float32")
    for col in ["on_ground", "after_gap"]:
        df[col] = df[col].astype(bool)
    for col in CATEGORY_COLS:
        df[col] = df[col].astype("category")
    df = df[FINAL_COLS]

    flights = summarize_flights(df) if len(df) else pd.DataFrame()
    stats["flights_kept"] = int(len(flights))
    stats["rows_final"] = int(len(df))
    return df, flights


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------

def discover(inputs) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        p = Path(item).expanduser()
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                name = f.name
                if not f.is_file() or name.startswith(".") or name.startswith("index.htm"):
                    continue
                if name.endswith((".json", ".json.gz", ".gz")) or name.startswith("trace_"):
                    files.append(f)
        else:
            print(f"warning: {p} does not exist, skipping", file=sys.stderr)
    return files


def require_parquet_engine():
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        raise SystemExit("Writing Parquet needs pyarrow. Install it with:  pip install pyarrow")


def _to_parquet(df: pd.DataFrame, path: Path):
    df.to_parquet(path, engine="pyarrow", compression="zstd", index=False)


def run(inputs, out_dir, cfg: Config | None = None, workers: int | None = None) -> dict:
    cfg = cfg or Config()
    require_parquet_engine()  # fail now, not after an hour of parsing
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    files = discover(inputs)
    if not files:
        raise SystemExit("No input files found.")
    workers = max(1, workers or (os.cpu_count() or 2) - 1)
    print(f"Parsing {len(files):,} files with {workers} worker(s)...")
    if cfg.bbox is None and len(files) > 500:
        print("  tip: a full day of global snapshots is very large; --bbox keeps memory manageable")

    t0 = time.time()
    stats: Counter = Counter()
    fmts: Counter = Counter()
    failures: list[dict] = []
    frames: list[pd.DataFrame] = []
    every = max(1, len(files) // 20)

    if workers == 1:
        results = (parse_file(f, cfg) for f in files)
        pool = None
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        results = pool.map(parse_file, files, repeat(cfg), chunksize=16)
    try:
        for i, (path, (df, st, fmt, err)) in enumerate(zip(files, results), 1):
            stats.update(st)
            if fmt:
                fmts[fmt] += 1
            if err:
                failures.append({"file": str(path), "error": err})
            if df is not None:
                frames.append(df)
            if i % every == 0 or i == len(files):
                print(f"  {i:,}/{len(files):,} files, {sum(map(len, frames)):,} rows kept, "
                      f"{time.time() - t0:,.0f} s")
    finally:
        if pool:
            pool.shutdown()

    if not frames:
        raise SystemExit("No usable positions after parsing. See errors above / check --bbox and --sources.")
    raw = pd.concat(frames, ignore_index=True)
    del frames
    stats["rows_parsed"] = len(raw)

    print("Cleaning and splitting into flights...")
    positions, flights = clean_and_split(raw, cfg, stats)
    del raw

    _to_parquet(positions, out / "positions.parquet")
    _to_parquet(flights, out / "flights.parquet")

    report = {
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "inputs": [str(i) for i in inputs],
        "config": asdict(cfg),
        "files_found": len(files),
        "file_formats": dict(fmts),
        "counts": dict(sorted(stats.items())),
        "time_range_utc": [str(positions["time"].min()), str(positions["time"].max())] if len(positions) else None,
        "failed_files": failures[:50],
        "failed_files_total": len(failures),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(out / "load_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    c = stats
    print(f"\nDone in {report['elapsed_s']:,} s -> {out}")
    print(f"  rows: {c['rows_raw']:,} raw, {c['rows_parsed']:,} after row checks, {c['rows_final']:,} final")
    print(f"  flights: {c['flights_found']:,} found, {c['flights_kept']:,} kept "
          f"({c['flights_dropped_short']:,} too short, {c['flights_dropped_ground_only']:,} ground-only)")
    if failures:
        print(f"  {len(failures)} file(s) could not be read - listed in load_report.json")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Parse ADS-B Exchange readsb-hist / trace files, clean them, split into flights, save Parquet.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("inputs", nargs="+", help="files and/or folders (searched recursively)")
    ap.add_argument("-o", "--out", required=True, help="output folder")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX"),
                    help="keep only positions inside this box")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--sources", nargs="+", default=list(DEFAULT_SOURCES), choices=KNOWN_SOURCES,
                     help="readsb source types to keep")
    src.add_argument("--all-sources", action="store_true", help="keep every source type (MLAT, TIS-B, ...)")
    ap.add_argument("--max-gap", type=float, default=Config.max_gap_s, help="seconds of silence that end a flight")
    ap.add_argument("--min-ground", type=float, default=Config.min_ground_s,
                    help="seconds on the ground before a takeoff starts a new flight")
    ap.add_argument("--min-points", type=int, default=Config.min_points, help="drop flights with fewer points")
    ap.add_argument("--min-duration", type=float, default=Config.min_duration_s, help="drop flights shorter than this (s)")
    ap.add_argument("--max-pos-age", type=float, default=Config.max_pos_age_s,
                    help="snapshots: drop positions older than this (s)")
    ap.add_argument("--keep-ground-only", action="store_true", help="keep flights that never get airborne")
    ap.add_argument("-j", "--workers", type=int, default=None, help="parallel processes (default: CPUs - 1)")
    a = ap.parse_args(argv)

    if a.bbox and not (a.bbox[0] < a.bbox[1] and a.bbox[2] < a.bbox[3]):
        ap.error("--bbox must be LAT_MIN LAT_MAX LON_MIN LON_MAX with min < max")
    cfg = Config(
        sources=None if a.all_sources else tuple(a.sources),
        bbox=tuple(a.bbox) if a.bbox else None,
        max_pos_age_s=a.max_pos_age,
        max_gap_s=a.max_gap,
        min_ground_s=a.min_ground,
        min_points=a.min_points,
        min_duration_s=a.min_duration,
        keep_ground_only=a.keep_ground_only,
    )
    run(a.inputs, a.out, cfg, a.workers)


if __name__ == "__main__":
    main()
