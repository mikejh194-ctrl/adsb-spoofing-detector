#!/usr/bin/env python3
"""
download_adsbx.py - Download one day of ADS-B Exchange sample trace files (archived).

Not used for the final results; kept for reference. Keeps only aircraft that flew
through the Florida bounding box.

ADS-B Exchange publishes free samples for the 1st of each month at
https://samples.adsbexchange.com/traces/YYYY/MM/01/xx/ (xx = last two hex digits of the
ICAO address). Each file is one aircraft's day of positions, gzip-compressed JSON.

Usage:   python archive/download_adsbx.py 2026-10-01 [--workers 24]
Output:  data/raw/adsbx/<date>/traces/<icao>.json.gz   raw files for kept aircraft
         data/interim/adsbx_<date>_points.parquet       one row per position report
Re-running the same date skips files already checked.
"""
import argparse
import gzip
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

BASE = "https://samples.adsbexchange.com/traces"

# Florida airspace box (matches the OpenSky request)
LAT_MIN, LAT_MAX = 24.5, 31.0
LON_MIN, LON_MAX = -87.6, -79.8

session = requests.Session()
session.headers["User-Agent"] = "CPSC303-student-project/1.0"


def get(url, tries=4):
    for i in range(tries):
        try:
            r = session.get(url, timeout=60)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 ** i)
    raise RuntimeError(f"failed after {tries} tries: {url}")


def decode(raw):
    """Files are gzipped but may arrive already decompressed by the server."""
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw)


HEX_RE = re.compile(r"^~?[0-9a-fA-F]+$")
NAME_RE = re.compile(r"trace_full_(~?[0-9a-fA-F]+)\.json")


def _extract_hexes(val, out):
    """Walk any JSON shape and collect aircraft hex IDs (same logic as the site's index.js)."""
    if isinstance(val, list):
        for v in val:
            _extract_hexes(v, out)
    elif isinstance(val, str):
        if HEX_RE.match(val):
            out.append(val)
        else:
            m = NAME_RE.search(val)
            if m:
                out.append(m.group(1))
    elif isinstance(val, dict):
        keys = list(val.keys())
        if keys and all(HEX_RE.match(k) for k in keys):
            out.extend(keys)
        for v in val.values():
            _extract_hexes(v, out)


def list_day(day_url):
    """The site's folder pages are built by JavaScript from one index file per day."""
    for name in ("index.json", "index.json.gz", "index.gz"):
        raw = get(f"{day_url}/{name}")
        if not raw:
            continue
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        text = raw.decode("utf-8", "replace")
        hexes = []
        try:
            _extract_hexes(json.loads(text), hexes)
        except json.JSONDecodeError:
            for line in text.splitlines():
                s = line.strip()
                if not s:
                    continue
                if s[0] in "[{":
                    try:
                        _extract_hexes(json.loads(s), hexes)
                        continue
                    except json.JSONDecodeError:
                        pass
                _extract_hexes(s, hexes)
        if hexes:
            print(f"Read {name}")
            return list(dict.fromkeys(h.lower() for h in hexes))
    return []


def in_florida(trace):
    for p in trace:
        lat, lon = p[1], p[2]
        if lat is not None and lon is not None and LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX:
            return True
    return False


def process(day_url, prefix, name, out_dir, done_log):
    icao = name.replace("trace_full_", "").split(".")[0].lower()
    if icao in done_log:
        return icao, None
    raw = get(f"{day_url}/{prefix}/{name}")
    if raw is None:
        return icao, False
    data = decode(raw)
    keep = in_florida(data.get("trace", []))
    if keep:
        with gzip.open(out_dir / f"{icao}.json.gz", "wt") as f:
            json.dump(data, f)
    return icao, keep


def to_points(trace_dir):
    """Flatten kept trace files into one table of position reports."""
    import pandas as pd

    def col(tr, i):
        return [p[i] if len(p) > i else None for p in tr]

    parts = []
    for fp in sorted(trace_dir.glob("*.json.gz")):
        with gzip.open(fp, "rt") as f:
            d = json.load(f)
        tr = d.get("trace", [])
        if not tr:
            continue
        t0 = d.get("timestamp", 0)
        alt = col(tr, 3)
        details = [p[8] if len(p) > 8 and isinstance(p[8], dict) else None for p in tr]
        part = pd.DataFrame({
            "ts": [t0 + p[0] for p in tr],
            "lat": col(tr, 1),
            "lon": col(tr, 2),
            "alt_baro": [None if a == "ground" else a for a in alt],
            "on_ground": [a == "ground" for a in alt],
            "gs": col(tr, 4),
            "track": col(tr, 5),
            "flags": col(tr, 6),
            "baro_rate": col(tr, 7),
            "callsign": [((x or {}).get("flight") or "").strip() or None for x in details],
            "source": col(tr, 9),
            "alt_geom": col(tr, 10),
        })
        # callsign only appears now and then; carry it forward within the aircraft
        part["callsign"] = part["callsign"].ffill()
        for c in ("lat", "lon", "alt_baro", "gs", "track", "baro_rate", "alt_geom"):
            part[c] = pd.to_numeric(part[c], errors="coerce").astype("float32" if c not in ("lat", "lon") else "float64")
        part.insert(0, "type", d.get("t"))
        part.insert(0, "reg", d.get("r"))
        part.insert(0, "icao", d.get("icao", fp.name.split(".")[0]))
        parts.append(part)

    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    for c in ("icao", "reg", "type", "source"):
        df[c] = df[c].astype("category")
    return df.sort_values(["icao", "ts"], kind="stable").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("date", help="YYYY-MM-DD, must be the 1st of a month")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--keep-tisb", action="store_true",
                    help="also check non-ICAO '~' tracks (TIS-B), skipped by default")
    args = ap.parse_args()

    y, m, d = args.date.split("-")
    day_url = f"{BASE}/{y}/{m}/{d}"
    out_dir = Path("data/raw/adsbx") / args.date / "traces"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir.parent / "checked.txt"
    done_log = set(log_path.read_text().split()) if log_path.exists() else set()

    print(f"Reading the aircraft index for {args.date} ...")
    hexes = list_day(day_url)
    if not hexes:
        sys.exit("No aircraft index found for that date. Check the date exists under traces/ on the site.")
    n_all = len(hexes)
    if not args.keep_tisb:
        hexes = [h for h in hexes if not h.startswith("~")]
    jobs = [(h.lstrip("~")[-2:], f"trace_full_{h}.json") for h in hexes]
    print(f"{n_all:,} aircraft in the index; {len(jobs):,} to check "
          f"({n_all - len(jobs):,} non-ICAO '~' tracks skipped); {len(done_log):,} already checked.")

    kept = checked = 0
    with open(log_path, "a") as log, ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(process, day_url, p, n, out_dir, done_log) for p, n in jobs]
        for fut in as_completed(futs):
            try:
                icao, keep = fut.result()
            except Exception as e:
                print("  error:", e)
                continue
            if keep is not None:
                log.write(icao + "\n")
            checked += 1
            kept += bool(keep)
            if checked % 2000 == 0:
                log.flush()
                print(f"  {checked:,}/{len(jobs):,} checked, {kept:,} Florida aircraft kept")

    print("Building points table ...")
    df = to_points(out_dir)
    out = Path("data/interim") / f"adsbx_{args.date}_points.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    n_ac = df["icao"].nunique() if not df.empty else 0
    print(f"Done: {n_ac:,} aircraft, {len(df):,} position reports -> {out}")


if __name__ == "__main__":
    main()
