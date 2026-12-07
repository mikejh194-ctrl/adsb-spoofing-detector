#!/usr/bin/env python3
"""
range_report.py - Hour-by-hour reception summary from the logger's snapshots.

Compares reception before and after a hardware change (antenna position, gain).
Standard library only, so it runs on the Pi.

    python3 range_report.py                               # last 48 h
    python3 range_report.py --hours 168                   # last week
    python3 range_report.py --change "2026-11-09 22:00"   # mark a change time (UTC)

Columns (per UTC hour)
  ac       mean aircraft with a fresh position per snapshot
  p50/p95  median / 95th-percentile range of positioned aircraft (nm)
  max      farthest aircraft (nm)
  msg/s    decoder message rate
  hot%     share of aircraft above -3 dBFS (a high share means gain is too high)
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path


def dist_nm(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 3440.065 * math.asin(math.sqrt(a))


def pct(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


def main():
    ap = argparse.ArgumentParser(description="Hourly range / message-rate summary from logged snapshots.")
    ap.add_argument("--data", default=str(Path.home() / "adsb/raw/readsb-hist"))
    ap.add_argument("--receiver", default=str(Path.home() / "adsb/receiver.json"))
    ap.add_argument("--hours", type=int, default=48, help="how far back to look")
    ap.add_argument("--every", type=int, default=6, help="read every Nth snapshot (6 = every 30 s)")
    ap.add_argument("--max-age", type=float, default=10.0, help="ignore positions older than this (s)")
    ap.add_argument("--change", help='UTC time you changed something, e.g. "2026-11-09 22:00"')
    a = ap.parse_args()

    rx = json.load(open(Path(a.receiver).expanduser()))
    rlat, rlon = float(rx["lat"]), float(rx["lon"])
    root = Path(a.data).expanduser()
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=a.hours)
    change = (datetime.strptime(a.change, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
              if a.change else None)

    files = []
    day = start.date()
    while day <= now.date():
        d = root / f"{day:%Y/%m/%d}"
        if d.is_dir():
            files += sorted(p for p in d.glob("*.json.gz") if not p.name.startswith("."))
        day += timedelta(days=1)
    files = files[:: max(1, a.every)]

    hours = defaultdict(lambda: {"snaps": 0, "ac": 0, "d": [], "hot": 0, "rssi_n": 0, "msgs": []})
    for f in files:
        try:
            with gzip.open(f, "rb") as g:
                doc = json.load(g)
        except Exception:
            continue
        t = doc.get("now")
        if not isinstance(t, (int, float)) or t < start.timestamp():
            continue
        h = hours[int(t // 3600)]
        h["snaps"] += 1
        if isinstance(doc.get("messages"), (int, float)):
            h["msgs"].append((t, doc["messages"]))
        for ac in doc.get("aircraft") or []:
            if "lat" not in ac or ac.get("seen_pos", 0) > a.max_age:
                continue
            h["ac"] += 1
            h["d"].append(dist_nm(rlat, rlon, ac["lat"], ac["lon"]))
            r = ac.get("rssi")
            if isinstance(r, (int, float)):
                h["rssi_n"] += 1
                h["hot"] += r > -3.0

    if not hours:
        raise SystemExit(f"No snapshots in the last {a.hours} h under {root}")

    print(f"Receiver {rlat:.4f}, {rlon:.4f}   ({len(files):,} snapshots read)\n")
    print(f"{'hour (UTC)':16s} {'local':>6s} {'ac':>5s} {'p50':>5s} {'p95':>5s} {'max':>5s} {'msg/s':>6s} {'hot%':>5s}")
    marked = False
    for k in sorted(hours):
        h = hours[k]
        t = datetime.fromtimestamp(k * 3600, timezone.utc)
        if change and not marked and t >= change:
            print("-" * 16 + " change " + "-" * 32)
            marked = True
        d = sorted(h["d"])
        m = h["msgs"]
        rate = ((m[-1][1] - m[0][1]) / (m[-1][0] - m[0][0])
                if len(m) > 1 and m[-1][0] > m[0][0] and m[-1][1] >= m[0][1] else float("nan"))
        hot = 100 * h["hot"] / h["rssi_n"] if h["rssi_n"] else float("nan")
        local = t.astimezone().strftime("%H:%M")
        print(f"{t:%Y-%m-%d %H}Z  {local:>6s} {h['ac'] / max(1, h['snaps']):5.0f} {pct(d, .5):5.0f} "
              f"{pct(d, .95):5.0f} {d[-1] if d else float('nan'):5.0f} {rate:6.0f} {hot:5.1f}")


if __name__ == "__main__":
    main()
