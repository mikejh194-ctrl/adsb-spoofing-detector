#!/usr/bin/env python3
"""
adsb_logger.py - Receiver data logger (runs on the Raspberry Pi).

Every --interval seconds (default 5), copies readsb's live aircraft.json to a gzipped
snapshot file:

    <out>/YYYY/MM/DD/HHMMSSZ.json.gz   (UTC)

This is the ADS-B Exchange readsb-hist layout, so src/adsbx_loader.py reads it directly.
Snapshots keep every field readsb reports, including rssi, seen_pos, integrity
categories and source type. Receive-only: it reads a file readsb has already decoded.

Installed as the adsb-logger systemd service by pi_setup.sh.
Usage:  python3 adsb_logger.py --src /run/readsb/aircraft.json --out ~/adsb/raw/readsb-hist
Logs:   journalctl -u adsb-logger -f
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

running = True


def _stop(signum, frame):
    global running
    running = False


def log(msg: str):
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%SZ} {msg}", flush=True)


def save_snapshot(raw: bytes, now: float, out: Path) -> Path:
    dt = datetime.fromtimestamp(now, timezone.utc)
    day_dir = out / f"{dt:%Y}" / f"{dt:%m}" / f"{dt:%d}"
    day_dir.mkdir(parents=True, exist_ok=True)
    name = f"{dt:%H%M%S}Z.json.gz"
    tmp = day_dir / f".{name}.tmp"  # hidden temp file: the loader ignores it if the write is interrupted
    with gzip.open(tmp, "wb", compresslevel=6) as g:
        g.write(raw)
    final = day_dir / name
    os.replace(tmp, final)  # atomic: the loader never sees half a file
    return final


def main(argv=None):
    ap = argparse.ArgumentParser(description="Save readsb aircraft.json snapshots (readsb-hist layout).")
    ap.add_argument("--src", default="/run/readsb/aircraft.json", help="readsb aircraft.json")
    ap.add_argument("--out", default=str(Path.home() / "adsb/raw/readsb-hist"), help="output root")
    ap.add_argument("--interval", type=float, default=5.0, help="seconds between snapshots")
    ap.add_argument("--min-free-gb", type=float, default=2.0, help="pause saving below this much free disk")
    ap.add_argument("--status-every", type=float, default=3600.0, help="seconds between status log lines")
    a = ap.parse_args(argv)

    src, out = Path(a.src), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    log(f"logging {src} -> {out} every {a.interval:g} s")
    last_now = None
    saved = aircraft_seen = 0
    last_status = last_err = 0.0
    last_err_msg = ""

    while running:
        tick = time.monotonic()
        try:
            free_gb = shutil.disk_usage(out).free / 1e9
            if free_gb < a.min_free_gb:
                raise RuntimeError(f"only {free_gb:.1f} GB free, not saving (copy data off the Pi)")
            raw = src.read_bytes()
            doc = json.loads(raw)
            now = doc.get("now")
            if not isinstance(now, (int, float)):
                raise ValueError("aircraft.json has no 'now' timestamp")
            if now != last_now:  # readsb stalled -> don't save duplicate snapshots
                save_snapshot(raw, float(now), out)
                last_now = now
                saved += 1
                aircraft_seen += len(doc.get("aircraft") or [])
            elif time.time() - now > 60:
                raise RuntimeError("aircraft.json has not updated for over a minute - is readsb running?")
        except Exception as exc:  # keep running through readsb restarts, partial reads, etc.
            msg = f"{type(exc).__name__}: {exc}"
            if msg != last_err_msg or time.monotonic() - last_err > 300:
                log(f"warning: {msg}")
                last_err, last_err_msg = time.monotonic(), msg
        else:
            last_err_msg = ""

        if time.monotonic() - last_status >= a.status_every:
            avg = aircraft_seen / saved if saved else 0
            log(f"status: {saved:,} snapshots saved since start, avg {avg:.1f} aircraft per snapshot")
            last_status = time.monotonic()

        time.sleep(max(0.0, a.interval - (time.monotonic() - tick)))

    log(f"stopped after {saved:,} snapshots")
    return 0


if __name__ == "__main__":
    sys.exit(main())
