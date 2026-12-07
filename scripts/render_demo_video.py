#!/usr/bin/env python3
"""
render_demo_video.py - Record the guided replay demo as an MP4 (backup video).

Plays the HTML page from demo.py in headless Chromium on a virtual clock, so every
frame is rendered exactly: intro card, playback with each guided stop held for --hold
seconds, then the results card. Frames are encoded with ffmpeg.

Requires: playwright (+ chromium), ffmpeg
Usage:    python scripts/render_demo_video.py results/demo/replay_20261109_1435.html
          -> results/demo/replay_20261109_1435.mp4 (1920x1080)
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Render the guided replay page to an MP4.")
    ap.add_argument("html", help="replay page written by src/demo.py")
    ap.add_argument("-o", "--out", default=None, help="output .mp4 (default: next to the HTML)")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--hold", type=float, default=8.0, help="seconds each guided caption stays on screen")
    ap.add_argument("--intro", type=float, default=6.0, help="seconds of intro card")
    ap.add_argument("--end", type=float, default=8.0, help="seconds of results card at the end")
    ap.add_argument("--chrome", default=None, help="path to a Chrome/Chromium binary (default: Playwright's)")
    a = ap.parse_args(argv)

    from playwright.sync_api import sync_playwright   # imported here so --help works without it

    html = Path(a.html).resolve()
    out = Path(a.out) if a.out else html.with_suffix(".mp4")
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found (macOS: brew install ffmpeg)")
    dt = 1000.0 / a.fps
    frames = Path(tempfile.mkdtemp(prefix="demo_frames_"))
    errs, n, t0 = [], 0, time.time()
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=a.chrome) if a.chrome else p.chromium.launch()
        pg = b.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1.5)
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(html.as_uri())
        pg.wait_for_timeout(1500)
        pg.evaluate("window.__demo.manual(true); window.__demo.video(%d);"
                    "document.querySelector('#intro .go').style.display='none'" % int(a.hold * 1000))
        raf = "new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))"

        def shot():
            nonlocal n
            pg.evaluate(raf)
            pg.screenshot(path=str(frames / f"f{n:05d}.jpg"), type="jpeg", quality=93)
            n += 1
            if n % 150 == 0:
                print(f"  {n} frames ...", flush=True)

        for _ in range(int(a.intro * a.fps)):
            pg.evaluate(f"window.__demo.tick({dt})"); shot()
        pg.evaluate("window.__demo.play()")
        while True:
            pg.evaluate(f"window.__demo.tick({dt})"); shot()
            st = pg.evaluate("window.__demo.state()")
            if st["now"] >= 899.99 and not st["playing"] and not st["caption"]:
                break
        for _ in range(int(a.end * a.fps)):
            pg.evaluate(f"window.__demo.tick({dt})"); shot()
        b.close()
    if errs:
        print("page errors:", errs, file=sys.stderr)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", str(frames / "f%05d.jpg"),
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", "-r", "30", str(out)], check=True)
    shutil.rmtree(frames, ignore_errors=True)
    print(f"Wrote {out} ({n / a.fps:.0f} s, {out.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
