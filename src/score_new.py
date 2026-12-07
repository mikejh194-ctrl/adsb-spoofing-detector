#!/usr/bin/env python3
"""
score_new.py - Apply the trained detectors to new data (no retraining).

Scores a features.py output folder with the models saved by train.py --save-models
and their alarm rules, exactly as chosen on the original validation split. Used to
build the replay demo from recordings made after the training data.

Input:   <features>/features.parquet           from features.py (new recording)
         <models>/model_{gb,rf,iso}.joblib      from train.py --save-models
         <models>/metrics.json                  original test-set results (shown on the demo's results card)
Output:  <out>/test_scores.parquet   per-message scores and alarms, same layout train.py writes
         <out>/metrics.json          copied from <models> (paper results are unchanged)
         <out>/new_data_summary.json alarm-level results of the saved models on the new data

Main functions
  score_all()  load each saved model, score every message, apply its alarm rule
  main()       CLI; prints attacks caught and clean-flight false alarms on the new data

Usage
  python src/score_new.py data/features/local_dec01-03 --models results/local_nov08-17 -o results/local_dec01-03
  python src/demo.py results/local_dec01-03 --labeled data/labeled/local_dec01-03 --list
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alarm import Streams   # noqa: E402  (same folder)
from train import score     # noqa: E402

META_KEEP = ["flight_id", "icao", "ts", "lat", "lon", "meta_alt_baro_ft", "label", "attack_type", "attack_id"]


def score_all(df: pd.DataFrame, models_dir: Path, names=("gb", "rf", "iso")):
    """Return (scores DataFrame in train.py's test_scores layout, alarm-level results per model)."""
    out = df[[c for c in META_KEEP if c in df]].copy()
    streams = Streams(df)
    results = {}
    for name in names:
        path = models_dir / f"model_{name}.joblib"
        if not path.exists():
            print(f"  {name}: {path} not found, skipped")
            continue
        t0 = time.time()
        saved = joblib.load(path)
        missing = [c for c in saved["features"] if c not in df]
        if missing:
            raise SystemExit(f"{name}: features missing from the new data: {missing}")
        s = score(name, saved["model"], df[saved["features"]], saved["medians"])
        rule = saved["alarm"]
        out[f"score_{name}"] = s.astype(np.float32)
        out[f"alarm_{name}"] = streams.alarm(s, rule["threshold"], rule["k"], rule["m"]).astype(np.int8)
        ev = streams.evaluate(s, rule["threshold"], rule["k"], rule["m"])
        results[name] = {"alarm_rule": f"{rule['k']} of {rule['m']} @ {rule['threshold']:.3g}",
                         "clean_flight_fa": ev["clean_flight_fa"], "attacks_caught": ev["attacks_caught"],
                         "median_delay_s": ev["median_delay_s"]}
        print(f"  {name:3s} rule {results[name]['alarm_rule']}: clean-flight FA {ev['clean_flight_fa']:.2%}, "
              f"caught {ev['attacks_caught']:.1%}, delay {ev['median_delay_s']:.0f} s  ({time.time() - t0:.0f} s)")
    return out, results


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score new data with the saved detectors (no retraining).")
    ap.add_argument("features", help="features.py output folder for the new recording")
    ap.add_argument("--models", default="results/local_nov08-17", help="train.py results folder with model_*.joblib")
    ap.add_argument("-o", "--out", default=None, help="output folder (default results/<features name>)")
    a = ap.parse_args(argv)

    src, models = Path(a.features).expanduser(), Path(a.models).expanduser()
    out = Path(a.out or Path("results") / src.name)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Reading {src / 'features.parquet'} ...")
    df = pd.read_parquet(src / "features.parquet")
    print(f"  {len(df):,} rows, {df['label'].mean():.1%} spoofed")

    scores, results = score_all(df, models)
    scores.to_parquet(out / "test_scores.parquet", index=False)
    shutil.copy(models / "metrics.json", out / "metrics.json")
    json.dump({"features": str(src), "models": str(models), "results": results},
              open(out / "new_data_summary.json", "w"), indent=2, default=str)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
