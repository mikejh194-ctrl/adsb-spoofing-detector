#!/usr/bin/env python3
"""
cross_eval.py - Step 6: cross-source test (own receiver -> OpenSky).

Tests whether a detector trained on the project's receiver works on OpenSky data
(paper Section IX, Table VI). OpenSky has no signal strength, so only RSSI-free
feature sets are compared. For each feature set:

  1. train gradient boosting on own-receiver data and choose its alarm rule on the
     own-receiver validation split (same split and seed as train.py);
  2. evaluate on the own-receiver test split                      -> "own receiver"
  3. apply the same model and rule unchanged to OpenSky           -> "OpenSky, as-is"
  4. keep the model, re-choose only the alarm rule using clean OpenSky validation
     flights (no OpenSky attack labels)                           -> "OpenSky, rule re-tuned"
  5. train and evaluate a new model on OpenSky alone              -> "OpenSky, retrained"

Feature sets
  no_rssi        all features except signal strength
  no_rssi_popup  also without first-appearance features (depend on receiver coverage)
  kin_only       kinematics + timing only
  kin_no_timing  kinematics only (OpenSky's report cadence differs)

Main functions
  split()          same fit/validation/test split as train.py
  train_one()      fit one gradient-boosting model
  retune_rule()    step 4 above
  main()           runs steps 1-5 and writes the tables

OpenSky hours must come from days not in the own-receiver data (before Nov 8, 2026,
when the receiver started feeding OpenSky), so no real flight is in both.

Usage
  python src/cross_eval.py data/features/local_nov08-17 data/features/opensky_20261105
  -> results/cross_opensky_20261105/cross_summary.md, cross_summary.csv, cross_per_attack.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alarm import DEFAULT_RULES, PROB_THRESHOLDS, Streams, choose_rule  # noqa: E402
from train import (DENSITY_FEATURES, POPUP_FEATURES, RSSI_FEATURES, make_model,  # noqa: E402
                   md_table, message_metrics)

TIMING_FEATURES = {"dt_s", "roll_dt_s", "n_msgs_pm5s"}
ATTACK_ORDER = ["flood", "position_offset", "icao_dup", "alt_vel", "ghost"]


def feature_sets(cols):
    base = [c for c in cols if c not in RSSI_FEATURES]
    return {
        "no_rssi": base,
        "no_rssi_popup": [c for c in base if c not in POPUP_FEATURES],
        "kin_only": [c for c in base if c not in POPUP_FEATURES | DENSITY_FEATURES],
        "kin_no_timing": [c for c in base if c not in POPUP_FEATURES | DENSITY_FEATURES | TIMING_FEATURES],
    }


def split(df, seed, test_size=0.25, val_size=0.2, max_train=800_000):
    """Same three-way split as train.py: fit / validation / test by split_group."""
    groups = df["split_group"].astype(str).to_numpy()
    rest, te = next(GroupShuffleSplit(1, test_size=test_size, random_state=seed).split(df, groups=groups))
    f_rel, v_rel = next(GroupShuffleSplit(1, test_size=val_size, random_state=seed + 1).split(rest, groups=groups[rest]))
    fit, val = rest[f_rel], rest[v_rel]
    if len(fit) > max_train:
        fit = np.sort(np.random.default_rng(seed).choice(fit, max_train, replace=False))
    return df.iloc[fit], df.iloc[val].reset_index(drop=True), df.iloc[te].reset_index(drop=True)


def evaluate(model, data, fc, rule, streams=None):
    s = model.predict_proba(data[fc])[:, 1]
    y = data["label"].to_numpy()
    m = message_metrics(y, s, (s >= 0.5).astype(int))
    st = streams or Streams(data)
    ev = st.evaluate(s, rule["threshold"], rule["k"], rule["m"])
    m.update({"clean_flight_fa": ev["clean_flight_fa"], "attacks_caught": ev["attacks_caught"],
              "median_delay_s": ev["median_delay_s"], "attacks": ev["attacks"], "clean_flights": ev["clean_flights"]})
    return m, ev["caught_by_type"]


def train_one(fit, val, fc, seed, val_streams=None, max_fa=0.01):
    model = make_model("gb", seed)
    model.fit(fit[fc], fit["label"].to_numpy())
    s_val = model.predict_proba(val[fc])[:, 1]
    rule = choose_rule(val_streams or Streams(val), s_val, PROB_THRESHOLDS, max_fa=max_fa)
    return model, rule


def retune_rule(model, fc, own_val, own_val_st, new_val, new_val_st, max_fa):
    """Alarm rule for a new source from its clean traffic only: at most max_fa of the new source's
    genuine validation flights alarm; among those rules, the one that catches the most attacks
    in the OWN validation data (the new source's attack labels are never used)."""
    s_own = model.predict_proba(own_val[fc])[:, 1]
    s_new = model.predict_proba(new_val[fc])[:, 1]
    best = None
    for thr in PROB_THRESHOLDS + [0.97, 0.99]:
        for k, m in DEFAULT_RULES:
            fa = new_val_st.evaluate(s_new, thr, k, m)["clean_flight_fa"]
            if fa > max_fa:
                continue
            caught = own_val_st.evaluate(s_own, thr, k, m)["attacks_caught"]
            if best is None or (caught, -fa) > (best["caught"], -best["fa"]):
                best = {"threshold": thr, "k": k, "m": m, "rule": f"{k} of {m}", "caught": caught, "fa": fa}
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description="Own-receiver model applied to OpenSky data (and vice versa).",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("own", help="features.py folder of the own-receiver data (e.g. data/features/local_nov08-17)")
    ap.add_argument("other", help="features.py folder of the OpenSky data (made with --rssi off)")
    ap.add_argument("-o", "--out", default=None, help="results folder (default results/cross_<other name>)")
    ap.add_argument("--sets", nargs="+", default=["no_rssi", "no_rssi_popup", "kin_only", "kin_no_timing"])
    ap.add_argument("--seed", type=int, default=303)
    ap.add_argument("--max-fa", type=float, default=0.01)
    ap.add_argument("--min-within", type=int, default=50_000,
                    help="train an OpenSky-only model only if the OpenSky data has at least this many rows")
    a = ap.parse_args(argv)

    own_dir, oth_dir = Path(a.own), Path(a.other)
    out = Path(a.out or Path("results") / f"cross_{oth_dir.name}")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    cols_own = json.loads((own_dir / "feature_report.json").read_text())["feature_cols"]
    cols_oth = json.loads((oth_dir / "feature_report.json").read_text())["feature_cols"]
    sets = {k: v for k, v in feature_sets(cols_own).items() if k in a.sets}
    for k, fc in sets.items():
        missing = [c for c in fc if c not in cols_oth]
        if missing:
            print(f"  note: {k}: {len(missing)} feature(s) missing in the OpenSky data, filled as NaN: {missing}")
    need = sorted({c for fc in sets.values() for c in fc} |
                  {"label", "attack_type", "attack_id", "flight_id", "icao", "ts", "split_group"})

    print(f"Reading {own_dir} ...")
    own = pd.read_parquet(own_dir / "features.parquet", columns=need)
    print(f"Reading {oth_dir} ...")
    import pyarrow.parquet as pq
    have = set(pq.ParquetFile(oth_dir / "features.parquet").schema.names)
    oth = pd.read_parquet(oth_dir / "features.parquet", columns=[c for c in need if c in have])
    for c in need:
        if c not in oth:
            oth[c] = np.nan
    print(f"  own receiver: {len(own):,} rows ({own.label.mean():.1%} spoofed); "
          f"OpenSky: {len(oth):,} rows ({oth.label.mean():.1%} spoofed), "
          f"{oth.flight_id.nunique():,} flights, {oth.loc[oth.label == 1, 'attack_id'].nunique():,} attacks")

    fit, val, test = split(own, a.seed)
    val_st, test_st, oth_st = Streams(val), Streams(test), Streams(oth)
    within = len(oth) >= a.min_within
    if within:
        ofit, oval, otest = split(oth, a.seed, max_train=800_000)
        oval_st, otest_st = Streams(oval), Streams(otest)
    else:
        print(f"  OpenSky data has < {a.min_within:,} rows: skipping the OpenSky-only model")

    rows, per = [], []
    for name, fc in sets.items():
        t1 = time.time()
        model, rule = train_one(fit, val, fc, a.seed, val_st, a.max_fa)
        rule_txt = f"{rule['rule']} @ {rule['threshold']:.3g}"
        for where, data, st in [("own receiver (test)", test, test_st), ("OpenSky (cross-source)", oth, oth_st)]:
            m, by = evaluate(model, data, fc, rule, st)
            rows.append({"features": name, "n_features": len(fc), "trained_on": "own receiver", "tested_on": where,
                         "alarm_rule": rule_txt, **m})
            per.append({"features": name, "trained_on": "own receiver", "tested_on": where, **by})
        if within:
            rr = retune_rule(model, fc, val, val_st, oval, oval_st, a.max_fa)
            if rr:
                m, by = evaluate(model, otest, fc, rr, otest_st)
                rows.append({"features": name, "n_features": len(fc), "trained_on": "own receiver",
                             "tested_on": "OpenSky (test), rule re-tuned on clean OpenSky traffic",
                             "alarm_rule": f"{rr['rule']} @ {rr['threshold']:.3g}", **m})
                per.append({"features": name, "trained_on": "own receiver",
                            "tested_on": "OpenSky (test), rule re-tuned on clean OpenSky traffic", **by})
            om, orule = train_one(ofit, oval, fc, a.seed, oval_st, a.max_fa)
            m, by = evaluate(om, otest, fc, orule, otest_st)
            rows.append({"features": name, "n_features": len(fc), "trained_on": "OpenSky", "tested_on": "OpenSky (test)",
                         "alarm_rule": f"{orule['rule']} @ {orule['threshold']:.3g}", **m})
            per.append({"features": name, "trained_on": "OpenSky", "tested_on": "OpenSky (test)", **by})
        r = [x for x in rows if x["features"] == name]
        print(f"  {name:13s} " + " | ".join(f"{x['tested_on'][:40]}: caught {x['attacks_caught']:.1%}, "
                                            f"FA {x['clean_flight_fa']:.2%}, AUC {x['roc_auc']:.3f}" for x in r) +
              f"  ({time.time() - t1:.0f} s)")

    summ = pd.DataFrame(rows)
    summ.to_csv(out / "cross_summary.csv", index=False)
    pa = pd.DataFrame(per)
    pa = pa[["features", "trained_on", "tested_on"] + [c for c in ATTACK_ORDER if c in pa]]
    pa.to_csv(out / "cross_per_attack.csv", index=False)
    show = summ[["features", "trained_on", "tested_on", "alarm_rule", "attacks_caught", "clean_flight_fa",
                 "median_delay_s", "f1", "precision", "recall", "roc_auc", "attacks", "clean_flights"]]
    lines = [f"# Cross-source evaluation: {own_dir.name} -> {oth_dir.name}", "",
             "Gradient boosting, no signal-strength features. 'own receiver' rows: trained and alarm rule tuned on "
             "the own-receiver fit/validation split, reported on its test split. 'OpenSky (cross-source)': the same "
             "model and rule applied unchanged to all OpenSky rows. 'rule re-tuned on clean OpenSky traffic': the "
             "own-receiver model, with only its alarm rule re-chosen so that at most --max-fa of clean OpenSky "
             "validation flights alarm (no OpenSky attack labels used), reported on the OpenSky test split. "
             "'trained on OpenSky': separate model, split and rule on the OpenSky data alone.", "",
             md_table(show), "", "## Attacks caught by type", "", md_table(pa.round(4)), ""]
    (out / "cross_summary.md").write_text("\n".join(lines))
    print(f"\nDone in {time.time() - t0:.0f} s -> {out}/cross_summary.md")


if __name__ == "__main__":
    main()
