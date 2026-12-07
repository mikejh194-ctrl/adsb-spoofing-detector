#!/usr/bin/env python3
"""
train.py - Step 4: train and evaluate the detectors.

Input:   <in>/features.parquet and feature_report.json from features.py
Output:  results/<name>/summary.md, summary.csv   result tables (paper Tables IV-V)
         results/<name>/metrics.json        metrics and the chosen alarm rule per model
         results/<name>/per_attack.csv      results per attack type
         results/<name>/feature_importance_rf.csv
         results/<name>/test_scores.parquet per-message scores and alarms (used by demo.py)
         results/<name>/model_<name>.joblib fitted models (with --save-models)

Main functions
  main()            split data, then train/score every model x feature set
  make_model()      model definitions: rf, gb, iso
  fit(), score()    fit a model; return a suspicion score per message (higher = more suspicious)
  feature_sets()    feature subsets for the ablation (all, no_popup, no_rssi, kin_only)
  message_metrics() precision, recall, F1, false-positive rate, ROC-AUC, PR-AUC
  per_attack()      recall, ROC-AUC and share caught by the alarm, per attack type

Models
  rf   Random Forest, 150 trees, min 10 samples per leaf (supervised)
  gb   HistGradientBoostingClassifier, up to 400 iterations, early stopping (supervised)
  iso  Isolation Forest, 300 trees, trained on genuine rows only; its message
       threshold flags 1% of genuine training rows

Data split (in main(), by split_group, so no flight or copied trajectory is in two sets)
  fit         trains the models (subsampled to --max-train rows)
  validation  chooses each model's alarm rule (alarm.choose_rule)
  test        used once, for every reported number

Usage
  python src/train.py data/features/local_nov08-17 --save-models
  python src/train.py data/features/local_nov08-17 --sets all --models gb -o results/check
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alarm import PROB_THRESHOLDS, Streams, choose_rule  # noqa: E402  (same folder)

RSSI_FEATURES = {"rssi", "rssi_norm", "rssi_slope_db_per_dec", "rssi_norm_std", "rssi_jump_db", "dist_rx_nm"}
POPUP_FEATURES = {"track_age_s", "seg_first_alt_ft", "seg_first_dist_ctr_nm"}
DENSITY_FEATURES = {"n_aircraft_cell", "n_new_tracks_cell"}
ISO_QUANTILES = [0.95, 0.98, 0.99, 0.995, 0.999]   # Isolation Forest alarm thresholds (genuine-score quantiles)


def feature_sets(cols):
    c = list(cols)
    return {
        "all": c,
        "no_popup": [x for x in c if x not in POPUP_FEATURES],
        "no_rssi": [x for x in c if x not in RSSI_FEATURES],
        "kin_only": [x for x in c if x not in RSSI_FEATURES | POPUP_FEATURES | DENSITY_FEATURES],
    }


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------

def message_metrics(y, score, flag):
    tp = int(((flag == 1) & (y == 1)).sum())
    fp = int(((flag == 1) & (y == 0)).sum())
    fn = int(((flag == 0) & (y == 1)).sum())
    tn = int(((flag == 0) & (y == 0)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return {
        "precision": round(prec, 4), "recall": round(rec, 4),
        "f1": round(2 * prec * rec / max(1e-12, prec + rec), 4),
        "fpr": round(fp / max(1, fp + tn), 5),
        "roc_auc": round(float(roc_auc_score(y, score)), 4),
        "pr_auc": round(float(average_precision_score(y, score)), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def per_attack(test, score, flag, alarm_eval):
    """Per attack type: message recall, ROC-AUC vs genuine, and share caught by the alarm rule."""
    rows = []
    at = test["attack_type"].astype(str).to_numpy()
    gen = at == "none"
    for t in sorted(set(at) - {"none"}):
        m = at == t
        sel = gen | m
        rows.append({
            "attack_type": t,
            "messages": int(m.sum()),
            "attacks": int(test.loc[m, "attack_id"].nunique()),
            "message_recall": round(float(flag[m].mean()), 4),
            "roc_auc_vs_genuine": round(float(roc_auc_score(m[sel].astype(int), score[sel])), 4),
            "caught_by_alarm": alarm_eval["caught_by_type"].get(t, np.nan),
        })
    rows.append({
        "attack_type": "clean genuine flights (false alarm)",
        "messages": int(gen.sum()),
        "attacks": alarm_eval["clean_flights"],
        "message_recall": round(float(flag[gen].mean()), 4),
        "roc_auc_vs_genuine": np.nan,
        "caught_by_alarm": alarm_eval["clean_flight_fa"],
    })
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional 'tabulate' package."""
    def fmt(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else f"{v:.4g}"
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------

def make_model(name, seed):
    if name == "rf":
        return RandomForestClassifier(n_estimators=150, min_samples_leaf=10, max_features="sqrt",
                                      n_jobs=-1, random_state=seed)
    if name == "gb":
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=63,
                                              l2_regularization=1.0, early_stopping=True,
                                              validation_fraction=0.1, random_state=seed)
    if name == "iso":
        return IsolationForest(n_estimators=300, max_samples=4096, n_jobs=-1, random_state=seed)
    raise ValueError(name)


def fit(name, model, X, y, medians):
    """Fit; returns the message-level threshold (0.5, or the 99% genuine quantile for iso)."""
    if name == "iso":
        g = X[y == 0].fillna(medians)
        model.fit(g)
        return float(np.quantile(-model.score_samples(g), 0.99))
    model.fit(X.fillna(-999) if name == "rf" else X, y)   # RF: NaN -> sentinel; HistGB handles NaN
    return 0.5


def score(name, model, X, medians):
    """Higher = more suspicious."""
    if name == "iso":
        return -model.score_samples(X.fillna(medians))
    return model.predict_proba(X.fillna(-999) if name == "rf" else X)[:, 1]


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="Train and evaluate ADS-B spoofing detectors.",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("input", help="features.py output folder")
    ap.add_argument("-o", "--out", default=None, help="results folder (default results/<input name>)")
    ap.add_argument("--models", nargs="+", default=["rf", "gb", "iso"], choices=["rf", "gb", "iso"])
    ap.add_argument("--sets", nargs="+", default=["all", "no_popup", "no_rssi", "kin_only"],
                    choices=["all", "no_popup", "no_rssi", "kin_only"])
    ap.add_argument("--test-size", type=float, default=0.25, help="share of split_groups held out for test")
    ap.add_argument("--val-size", type=float, default=0.2, help="share of the remaining groups used for validation")
    ap.add_argument("--max-train", type=int, default=800_000, help="subsample fit rows (speed)")
    ap.add_argument("--max-fa", type=float, default=0.01,
                    help="alarm rule target: max share of clean genuine flights that alarm (on validation)")
    ap.add_argument("--seed", type=int, default=303)
    ap.add_argument("--save-models", action="store_true", help="also save fitted models (.joblib)")
    a = ap.parse_args(argv)

    src = Path(a.input).expanduser()
    rep = json.loads((src / "feature_report.json").read_text())
    cols = rep["feature_cols"]
    out = Path(a.out or Path("results") / src.name)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"Reading {src / 'features.parquet'} ...")
    df = pd.read_parquet(src / "features.parquet")
    groups = df["split_group"].astype(str).to_numpy()
    rest_idx, te_idx = next(GroupShuffleSplit(1, test_size=a.test_size, random_state=a.seed)
                            .split(df, groups=groups))
    fit_rel, val_rel = next(GroupShuffleSplit(1, test_size=a.val_size, random_state=a.seed + 1)
                            .split(rest_idx, groups=groups[rest_idx]))
    fit_idx, val_idx = rest_idx[fit_rel], rest_idx[val_rel]
    rng = np.random.default_rng(a.seed)
    if len(fit_idx) > a.max_train:
        fit_idx = np.sort(rng.choice(fit_idx, a.max_train, replace=False))
    train = df.iloc[fit_idx]
    val = df.iloc[val_idx].reset_index(drop=True)
    test = df.iloc[te_idx].reset_index(drop=True)
    ytr, yte = train["label"].to_numpy(), test["label"].to_numpy()
    print(f"  {len(df):,} rows -> fit {len(train):,} ({ytr.mean():.1%} spoofed), validation {len(val):,}, "
          f"test {len(test):,} ({yte.mean():.1%} spoofed); disjoint split_groups")
    val_streams, test_streams = Streams(val), Streams(test)

    sets = feature_sets(cols)
    summary, all_attack = [], []
    keep = [c for c in ["flight_id", "icao", "ts", "lat", "lon", "meta_alt_baro_ft", "label",
                        "attack_type", "attack_id"] if c in test]
    scores_out = test[keep].copy()
    for set_name in a.sets:
        fc = sets[set_name]
        medians = train[fc].median()
        for name in a.models:
            t1 = time.time()
            model = make_model(name, a.seed)
            msg_thr = fit(name, model, train[fc], ytr, medians)
            s_val = score(name, model, val[fc], medians)
            s = score(name, model, test[fc], medians)
            flag = (s >= msg_thr).astype(int) if name != "iso" else (s > msg_thr).astype(int)

            # alarm rule: chosen on validation, applied once to test
            if name == "iso":
                g = s_val[val["label"].to_numpy() == 0]
                thresholds = [float(np.quantile(g, q)) for q in ISO_QUANTILES]
            else:
                thresholds = PROB_THRESHOLDS
            rule = choose_rule(val_streams, s_val, thresholds, max_fa=a.max_fa)
            ev = test_streams.evaluate(s, rule["threshold"], rule["k"], rule["m"])

            m = message_metrics(yte, s, flag)
            m.update({"model": name, "features": set_name, "n_features": len(fc),
                      "alarm_rule": f"{rule['rule']} @ {rule['threshold']:.3g}",
                      "clean_flight_fa": ev["clean_flight_fa"], "attacks_caught": ev["attacks_caught"],
                      "median_delay_s": ev["median_delay_s"], "val_clean_flight_fa": rule["clean_flight_fa"],
                      "fit_s": round(time.time() - t1, 1)})
            summary.append(m)
            pa = per_attack(test, s, flag, ev)
            pa.insert(0, "features", set_name)
            pa.insert(0, "model", name)
            all_attack.append(pa)
            print(f"  {name:3s} {set_name:9s} msg F1 {m['f1']:.3f} (P {m['precision']:.3f} R {m['recall']:.3f} "
                  f"FPR {m['fpr']:.4f} AUC {m['roc_auc']:.3f}) | alarm {m['alarm_rule']}: "
                  f"clean-flight FA {ev['clean_flight_fa']:.2%}, caught {ev['attacks_caught']:.1%}, "
                  f"delay {ev['median_delay_s']:.0f} s  ({m['fit_s']:.0f} s)")
            if set_name == "all":
                scores_out[f"score_{name}"] = s.astype(np.float32)
                scores_out[f"alarm_{name}"] = test_streams.alarm(s, rule["threshold"], rule["k"], rule["m"]).astype(np.int8)
                if name == "rf":
                    imp = pd.Series(model.feature_importances_, index=fc).sort_values(ascending=False)
                    imp.rename("importance").to_csv(out / "feature_importance_rf.csv")
                if a.save_models:
                    import joblib
                    joblib.dump({"model": model, "name": name, "features": fc, "message_threshold": msg_thr,
                                 "alarm": {"threshold": rule["threshold"], "k": rule["k"], "m": rule["m"]},
                                 "medians": medians}, out / f"model_{name}.joblib")

    summ = pd.DataFrame(summary)[["model", "features", "n_features", "precision", "recall", "f1", "fpr",
                                  "roc_auc", "pr_auc", "alarm_rule", "clean_flight_fa", "attacks_caught",
                                  "median_delay_s", "val_clean_flight_fa", "tp", "fp", "fn", "tn", "fit_s"]]
    summ.to_csv(out / "summary.csv", index=False)
    pa = pd.concat(all_attack, ignore_index=True)
    pa.to_csv(out / "per_attack.csv", index=False)
    scores_out.to_parquet(out / "test_scores.parquet", index=False)

    lines = [f"# Results: {src.name}", "",
             f"Fit {len(train):,} rows / validation {len(val):,} / test {len(test):,} rows; disjoint split_groups "
             f"(test = flights never seen in training or rule tuning).", "",
             f"Alarm rule per model: chosen on validation as the threshold + 'k of last m messages' that catches the "
             f"most attacks with at most {a.max_fa:.1%} of clean genuine flights alarming.", "",
             "## Message level and alarm level", "",
             md_table(summ.drop(columns=["tp", "fp", "fn", "tn", "pr_auc"])), ""]
    for (mname, fset), g in pa.groupby(["model", "features"], sort=False):
        lines += [f"## Per attack type: {mname}, features={fset}", "",
                  md_table(g.drop(columns=["model", "features"])), ""]
    (out / "summary.md").write_text("\n".join(lines))
    json.dump({"input": str(src), "fit_rows": len(train), "val_rows": len(val), "test_rows": len(test),
               "args": vars(a), "results": summary}, open(out / "metrics.json", "w"), indent=2, default=str)

    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print("\nPer attack type (feature set 'all'):")
        print(pa[pa.features == "all"].drop(columns=["features"]).to_string(index=False))
    print(f"\nDone in {time.time() - t0:.0f} s -> {out}  (summary.md has everything)")


if __name__ == "__main__":
    main()
