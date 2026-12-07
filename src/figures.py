#!/usr/bin/env python3
"""
figures.py - Report figures.

Input:   results/<name>/ from train.py; optionally --features (features.py output) and
         --positions (adsbx_loader.py output)
Output:  results/figures/*.png, or results/figures_paper/*.png with --paper
         (IEEE column width, no titles; the paper's captions carry them)

Figure (function)                                   Paper figure
  fig1_caught_by_attack.png  (fig_caught)            -
  fig2_ablation.png          (fig_ablation)          Fig. 3  feature-group ablation
  fig3_alarm_tradeoff.png    (fig_tradeoff)          Fig. 4  attacks caught vs false alarms
  fig4_feature_importance.png (fig_importance)       Fig. 7  top Random Forest features
  fig5_roc.png               (fig_roc)               -
  fig6_delay.png             (fig_delay)             Fig. 5  time to alarm
  fig7_rssi_distance.png     (fig_rssi, --features)  Fig. 6  RSSI vs claimed range
  fig8_examples.png          (fig_examples)          Fig. 8  one example of each attack
  fig9_coverage.png          (fig_coverage, --positions)  Fig. 2  receiver coverage

Usage
  python src/figures.py results/local_nov08-17 \
      --features data/features/local_nov08-17 --positions data/processed/local_nov08-17 [--paper]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alarm import DEFAULT_RULES, PROB_THRESHOLDS, Streams  # noqa: E402
from receiver_location import RECEIVER  # noqa: E402

# ---- palette (colorblind-safe categorical colors) ----
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MODEL_COL = {"gb": SERIES[0], "rf": SERIES[1], "iso": SERIES[2]}
MODEL_NAME = {"gb": "Gradient boosting", "rf": "Random Forest", "iso": "Isolation Forest"}
MODEL_SHORT = {"gb": "Grad. boosting", "rf": "Random Forest", "iso": "Isolation Forest"}
SHORT_ATTACK = {"flood": "Flood", "position_offset": "Position drift", "icao_dup": "ID hijack",
                "alt_vel": "Alt./speed tampering", "ghost": "Ghost aircraft"}
ATTACK_NAME = {"flood": "Flood of ghosts", "position_offset": "Position drift", "icao_dup": "ID hijack (duplicate ICAO)",
               "alt_vel": "Altitude / speed tampering", "ghost": "Ghost aircraft"}
SET_NAME = {"all": "All features", "no_popup": "Without pop-up features", "no_rssi": "Without signal strength",
            "kin_only": "Kinematics only"}
GENUINE_COL, SPOOF_COL = "#86b6ef", SERIES[1]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 12.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 10, "font.size": 10.5, "axes.labelsize": 10.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "legend.frameon": False, "legend.fontsize": 10, "lines.linewidth": 2,
    "axes.axisbelow": True,
})


PAPER = False          # set by --paper: IEEE column-width figures
COL_W = 3.45           # inches


def fs(normal, paper):
    """Figure size for the current mode."""
    return paper if PAPER else normal


def title(ax, text, **kw):
    if not PAPER:
        ax.set_title(text, **kw)


def suptitle(fig, text):
    if not PAPER:
        fig.suptitle(text, x=0.01, ha="left", fontweight="bold", fontsize=12.5)


def paper_mode():
    global PAPER
    PAPER = True
    plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.titlesize": 7.5, "lines.linewidth": 1.4, "grid.linewidth": 0.5,
                         "axes.titlepad": 4, "savefig.facecolor": "white", "figure.facecolor": "white",
                         "axes.facecolor": "white"})


def pct(v):
    return f"{100 * v:.1f}%"


def save(fig, out, name, note=None):
    if note and not PAPER:
        fig.text(0.01, -0.01, note, fontsize=8.5, color=INK2, ha="left", va="top", wrap=True)
    fig.savefig(out / name, dpi=300 if PAPER else 200, bbox_inches="tight", pad_inches=0.03 if PAPER else 0.15)
    plt.close(fig)
    print("  wrote", out / name)


def hbar_groups(ax, cats, series, values, colors, labels, fmt=pct, xmax=1.05, invert=True):
    """Grouped horizontal bars with a 2-px surface gap and a value label at each bar end."""
    n = len(series)
    h = 0.8 / n
    y = np.arange(len(cats))
    for j, s in enumerate(series):
        v = np.array([values[s].get(c, np.nan) for c in cats], float)
        pos = y - 0.4 + h * (j + 0.5)
        ax.barh(pos, v, height=h, color=colors[s], edgecolor="white" if PAPER else SURFACE,
                linewidth=0.6 if PAPER else 1.5, label=labels[s])
        for p, val in zip(pos, v):
            if not np.isnan(val):
                ax.text(val + 0.01 * xmax, p, fmt(val), va="center", fontsize=6 if PAPER else 8.5, color=INK2)
    ax.set_yticks(y, cats)
    if invert:
        ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)


# --------------------------------------------------------------------------------------
def fig_caught(pa, out):
    a = pa[pa.features == "all"]
    types = (a[a.model == "gb"].set_index("attack_type")["caught_by_alarm"].drop(
        index=[t for t in a.attack_type.unique() if t.startswith("clean")], errors="ignore").sort_values(ascending=False))
    models = ["gb", "rf", "iso"]
    vals = {m: a[a.model == m].set_index("attack_type")["caught_by_alarm"].to_dict() for m in models}
    n_att = a[a.model == "gb"].set_index("attack_type")["attacks"].to_dict()
    nm = SHORT_ATTACK if PAPER else ATTACK_NAME
    lab = lambda t: f"{nm.get(t, t)}\n(n={n_att[t]:,})" if PAPER else f"{nm.get(t, t)}  (n={n_att[t]:,})"
    cats = [lab(t) for t in types.index]
    vals = {m: {lab(t): v.get(t, np.nan) for t in types.index} for m, v in vals.items()}
    fig, ax = plt.subplots(figsize=fs((8.2, 4.6), (COL_W, 3.0)))
    hbar_groups(ax, cats, models, vals, MODEL_COL, MODEL_SHORT if PAPER else MODEL_NAME, xmax=1.18 if PAPER else 1.12)
    ax.xaxis.set_major_formatter(lambda x, _: f"{100 * x:.0f}%")
    ax.set_xlabel("Attacks that raised an alarm (test set)")
    title(ax, "Attacks caught by the alarm, per attack type", pad=30)
    clean = a[a.attack_type.str.startswith("clean")].set_index("model")["caught_by_alarm"]
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.2,
              handlelength=0.8 if PAPER else 2, columnspacing=0.6 if PAPER else 2, handletextpad=0.3 if PAPER else 0.8)
    save(fig, out, "fig1_caught_by_attack.png",
         note="Clean genuine flights that raised a false alarm: " +
              ", ".join(f"{MODEL_NAME[m]} {pct(clean[m])}" for m in models) +
              f"  ({int(a[a.attack_type.str.startswith('clean')]['attacks'].iloc[0]):,} test flights)")


def fig_ablation(metrics, out):
    r = pd.DataFrame(metrics["results"])
    sets = ["all", "no_popup", "no_rssi", "kin_only"]
    models = ["gb", "rf"]
    if PAPER:
        fig, ax = plt.subplots(figsize=(COL_W, 2.2))
        short = {"all": "All features", "no_popup": "No pop-up", "no_rssi": "No signal strength", "kin_only": "Kinematics only"}
        vals = {m: {short[s]: float(r[(r.model == m) & (r.features == s)]["attacks_caught"].iloc[0]) for s in sets}
                for m in models}
        hbar_groups(ax, [short[s] for s in sets], models, vals, MODEL_COL, MODEL_SHORT, xmax=1.15)
        ax.xaxis.set_major_formatter(lambda x, _: f"{100 * x:.0f}%")
        ax.set_xlabel("Test attacks that raised an alarm")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2, handlelength=1.0)
        save(fig, out, "fig2_ablation.png")
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for i, (ax, col, title_, xlab, fmt, xmax, xmin) in enumerate([
            (axes[0], "attacks_caught", "Attacks caught by the alarm", "share of test attacks", pct, 1.12, 0),
            (axes[1], "roc_auc", "Message-level ROC-AUC", "ROC-AUC (1.0 = perfect)", lambda v: f"{v:.3f}", 1.0, 0.5)]):
        vals = {m: {SET_NAME[s]: float(r[(r.model == m) & (r.features == s)][col].iloc[0]) for s in sets} for m in models}
        hbar_groups(ax, [SET_NAME[s] for s in sets], models, vals, MODEL_COL, MODEL_NAME, fmt=fmt, xmax=xmax, invert=(i == 0))
        if xmin:
            ax.set_xlim(xmin, 1.04)
        if col == "attacks_caught":
            ax.xaxis.set_major_formatter(lambda x, _: f"{100 * x:.0f}%")
        ax.set_title(title_, fontsize=11.5)
        ax.set_xlabel(xlab)
    suptitle(fig, "What each feature group is worth (ablation)")
    fig.tight_layout()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", bbox_to_anchor=(0.99, 1.0), ncol=2)
    save(fig, out, "fig2_ablation.png",
         note="Each model was retrained without the feature group; alarm rule re-tuned on validation each time.")


FA_FLOOR = 0.0005     # rules with zero false alarms are drawn here on the log axis


def fig_tradeoff(scores, metrics, out):
    st = Streams(scores)
    r = pd.DataFrame(metrics["results"])
    fig, ax = plt.subplots(figsize=fs((7.6, 4.8), (COL_W, 2.7)))
    fsz = 6 if PAPER else 8.5
    for m in ["gb", "rf"]:
        s = scores[f"score_{m}"].to_numpy(float)
        pts = [st.evaluate(s, thr, k, mm) for thr in PROB_THRESHOLDS for k, mm in DEFAULT_RULES]
        fa = np.maximum(np.array([p["clean_flight_fa"] for p in pts]), FA_FLOOR)
        ca = np.array([p["attacks_caught"] for p in pts])
        ax.scatter(100 * fa, 100 * ca, s=8 if PAPER else 22, color=MODEL_COL[m], alpha=0.35, linewidths=0)
        o = np.argsort(fa); best = -1; fx, fy = [], []
        for i in o:                       # Pareto frontier: most attacks caught for a given false-alarm rate
            if ca[i] > best:
                best = ca[i]; fx.append(fa[i]); fy.append(ca[i])
        ax.plot(100 * np.array(fx), 100 * np.array(fy), color=MODEL_COL[m],
                label=(MODEL_SHORT[m] if PAPER else MODEL_NAME[m] + " (best rules)"))
        row = r[(r.model == m) & (r.features == "all")].iloc[0]
        ax.scatter([100 * row.clean_flight_fa], [100 * row.attacks_caught], s=30 if PAPER else 90, color=MODEL_COL[m],
                   edgecolor="white", linewidth=1.2 if PAPER else 2, zorder=5)
        off, ha = ((-50, 30), "right") if m == "gb" else ((14, -16), "left")
        if not PAPER: ax.annotate(f"used: {row.alarm_rule.replace(' @ ', ' msgs ≥ ')}\n"
                    f"{pct(row.clean_flight_fa)} false alarms, {pct(row.attacks_caught)} caught",
                    (100 * row.clean_flight_fa, 100 * row.attacks_caught), xytext=off, textcoords="offset points",
                    fontsize=fsz, color=INK2, va="center", ha=ha,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
        if m == "gb":
            one = st.evaluate(s, 0.5, 1, 1)
            ax.scatter([100 * one["clean_flight_fa"]], [100 * one["attacks_caught"]], s=22 if PAPER else 60, marker="D",
                       facecolor="white", edgecolor=MODEL_COL[m], linewidth=1.2 if PAPER else 2, zorder=5)
            if not PAPER: ax.annotate(f"alarm on any single message ≥ 0.5:\n{pct(one['clean_flight_fa'])} false alarms",
                        (100 * one["clean_flight_fa"], 100 * one["attacks_caught"]), xytext=(-4, -80 if PAPER else -150),
                        textcoords="offset points", fontsize=fsz, color=INK2, ha="right",
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.axvline(1.0, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    if PAPER:
        ax.text(0.94, 61.2, "1% target", fontsize=fsz, color=INK2, ha="right")
    else:
        ax.text(1.06, 61.2, "1% target", fontsize=fsz, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(100 * FA_FLOOR * 0.8, 35)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}%")
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0f}%")
    ax.set_xlabel("Clean flights that raise a false alarm (log scale)")
    ax.set_ylabel("Attacks caught")
    ax.set_ylim(60, 100)
    title(ax, "Alarm rule trade-off (test set): k of the last m messages above a threshold")
    ax.legend(loc="lower right", handlelength=1.2 if PAPER else 2)
    save(fig, out, "fig3_alarm_tradeoff.png",
         note="Each faint dot is one rule (threshold 0.5–0.95 × k-of-m windows); rules with no false alarms are drawn at the left edge.\n"
              "The rule actually used was picked on the validation split, before looking at the test set.")


def feature_group(f):
    if f in {"rssi", "rssi_norm", "rssi_slope_db_per_dec", "rssi_norm_std", "rssi_jump_db", "dist_rx_nm"}:
        return "Signal strength vs distance"
    if f in {"track_age_s", "seg_first_alt_ft", "seg_first_dist_ctr_nm"}:
        return "Where the track appeared"
    if f in {"n_aircraft_cell", "n_new_tracks_cell"}:
        return "Traffic density"
    return "Kinematics / timing"


FEATURE_LABEL = {
    "rssi_norm": "signal strength vs expected for distance", "seg_first_dist_ctr_nm": "distance from receiver when track appeared",
    "dr_err_nm_per_min": "dead-reckoning error per minute", "roll_vrate_err_abs": "climb-rate mismatch (rolling)",
    "track_age_s": "track age", "dist_rx_nm": "distance from receiver", "roll_turn_rate_abs": "turn rate (rolling)",
    "rssi_slope_db_per_dec": "signal slope vs distance", "roll_gs_err_abs": "speed mismatch (rolling)",
    "seg_first_alt_ft": "altitude when track appeared", "dr_err_nm": "dead-reckoning position error",
    "roll_gs_ratio": "reported / implied speed (rolling)", "roll_track_err": "heading mismatch (rolling)",
    "baro_geom_dev_ft": "baro vs GNSS altitude deviation", "rssi": "raw signal strength", "rssi_norm_std": "signal variability",
    "n_aircraft_cell": "aircraft nearby", "n_new_tracks_cell": "new tracks nearby", "roll_dt_s": "message interval (rolling)",
    "alt_baro_ft": "altitude", "gs_kt": "reported ground speed", "implied_gs_kt": "speed implied by positions",
    "conflict_kt": "same ID in two places (implied speed)", "roll_impossible_jumps": "impossible jumps (rolling)",
    "dr_alt_err_ft": "dead-reckoning altitude error", "n_msgs_pm5s": "messages per ±5 s",
    "baro_rate_fpm": "reported climb rate", "baro_geom_diff_ft": "baro vs GNSS altitude difference", "roll_accel_abs": "acceleration (rolling)", "rssi_jump_db": "signal jump",
}


PAPER_FEATURE_LABEL = {
    "rssi_norm": "RSSI vs expected for range", "seg_first_dist_ctr_nm": "range where track appeared",
    "dr_err_nm_per_min": "dead-reckoning error/min", "roll_vrate_err_abs": "climb-rate mismatch",
    "track_age_s": "track age", "dist_rx_nm": "range from receiver", "roll_turn_rate_abs": "turn rate",
    "rssi_slope_db_per_dec": "RSSI slope vs range", "roll_gs_err_abs": "speed mismatch",
    "seg_first_alt_ft": "altitude where track appeared", "dr_err_nm": "dead-reckoning error",
    "baro_geom_diff_ft": "baro vs GNSS altitude"}
PAPER_GROUP = {"Kinematics / timing": "Kinematics", "Signal strength vs distance": "Signal strength",
               "Where the track appeared": "Pop-up"}


def fig_importance(imp, out, top=15):
    top = 10 if PAPER else top
    imp = imp.sort_values(ascending=False).head(top)
    groups = ["Kinematics / timing", "Signal strength vs distance", "Where the track appeared", "Traffic density"]
    gcol = dict(zip(groups, SERIES[:4]))
    fig, ax = plt.subplots(figsize=fs((8.2, 5.4), (2.05, 2.5)))
    y = np.arange(len(imp))
    cols = [gcol[feature_group(f)] for f in imp.index]
    ax.barh(y, imp.values, color=cols, height=0.7, edgecolor="white" if PAPER else SURFACE, linewidth=0.6 if PAPER else 1.5)
    lab = (lambda f: PAPER_FEATURE_LABEL.get(f, FEATURE_LABEL.get(f, f))) if PAPER else (lambda f: FEATURE_LABEL.get(f, f))
    ax.set_yticks(y, [lab(f) for f in imp.index])
    for yy, v in zip(y, imp.values):
        ax.text(v + 0.001, yy, f"{v:.3f}", va="center", fontsize=6 if PAPER else 8.5, color=INK2)
    ax.invert_yaxis(); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
    used = [g for g in groups if g in {feature_group(f) for f in imp.index}]
    from matplotlib.patches import Patch
    ax.legend([Patch(color=gcol[g]) for g in used], used, loc="lower right", handlelength=1.0 if PAPER else 2)
    ax.set_xlabel("RF importance (impurity decrease)" if PAPER else "Random Forest importance (mean decrease in impurity)")
    if PAPER:
        ax.set_xlim(0, imp.max() * 1.95)
        ax.set_xticks([0, 0.05, 0.1])
        ax.legend([Patch(color=gcol[g]) for g in used], [PAPER_GROUP.get(g, g) for g in used], loc="lower right",
                  handlelength=0.8, handletextpad=0.4)
    title(ax, f"Top {top} features (Random Forest, all features)")
    save(fig, out, "fig4_feature_importance.png")


def fig_roc(scores, metrics, out):
    from sklearn.metrics import roc_curve
    y = scores["label"].to_numpy()
    r = pd.DataFrame(metrics["results"])
    fig, ax = plt.subplots(figsize=fs((6.6, 4.8), (COL_W, 2.5)))
    for m in ["gb", "rf", "iso"]:
        fpr, tpr, _ = roc_curve(y, scores[f"score_{m}"].to_numpy(float))
        auc = float(r[(r.model == m) & (r.features == "all")].roc_auc.iloc[0])
        ax.plot(np.clip(fpr, 1e-5, 1), tpr, color=MODEL_COL[m], label=f"{MODEL_NAME[m]} (AUC {auc:.3f})")
    ax.set_xscale("log"); ax.set_xlim(1e-4, 1); ax.set_ylim(0, 1.01)
    ax.xaxis.set_major_formatter(lambda x, _: f"{100 * x:g}%")
    ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    ax.set_xlabel("Genuine messages flagged (false-positive rate, log scale)")
    ax.set_ylabel("Spoofed messages flagged")
    title(ax, "Message-level ROC curves (test set)")
    ax.legend(loc="upper left")
    save(fig, out, "fig5_roc.png")


def fig_delay(scores, metrics, out, model="gb"):
    r = pd.DataFrame(metrics["results"])
    row = r[(r.model == model) & (r.features == "all")].iloc[0]
    rule = row.alarm_rule                              # e.g. "5 of 10 @ 0.7"
    k, m = int(rule.split()[0]), int(rule.split()[2]); thr = float(rule.split("@")[1])
    st = Streams(scores)
    on = st.alarm(scores[f"score_{model}"].to_numpy(float), thr, k, m)[st.order]
    lab = st.label
    start = pd.Series(st.ts[lab]).groupby(st.attack_id[lab]).min()
    types = pd.Series(st.attack_type[lab]).groupby(st.attack_id[lab]).first()
    first = pd.Series(st.ts[on & lab]).groupby(st.attack_id[on & lab]).min()
    delay = (first - start.reindex(first.index)).reindex(start.index)      # NaN = never caught
    order = ["flood", "icao_dup", "position_offset", "alt_vel", "ghost"]
    fig, ax = plt.subplots(figsize=fs((7.6, 4.6), (COL_W, 2.4)))
    xs = np.linspace(0, 300, 601)
    for j, t in enumerate(order):
        d = delay[types == t].to_numpy(float)
        if not len(d):
            continue
        frac = [(d <= x).mean() for x in xs]                   # never-caught attacks keep the curve below 100%
        nm = SHORT_ATTACK if PAPER else ATTACK_NAME
        ax.plot(xs, frac, color=SERIES[j], label=f"{nm[t]} (median {np.nanmedian(d):.0f} s)")
    ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    ax.set_xlim(0, 300); ax.set_ylim(0, 1.0)
    ax.set_xlabel("Seconds since the attack began")
    ax.set_ylabel("Attacks already alarmed")
    title(ax, f"How fast the alarm fires ({MODEL_NAME[model]}, {rule.replace(' @ ', ' msgs ≥ ')})")
    ax.legend(loc="lower right", fontsize=6.5 if PAPER else 9, handlelength=1.2 if PAPER else 2)
    save(fig, out, "fig6_delay.png", note="Curves end below 100% where some attacks of that type were never alarmed.")


def fig_rssi(features_dir, out, n=150_000, seed=303):
    import pyarrow.parquet as pq
    cols = ["rssi", "dist_rx_nm", "label", "attack_type"]
    t = pq.read_table(Path(features_dir) / "features.parquet", columns=cols).to_pandas()
    t = t.dropna(subset=["rssi", "dist_rx_nm"])
    t = t[t.dist_rx_nm > 0.5]
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(*((2, 1) if PAPER else (1, 2)), figsize=fs((10, 4.2), (COL_W, 3.9)), sharey=True, sharex=True)
    for ax, (name, sel, col) in zip(axes, [("Genuine aircraft", t.label == 0, GENUINE_COL),
                                           ("Spoofed messages (one ground transmitter)", t.label == 1, SPOOF_COL)]):
        d = t[sel]
        d = d.iloc[rng.choice(len(d), min(n, len(d)), replace=False)]
        ax.hexbin(d.dist_rx_nm, d.rssi, xscale="log", gridsize=45 if PAPER else 70, mincnt=1, bins="log",
                  cmap=matplotlib.colors.LinearSegmentedColormap.from_list("c", ["#e8eef8", col if col != GENUINE_COL else "#1c5cab"]),
                  linewidths=0)
        ax.set_title(name, fontsize=7.5 if PAPER else 11.5)
        if not PAPER or ax is axes[-1]:
            ax.set_xlabel("Distance from receiver claimed in the message (nm, log)")
        ax.grid(True, which="both", alpha=0.6)
    # genuine trend line for reference on both panels
    bins = np.logspace(np.log10(1), np.log10(250), 30)
    mids = np.sqrt(bins[1:] * bins[:-1])
    med = {lab: t[t.label == lab].groupby(pd.cut(t[t.label == lab].dist_rx_nm, bins), observed=False).rssi.median().to_numpy()
           for lab in (0, 1)}
    for ax in axes:
        ax.plot(mids, med[0], color=INK, linewidth=1.1 if PAPER else 1.6, linestyle=(0, (5, 3)), label="genuine median")
    axes[1].plot(mids, med[1], color=INK, linewidth=1.2 if PAPER else 1.8, label="spoofed median")
    for ax in (axes if PAPER else axes[:1]):
        ax.set_ylabel("RSSI (dBFS)" if PAPER else "Received signal strength (dBFS)")
    axes[1].legend(loc="lower left", handlelength=1.6 if PAPER else 2)
    axes[0].xaxis.set_major_formatter(lambda x, _: f"{x:g}")
    suptitle(fig, "Real signals get weaker with distance; spoofed messages don't follow that curve")
    fig.tight_layout()
    save(fig, out, "fig7_rssi_distance.png",
         note=f"Random sample of {n:,} messages per panel. Real aircraft get weaker with distance; injected messages "
              "all come from one transmitter, so their strength doesn't match the claimed position.")


def load_coast():
    p = Path(__file__).resolve().parent / "demo_assets" / "coast_fl.json"
    return json.loads(p.read_text()) if p.exists() else []


def fig_examples(scores, out, model="gb"):
    coast = load_coast()
    s = scores
    order = ["ghost", "flood", "position_offset", "alt_vel", "icao_dup"]
    if PAPER:
        fig, grid = plt.subplots(2, 3, figsize=(COL_W, 2.55))
        axes = list(grid.flat[:5]); leg_ax = grid.flat[5]
    else:
        fig, axes = plt.subplots(1, 5, figsize=(16, 4.1))
    rng = np.random.default_rng(7)
    for ax, t in zip(axes, order):
        att = s[s.attack_type == t]
        # a caught attack with a reasonable number of messages
        g = att.groupby("attack_id").agg(n=("ts", "size"), caught=(f"alarm_{model}", "max"))
        cand = g[(g.caught == 1) & (g.n.between(30, 400))].index.to_numpy()
        if not len(cand):
            cand = g.index.to_numpy()
        aid = cand[rng.integers(len(cand))]
        a = att[att.attack_id == aid].sort_values("ts")
        fids = a.flight_id.unique()
        t0, t1 = a.ts.min() - 300, a.ts.max() + 300
        ctx = s[(s.flight_id.isin(fids)) & (s.label == 0) & (s.ts.between(t0, t1))].sort_values("ts")
        if t == "icao_dup":                               # the real aircraft whose ID was copied
            ctx = s[(s.icao.isin(a.icao.unique())) & (s.label == 0) & (s.ts.between(t0, t1))].sort_values("ts")
        if t == "flood":                                  # all ghosts of this flood
            a = att[att.attack_id == aid]
        for line in coast:
            ln = np.array(line); ax.plot(ln[:, 1], ln[:, 0], color="#b9c3d2", linewidth=0.5 if PAPER else 0.8, zorder=1)
        k = 0.35 if PAPER else 1.0
        ax.scatter(ctx.lon, ctx.lat, s=5 * k, color=GENUINE_COL, zorder=2, label="genuine messages", linewidths=0)
        al = a[a[f"alarm_{model}"] == 1]
        ax.scatter(a.lon, a.lat, s=6 * k, color=SPOOF_COL, zorder=3, label="spoofed messages", linewidths=0)
        ax.scatter(al.lon, al.lat, s=16 * k, facecolor="none", edgecolor="#3a3a38", linewidth=0.45 * (0.6 if PAPER else 1),
                   alpha=0.8, zorder=4, label="alarm on")
        ax.scatter([RECEIVER[1]], [RECEIVER[0]], marker="^", s=50 * k, color=INK, zorder=5, label="receiver")
        allp = pd.concat([ctx[["lat", "lon"]], a[["lat", "lon"]]])
        la0, la1 = allp.lat.quantile(0.01), allp.lat.quantile(0.99)
        lo0, lo1 = allp.lon.quantile(0.01), allp.lon.quantile(0.99)
        span = max(la1 - la0, (lo1 - lo0) * np.cos(np.radians(29)), 0.25) * 0.6 + 0.05
        cla, clo = (la0 + la1) / 2, (lo0 + lo1) / 2
        ax.set_ylim(cla - span, cla + span); ax.set_xlim(clo - span / np.cos(np.radians(29)), clo + span / np.cos(np.radians(29)))
        ax.set_aspect(1 / np.cos(np.radians(29)))
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(GRID)
        delay = al.ts.min() - a.ts.min() if len(al) else np.nan
        ax.set_title((SHORT_ATTACK if PAPER else ATTACK_NAME)[t], fontsize=6.5 if PAPER else 11)
        ax.text(0.03, 0.03, (f"alarm after {delay:.0f} s" if delay == delay else "no alarm"), transform=ax.transAxes,
                fontsize=5.5 if PAPER else 8.5, color=INK2)
    if PAPER:
        h, l = axes[0].get_legend_handles_labels()
        leg_ax.axis("off")
        leg_ax.legend(h, l, loc="center", fontsize=5.8, markerscale=2.2, handletextpad=0.3, frameon=False)
        fig.tight_layout(pad=0.2, w_pad=0.3, h_pad=0.6)
    else:
        axes[0].legend(loc="upper left", fontsize=8, markerscale=1.6, handletextpad=0.2, borderaxespad=0.2)
        suptitle(fig, "One example of each attack (test set, gradient boosting)")
        fig.tight_layout()
    save(fig, out, "fig8_examples.png",
         note="Blue: genuine messages of the same aircraft / ICAO around the attack. Orange: injected messages. Rings: messages where the alarm was on.")


def fig_coverage(positions_dir, out):
    import pyarrow.parquet as pq
    p = pq.read_table(Path(positions_dir) / "positions.parquet", columns=["lat", "lon"]).to_pandas()
    coast = load_coast()
    fig, ax = plt.subplots(figsize=fs((6.6, 6.2), (COL_W, 3.1)))
    hb = ax.hexbin(p.lon, p.lat, gridsize=80 if PAPER else 110, bins="log", mincnt=1, linewidths=0,
                   cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cde2fb", "#2a78d6", "#0d366b"]))
    for line in coast:
        ln = np.array(line); ax.plot(ln[:, 1], ln[:, 0], color="#6f7b8c", linewidth=0.5 if PAPER else 0.8)
    for nm in (50, 100, 150, 200):
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(RECEIVER[1] + nm / 60 * np.cos(th) / np.cos(np.radians(RECEIVER[0])), RECEIVER[0] + nm / 60 * np.sin(th),
                color=INK2, linewidth=0.5 if PAPER else 0.7, linestyle=(0, (3, 3)))
        ax.text(RECEIVER[1], RECEIVER[0] + nm / 60 + 0.05, f"{nm} nm", fontsize=5.5 if PAPER else 8, color=INK2, ha="center")
    ax.scatter([RECEIVER[1]], [RECEIVER[0]], marker="^", s=25 if PAPER else 70, color=INK, zorder=5)
    ax.set_aspect(1 / np.cos(np.radians(RECEIVER[0])))
    ax.set_xlim(RECEIVER[1] - 4.3, RECEIVER[1] + 4.3); ax.set_ylim(RECEIVER[0] - 3.7, RECEIVER[0] + 3.7)
    ax.grid(False); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    cb = fig.colorbar(hb, ax=ax, shrink=0.75, pad=0.02); cb.set_label("positions per cell (log)"); cb.outline.set_visible(False)
    title(ax, f"Receiver coverage: {len(p):,} genuine positions")
    save(fig, out, "fig9_coverage.png", note="Own receiver at Daytona Beach (triangle), Nov 8–17, 2026.")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Make the report figures.")
    ap.add_argument("results", help="train.py results folder (metrics.json, per_attack.csv, test_scores.parquet ...)")
    ap.add_argument("-o", "--out", default="results/figures")
    ap.add_argument("--features", default=None, help="features.py folder (for the signal-strength figure)")
    ap.add_argument("--positions", default=None, help="adsbx_loader.py folder (for the coverage map)")
    ap.add_argument("--paper", action="store_true",
                    help="IEEE column-width versions (default output folder results/figures_paper)")
    a = ap.parse_args(argv)
    if a.paper:
        paper_mode()
        if a.out == "results/figures":
            a.out = "results/figures_paper"
    res = Path(a.results)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((res / "metrics.json").read_text())
    pa = pd.read_csv(res / "per_attack.csv")
    print("Reading test scores ...")
    scores = pd.read_parquet(res / "test_scores.parquet")
    fig_caught(pa, out)
    fig_ablation(metrics, out)
    fig_tradeoff(scores, metrics, out)
    if (res / "feature_importance_rf.csv").exists():
        fig_importance(pd.read_csv(res / "feature_importance_rf.csv", index_col=0)["importance"], out)
    fig_roc(scores, metrics, out)
    fig_delay(scores, metrics, out)
    fig_examples(scores, out)
    if a.features:
        fig_rssi(a.features, out)
    if a.positions:
        fig_coverage(a.positions, out)
    print("Done ->", out)


if __name__ == "__main__":
    main()
