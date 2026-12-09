#!/usr/bin/env python3
"""
demo.py - Step 5: build the replay demo (one self-contained HTML page).

Replays a window of real test-set traffic with the simulated attacks and shows the
detector's alarms as they fired. Only test flights are used (never seen in training
or alarm-rule tuning). The page needs no internet connection.

Input:   results/<name>/test_scores.parquet  per-message scores and alarms (from train.py)
         results/<name>/metrics.json         alarm rule and test results per model
         data/labeled/<name>/positions_labeled.parquet, attacks.csv  (callsigns, attack details)
Output:  results/demo/replay_<local date-time>.html        the demo page
         results/demo/replay_<local date-time>_notes.md    timeline of the guided stops

Main functions
  load_scores()      read test-set scores; split ID-hijack tracks into real and fake
  rank_windows()     score candidate 15-min windows (attack types covered, no false alarms)
  guided_stops()     choose the guided-mode pauses and write their captions
  build_scenario()   assemble tracks, alarms, truth and stops into the page's JSON data
  write_notes()      write the presenter notes file
  render_html()      fill the HTML/CSS/JavaScript template (PAGE) with that data

Display: radar-scope style. Each target has history dots, a 1-min trend line and a
data block (callsign, altitude in hundreds of ft, ground speed in kt). Cyan = no alarm,
red = alarm active (the model's alarm rule fired for that address within the last 60 s).
Alarms in one area (flood) or on one address seen in two places (ID hijack) are grouped.

Keys: Space play/pause/continue, G guided mode, R reveal truth, L all data blocks,
V trend-line length, M online map tiles, F full screen, Left/Right -/+30 s,
1/2/3 model, Home restart, S results.

Usage
  python src/demo.py results/local_nov08-17                      # picks the best window
  python src/demo.py results/local_nov08-17 --list               # list candidate windows
  python src/demo.py results/local_nov08-17 --start "2026-11-09 14:35" --minutes 15
      (--start is local time in --tz, default America/New_York)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from receiver_location import RECEIVER  # noqa: E402  (same folder)

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "demo_assets"
PRE_ROLL_S = 120.0   # data loaded before the window so aircraft are on screen (with history) at 0:00
MODEL_NAMES = {"gb": "Gradient boosting", "rf": "Random Forest", "iso": "Isolation Forest (unsupervised)"}
TYPE_LABELS = {"ghost": "Ghost aircraft", "flood": "Flood of ghosts", "icao_dup": "ID hijack (duplicate ICAO)",
               "position_offset": "Position drift", "alt_vel": "Altitude / speed tampering"}
VICTIM_ATTACKS = ("alt_vel", "position_offset", "icao_dup")
PLACES = [("Daytona Beach", 29.21, -81.02), ("Orlando", 28.538, -81.379), ("Jacksonville", 30.332, -81.656),
          ("Gainesville", 29.652, -82.325), ("Ocala", 29.187, -82.140), ("Melbourne", 28.084, -80.608), ("Cape Canaveral", 28.392, -80.604),
          ("Tampa", 27.951, -82.457), ("Lakeland", 28.040, -81.950), ("Leesburg", 28.811, -81.878),
          ("Tallahassee", 30.438, -84.281), ("Savannah", 32.081, -81.091), ("Vero Beach", 27.639, -80.398)]
STYLE_LABELS = {"replay": "replayed real flight", "synthetic": "generated path", "alt_step": "altitude jump",
                "alt_ramp": "slow altitude change", "gs_scale": "speed scaled", "vrate": "fake climb/descent rate"}


def pretty_rule(rule: str) -> str:
    return rule.replace(" of ", " of the last ").replace(" @ ", " messages scoring >= ") if rule else "-"


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------

def load_scores(results_dir: Path):
    path = results_dir / "test_scores.parquet"
    if not path.exists():
        raise SystemExit(f"{path} not found - run train.py first")
    s = pd.read_parquet(path)
    for c in ["flight_id", "icao", "attack_type"]:
        s[c] = s[c].astype(str)
    s["ts"] = s["ts"].astype(float)
    s["label"] = s["label"].astype(int)
    s["attack_id"] = s["attack_id"].astype(int)
    models = [m for m in ("gb", "rf", "iso") if f"alarm_{m}" in s and f"score_{m}" in s]
    if not models:
        raise SystemExit("test_scores.parquet has no alarm_* columns - rerun the current train.py")
    # Display track: one per flight_id, except that the fake half of an ICAO hijack gets its
    # own track (it shares the real aircraft's flight_id and ICAO address).
    dup = (s["label"] == 1) & (s["attack_type"] == "icao_dup")
    s["track"] = s["flight_id"]
    s.loc[dup, "track"] = s.loc[dup, "flight_id"] + "#dup" + s.loc[dup, "attack_id"].astype(str)
    s = s.sort_values(["track", "ts"], kind="mergesort").reset_index(drop=True)
    return s, models


def global_info(s: pd.DataFrame, models):
    """Per-track first alarm, per-attack start/end/first alarm, victims - over the whole test set."""
    lab = s["label"] == 1
    victims = set(s.loc[lab & s["attack_type"].isin(VICTIM_ATTACKS), "flight_id"])
    track_fa = {m: s.loc[s[f"alarm_{m}"] == 1].groupby("track")["ts"].min() for m in models}
    att = s.loc[lab].groupby("attack_id").agg(type=("attack_type", "first"), t_start=("ts", "min"),
                                              t_end=("ts", "max"), n=("ts", "size"))
    for m in models:
        att[f"fa_{m}"] = s.loc[lab & (s[f"alarm_{m}"] == 1)].groupby("attack_id")["ts"].min()
    spoof_start = s.loc[lab].groupby("track")["ts"].min()      # first spoofed message per track
    # an ICAO-hijack victim's "attack start" is when its duplicate appeared
    dup = s.loc[lab & (s["attack_type"] == "icao_dup")]
    victim_start = dup.groupby("flight_id")["ts"].min()
    has_fake = s.loc[lab].groupby("track").size()
    clean_tracks = set(s["track"].unique()) - set(has_fake.index)
    clean_tracks = {t for t in clean_tracks if t.split("#")[0] not in victims}
    return {"victims": victims, "track_fa": track_fa, "attacks": att, "clean_tracks": clean_tracks,
            "spoof_start": spoof_start, "victim_start": victim_start}


def load_attack_details(labeled_dir: Path) -> dict:
    path = labeled_dir / "attacks.csv"
    if not path.exists():
        return {}
    a = pd.read_csv(path)
    out = {}
    for r in a.itertuples(index=False):
        try:
            params = json.loads(r.params) if isinstance(r.params, str) else {}
        except ValueError:
            params = {}
        out[int(r.attack_id)] = {"style": str(r.style), "params": params}
    return out


def load_callsigns(labeled_dir: Path, w0: float, w1: float) -> pd.DataFrame | None:
    path = labeled_dir / "positions_labeled.parquet"
    if not path.exists():
        return None
    c = pd.read_parquet(path, columns=["icao", "ts", "callsign"],
                        filters=[("ts", ">=", w0 - 1.0), ("ts", "<=", w1 + 1.0)])
    c["icao"] = c["icao"].astype(str)
    c["callsign"] = c["callsign"].astype(object)
    return c.drop_duplicates(["icao", "ts"])


def finite(v):
    """None for missing / NaN / inf (keeps the page's JSON valid)."""
    try:
        return v if v is not None and math.isfinite(float(v)) else None
    except (TypeError, ValueError):
        return None


def load_metrics(results_dir: Path) -> dict:
    path = results_dir / "metrics.json"
    if not path.exists():
        return {}
    m = json.loads(path.read_text())
    return {r["model"]: r for r in m.get("results", []) if r.get("features") == "all"}


# --------------------------------------------------------------------------------------
# Choosing the replay window
# --------------------------------------------------------------------------------------

def rank_windows(s, info, minutes, model, step_s=60.0):
    """Score every window: attack types fully inside it (most important), number of attacks,
    traffic, and no false alarm on a clean flight anywhere near it."""
    W = minutes * 60.0
    att = info["attacks"]
    codes, _ = pd.factorize(att["type"])
    a0, a1 = att["t_start"].to_numpy(), att["t_end"].to_numpy()
    afa = att[f"fa_{model}"].to_numpy()
    gen_ts = np.sort(s.loc[s["label"] == 0, "ts"].to_numpy())
    clean = s["track"].isin(info["clean_tracks"]).to_numpy()
    fa_ts = np.sort(s.loc[clean & (s[f"alarm_{model}"] == 1).to_numpy(), "ts"].to_numpy())
    starts = np.arange(s["ts"].min(), s["ts"].max() - W, step_s)
    rows = []
    for w0 in starts:
        w1 = w0 + W
        inside = (a0 >= w0 + 30) & (a1 <= w1 - 30)
        n_in = int(inside.sum())
        if n_in == 0:
            continue
        n_types = int(np.unique(codes[inside]).size)
        caught = int((inside & (afa <= w1)).sum())
        traffic = int(np.searchsorted(gen_ts, w1) - np.searchsorted(gen_ts, w0))
        fa = int(np.searchsorted(fa_ts, w1) - np.searchsorted(fa_ts, w0 - PRE_ROLL_S))
        busy = int(((a0 < w0) & (a1 > w0 - PRE_ROLL_S)).sum())   # attacks already under way at the start
        score = n_types * 1000 + min(n_in, 30) * 10 + min(traffic, 20000) / 200 - fa * 5000 - busy * 40
        rows.append((w0, n_types, n_in, caught, traffic, fa, busy, score))
    r = pd.DataFrame(rows, columns=["w0", "attack_types", "attacks_inside", "caught_inside",
                                    "genuine_msgs", "clean_false_alarms", "under_way_at_start", "score"])
    return r.sort_values("score", ascending=False).reset_index(drop=True)


def pick_distinct(ranked: pd.DataFrame, k: int, min_gap_s: float) -> pd.DataFrame:
    chosen = []
    for r in ranked.itertuples(index=False):
        if all(abs(r.w0 - c.w0) >= min_gap_s for c in chosen):
            chosen.append(r)
        if len(chosen) == k:
            break
    return pd.DataFrame(chosen)


def local(ts: float, tz: str) -> pd.Timestamp:
    return pd.Timestamp(ts, unit="s", tz="UTC").tz_convert(tz)


# --------------------------------------------------------------------------------------
# Building the scenario
# --------------------------------------------------------------------------------------

def describe(kind, cs, icao, atk, details):
    """Truth text shown after 'Reveal truth'."""
    d = details.get(atk, {}) if atk is not None else {}
    p = d.get("params", {})
    if kind == "genuine":
        return "Real aircraft"
    if kind == "hijack_victim":
        return f"Real aircraft - a fake track copied its ID ({icao.upper()})"
    if kind == "icao_dup":
        dist = f" {p['start_dist_nm']:.0f} nm away" if "start_dist_nm" in p else ""
        return f"FAKE - second track using {cs}'s ID {icao.upper()}{dist} (identity hijack)"
    if kind == "ghost":
        if d.get("style") == "replay":
            return "FAKE - ghost aircraft (a real flight's path replayed somewhere else)"
        return "FAKE - ghost aircraft (generated path)"
    if kind == "flood":
        n = p.get("n_ghosts")
        return f"FAKE - one of {n} flood ghosts" if n else "FAKE - flood ghost"
    if kind == "position_offset":
        x = p.get("final_offset_nm")
        return (f"Real aircraft - reported position spoofed, drifting up to {x:.1f} nm off its true path"
                if x is not None else "Real aircraft - reported position spoofed")
    if kind == "alt_vel":
        st = d.get("style")
        if st == "alt_step":
            what = f"altitude jumped {p.get('offset_ft', 0):+,} ft"
        elif st == "alt_ramp":
            what = f"altitude slowly pushed {p.get('offset_ft', 0):+,} ft"
        elif st == "gs_scale":
            what = f"ground speed multiplied by {p.get('scale', 0):.2f}"
        elif st == "vrate":
            what = f"fake climb/descent rate {p.get('added_fpm', 0):+,} ft/min"
        else:
            what = "altitude/speed altered"
        return f"Real aircraft - {what} (spoofed)"
    return kind


def attack_phrase(kind, details, atk):
    """What the attack does, in plain words (for captions)."""
    d = details.get(atk, {}) if atk is not None else {}
    p, st = d.get("params", {}), d.get("style")
    if kind == "alt_vel":
        if st == "alt_step":
            return f"its reported altitude suddenly jumped {p.get('offset_ft', 0):+,} ft"
        if st == "alt_ramp":
            return f"its reported altitude is slowly being pushed {p.get('offset_ft', 0):+,} ft"
        if st == "gs_scale":
            return f"its reported ground speed was secretly multiplied by {p.get('scale', 0):.2f}"
        if st == "vrate":
            return f"a fake climb/descent rate of {p.get('added_fpm', 0):+,} ft/min was added to its messages"
        return "its reported altitude or speed was altered"
    if kind == "position_offset":
        x = p.get("final_offset_nm")
        far = f" (up to {x:.1f} nm)" if x is not None else ""
        return f"its reported position is slowly being pulled off its real path{far}"
    if kind == "ghost":
        return "this aircraft does not exist - a transmitter is inventing it"
    if kind == "flood":
        return "dozens of aircraft that do not exist appeared at once"
    if kind == "icao_dup":
        return "a second transmitter is copying a real aircraft's ID"
    return kind


def pos_at(tr, t):
    """Position of a display track at replay time t (last message at or before t)."""
    k = max(0, int(np.searchsorted(np.asarray(tr["t"]), t, side="right")) - 1)
    return tr["la"][k], tr["lo"][k]


def dist_nm(p, q):
    return float(np.hypot((p[0] - q[0]) * 60, (p[1] - q[1]) * 60 * np.cos(np.radians(p[0]))))


def rule_words(rule: str) -> str:
    parts = rule.split(" ") if rule else []
    if len(parts) >= 3 and parts[1] == "of":
        return f"{parts[0]} of its last {parts[2]} messages to look suspicious"
    return "several suspicious messages in a row"


def guided_stops(data: dict, model: str) -> list:
    """Key moments for guided mode: when to pause, what to say, which aircraft to circle."""
    W, tracks = data["meta"]["duration"], data["tracks"]
    rule = data["summary"][model]["rule"]
    att = [a for a in data["attacks"] if a["n_in"] >= 5]
    fa = lambda a: a["fa"][model]
    caught = [a for a in att if fa(a) is not None and 0 <= fa(a) <= W - 5]
    stops = []

    first = sorted((a for a in caught if a["t0"] >= -30 and a["type"] not in ("flood", "icao_dup")), key=fa)
    if first:
        a = first[0]
        stops.append({"t": fa(a) + 3, "title": f"First alarm: {a['cs']}",
                      "text": f"{a['phrase'][0].upper() + a['phrase'][1:]}. An alarm needs {rule_words(rule)}, "
                              f"so one odd message can't set it off. Flagged {fa(a) - a['t0']:.0f} s after the attack began.",
                      "focus": a["tracks"], "label": a["tracks"][:1]})

    for a in caught:
        if a["type"] != "icao_dup":
            continue
        fake = tracks[a["tracks"][0]]
        real = [t for t in tracks if t["kind"] == "hijack_victim" and t["icao"] == fake["icao"]]
        sep = f" {dist_nm(pos_at(fake, fa(a)), pos_at(real[0], fa(a))):.0f} nm away" if real else ""
        ids = a["tracks"] + [t["id"] for t in real[:1]]
        stops.append({"t": fa(a) + 3, "title": f"ID hijack: {a['cs']}",
                      "text": f"A second transmitter is broadcasting {a['cs']}'s ID ({fake['icao']}){sep}. "
                              f"One aircraft can't be in two places at once, so both tracks are flagged - "
                              f"{fa(a) - a['t0']:.0f} s after the copy appeared.",
                      "focus": ids, "label": ids})
        break

    for a in caught:
        if a["type"] != "flood" or a["t0"] < 0:
            continue
        ft = [tracks[i] for i in a["tracks"]]
        n = len(ft)
        alarms = sorted(t["fv"][model] for t in ft if t["fv"][model] is not None and t["fv"][model] <= W)
        if not alarms:
            continue
        t_stop = min(alarms[max(0, int(np.ceil(0.8 * len(alarms))) - 1)], a["t0"] + 120)
        t_stop = max(t_stop, alarms[0] + 5)
        k = sum(x <= t_stop for x in alarms)
        appear = [t["t"][0] for t in ft]
        spread = max(appear) - min(appear)
        within = f"within {spread:.0f} s" if spread >= 5 else "at the same moment"
        stops.append({"t": t_stop, "title": f"Flood: {n} fake aircraft",
                      "text": f"{n} aircraft that don't exist appeared {within} (circled). {k} are already flagged; "
                              f"their alarms are grouped into one log entry instead of {k}.",
                      "focus": a["tracks"], "label": a["tracks"][:1]})
        break

    slow = [a for a in caught if a["t0"] >= 0 and fa(a) - a["t0"] >= 90 and a["type"] in ("position_offset", "alt_vel")]
    if slow:
        a = max(slow, key=lambda a: fa(a) - a["t0"])
        delay = fa(a) - a["t0"]
        stops.append({"t": a["t0"] + min(60.0, delay / 2), "title": f"Slow attack: {a['cs']} (not flagged yet)",
                      "text": f"{a['phrase'][0].upper() + a['phrase'][1:]}. Gradual changes look almost like normal "
                              "flying, which makes this the hardest attack to catch.",
                      "focus": a["tracks"], "label": a["tracks"][:1]})
        stops.append({"t": fa(a) + 3, "title": f"{a['cs']} flagged",
                      "text": f"Caught {delay:.0f} s after the attack began. Slow attacks are detected, "
                              "just later than sudden ones.",
                      "focus": a["tracks"], "label": a["tracks"][:1]})

    out = []
    for st in sorted(stops, key=lambda x: x["t"]):
        if 0 < st["t"] < W and all(abs(st["t"] - o["t"]) >= 20 for o in out):
            st["t"] = round(st["t"], 1)
            out.append(st)
    return out


def build_scenario(s, info, models, w0, minutes, labeled_dir, tz, metrics, default_model, speed, map_mode="offline"):
    W = minutes * 60.0
    w1 = w0 + W
    win = s[(s["ts"] >= w0 - PRE_ROLL_S) & (s["ts"] <= w1)].copy()
    in_win = win["ts"] >= w0
    sizes = win.loc[in_win].groupby("track").size()
    win = win[win["track"].isin(sizes[sizes >= 3].index)]
    if win.empty:
        raise SystemExit("no test traffic in that window")

    calls = load_callsigns(labeled_dir, w0 - PRE_ROLL_S, w1)
    if calls is not None:
        win = win.merge(calls, on=["icao", "ts"], how="left")
    else:
        win["callsign"] = None
    details = load_attack_details(labeled_dir)
    att = info["attacks"]

    tracks = []
    for key, g in win.groupby("track", sort=False):
        g = g.sort_values("ts")
        icao = g["icao"].iat[0]
        cs_vals = g["callsign"].dropna().astype(str).str.strip()
        cs_vals = cs_vals[cs_vals != ""]
        cs = cs_vals.mode().iat[0] if len(cs_vals) else icao.upper()
        fakes = g.loc[g["label"] == 1]
        if len(fakes):
            kind = fakes["attack_type"].mode().iat[0]
            atk_ids = sorted(int(a) for a in fakes["attack_id"].unique())
        elif key.split("#")[0] in info["victims"]:
            kind, atk_ids = "hijack_victim", []
        else:
            kind, atk_ids = "genuine", []
        fa = {}
        for m in models:
            v = info["track_fa"][m].get(key)
            fa[m] = None if v is None or pd.isna(v) else round(float(v) - w0, 1)
        ss = info["spoof_start"].get(key)
        if (ss is None or pd.isna(ss)) and kind == "hijack_victim":
            ss = info["victim_start"].get(key.split("#")[0])
        ss = None if ss is None or pd.isna(ss) else round(float(ss) - w0, 1)
        alt = g["meta_alt_baro_ft"].to_numpy(float) if "meta_alt_baro_ft" in g else np.full(len(g), np.nan)
        rel = g["ts"].to_numpy() - w0
        fv = {}
        for m in models:
            hit = g[f"alarm_{m}"].to_numpy() == 1
            fv[m] = round(float(rel[hit].min()), 1) if hit.any() else None
        tr = {
            "id": len(tracks), "key": key, "cs": cs, "icao": icao.upper(), "kind": kind, "atk": atk_ids,
            "fa": fa, "fv": fv, "ss": ss,
            "al": {m: "".join("1" if x == 1 else "0" for x in g[f"alarm_{m}"].to_numpy()) for m in models},
            "t": np.round(g["ts"].to_numpy() - w0, 1).tolist(),
            "la": np.round(g["lat"].to_numpy(float), 5).tolist(),
            "lo": np.round(g["lon"].to_numpy(float), 5).tolist(),
            "alt": [None if np.isnan(v) else int(round(v)) for v in alt],
            "lab": g["label"].astype(int).tolist(),
            "sc": {m: np.round(g[f"score_{m}"].to_numpy(float), 3).tolist() for m in models},
        }
        tracks.append(tr)

    # truth texts (an ICAO hijack mentions the real aircraft's callsign)
    for tr in tracks:
        atk = tr["atk"][0] if tr["atk"] else None
        tr["truth"] = describe(tr["kind"], tr["cs"], tr["icao"], atk, details)

    attacks = []
    for aid in sorted({a for tr in tracks for a in tr["atk"]}):
        r = att.loc[aid]
        a_tracks = [tr["id"] for tr in tracks if aid in tr["atk"]]
        n_in = int(((win["attack_id"] == aid) & (win["label"] == 1) & (win["ts"] >= w0)).sum())
        fa = {m: (None if pd.isna(r[f"fa_{m}"]) else round(float(r[f"fa_{m}"]) - w0, 1)) for m in models}
        attacks.append({
            "id": int(aid), "type": r["type"], "label": TYPE_LABELS.get(r["type"], r["type"]),
            "tracks": a_tracks, "cs": tracks[a_tracks[0]]["cs"] if a_tracks else "",
            "t0": round(float(r["t_start"]) - w0, 1), "t1": round(float(r["t_end"]) - w0, 1),
            "n_in": n_in, "fa": fa, "style": details.get(int(aid), {}).get("style", ""),
            "phrase": attack_phrase(r["type"], details, int(aid)),
        })

    summary = {}
    for m in models:
        shown = [a for a in attacks if a["n_in"] >= 5]
        caught = [a for a in shown if a["fa"][m] is not None and a["fa"][m] <= W]
        delays = [a["fa"][m] - a["t0"] for a in caught]
        by_type = {}
        for a in shown:
            c = by_type.setdefault(a["label"], [0, 0])
            c[1] += 1
            c[0] += int(a in caught)
        clean = [t for t in tracks if t["kind"] == "genuine" and sum(x >= 0 for x in t["t"]) >= 5]
        false_alarms = [t for t in clean if t["fv"][m] is not None and t["fv"][m] <= W]
        mt = metrics.get(m, {})
        summary[m] = {
            "attacks": len(shown), "caught": len(caught),
            "median_delay": round(float(np.median(delays)), 0) if delays else None,
            "by_type": by_type,
            "missed": [{"label": a["label"], "cs": a["cs"]} for a in shown if a not in caught],
            "clean": len(clean), "false_alarms": len(false_alarms),
            "false_alarm_cs": [t["cs"] for t in false_alarms],
            "victims": sum(t["kind"] in ("hijack_victim", "position_offset", "alt_vel") for t in tracks),
            "rule": mt.get("alarm_rule", ""),
            "test_caught": finite(mt.get("attacks_caught")), "test_fa": finite(mt.get("clean_flight_fa")),
            "test_delay": finite(mt.get("median_delay_s")),
        }

    coast = json.loads((ASSETS / "coast_fl.json").read_text()) if (ASSETS / "coast_fl.json").exists() else []
    t_loc0, t_loc1 = local(w0, tz), local(w1, tz)
    n_real = sum(t["kind"] in ("genuine", "hijack_victim", "position_offset", "alt_vel") for t in tracks)
    # starting view: the area holding 90% of the replayed messages (zoomed in on the action;
    # guided stops pan out if an aircraft they talk about is outside it)
    d_all = np.concatenate([np.hypot((np.asarray(t["la"]) - RECEIVER[0]) * 60,
                                     (np.asarray(t["lo"]) - RECEIVER[1]) * 60 * np.cos(np.radians(RECEIVER[0])))
                            for t in tracks])
    R = float(np.clip(np.percentile(d_all, 90) + 5, 35, 160))
    dla, dlo = R / 60, R / (60 * np.cos(np.radians(RECEIVER[0])))
    view = [[RECEIVER[0] - dla, RECEIVER[1] - dlo], [RECEIVER[0] + dla, RECEIVER[1] + dlo]]
    already = sum(1 for a in attacks if a["t0"] < 0 and a["n_in"] >= 5)
    intro = [f"Real air traffic recorded by the project's receiver in Daytona Beach, FL on {t_loc0:%a %b} {t_loc0.day}, "
             f"{t_loc0:%-I:%M} to {t_loc1:%-I:%M %p}, replayed at {speed}× speed.",
             "Simulated spoofing attacks are mixed in: fake aircraft, a flood of ghosts, a stolen ID, and tampered "
             "position, altitude or speed. The detector is not told which aircraft are fake.",
             "Every flight shown is from the test set: the model never saw it during training."]
    if already:
        intro.append(f"{already} attacks started before this clip begins, so a few aircraft are already red at the start.")
    meta = {
        "view": view, "intro": intro,
        "t0": w0, "duration": W, "tz": tz, "receiver": list(RECEIVER),
        "models": {m: {"name": MODEL_NAMES[m], "rule": summary[m]["rule"]} for m in models},
        "default_model": default_model if default_model in models else models[0],
        "speed": speed, "coast": coast, "places": PLACES, "map": map_mode,
        "subtitle": (f"Daytona Beach receiver · {t_loc0:%a %b} {t_loc0.day}, {t_loc0:%Y}, "
                     f"{t_loc0:%-I:%M}–{t_loc1:%-I:%M %p %Z} · {n_real} real aircraft + {len(attacks)} simulated attacks"
                     " · test flights only"),
    }
    data = {"meta": meta, "tracks": tracks, "attacks": attacks, "summary": summary}
    data["stops"] = {m: guided_stops(data, m) for m in models}
    return data


# --------------------------------------------------------------------------------------
# Presenter notes (timeline of the guided stops)
# --------------------------------------------------------------------------------------

def write_notes(data: dict, path: Path, model: str, tz: str):
    M, W = data["meta"], data["meta"]["duration"]
    t0 = M["t0"]
    clock = lambda t: f"{local(t0 + t, tz):%-I:%M:%S %p}"
    mm = lambda t: f"{'-' if t < 0 else ''}{int(abs(t) // 60)}:{int(abs(t) % 60):02d}"
    tracks = data["tracks"]
    S = data["summary"][model]
    lines = [f"# Demo notes: {M['subtitle']}", "",
             f"Detector shown first: {MODEL_NAMES[model]}. Alarm rule: {pretty_rule(S['rule'])}.",
             f"In this replay: {S['caught']} of {S['attacks']} attacks flagged, median {S['median_delay']} s to alarm, "
             f"{S['false_alarms']} of {S['clean']} clean aircraft falsely alarmed.",
             "", "Replay time = position on the timeline (0:00 - 15:00). At 20x speed one replay minute lasts 3 s.", "",
             "## Attack timeline (ground truth - presenter only, until 'Reveal truth')", "",
             "| Replay time | Clock | Attack | Aircraft | Alarm | Delay |", "|---|---|---|---|---|---|"]
    for a in sorted(data["attacks"], key=lambda a: a["t0"]):
        if a["n_in"] < 5:
            continue
        cs = sorted({tracks[i]["cs"] for i in a["tracks"]})
        who = ", ".join(cs[:3]) + (f" +{len(cs) - 3} more" if len(cs) > 3 else "")
        fa = a["fa"][model]
        if fa is None or fa > W:
            alarm, delay = "**not flagged**", "-"
        else:
            alarm, delay = f"{mm(fa)} ({clock(fa)})", f"{fa - a['t0']:.0f} s"
        style = (f" ({STYLE_LABELS.get(a['style'], a['style'])})"
                 if a.get("style") and a["type"] in ("ghost", "alt_vel") else "")
        when = mm(a["t0"]) + (" (before start)" if a["t0"] < 0 else "")
        lines.append(f"| {when} | {clock(a['t0'])} | {a['label']}{style} | {who} | {alarm} | {delay} |")
    lines += ["", "Negative replay times: the attack was already under way when the replay starts "
              "(the page loads 2 minutes of lead-in so aircraft have history at 0:00).",
              "", "## Guided mode stops (the replay pauses by itself; Space continues)", ""]
    for st in data["stops"][model]:
        lines.append(f"- {mm(st['t'])} - **{st['title']}**: {st['text']}")
    lines += ["", "## Extra talking points", ""]
    lines += [f"- At the start: the intro card explains the view; a few aircraft are red because their attacks began before the clip.",
              "- Banners on the map announce each alarm as it fires - you can talk over them without pausing."]
    lines += ["- End (or press S): results card. Then press R (Reveal truth) and replay a section to show "
              "which alarms were right, and the attack that was missed (yellow label, no red dot).",
              "- Press 3 to switch to the Isolation Forest: it only catches the ID hijacks - the 'physically impossible' attack.",
              "- Press G to turn guided mode off if you would rather pause by hand (Space).",
              "", "Keys: Space play/pause/continue, G guided on/off, R reveal, L all data blocks, V trend lines, M map offline/online, "
              "F full screen, Left/Right 30 s, 1/2/3 model, Home restart, S results"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------------------

def render_html(data: dict, title: str) -> str:
    css = (ASSETS / "leaflet.css").read_text()
    js = (ASSETS / "leaflet.js").read_text()
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    return (PAGE.replace("__TITLE__", title)
                .replace("__LEAFLET_CSS__", css)
                .replace("__LEAFLET_JS__", js.replace("</script", "<\\/script"))
                .replace("__DATA__", payload))


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>__LEAFLET_CSS__</style>
<style>
:root { --bg:#04070d; --panel:#111a2e; --panel2:#0f172a; --line:#26375a; --text:#eef3fa; --muted:#a3b4cc;
        --trust:#7dd3fc; --alarm:#ff4d6d; --truth:#facc15; --ok:#4ade80; --focus:#ffffff; }
* { box-sizing: border-box; }
html, body { margin:0; height:100%; background:var(--bg); color:var(--text);
  font:15px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
#app { display:grid; grid-template-columns:minmax(0, 1fr) 350px; grid-template-rows:auto minmax(0, 1fr) auto; height:100vh; }
header { grid-column:1 / 3; padding:9px 16px; border-bottom:1px solid var(--line); background:var(--panel2);
  display:flex; align-items:baseline; gap:14px; flex-wrap:wrap; }
header .title { font-size:20px; font-weight:750; letter-spacing:.2px; }
header .sub { color:var(--muted); font-size:14px; }
#mapwrap { grid-column:1; grid-row:2; position:relative; min-height:0; }
#map { position:absolute; inset:0; background:var(--bg); }
#side { grid-column:2; grid-row:2 / 4; background:var(--panel); border-left:1px solid var(--line);
  display:flex; flex-direction:column; min-height:0; }
#bar { grid-column:1; grid-row:3; background:var(--panel2); border-top:1px solid var(--line); padding:8px 12px;
  display:flex; align-items:center; gap:8px; min-width:0; }
button, select { background:#1b2742; color:var(--text); border:1px solid var(--line); border-radius:7px;
  padding:6px 11px; font:inherit; cursor:pointer; }
button:hover, select:hover { border-color:#4a6894; }
button.primary { background:#2563eb; border-color:#2563eb; font-weight:650; min-width:96px; }
#timeline { position:relative; flex:1; min-width:120px; height:32px; display:flex; align-items:center; }
#scrub { width:100%; accent-color:#60a5fa; position:relative; z-index:2; }
#ticks { position:absolute; left:8px; right:8px; top:0; bottom:0; pointer-events:none; }
#ticks i { position:absolute; top:2px; width:2px; height:8px; border-radius:1px; }
#ticks i.al { background:var(--alarm); }
#ticks i.at { background:var(--truth); top:auto; bottom:2px; }
#ticks i.st { background:#fff; width:4px; height:4px; top:-1px; border-radius:50%; margin-left:-1px; }
#tlabel { color:var(--muted); font-variant-numeric:tabular-nums; min-width:100px; text-align:right; }
.clockbox { padding:12px 16px 8px; border-bottom:1px solid var(--line); }
#clock { font-size:34px; font-weight:750; font-variant-numeric:tabular-nums; letter-spacing:.5px; line-height:1.15; }
#clockSub { color:var(--muted); font-size:13px; }
.stats { display:grid; grid-template-columns:1fr 1fr; gap:8px; padding:10px 16px; border-bottom:1px solid var(--line); }
.stat { background:var(--panel2); border:1px solid var(--line); border-radius:9px; padding:7px 10px; }
.stat .v { font-size:26px; font-weight:750; font-variant-numeric:tabular-nums; line-height:1.2; }
.stat .k { color:var(--muted); font-size:13px; }
.stat.alarm .v { color:var(--alarm); }
.stat.truth { border-color:#6b5713; }
.stat.truth .v { color:var(--truth); }
.truthonly { display:none; }
body.reveal .truthonly { display:block; }
.ctl { padding:10px 16px; border-bottom:1px solid var(--line); display:grid; grid-template-columns:auto 1fr; gap:8px 10px; align-items:center; }
.ctl label { color:var(--muted); font-size:13px; }
.toggles { display:flex; gap:6px; flex-wrap:wrap; grid-column:1 / 3; }
.toggles button { padding:5px 9px; font-size:14px; }
.toggles button.on { background:#3a2f0a; border-color:var(--truth); color:var(--truth); }
#bGuided.on, #bVec.on { background:#10284a; border-color:#60a5fa; color:#bfdbfe; }
#rule { grid-column:1 / 3; color:var(--muted); font-size:13px; margin-top:-2px; }
.loghead { padding:9px 16px 4px; color:var(--muted); font-size:13px; text-transform:uppercase; letter-spacing:.8px;
  display:flex; justify-content:space-between; }
#log { flex:1; overflow:auto; padding:0 12px 10px; min-height:0; }
.ev { border-left:4px solid var(--alarm); background:var(--panel2); border-radius:7px; padding:6px 10px; margin:6px 0;
  animation: pop .6s ease-out; }
@keyframes pop { from { background:#4a1224; } to { background:var(--panel2); } }
.ev .t { color:var(--muted); font-variant-numeric:tabular-nums; margin-right:6px; font-size:13px; }
.ev b { font-size:16px; }
.ev .icao { color:var(--muted); font-size:12px; margin-left:5px; }
.ev .why { color:var(--muted); font-size:13.5px; margin-top:2px; }
.ev .cs { color:#d5deea; font-size:13px; margin-top:2px; }
.ev.good .why { color:var(--ok); }
.ev.bad { border-left-color:#fb923c; }
.ev.bad .why { color:#fb923c; }
.empty { color:var(--muted); font-size:14px; padding:8px 4px; }
.legend { border-top:1px solid var(--line); padding:8px 16px 10px; font-size:13px; color:var(--muted);
  display:grid; grid-template-columns:auto 1fr; gap:4px 9px; align-items:center; }
.sw { width:13px; height:13px; border-radius:50%; display:inline-block; }
.sw.trust { background:var(--trust); } .sw.alarm { background:var(--alarm); }
.sw.truth { border:2px dashed var(--truth); background:transparent; }
.sw.rx { border:2px solid #fff; background:var(--bg); }
.vecsw { display:inline-flex; align-items:center; width:13px; height:13px; position:relative; }
.vecsw:before { content:""; position:absolute; left:0; top:3px; width:7px; height:7px; border-radius:50%; background:var(--trust); }
.vecsw:after { content:""; position:absolute; left:6px; top:6px; width:16px; height:1.6px; background:var(--trust); }
.leaflet-container { background:var(--bg); font:inherit; }
.leaflet-tooltip.tt { background:transparent; border:0; box-shadow:none; padding:0 0 0 2px; font-size:13.5px;
  font-weight:650; line-height:1.12; white-space:nowrap; text-shadow:0 0 3px #000, 0 0 3px #000, 0 0 2px #000;
  font-family:"SF Mono", Menlo, Consolas, "Roboto Mono", monospace; }
.tt .l2 { font-weight:500; opacity:.92; }
.tt .l3 { font-weight:500; font-size:12px; font-family:-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
.leaflet-tooltip.tt:before { display:none; }
.tt .a { color:#ffb3c1; } .tt .n { color:#cdeffd; } .tt .y { color:var(--truth); } .tt .f { color:#fff; }
.ringlbl { color:#8aa3c7; font-size:12px; white-space:nowrap; }
.place { color:#b3c3db; font-size:13px; white-space:nowrap; text-shadow:0 0 3px #000; }
.leaflet-popup-content-wrapper, .leaflet-popup-tip { background:#0f172a; color:var(--text); border:1px solid var(--line); }
.leaflet-popup-content { margin:10px 12px; font-size:14px; }
.pop b { font-size:16px; } .pop .m { color:var(--muted); } .pop .tr { margin-top:6px; color:var(--truth); }
.leaflet-control-attribution { font-size:10px; }
/* overlays on the map */
.ovl { position:absolute; z-index:1000; }
#banner { top:14px; left:50%; transform:translateX(-50%); pointer-events:none; display:none; max-width:86%;
  background:rgba(70, 10, 26, .93); border:2px solid var(--alarm); border-radius:11px; padding:9px 20px; text-align:center;
  box-shadow:0 8px 30px rgba(0,0,0,.45); }
#banner .h { font-size:21px; font-weight:800; color:#fff; white-space:nowrap; }
#banner .s { font-size:14px; color:#ffd0d9; margin-top:1px; }
#caption { left:50%; bottom:16px; transform:translateX(-50%); width:min(720px, 92%); display:none;
  background:rgba(9, 16, 32, .95); border:1px solid #3b5a8c; border-left:5px solid #60a5fa; border-radius:11px;
  padding:13px 18px 11px; box-shadow:0 10px 36px rgba(0,0,0,.5); }
#caption .h { font-size:21px; font-weight:800; }
#caption .x { font-size:16.5px; line-height:1.45; margin-top:4px; color:#dbe5f3; }
#caption .k { font-size:13px; color:var(--muted); margin-top:7px; }
#intro { left:50%; top:50%; transform:translate(-50%, -50%); width:min(660px, 90%);
  background:rgba(9, 16, 32, .96); border:1px solid #3b5a8c; border-radius:14px; padding:20px 24px 16px;
  box-shadow:0 16px 50px rgba(0,0,0,.55); }
#intro h2 { margin:0 0 10px; font-size:24px; }
#intro p { margin:0 0 9px; font-size:16px; line-height:1.45; color:#dbe5f3; }
#intro .lg { display:flex; gap:22px; margin:12px 0 8px; font-size:16px; align-items:center; }
#intro .lg span { display:inline-flex; gap:8px; align-items:center; }
#intro .go { margin-top:12px; font-size:17px; font-weight:650; }
kbd { background:#1b2742; border:1px solid var(--line); border-radius:5px; padding:1px 7px; font-size:0.85em; font-family:inherit; }
#modal { position:fixed; inset:0; background:rgba(3,7,18,.72); display:none; align-items:center; justify-content:center; z-index:2000; }
#modal.show { display:flex; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:22px 28px; width:min(700px, 92vw);
  max-height:90vh; overflow:auto; box-shadow:0 20px 60px rgba(0,0,0,.5); }
.card h2 { margin:0 0 4px; font-size:23px; } .card .m { color:var(--muted); font-size:14px; }
.big { display:grid; grid-template-columns:repeat(3, 1fr); gap:10px; margin:16px 0; }
.big > div { background:var(--panel2); border:1px solid var(--line); border-radius:10px; padding:10px 12px; }
.big .v { font-size:30px; font-weight:800; } .big .k { color:var(--muted); font-size:13px; }
.card table { width:100%; border-collapse:collapse; margin:8px 0 12px; font-size:15px; }
.card td, .card th { padding:5px 6px; border-bottom:1px solid var(--line); text-align:left; }
.card th { color:var(--muted); font-weight:500; }
.card .foot { color:var(--muted); font-size:13px; margin-top:10px; }
</style>
</head>
<body>
<div id="app">
  <header><div class="title">ADS-B spoofing detector: replay</div><div class="sub" id="sub"></div></header>
  <div id="mapwrap">
    <div id="map"></div>
    <div id="banner" class="ovl"><div class="h" id="bannerH"></div><div class="s" id="bannerS"></div></div>
    <div id="caption" class="ovl"><div class="h" id="capH"></div><div class="x" id="capX"></div>
      <div class="k" id="capK"></div></div>
    <div id="intro" class="ovl"></div>
  </div>
  <aside id="side">
    <div class="clockbox"><div id="clock">--:--:--</div><div id="clockSub"></div></div>
    <div class="stats">
      <div class="stat"><div class="v" id="sOn">0</div><div class="k">aircraft on screen</div></div>
      <div class="stat alarm"><div class="v" id="sAl">0</div><div class="k">alarmed so far</div></div>
      <div class="stat truth truthonly"><div class="v" id="sFk">0</div><div class="k">spoofed tracks on screen</div></div>
      <div class="stat truth truthonly"><div class="v" id="sMs">0</div><div class="k">spoofed, no alarm (yet)</div></div>
    </div>
    <div class="ctl">
      <label for="model">Detector</label><select id="model"></select>
      <div id="rule"></div>
      <div class="toggles">
        <button id="bGuided" title="G">Guided</button>
        <button id="bReveal" title="R">Reveal truth</button>
        <button id="bVec" title="V">Trend: 1 min</button>
        <button id="bLabels" title="L">Data blocks</button>
        <button id="bMap" title="M">Map</button>
      </div>
    </div>
    <div class="loghead"><span>Alarm log</span><span id="logCount"></span></div>
    <div id="log"><div class="empty">No alarms yet.</div></div>
    <div class="legend">
      <span class="sw trust"></span><span>trusted by the detector</span>
      <span class="vecsw"></span><span>&nbsp;&nbsp;&nbsp;&nbsp;trend line = position in <span id="lgVec">1 min</span> · dots = history</span>
      <span class="sw alarm"></span><span>alarm active (clears 60 s after it stops)</span>
      <span class="sw truth"></span><span>actually spoofed (after “Reveal truth”)</span>
      <span class="sw rx"></span><span>receiver · rings 25 / 50 / 100 / 150 nm</span>
    </div>
  </aside>
  <div id="bar">
    <button class="primary" id="bPlay" title="Space">▶ Play</button>
    <button id="bBack" title="Left arrow">−30 s</button>
    <button id="bFwd" title="Right arrow">+30 s</button>
    <button id="bRestart" title="Home">⟲</button>
    <select id="speed" title="Replay speed"></select>
    <div id="timeline"><div id="ticks"></div><input type="range" id="scrub" min="0" max="900" step="1" value="0"></div>
    <span id="tlabel">0:00 / 15:00</span>
    <button id="bResults" title="S">Results</button>
    <button id="bFull" title="F (full screen)">⛶</button>
  </div>
</div>
<div id="modal"><div class="card" id="card"></div></div>
<script>__LEAFLET_JS__</script>
<script>const DATA = __DATA__;</script>
<script>
(function () {
  "use strict";
  const D = DATA, M = D.meta, W = M.duration;
  const HOLD = 30, GAP = 60, LABEL_S = 45, GROUP_S = 60, GROUP_NM = 30, ALARM_HOLD = 60, PRE = 120;
  const BANNER_MS = 4500, FADE_MS = 600, PULSE_MS = 1500, PULSES = 2;
  const HIST_DT = 10, HIST_N = 5, VWIN = 20, VEC_STEPS = [0, 1, 2, 4];   // history every 10 s; speed over ~20 s
  const COL = { trust: "#7dd3fc", alarm: "#ff4d6d", truth: "#facc15", focus: "#ffffff" };
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const fmtClock = (t) => new Date((M.t0 + t) * 1000).toLocaleTimeString("en-US",
    { timeZone: M.tz, hour: "numeric", minute: "2-digit", second: "2-digit" });
  const zone = new Date(M.t0 * 1000).toLocaleTimeString("en-US", { timeZone: M.tz, timeZoneName: "short" }).split(" ").pop();
  const prettyRule = (r) => (r ? r.replace(" of ", " of the last ").replace(" @ ", " messages scoring ≥ ") : "");
  const ruleShort = (r) => { const m = /^(\d+) of (\d+)/.exec(r || ""); return m ? m[1] + " of its last " + m[2] + " messages looked suspicious" : "alarm rule fired"; };
  const mmss = (t) => { t = Math.max(0, Math.round(t)); return Math.floor(t / 60) + ":" + String(t % 60).padStart(2, "0"); };

  let model = M.default_model, reveal = false, labelsAll = false, playing = false, guided = true, vecMin = 1;
  let speed = M.speed, now = 0, shownResults = false;
  // "wall" = presentation clock in ms (drives banners, pulses and video holds; advanced by tick())
  let wall = 0, manual = false, autoHold = 0, lastFrame = null;
  let caption = null, captionAt = 0, banner = null, introOn = true;
  const pulses = [], focusMarks = [];
  let focusLabel = new Set();

  // ---- static UI ------------------------------------------------------------------------
  $("sub").textContent = M.subtitle;
  for (const m of Object.keys(M.models)) {
    const o = document.createElement("option"); o.value = m; o.textContent = M.models[m].name; $("model").appendChild(o);
  }
  $("model").value = model;
  for (const v of [5, 10, 20, 40, 60]) {
    const o = document.createElement("option"); o.value = v; o.textContent = v + "× speed"; $("speed").appendChild(o);
  }
  $("speed").value = String(speed);
  $("scrub").max = String(W);
  $("intro").innerHTML = "<h2>Detecting spoofed ADS-B messages</h2>" + (M.intro || []).map((p) => "<p>" + esc(p) + "</p>").join("") +
    '<div class="lg"><span><i class="sw trust"></i> trusted by the detector</span><span><i class="sw alarm"></i> alarm raised</span>' +
    '<span><i class="vecsw"></i>&nbsp;&nbsp;&nbsp; trend line: where it will be in 1 min</span></div>' +
    '<div class="go">Press <kbd>Space</kbd> to start' + '<span id="introGuided">. The replay pauses by itself at the key moments.</span></div>';

  // ---- map ------------------------------------------------------------------------------
  const map = L.map("map", { preferCanvas: true, zoomSnap: 0.25, attributionControl: true });
  const tiles = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    { maxZoom: 13, attribution: "Tiles &copy; Esri &mdash; Esri, HERE, Garmin, &copy; OpenStreetMap contributors" });
  const coast = L.layerGroup((M.coast || []).map((l) => L.polyline(l, { color: "#6f8db8", weight: 1.8, interactive: false })));
  for (const [name, la, lo] of (M.places || [])) {
    L.circleMarker([la, lo], { radius: 2.5, color: "#8aa3c7", weight: 1, fillColor: "#8aa3c7", fillOpacity: 1, interactive: false }).addTo(coast);
    L.marker([la, lo], { interactive: false, keyboard: false,
      icon: L.divIcon({ className: "place", html: name, iconSize: [120, 16], iconAnchor: [-6, 8] }) }).addTo(coast);
  }
  let online = true, tileOk = 0, tileErr = 0;
  function setMap(on) {
    online = on;
    if (on) { coast.remove(); tiles.addTo(map); } else { tiles.remove(); coast.addTo(map); }
    $("bMap").textContent = on ? "Map: online" : "Map: offline";
  }
  tiles.on("tileload", () => { tileOk++; });
  tiles.on("tileerror", () => { tileErr++; if (online && tileOk === 0 && tileErr >= 6) setMap(false); });

  const rx = M.receiver;
  for (const nm of [25, 50, 100, 150]) {
    L.circle(rx, { radius: nm * 1852, color: "#3f5d8a", weight: 1.3, fill: false, dashArray: "5 7", interactive: false }).addTo(map);
    L.marker([rx[0] + nm / 60, rx[1]], { interactive: false, keyboard: false,
      icon: L.divIcon({ className: "ringlbl", html: nm + " nm", iconSize: [48, 15], iconAnchor: [-4, 8] }) }).addTo(map);
  }
  L.circleMarker(rx, { radius: 7, color: "#ffffff", weight: 2.5, fillColor: "#0b1220", fillOpacity: 1 })
    .bindTooltip("Receiver, Daytona Beach").addTo(map);

  // ---- tracks ---------------------------------------------------------------------------
  const T = D.tracks.map((tr) => Object.assign(tr, {
    i: -1, shown: false, col: null, ringOn: false, tip: null, lead: true, groupN: 1, sameId: false, hq: null, l2: "",
    vec: L.polyline([], { color: COL.trust, weight: 1.7, opacity: 0.95, interactive: false }), vecOn: false,
    hist: [], histOn: false,
    dot: L.circleMarker(rx, { radius: 5, color: "#04070d", weight: 1.2, fillColor: COL.trust, fillOpacity: 1 }),
    ring: L.circleMarker(rx, { radius: 11, color: COL.truth, weight: 2.2, fill: false, dashArray: "3 3", interactive: false }),
  }));
  const A = new Map(D.attacks.map((a) => [a.id, a]));
  for (const o of T) {
    o.lastA = {};
    for (const m of Object.keys(o.al)) {
      const arr = new Float64Array(o.t.length); let last = -Infinity;
      for (let k = 0; k < o.t.length; k++) { if (o.al[m].charCodeAt(k) === 49) last = o.t[k]; arr[k] = last; }
      o.lastA[m] = arr;
    }
  }
  for (const o of T) o.dot.on("click", () => showInfo(o));
  // velocity per message (deg/s), from the position ~VWIN seconds earlier: drives trend lines and ground speed
  for (const o of T) {
    const n = o.t.length; o.vla = new Float64Array(n).fill(NaN); o.vlo = new Float64Array(n).fill(NaN);
    let j = 0;
    for (let k = 0; k < n; k++) {
      while (j + 1 < k && o.t[k] - o.t[j + 1] >= VWIN) j++;
      const dt = o.t[k] - o.t[j];
      if (dt >= 4 && dt <= 90) { o.vla[k] = (o.la[k] - o.la[j]) / dt; o.vlo[k] = (o.lo[k] - o.lo[j]) / dt; }
    }
    for (let k = 0; k < HIST_N; k++)
      o.hist.push(L.circleMarker(rx, { radius: 2.9 - k * 0.3, stroke: false, fillColor: COL.trust, fillOpacity: 0.9 - k * 0.14, interactive: false }));
  }
  const knots = (o, i) => {   // ground speed in knots at message i
    if (i < 0 || isNaN(o.vla[i])) return null;
    return 3600 * Math.hypot(o.vla[i] * 60, o.vlo[i] * 60 * Math.cos(o.la[i] * Math.PI / 180));
  };

  const view = L.latLngBounds(M.view);
  map.fitBounds(view, { padding: [6, 6] });
  setMap(M.map === "online" && navigator.onLine !== false);   // after the view is set (labels need it)
  window.addEventListener("resize", () => map.invalidateSize());

  function idxAt(o, t) {
    const a = o.t; let i = o.i;
    if (i < 0 || i >= a.length || a[i] > t) {
      let lo = 0, hi = a.length - 1, r = -1;
      while (lo <= hi) { const m = (lo + hi) >> 1; if (a[m] <= t) { r = m; lo = m + 1; } else hi = m - 1; }
      return r;
    }
    while (i + 1 < a.length && a[i + 1] <= t) i++;
    return i;
  }
  function posAt(o, i, t) {
    if (i + 1 < o.t.length && o.t[i + 1] - o.t[i] <= GAP) {
      const f = (t - o.t[i]) / (o.t[i + 1] - o.t[i]);
      return [o.la[i] + f * (o.la[i + 1] - o.la[i]), o.lo[i] + f * (o.lo[i + 1] - o.lo[i])];
    }
    return [o.la[i], o.lo[i]];
  }
  // "alarmed" = the alarm rule has fired for this aircraft at some point in the replay so far;
  // "active"  = it fired within the last ALARM_HOLD seconds (drawn red; clears when spoofing stops)
  const alarmAt = (o, t) => o.fv[model] !== null && o.fv[model] <= t;
  const alarmShown = (o) => Math.max(o.fv[model], o.t[0]);
  const activeAt = (o, i, t) => i >= 0 && t - o.lastA[model][i] <= ALARM_HOLD;
  const distNm = (p, q) => Math.hypot((p[0] - q[0]) * 60, (p[1] - q[1]) * 60 * Math.cos(p[0] * Math.PI / 180));

  // data block: callsign / altitude (hundreds of ft) + ground speed (kt) / optional note
  function setTip(o, cls, suffix) {
    const key = cls === null ? null : cls + "|" + (suffix || "") + "|" + o.l2;
    if (key === o.tip) return;
    if (cls === null) { o.dot.unbindTooltip(); }
    else {
      const html = '<div class="' + cls + '">' + esc(o.cs) + '<br><span class="l2">' + esc(o.l2) + "</span>" +
        (suffix ? '<br><span class="l3">' + esc(suffix.trim()) + "</span>" : "") + "</div>";
      if (o.tip === null) o.dot.bindTooltip(html, { permanent: true, direction: "right", offset: [9, -10], className: "tt" });
      else o.dot.setTooltipContent(html);
      if (o.shown) o.dot.openTooltip();
    }
    o.tip = key;
  }

  // ---- frame update ---------------------------------------------------------------------
  let lastAlarmCount = -1, quiet = true;   // quiet: the next log render must not announce (seek, model change)
  function update() {
    // regroup alarms first, so labels drawn below use up-to-date groups (matters when paused/seeking)
    let alarms = 0;
    for (const o of T) if (alarmAt(o, now)) alarms++;
    if (alarms !== lastAlarmCount) { lastAlarmCount = alarms; renderLog(); }
    let onScreen = 0, fakesOn = 0;
    for (const o of T) {
      const i = idxAt(o, now); o.i = i;
      const vis = i >= 0 && now - o.t[i] <= HOLD;
      if (!vis) {
        if (o.shown) {
          o.dot.remove(); o.vec.remove(); o.ring.remove(); o.shown = false; o.ringOn = false; o.vecOn = false;
          for (const h of o.hist) h.remove();
          o.histOn = false; o.hq = null;
        }
        continue;
      }
      onScreen++;
      const p = posAt(o, i, now);
      if (!o.shown) { o.dot.addTo(map); o.shown = true; if (o.tip) o.dot.openTooltip(); }
      o.dot.setLatLng(p);
      const al = activeAt(o, i, now);
      const col = al ? COL.alarm : COL.trust;
      if (o.col !== col) {
        o.dot.setStyle({ fillColor: col }); o.vec.setStyle({ color: col });
        for (const h of o.hist) h.setStyle({ fillColor: col });
        o.col = col;
      }
      // trend line: where the aircraft will be in vecMin minutes at its current track and speed
      const vok = vecMin > 0 && !isNaN(o.vla[i]);
      if (vok) {
        const s = vecMin * 60;
        o.vec.setLatLngs([p, [p[0] + o.vla[i] * s, p[1] + o.vlo[i] * s]]);
        if (!o.vecOn) { o.vec.addTo(map); o.vecOn = true; }
      } else if (o.vecOn) { o.vec.remove(); o.vecOn = false; }
      // history dots and the data block refresh once per HIST_DT seconds, like radar returns
      const hq = Math.floor(now / HIST_DT) * HIST_DT;
      if (o.hq !== hq) {
        o.hq = hq;
        for (let k = 0; k < HIST_N; k++) {
          const th = hq - k * HIST_DT, h = o.hist[k];
          const j = th >= o.t[0] ? idxAt(o, th) : -1;
          if (j >= 0 && th - o.t[j] <= HOLD) { h.setLatLng(posAt(o, j, th)); if (!map.hasLayer(h)) h.addTo(map); }
          else h.remove();
        }
        const a = o.alt[i], g = knots(o, i);
        o.l2 = (a === null ? "---" : String(Math.max(0, Math.round(a / 100))).padStart(3, "0")) + " " +
               (g === null ? "---" : String(Math.round(g)).padStart(3, " "));
      }
      const fake = o.lab[i] === 1;
      if (fake) fakesOn++;
      const ring = reveal && fake;
      if (ring && !o.ringOn) { o.ring.addTo(map); o.ringOn = true; } else if (!ring && o.ringOn) { o.ring.remove(); o.ringOn = false; }
      if (o.ringOn) o.ring.setLatLng(p);
      // labels: the aircraft a caption talks about; a new alarm (once per group) for LABEL_S seconds;
      // after "Reveal truth", spoofed aircraft the detector has NOT flagged
      const fresh = al && alarmAt(o, now) && o.lead && now - alarmShown(o) <= LABEL_S;
      if (focusLabel.has(o.id)) setTip(o, "f", "");
      else if (fresh) setTip(o, "a", o.groupN > 1 ? (o.sameId ? "same ID in " + o.groupN + " places" : "+" + (o.groupN - 1) + " more") : "");
      else if (reveal && fake && !al) setTip(o, "y", "");
      else if (labelsAll) setTip(o, al ? "a" : "n", "");
      else setTip(o, null, "");
    }
    for (const f of focusMarks) { if (f.o.shown) { f.m.setLatLng(f.o.dot.getLatLng()); if (!map.hasLayer(f.m)) f.m.addTo(map); } else f.m.remove(); }
    let notFlagged = 0;
    for (const o of T) if (o.shown && o.lab[o.i] === 1 && !activeAt(o, o.i, now)) notFlagged++;
    $("sOn").textContent = onScreen; $("sAl").textContent = alarms;
    $("sFk").textContent = fakesOn; $("sMs").textContent = notFlagged;
    $("clock").textContent = fmtClock(now);
    $("clockSub").textContent = zone + " · replay at " + speed + "× speed" + (playing ? "" : " · paused");
    $("tlabel").textContent = mmss(now) + " / " + mmss(W);
    if (document.activeElement !== $("scrub")) $("scrub").value = String(Math.round(now));
  }

  // banners and pulses fade on the presentation clock
  function animate() {
    if (banner) {
      const age = wall - banner.t0;
      if (age > BANNER_MS + FADE_MS) { $("banner").style.display = "none"; banner = null; }
      else $("banner").style.opacity = String(age > BANNER_MS ? 1 - (age - BANNER_MS) / FADE_MS : 1);
    }
    for (let k = pulses.length - 1; k >= 0; k--) {
      const p = pulses[k], age = wall - p.t0;
      if (age > PULSE_MS * PULSES || !p.o.shown) { p.m.remove(); pulses.splice(k, 1); continue; }
      const f = (age % PULSE_MS) / PULSE_MS;
      p.m.setLatLng(p.o.dot.getLatLng()); p.m.setRadius(7 + 30 * f); p.m.setStyle({ opacity: 0.95 * (1 - f) });
    }
  }

  // ---- alarm log ------------------------------------------------------------------------
  const delayOf = (o) => (o.ss === null || o.fa[model] === null ? null : Math.round(o.fa[model] - o.ss));
  function truthCat(o) {
    if (o.kind === "genuine") return { k: "false alarm (real aircraft)", bad: true };
    if (o.kind === "hijack_victim") return { k: "real aircraft whose ID was hijacked", bad: false };
    const a = A.get(o.atk[0]);
    return { k: a ? a.label : o.kind, bad: false };
  }
  function truthLine(o) {
    const c = truthCat(o);
    if (c.bad) return { cls: "bad", txt: "✘ False alarm: real aircraft, nothing spoofed" };
    if (o.kind === "hijack_victim") return { cls: "good", txt: "✔ Real aircraft whose ID was hijacked; its duplicate is fake" };
    const d = delayOf(o);
    const before = o.fa[model] !== null && o.fa[model] < -PRE ? ", already flagged before the replay began" :
      d !== null && d >= 0 ? ", flagged " + d + " s after its spoofing began" : "";
    return { cls: "good", txt: "✔ " + c.k + before };
  }
  // Alarms close together in time and space (a flood), or for one ICAO address seen in two places
  // (an ID hijack), become one log entry.
  function groupAlarms() {
    for (const o of T) { o.lead = true; o.groupN = 1; o.sameId = false; }
    const items = T.filter((o) => alarmAt(o, now)).sort((x, y) => alarmShown(x) - alarmShown(y));
    const groups = [];
    for (const o of items) {
      const ta = alarmShown(o);
      const i = Math.max(0, idxAt(o, ta));
      const p = [o.la[i], o.lo[i]];
      let g = null;
      for (let k = groups.length - 1; k >= 0 && k >= groups.length - 8; k--) {
        const c = groups[k];
        if (ta - c.tLast > GROUP_S) continue;
        const sameIcao = c.members.some((m) => m.icao === o.icao);
        const idPair = c.members.length > 1 && c.members.every((m) => m.icao === c.members[0].icao);
        if (sameIcao || (!idPair && distNm(p, c.p) <= GROUP_NM)) { g = c; break; }
      }
      if (g) { g.members.push(o); g.ps.push(p); g.tLast = ta; }
      else groups.push({ members: [o], p: p, ps: [p], tFirst: ta, tLast: ta });
    }
    for (const g of groups) {
      g.sameId = g.members.length > 1 && g.members.every((m) => m.icao === g.members[0].icao);
      g.members.forEach((o, j) => { o.lead = j === 0; o.groupN = g.members.length; o.sameId = g.sameId; });
    }
    return { items, groups };
  }
  const announced = new Set();
  function announce(g, refresh) {
    const n = g.members.length, o = g.members[0];
    let h, s;
    if (g.sameId) { h = "⚠ Alarm: " + o.cs + ": same ID in " + n + " places"; s = Math.round(distNm(g.ps[0], g.ps[1])) + " nm apart · one aircraft can't be in two places"; }
    else if (n > 1) { h = "⚠ " + n + " aircraft flagged together"; s = "within " + Math.max(1, Math.round(g.tLast - g.tFirst)) + " s, all in one area"; }
    else { h = "⚠ Alarm: " + o.cs; s = ruleShort(M.models[model].rule); }
    $("bannerH").textContent = h; $("bannerS").textContent = s;
    $("banner").style.display = "block"; $("banner").style.opacity = "1";
    banner = { key: o.id, n: n, t0: wall };
    if (!refresh && o.shown) {
      const m = L.circleMarker(o.dot.getLatLng(), { radius: 7, color: COL.alarm, weight: 3, fill: false, interactive: false }).addTo(map);
      pulses.push({ o: o, m: m, t0: wall });
    }
  }
  function renderLog() {
    const { items, groups } = groupAlarms();
    for (const g of groups) {
      const key = g.members[0].id;
      if (!announced.has(key)) { announced.add(key); if (!quiet && playing && now - g.tFirst <= 20) announce(g, false); }
      else if (!quiet && banner && banner.key === key && banner.n !== g.members.length) announce(g, true);
    }
    quiet = false;
    $("logCount").textContent = items.length ? items.length + " aircraft" : "";
    if (!items.length) { $("log").innerHTML = '<div class="empty">No alarms yet.</div>'; return; }
    const rs = esc(ruleShort(M.models[model].rule));
    $("log").innerHTML = groups.slice().reverse().slice(0, 60).map((g) => {
      if (g.members.length === 1) {
        const o = g.members[0];
        const tl = reveal ? truthLine(o) : { cls: "", txt: rs };
        return '<div class="ev ' + tl.cls + '"><span class="t">' + fmtClock(alarmShown(o)) + "</span><b>" + esc(o.cs) +
          '</b><span class="icao">' + esc(o.icao) + '</span><div class="why">' + tl.txt + "</div></div>";
      }
      const n = g.members.length;
      if (g.sameId) {
        const o = g.members[0];
        let cls = "", why = "same ID seen in " + n + " places, " + Math.round(distNm(g.ps[0], g.ps[1])) + " nm apart";
        if (reveal) {
          why = g.members.map((m) => truthLine(m).txt).join("<br>");
          cls = g.members.some((m) => truthCat(m).bad) ? "bad" : "good";
        }
        return '<div class="ev ' + cls + '"><span class="t">' + fmtClock(g.tFirst) + "</span><b>" + esc(o.cs) +
          '</b><span class="icao">' + esc(o.icao) + '</span><div class="why">' + why + "</div></div>";
      }
      const names = g.members.slice(0, 4).map((o) => esc(o.cs)).join(", ") + (n > 4 ? " +" + (n - 4) + " more" : "");
      const span = Math.round(g.tLast - g.tFirst);
      let cls = "", why = n + " aircraft flagged " + (span < 5 ? "at once" : "within " + span + " s") + " in one area";
      if (reveal) {
        const counts = new Map(); let bad = 0; const ds = [];
        for (const o of g.members) {
          const c = truthCat(o); if (c.bad) bad++;
          counts.set(c.k, (counts.get(c.k) || 0) + 1);
          const d = delayOf(o); if (d !== null && d >= 0 && !c.bad) ds.push(d);
        }
        ds.sort((x, y) => x - y);
        const med = ds.length ? " · median " + ds[Math.floor(ds.length / 2)] + " s after spoofing began" : "";
        why = [...counts].map(([k, v]) => (k.startsWith("false") ? "✘ " : "✔ ") + v + " × " + esc(k)).join(" · ") + med;
        cls = bad ? "bad" : "good";
      }
      return '<div class="ev ' + cls + '"><span class="t">' + fmtClock(g.tFirst) + "</span><b>" + n +
        ' aircraft alarmed together</b><div class="cs">' + names + '</div><div class="why">' + why + "</div></div>";
    }).join("");
  }

  // ---- guided mode ----------------------------------------------------------------------
  const stopsFor = (m) => (D.stops && D.stops[m]) || [];
  const done = new Set();          // "<model>:<t>" of stops already shown since the last seek past them
  const stopKey = (s) => model + ":" + s.t;
  function showCaption(s) {
    caption = s; captionAt = wall;
    $("capH").textContent = s.title; $("capX").textContent = s.text;
    $("capK").innerHTML = autoHold ? "" : "Press <kbd>Space</kbd> to continue";
    $("caption").style.display = "block";
    focusLabel = new Set(s.label || []);
    const pts = [];
    for (const id of s.focus || []) {
      const o = T[id];
      const m = L.circleMarker(rx, { radius: 12, color: COL.focus, weight: 2.5, fill: false, interactive: false });
      focusMarks.push({ o: o, m: m });
      if (o.shown) pts.push(o.dot.getLatLng());
    }
    // make sure the circled aircraft are on screen (the caption covers the bottom of the map)
    if (pts.length) {
      const b = map.getBounds(), inner = L.latLngBounds(b.getSouthWest(), b.getNorthEast()).pad(-0.08);
      if (!pts.every((p) => inner.contains(p))) {
        const nb = L.latLngBounds(b.getSouthWest(), b.getNorthEast()); pts.forEach((p) => nb.extend(p));
        map.fitBounds(nb, { paddingTopLeft: [30, 30], paddingBottomRight: [30, 150] });
      }
    }
    update();
  }
  function hideCaption() {
    if (!caption) return;
    caption = null; $("caption").style.display = "none";
    for (const f of focusMarks) f.m.remove();
    focusMarks.length = 0; focusLabel = new Set();
  }
  function hideIntro() { if (introOn) { introOn = false; $("intro").style.display = "none"; } }
  function setGuided(g) {
    guided = g; $("bGuided").classList.toggle("on", g); $("bGuided").textContent = g ? "Guided: on" : "Guided: off";
    $("introGuided").style.display = g ? "" : "none";
    if (!g) hideCaption();
    renderTicks(); update();
  }

  // ---- timeline ticks -------------------------------------------------------------------
  function renderTicks() {
    const parts = [];
    const seen = new Set();
    for (const o of T) {
      const f = o.fv[model];
      if (f !== null && f >= 0 && f <= W) { const k = Math.round(f / W * 400); if (!seen.has(k)) { seen.add(k); parts.push('<i class="al" style="left:' + (f / W * 100) + '%"></i>'); } }
    }
    if (reveal) for (const a of D.attacks) if (a.t0 >= 0 && a.t0 <= W) parts.push('<i class="at" style="left:' + (a.t0 / W * 100) + '%"></i>');
    if (guided) for (const s of stopsFor(model)) parts.push('<i class="st" style="left:' + (s.t / W * 100) + '%"></i>');
    $("ticks").innerHTML = parts.join("");
  }

  // ---- popups and results ---------------------------------------------------------------
  function showInfo(o) {
    const i = Math.max(0, o.i);
    const alt = o.alt[i] === null ? "—" : o.alt[i].toLocaleString() + " ft";
    const sc = o.sc[model][i];
    const al = activeAt(o, o.i, now) ? '<span style="color:#ffb3c1">ALARM active (first at ' + fmtClock(alarmShown(o)) + ")</span>"
      : alarmAt(o, now) ? '<span class="m">alarm cleared (first at ' + fmtClock(alarmShown(o)) + ")</span>" : "no alarm";
    let html = '<div class="pop"><b>' + esc(o.cs) + '</b> <span class="m">' + esc(o.icao) + "</span><br>" +
      '<span class="m">Altitude</span> ' + alt + '<br><span class="m">' + esc(M.models[model].name) + " score</span> " +
      (sc === null || sc === undefined ? "—" : sc.toFixed(2)) + "<br>" + al;
    if (reveal) html += '<div class="tr">' + esc(o.truth) + "</div>";
    html += "</div>";
    L.popup({ closeButton: true, autoPan: false }).setLatLng(o.dot.getLatLng()).setContent(html).openOn(map);
  }

  function showResults() {
    const S = D.summary[model], name = M.models[model].name;
    const pct = (a, b) => b ? Math.round(100 * a / b) + "%" : "—";
    const rows = Object.entries(S.by_type).map(([k, v]) => "<tr><td>" + esc(k) + "</td><td>" + v[0] + " of " + v[1] + "</td></tr>").join("");
    const missed = S.missed.length ? "<p class='m'>Not flagged during the replay: " +
      S.missed.map((x) => esc(x.label) + " (" + esc(x.cs) + ")").join(", ") + "</p>" : "";
    const fa = S.false_alarms ? " (" + S.false_alarm_cs.map(esc).join(", ") + ")" : "";
    const test = S.test_caught !== null && S.test_caught !== undefined ?
      "Whole test set (" + esc(name) + "): " + (100 * S.test_caught).toFixed(1) + "% of attacks raise an alarm, " +
      (100 * (S.test_fa || 0)).toFixed(2) + "% of clean flights do" +
      (S.test_delay === null || S.test_delay === undefined ? "." : ", median " + Math.round(S.test_delay) + " s after the attack starts.") : "";
    $("card").innerHTML =
      "<h2>Results: " + esc(name) + "</h2><div class='m'>This " + Math.round(W / 60) + "-minute replay · alarm rule: " +
      esc(prettyRule(S.rule) || "—") + "</div>" +
      "<div class='big'><div><div class='v'>" + S.caught + " / " + S.attacks + "</div><div class='k'>attacks flagged (" + pct(S.caught, S.attacks) + ")</div></div>" +
      "<div><div class='v'>" + (S.median_delay === null ? "—" : Math.round(S.median_delay) + " s") + "</div><div class='k'>median time to alarm</div></div>" +
      "<div><div class='v'>" + S.false_alarms + " / " + S.clean + "</div><div class='k'>real aircraft falsely alarmed" + fa + "</div></div></div>" +
      "<table><tr><th>Attack type</th><th>Flagged</th></tr>" + rows + "</table>" + missed +
      "<div class='foot'>" + test + "<br>Every flight here is from the test set: the model never saw it during training or rule tuning." +
      " Spoofed messages are simulated in software from real traffic; nothing was transmitted.</div>" +
      "<div class='foot'>Press <kbd>S</kbd> or click outside to close · <kbd>R</kbd> reveals which aircraft were fake.</div>";
    $("modal").classList.add("show");
  }
  $("modal").addEventListener("click", (e) => { if (e.target === $("modal")) $("modal").classList.remove("show"); });

  // ---- controls -------------------------------------------------------------------------
  function setPlaying(p) {
    if (p) {
      hideIntro(); hideCaption();
      if (now >= W) { seek(0); shownResults = false; }
    }
    playing = p;
    $("bPlay").textContent = p ? "❚❚ Pause" : "▶ Play";
    update();
  }
  function clearAlerts() {
    banner = null; $("banner").style.display = "none";
    for (const p of pulses) p.m.remove();
    pulses.length = 0;
  }
  function seek(t) {
    hideIntro(); hideCaption(); clearAlerts();
    now = Math.max(0, Math.min(W, t));
    for (const o of T) { o.i = -1; o.hq = null; }
    done.clear(); for (const s of stopsFor(model)) if (s.t <= now + 0.01) done.add(stopKey(s));
    lastAlarmCount = -1; quiet = true; update();
  }
  function setModel(m) {
    model = m; $("model").value = m;
    $("rule").textContent = M.models[m].rule ? "Alarm rule: " + prettyRule(M.models[m].rule) : "";
    for (const o of T) o.col = null;
    hideCaption(); clearAlerts(); done.clear(); for (const s of stopsFor(m)) if (s.t <= now + 0.01) done.add(stopKey(s));
    lastAlarmCount = -1; quiet = true; renderTicks(); update();
  }
  function setReveal(r) { reveal = r; document.body.classList.toggle("reveal", r); $("bReveal").classList.toggle("on", r); lastAlarmCount = -1; quiet = true; renderTicks(); update(); }
  function setLabels(v) { labelsAll = v; $("bLabels").classList.toggle("on", v); update(); }
  function setVec(v) {
    vecMin = v; $("bVec").textContent = v ? "Trend: " + v + " min" : "Trend: off"; $("bVec").classList.toggle("on", v > 0);
    $("lgVec").textContent = v ? v + " min" : "1 min (off)"; update();
  }
  const nextVec = () => VEC_STEPS[(VEC_STEPS.indexOf(vecMin) + 1) % VEC_STEPS.length];
  function toggleFull() {
    const d = document, el = d.documentElement;
    if (d.fullscreenElement || d.webkitFullscreenElement) (d.exitFullscreen || d.webkitExitFullscreen).call(d);
    else if (el.requestFullscreen) el.requestFullscreen(); else if (el.webkitRequestFullscreen) el.webkitRequestFullscreen();
  }
  function spaceKey() {
    if ($("modal").classList.contains("show")) { $("modal").classList.remove("show"); return; }
    setPlaying(!playing);     // starting playback also closes the intro / caption
  }

  $("bPlay").onclick = () => spaceKey();
  $("bBack").onclick = () => seek(now - 30);
  $("bFwd").onclick = () => seek(now + 30);
  $("bRestart").onclick = () => { shownResults = false; seek(0); };
  $("bResults").onclick = () => showResults();
  $("bGuided").onclick = () => setGuided(!guided);
  $("bReveal").onclick = () => setReveal(!reveal);
  $("bLabels").onclick = () => setLabels(!labelsAll);
  $("bVec").onclick = () => setVec(nextVec());
  $("bMap").onclick = () => setMap(!online);
  $("bFull").onclick = () => toggleFull();
  $("model").onchange = (e) => { setModel(e.target.value); e.target.blur(); };
  $("speed").onchange = (e) => { speed = Number(e.target.value); e.target.blur(); update(); };
  $("scrub").addEventListener("input", (e) => seek(Number(e.target.value)));
  $("scrub").addEventListener("change", (e) => e.target.blur());
  // a clicked button must not keep focus, or Space would "click" it again on top of our shortcut
  for (const b of document.querySelectorAll("button")) b.addEventListener("click", () => b.blur());
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "SELECT" || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.target.id === "scrub") e.target.blur();   // shortcuts win over the slider's own arrow keys
    const k = e.key;
    if (k === " ") { e.preventDefault(); spaceKey(); }
    else if (k === "ArrowLeft") { e.preventDefault(); seek(now - 30); }
    else if (k === "ArrowRight") { e.preventDefault(); seek(now + 30); }
    else if (k === "Home") { shownResults = false; seek(0); }
    else if (k === "g" || k === "G") setGuided(!guided);
    else if (k === "r" || k === "R") setReveal(!reveal);
    else if (k === "l" || k === "L") setLabels(!labelsAll);
    else if (k === "v" || k === "V") setVec(nextVec());
    else if (k === "m" || k === "M") setMap(!online);
    else if (k === "f" || k === "F") toggleFull();
    else if (k === "s" || k === "S") { if ($("modal").classList.contains("show")) $("modal").classList.remove("show"); else showResults(); }
    else if (k === "Escape") $("modal").classList.remove("show");
    else if (k >= "1" && k <= "3") { const m = Object.keys(M.models)[Number(k) - 1]; if (m) setModel(m); }
  });

  // advance the presentation by dt milliseconds (called every animation frame, or by the video renderer)
  function tick(dt) {
    wall += dt;
    if (playing) {
      const prev = now;
      now = Math.min(W, now + dt / 1000 * speed);
      const s = guided ? stopsFor(model).find((x) => !done.has(stopKey(x)) && x.t > prev && x.t <= now) : null;
      if (s) { now = s.t; done.add(stopKey(s)); playing = false; $("bPlay").textContent = "▶ Play"; showCaption(s); }
      else update();
      if (now >= W && playing) { setPlaying(false); if (!shownResults) { shownResults = true; showResults(); } }
    } else if (caption && autoHold && wall - captionAt >= autoHold) {
      setPlaying(true);
    }
    animate();
  }
  function frame(ts) {
    if (!manual) { if (lastFrame !== null) tick(Math.min(100, ts - lastFrame)); lastFrame = ts; }
    requestAnimationFrame(frame);
  }
  // hooks for the automated checks and the video renderer (harmless in normal use)
  window.__demo = { seek, setModel, setReveal, setGuided, info: (id) => showInfo(T[id]),
    play: () => setPlaying(true), tick: (ms) => tick(ms),
    manual: (v) => { manual = v; lastFrame = null; }, video: (holdMs) => { autoHold = holdMs; },
    state: () => ({ now, model, reveal, guided, playing, caption: caption ? caption.title : null,
      banner: banner ? $("bannerH").textContent : null, intro: introOn,
      onScreen: Number($("sOn").textContent), alarms: Number($("sAl").textContent) }) };

  setGuided(true);
  setVec(1);
  setModel(model);
  update();
  requestAnimationFrame(frame);
})();
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the self-contained replay demo (HTML).",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("results", help="train.py results folder, e.g. results/local_nov08-17")
    ap.add_argument("--labeled", default=None,
                    help="spoof_generator output folder (default data/labeled/<results name>)")
    ap.add_argument("--start", default=None, help='window start in LOCAL time, e.g. "2026-11-09 12:27" (default: best window)')
    ap.add_argument("--minutes", type=float, default=15.0, help="replay length (real minutes)")
    ap.add_argument("--model", default="gb", choices=["gb", "rf", "iso"], help="detector shown first")
    ap.add_argument("--speed", type=int, default=20, choices=[5, 10, 20, 40, 60], help="initial replay speed")
    ap.add_argument("--tz", default="America/New_York", help="time zone for clocks")
    ap.add_argument("--map", default="offline", choices=["offline", "online"],
                    help="starting map: embedded coastline (no internet) or online tiles (M toggles)")
    ap.add_argument("--list", action="store_true", help="print the best candidate windows and exit")
    ap.add_argument("-o", "--out", default=None, help="output .html (default results/demo/replay_<start>.html)")
    a = ap.parse_args(argv)

    if not (ASSETS / "leaflet.js").exists():
        raise SystemExit(f"{ASSETS}/leaflet.js missing - the demo_assets folder must sit next to demo.py")
    results_dir = Path(a.results).expanduser()
    labeled_dir = Path(a.labeled).expanduser() if a.labeled else Path("data/labeled") / results_dir.name
    if not labeled_dir.exists():
        print(f"note: {labeled_dir} not found - callsigns and attack details will be missing", file=sys.stderr)

    print(f"Reading {results_dir / 'test_scores.parquet'} ...")
    s, models = load_scores(results_dir)
    info = global_info(s, models)
    model = a.model if a.model in models else models[0]
    ranked = rank_windows(s, info, a.minutes, model)

    if a.list:
        top = pick_distinct(ranked, 10, a.minutes * 60)
        print(f"\nBest {a.minutes:g}-minute windows (test flights, {MODEL_NAMES[model]} alarms):")
        print(f"  {'start (local, use with --start)':32s} types  attacks  flagged  false alarms  under way at start")
        for r in top.itertuples(index=False):
            print(f"  {local(r.w0, a.tz):%Y-%m-%d %H:%M %Z}            {r.attack_types}      {r.attacks_inside:3d}"
                  f"      {r.caught_inside:3d}      {r.clean_false_alarms:3d}           {r.under_way_at_start}")
        return

    if a.start:
        w0 = pd.Timestamp(a.start).tz_localize(a.tz).tz_convert("UTC").timestamp()
    else:
        if ranked.empty:
            raise SystemExit("no window with attacks found")
        w0 = float(ranked["w0"].iat[0])
    metrics = load_metrics(results_dir)
    data = build_scenario(s, info, models, w0, a.minutes, labeled_dir, a.tz, metrics, model, a.speed, a.map)

    t_loc = local(w0, a.tz)
    out = Path(a.out) if a.out else Path("results") / "demo" / f"replay_{t_loc:%Y%m%d_%H%M}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(data, f"ADS-B spoofing replay, {t_loc:%b %d %H:%M}"), encoding="utf-8")

    notes = out.with_name(out.stem + "_notes.md")
    write_notes(data, notes, model, a.tz)
    S = data["summary"][model]
    print(f"\nReplay: {data['meta']['subtitle']}")
    print(f"  {len(data['tracks'])} tracks, {sum(len(t['t']) for t in data['tracks']):,} messages, "
          f"{len(data['attacks'])} attacks in view")
    print(f"  {MODEL_NAMES[model]} (alarm: {pretty_rule(S['rule'])}): {S['caught']} of {S['attacks']} attacks flagged, "
          f"median {S['median_delay']} s; {S['false_alarms']} of {S['clean']} clean aircraft falsely alarmed")
    print(f"\nWrote {out} ({out.stat().st_size / 1e6:.1f} MB) and {notes.name} (narration timeline).")
    print(f"Open it with:\n  open {out}")


if __name__ == "__main__":
    main()
