#!/usr/bin/env python3
"""
alarm.py - Step 4b: turn per-message scores into per-aircraft alarms.

Used by train.py and cross_eval.py.

Rule (paper Eq. 4): an alarm is raised for an ICAO address when at least k of its last
m reports scored >= threshold. "k of m" rather than "k in a row" because an ID hijack
interleaves genuine and forged reports.

Main pieces
  Streams.alarm()     apply a (threshold, k, m) rule to every message
  Streams.evaluate()  alarm-level metrics for one rule:
                        clean_flight_fa  share of genuine, unattacked flights that ever alarm
                        attacks_caught   share of attacks with an alarm on at least one report
                        median_delay_s   median time from attack start to first alarm
  choose_rule()       search thresholds and k-of-m windows on validation data; keep the rule
                      that catches the most attacks with clean_flight_fa <= max_fa (default 1%)

The rule is always chosen on the validation split and applied unchanged to the test split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

VICTIM_ATTACKS = ("alt_vel", "position_offset", "icao_dup")   # attacks that reuse a real flight_id
DEFAULT_RULES = [(1, 1), (2, 3), (2, 4), (3, 5), (3, 6), (4, 8), (5, 10)]
PROB_THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


class Streams:
    """Messages ordered by ICAO address and time, with stream-start markers."""

    def __init__(self, df: pd.DataFrame, gap_s: float = 600.0):
        icao = pd.factorize(df["icao"].astype(str))[0]
        ts = df["ts"].to_numpy(float)
        self.order = np.lexsort((ts, icao))
        ic, t = icao[self.order], ts[self.order]
        self.new = np.r_[True, ic[1:] != ic[:-1]] | np.r_[True, np.diff(t) > gap_s]
        self.ts = t
        idx = np.arange(len(t))
        self.seg_first = np.maximum.accumulate(np.where(self.new, idx, 0))
        if "label" in df:
            self.label = df["label"].to_numpy()[self.order] == 1
            self.attack_id = df["attack_id"].to_numpy()[self.order]
            self.attack_type = df["attack_type"].astype(str).to_numpy()[self.order]
            fid = df["flight_id"].astype(str).to_numpy()[self.order]
            victims = set(fid[self.label & np.isin(self.attack_type, VICTIM_ATTACKS)])
            self.clean = (~self.label) & ~np.isin(fid, list(victims))
            self.fid = fid
            self.n_clean = len(set(fid[self.clean]))

    def alarm(self, score, thr, k, m):
        """Boolean alarm per message, in the ORIGINAL row order of the DataFrame."""
        b = (np.asarray(score)[self.order] >= thr).astype(np.int32)
        c = np.r_[0, np.cumsum(b)]
        idx = np.arange(len(b))
        lo = np.maximum(idx - m + 1, self.seg_first)
        on = (c[idx + 1] - c[lo]) >= k
        out = np.empty_like(on)
        out[self.order] = on
        return out

    def evaluate(self, score, thr, k, m) -> dict:
        on = self.alarm(score, thr, k, m)[self.order]
        lab = self.label
        fa = len(set(self.fid[self.clean & on])) / max(1, self.n_clean)
        hit = pd.Series(on[lab]).groupby(self.attack_id[lab]).any()
        types = pd.Series(self.attack_type[lab]).groupby(self.attack_id[lab]).first()
        start = pd.Series(self.ts[lab]).groupby(self.attack_id[lab]).min()
        first = pd.Series(self.ts[on & lab]).groupby(self.attack_id[on & lab]).min()
        delay = (first - start.reindex(first.index))
        return {
            "threshold": thr, "rule": f"{k} of {m}", "k": k, "m": m,
            "clean_flight_fa": round(fa, 4),
            "attacks_caught": round(float(hit.mean()), 4),
            "median_delay_s": round(float(delay.median()), 1) if len(delay) else np.nan,
            "caught_by_type": {t: round(float(v), 4) for t, v in hit.groupby(types.reindex(hit.index)).mean().items()},
            "attacks": int(hit.size), "clean_flights": int(self.n_clean),
        }


def choose_rule(streams: Streams, score, thresholds, rules=DEFAULT_RULES, max_fa=0.01) -> dict:
    """Best (threshold, k, m) on validation data: most attacks caught with clean-flight
    false alarms <= max_fa (ties -> fewer false alarms). If nothing meets max_fa, the rule
    with the fewest false alarms."""
    results = [streams.evaluate(score, thr, k, m) for thr in thresholds for k, m in rules]
    ok = [r for r in results if r["clean_flight_fa"] <= max_fa]
    if ok:
        return max(ok, key=lambda r: (r["attacks_caught"], -r["clean_flight_fa"]))
    return min(results, key=lambda r: (r["clean_flight_fa"], -r["attacks_caught"]))
