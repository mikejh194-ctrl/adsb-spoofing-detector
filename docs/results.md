# Results (final run, Nov 18, 2026)

Data: own receiver, Daytona Beach, Nov 8–17 → 2,845,839 genuine positions, 24,386 flights.
After injection (calibrated generator, see findings_2026-11-17.md): 3,347,551 airborne rows, ~25% spoofed, ~9,900 attacks.
Split by split_group into disjoint fit (800,000-row sample) / validation (487,830) / test (839,195 rows, 4,168 clean genuine flights).
Alarm rule (alarm.py) chosen on validation: threshold + "k of the last m messages from one ICAO address", most attacks caught with ≤1% clean flights alarming.
Full tables: results/local_nov08-17/summary.md. GitHub commit 52f9137.

## Main table (test set)

| Model | Features | Msg F1 | Precision | Recall | Msg FPR | ROC-AUC | Alarm rule | Clean flights alarmed | Attacks caught | Median delay |
|---|---|---|---|---|---|---|---|---|---|---|
| **Gradient boosting** | all | **0.929** | 0.974 | 0.888 | 0.82% | 0.989 | 5 of 10 @ 0.7 | **0.77%** | **93.7%** | 32 s |
| Random Forest | all | 0.897 | 0.976 | 0.831 | 0.71% | 0.983 | 5 of 10 @ 0.6 | 0.67% | 88.7% | 35 s |
| Isolation Forest | all | 0.079 | 0.611 | 0.042 | 0.94% | 0.667 | 2 of 3 | 0.02% | 26.4% | 6 s |
| Gradient boosting | no pop-up | 0.904 | 0.957 | 0.856 | 1.34% | 0.982 | 5 of 10 @ 0.7 | 0.98% | 92.3% | 35 s |
| Gradient boosting | no RSSI | 0.890 | 0.955 | 0.834 | 1.38% | 0.972 | 3 of 6 @ 0.9 | 0.38% | 82.0% | 25 s |
| Gradient boosting | kinematics only | 0.785 | 0.876 | 0.711 | 3.52% | 0.926 | 1 of 1 @ 0.95 | 0.91% | 68.6% | 15 s |
| Random Forest | no pop-up | 0.870 | 0.964 | 0.792 | 1.02% | 0.975 | 4 of 8 @ 0.6 | 1.13% | 87.8% | 34 s |
| Random Forest | no RSSI | 0.866 | 0.962 | 0.787 | 1.10% | 0.966 | 4 of 8 @ 0.7 | 0.77% | 77.9% | 35 s |
| Random Forest | kinematics only | 0.762 | 0.884 | 0.670 | 3.05% | 0.920 | 1 of 1 @ 0.9 | 0.50% | 66.7% | 22 s |

## Per attack type (feature set "all")

| Attack | Test attacks | GB msg recall | GB ROC-AUC | **GB caught by alarm** | RF caught | Isolation Forest caught |
|---|---|---|---|---|---|---|
| flood | 42 | 0.970 | 0.999 | **100%** | 100% | 0% |
| position_offset | 630 | 0.928 | 0.990 | **98.1%** | 96.4% | 0% |
| icao_dup | 668 | 0.929 | 0.997 | **94.3%** | 91.8% | **99.7%** |
| alt_vel | 615 | 0.834 | 0.976 | **91.7%** | 82.1% | 0.5% |
| ghost | 577 | 0.768 | 0.982 | **89.8%** | 83.2% | 0% |
| clean genuine flights alarmed | 4,168 flights | — | — | **0.77%** | 0.67% | 0.02% |

## Takeaways for the report
1. **Gradient boosting is the best detector**: 93.7% of attacks raise an alarm, 0.77% of clean flights do, median 32 s after the attack starts.
2. **The alarm rule matters as much as the model.** Per-message flags with "any 3 flagged messages" alarmed 5.3% of clean flights; requiring 5 of the last 10 messages, tuned on validation, cuts that to 0.77% while keeping 93.7% of attacks.
3. **Own receiver (RSSI) is worth ~12 points of detection** (93.7% → 82.0%). OpenSky/ADS-B Exchange data has no per-receiver signal strength.
4. **Pop-up features are not doing the work** (93.7% → 92.3% without them), so the detector does not depend on how ghosts are placed.
5. **Kinematics alone still catch 68.6%** (ROC-AUC 0.93): physics consistency is the core signal, RSSI the strongest add-on.
6. **Unsupervised (Isolation Forest) finds the physically impossible, not the realistic**: it catches 99.7% of ICAO hijacks (one aircraft in two places) with almost no false alarms, but ~0% of ghosts, drifts and tampering built to fly normally. Those need a supervised model with attack examples, a real limitation since real attacks may differ from the simulated ones.
7. **Hardest attacks**: ghosts (half are replayed real flights, physically perfect) and altitude/speed tampering.
8. **Generator realism lowered the scores honestly**: earlier runs with an uncalibrated generator looked better (alarm catch 95.0%) because the model could exploit generator artifacts (too-smooth tracks, loud attacker, wrong altitudes). The final numbers exclude those shortcuts.

## Limitations to state
- Attacks are simulated (software-only), calibrated to real traffic but not real spoofers; detection of real-world attacks may be lower.
- One receiver, one location (Daytona Beach), 10 days, heavy flight-training traffic.
- Attacker modelled as a single fixed ground transmitter; a moving or power-adjusting spoofer could weaken the RSSI cue.
- Replayed ghosts reuse real trajectories; ~half the ghost class is physically perfect by construction.
