# Detecting ADS-B Spoofing with Machine Learning

Michael Holmes, Embry-Riddle Aeronautical University. Final project for CPSC 303 Cryptography and Network Security, Fall 2026.

ADS-B is the broadcast system aircraft use to report their identity, position, altitude and speed.
Its messages carry no authentication or encryption, so anyone with an inexpensive transmitter can
inject aircraft that do not exist or alter the reports of real ones. This project detects spoofed
ADS-B traffic without changing the protocol: it checks whether each aircraft's reports are
physically consistent, and raises an alarm when they are not.

- Project website: https://mikejh194-ctrl.github.io/adsb-spoofing-detector/
- Paper: [ADS-B_Spoofing_Paper-Holmes.pdf](docs/ADS-B_Spoofing_Paper-Holmes.pdf)
- Demo: [replay_20261202_1028.html](results/demo/replay_20261202_1028.html), a radar-style replay of 15 minutes of real traffic with simulated attacks (see [Replay demo](#replay-demo)), and a [video recording](results/demo/replay_20261202_1028.mp4) of it
- Data: a one-day sample is included so the pipeline can be run without the full dataset (see [Quick start](#quick-start-with-the-sample-data))

## Results

Ten days of traffic (Nov 8-17, 2026) were recorded with a dedicated receive-only station in Daytona
Beach, FL: about 2.8 million genuine positions from 24,386 flights. A quarter of the messages were then
replaced with five kinds of simulated attack. Every number below comes from a held-out test set
of flights that were never used for training or for tuning the alarm rule. Each alarm rule was chosen
so that no more than 1% of clean flights raise an alarm.

| Detector (40 features) | Attacks caught | Clean flights falsely alarmed | Median time to alarm |
|---|---|---|---|
| Gradient boosting | 93.7% | 0.77% | 32 s |
| Random Forest | 88.7% | 0.67% | 35 s |
| Isolation Forest (unsupervised) | 26.4% | 0.02% | 6 s |

![Attacks caught by the alarm, per attack type](results/figures/fig1_caught_by_attack.png)

Gradient boosting was the strongest detector and caught roughly 90% or more of every attack type.
The alarm rule mattered as much as the model: alarming on any 3 flagged messages falsely alarmed 5.3%
of clean flights, while requiring 5 of the last 10 messages reduced that to 0.77% and still caught
93.7% of attacks. Signal strength (RSSI) added about 12 points; without it gradient boosting caught 82.0%,
and kinematic checks alone caught 68.6%. The unsupervised Isolation Forest caught 99.7% of ID hijacks
(one aircraft appearing in two places) but almost none of the attacks designed to fly realistically.

Two further tests looked at generalization. Applied without retraining to traffic recorded two weeks
later (Dec 1-3), gradient boosting caught 94.1% of attacks, but the clean-flight false-alarm rate rose to
4.6%, so the alarm threshold should be re-tuned periodically on recent clean traffic. On OpenSky Network
data, the model trained on this receiver alarmed 59% of clean flights; retrained on OpenSky data it
caught 74% of attacks at 1.4% false alarms.

Full tables are in [`docs/results.md`](docs/results.md),
[`results/local_nov08-17/summary.md`](results/local_nov08-17/summary.md) and
[`results/cross_opensky_20261105/cross_summary.md`](results/cross_opensky_20261105/cross_summary.md).

## How it works

1. Record genuine traffic. A Raspberry Pi with an RTL-SDR dongle and the `readsb` decoder saves a
   snapshot of every aircraft in range every 5 seconds, including signal strength.
2. Clean and split into flights. Bad rows, duplicates and frozen positions are removed, and each
   aircraft's messages are divided into individual flights.
3. Inject labeled attacks (in software only). Five attack types are added to the recorded data:

   | Attack | What the attacker does |
   |---|---|
   | Ghost aircraft | Broadcasts an aircraft that does not exist (a generated or replayed track) |
   | Flood | Creates dozens of ghosts at once to overwhelm a display |
   | Position drift | Slowly pulls a real aircraft's reported position away from its true track |
   | Altitude / speed tampering | Alters a real aircraft's reported altitude, climb rate or speed |
   | ID hijack | Transmits a second track under a real aircraft's ICAO address |

   Fake tracks copy the timing, noise, turning behaviour and signal levels of real aircraft, so a
   detector cannot win by spotting an unrealistically clean simulation.
4. Compute 40 consistency features per message, in six groups: kinematics (does the implied speed match the
   reported speed?), dead reckoning (is the aircraft where its last heading and speed predict?),
   timing and identity (impossible jumps under one address), signal strength corrected for distance
   (is the signal as strong as an aircraft at that range should be?), traffic density, and pop-up
   behaviour (tracks appearing mid-air close to the receiver).
5. Score and alarm. A classifier scores every message, and an alarm fires when at least *k* of the
   last *m* messages from one ICAO address score above a threshold.

Train, validation and test sets are split by flight group, so an attack and the genuine flight it
was built from always land in the same set and no information leaks between them.

<p align="center"><img src="results/figures_paper/fig_pipeline.png" alt="Pipeline: genuine traffic, loader, spoof generator, feature extraction, detectors and alarm rule, then evaluation and replay demo" width="380"></p>

Safety: every spoofed message in this project exists only as a labeled row in a data file. Nothing
was ever transmitted; the receiver is receive-only.

## Replay demo

The demo page replays a 15-minute window of real traffic (Dec 2, 2026, 10:28-10:43 AM EST), recorded
after the models were trained, with 18 simulated attacks mixed in. The detector's alarms appear as they
fired. In this window gradient boosting flagged 17 of 17 attacks (median 25 s) with 0 of 40 clean
aircraft falsely alarmed.

GitHub shows HTML files as source code, so download the file and open it in a browser (or clone the
repository). It is self-contained and needs no internet connection. Useful keys: `Space` play/pause,
`G` guided mode (pauses and explains each attack), `R` reveal the ground truth, `1 / 2 / 3` switch
model, `S` results summary. The attack timeline is in
[`replay_20261202_1028_notes.md`](results/demo/replay_20261202_1028_notes.md). An earlier replay taken
from the November test set is also included (`replay_20261109_1435.*`).

## Quick start with the sample data

Requires Python 3.13.

```bash
git clone https://github.com/mikejh194-ctrl/adsb-spoofing-detector.git
cd adsb-spoofing-detector
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# features, then training and evaluation of all three models (run from the repository root)
python src/features.py data/sample -o data/features/sample --rssi off
python src/train.py data/features/sample -o results/sample
```

[`data/sample/`](data/sample/README.md) holds one day of recorded traffic (Dec 2, 2026; 2,415 flights)
both clean and with attacks injected. Signal strength is removed from the sample because, combined
with aircraft positions, it could reveal the receiver's location. Results from the sample will therefore
be lower than the published ones, which use signal strength and ten days of data.

## Reproducing the paper

The full dataset (about 2.5 GB of raw receiver snapshots) is not in the repository. With the snapshots
in `data/raw/local/readsb-hist/YYYY/MM/DD/`, these commands rebuild every number, figure and the demo.
The random seed (303) is fixed. The receiver's exact location is private: range-based features use a
rounded Daytona Beach location unless a `receiver_location.json` file is present (see
[`src/receiver_location.py`](src/receiver_location.py)), so rebuilt results can differ slightly.

```bash
# Own-receiver pipeline (Nov 8-17)
python src/adsbx_loader.py data/raw/local/readsb-hist/2026/11 -o data/processed/local_nov08-17
python src/spoof_generator.py data/processed/local_nov08-17 -o data/labeled/local_nov08-17 --rssi on
python src/features.py data/labeled/local_nov08-17 -o data/features/local_nov08-17
python src/train.py data/features/local_nov08-17 --save-models        # -> results/local_nov08-17/

# Figures (add --paper for the IEEE column-width versions in results/figures_paper/)
python src/figures.py results/local_nov08-17 \
    --features data/features/local_nov08-17 --positions data/processed/local_nov08-17

# Cross-source test on OpenSky (needs OpenSky historical-data access; see src/opensky_loader.py)
python src/opensky_loader.py --start "2026-11-05 14:00" --hours 6 -o data/processed/opensky_20261105
python src/spoof_generator.py data/processed/opensky_20261105 -o data/labeled/opensky_20261105 --rssi off
python src/features.py data/labeled/opensky_20261105 -o data/features/opensky_20261105 --rssi off
python src/cross_eval.py data/features/local_nov08-17 data/features/opensky_20261105

# New data (Dec 1-3) scored by the saved Nov 8-17 models, then the demo page and video
python src/adsbx_loader.py data/raw/local/readsb-hist/2026/12 -o data/processed/local_dec01-03
python src/spoof_generator.py data/processed/local_dec01-03 -o data/labeled/local_dec01-03 --rssi on --seed 303
python src/features.py data/labeled/local_dec01-03 -o data/features/local_dec01-03
python src/score_new.py data/features/local_dec01-03 -o results/local_dec01-03
python src/demo.py results/local_dec01-03 --labeled data/labeled/local_dec01-03 --start "2026-12-02 10:28"
python scripts/render_demo_video.py results/demo/replay_20261202_1028.html   # optional, needs Playwright + ffmpeg
```

## Repository layout

```
src/            detection pipeline (every file opens with a header listing its inputs, outputs and functions)
receiver/       Raspberry Pi receiver: setup script, snapshot logger, status and range tools,
                3D-printable antenna mounts
scripts/        demo video recorder
results/        metrics, tables, figures and the replay demo
docs/           paper (PDF + Word), original proposal, results and calibration notes, and the
                project website (index.html, served by GitHub Pages)
data/sample/    one-day data sample (data/external/ records a public dataset reviewed but not used)
archive/        early ADS-B Exchange download scripts, not used for the final results
```

### Code guide

| Step | What it does | File | Main functions |
|---|---|---|---|
| 0 | Record live traffic on the Pi (snapshot every 5 s) | `receiver/adsb_logger.py` | `save_snapshot` |
| 1 | Parse, clean and split receiver data into flights | `src/adsbx_loader.py` | `parse_file`, `clean_and_split`, `split_flights` |
| 1b | Download OpenSky data into the same format | `src/opensky_loader.py` | `download`, `to_raw`, `snapshot_thin` |
| 2 | Inject the five labeled attacks | `src/spoof_generator.py` | `Injector.ghost`, `.flood`, `.position_offset`, `.alt_vel`, `.icao_dup` |
| 3 | Compute the 40 detection features | `src/features.py` | `build_features` |
| 4 | Split data, train and evaluate the three models | `src/train.py` | `main`, `make_model`, `fit`, `score` |
| 4b | Alarm rule and alarm-level metrics | `src/alarm.py` | `Streams.alarm`, `Streams.evaluate`, `choose_rule` |
| 4c | Score new data with saved models | `src/score_new.py` | `score_all` |
| 5 | Build the replay demo page | `src/demo.py` | `build_scenario`, `guided_stops`, `render_html` |
| 6 | Cross-source test on OpenSky | `src/cross_eval.py` | `main`, `retune_rule` |
|  | Paper figures | `src/figures.py` | one `fig_*` function per figure |

`adsbx_loader.py` is named after the readsb / ADS-B Exchange snapshot format it reads; it is the loader
for the project's own receiver data.

<details>
<summary>Where specific techniques are implemented</summary>

| Technique | Location |
|---|---|
| Removing bad rows | `adsbx_loader.py`: `apply_domain_limits`, `drop_repeated_positions`, `filter_flights` |
| Defining a flight (600-s gap, or takeoff after 120 s on the ground) | `adsbx_loader.py`: `split_flights` |
| Making synthetic tracks realistic | `spoof_generator.py`: `Injector.synth_track`, `Injector.sample_dt`, `Injector.anchor` |
| Attacker signal strength | `spoof_generator.py`: `Injector.rssi_base`, `Injector.rssi` |
| Preventing train/test leakage | `spoof_generator.py`: `Groups` (sets `split_group`); `train.py`: `main` (`GroupShuffleSplit`) |
| Implied speed and speed residual (paper Eqs. 1-2) | `features.py`: `build_features`, section `# ---- kinematic` |
| Dead-reckoning check (catches slow drift) | `features.py`: `build_features`, section `# ---- rolling consistency` (`dr_err_nm`) |
| ID-hijack check (impossible jumps over 750 kt) | `features.py`: `build_features`, section `# ---- timing / identity` (`conflict_kt`) |
| Signal strength corrected for range (paper Eq. 3) | `features.py`: `build_features`, section `# ---- signal strength` (`rssi_norm`) |
| Flood check (density, new tracks per cell) | `features.py`: `build_features`, section `# ---- density / flooding` |
| Model settings and ablation feature sets | `train.py`: `make_model`, `feature_sets` |
| Alarm rule (paper Eq. 4) and how it is tuned | `alarm.py`: `Streams.alarm`, `choose_rule` |
| Choosing the demo window and guided-mode captions | `demo.py`: `rank_windows`, `guided_stops` |

</details>

## Limitations

- The attacks are simulated. They were calibrated against real traffic, but real attackers may behave
  differently, and the supervised models only learn attack types they have seen.
- All main results come from one receiver at one location. Thresholds need re-tuning for a new site or
  data source, as the OpenSky test and the Dec 1-3 false-alarm rate show.
- A replayed ghost (a real recorded trajectory under a new name) passes every within-track physics check
  by construction; it can only be caught by where it first appears and whether its signal strength fits its range (80.1% caught, against 99.7% for generated ghosts). Signal strength is only
  available from a dedicated receiver, not from aggregated feeds such as OpenSky.

## Data sources

- Own receiver (all main results): FlightAware Pro Stick Plus with a Raspberry Pi in Daytona Beach,
  FL, running readsb; snapshots every 5 s, with signal strength.
- OpenSky Network historical state vectors (cross-source test only), https://opensky-network.org.
  M. Schäfer et al., "Bringing up OpenSky: A large-scale ADS-B sensor network for research," IPSN 2014.
- Reviewed but not used in the final results: ADS-B Exchange sample data (https://samples.adsbexchange.com)
  and N. Kaabouch, H. Ould Slimane and S. Benouadah, *ADS-B Message Injection Attacks Dataset (V1)*,
  Mendeley Data, 2022, https://doi.org/10.17632/6fhw732ccz.1 (CC BY 4.0).
