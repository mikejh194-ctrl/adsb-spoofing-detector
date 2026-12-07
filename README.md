# Detecting ADS-B Spoofing with Machine Learning

CPSC 303 Cryptography & Network Security, individual final project (Fall 2026), Michael Holmes, Embry-Riddle.

ADS-B messages are unauthenticated, so anyone with a transmitter can inject fake aircraft or alter
real ones. This project detects spoofed messages **without changing the protocol**, by checking whether
each aircraft's reports are physically consistent: does the track obey basic kinematics, does the
signal strength match the claimed distance from the receiver, does the message timing look like a
real transponder? A per-message classifier scores every report, and an alarm rule ("at least k of
the last m messages from one ICAO address score above a threshold") turns those scores into
operator-facing alarms.

- **Paper:** [`docs/ADS-B_Spoofing_Paper-Holmes.pdf`](docs/ADS-B_Spoofing_Paper-Holmes.pdf) (IEEE format; Word source alongside it)
- **Demo:** [`results/demo/replay_20261202_1028.html`](results/demo/replay_20261202_1028.html) (open in any browser; backup video `.mp4` next to it).
  Dec 2 traffic recorded after training, scored by the trained models without retraining. The earlier Nov 9 test-set replay is `results/demo/replay_20261109_1435.html`.

**Safety:** every spoofed message exists only as a labeled row in a data file. Nothing is ever
transmitted; the receiver is receive-only.

## Results (test set: flights never used in training or alarm tuning)

Data: 10 days (Nov 8-17, 2026) from my own receiver in Daytona Beach, FL, with 25% of messages
replaced by five simulated attack types (ghost aircraft, message flood, position drift,
altitude/speed tampering, ICAO-address hijack). Alarm rules were chosen on a validation split so that at
most 1% of clean flights ever raise an alarm.

| Detector (all 40 features) | Attacks caught | Clean flights falsely alarmed | Median time to alarm |
|---|---|---|---|
| Gradient boosting | **93.7%** | 0.77% | 32 s |
| Random Forest | 88.7% | 0.67% | 35 s |
| Isolation Forest (unsupervised) | 26.4% | 0.02% | 6 s |

Without signal-strength features, gradient boosting still catches 82% of attacks (0.38% false alarms).
A model trained on my receiver does **not** transfer unchanged to OpenSky's merged multi-receiver data
(59% of clean flights alarmed); retrained on OpenSky it catches 74% at 1.4%. Full tables:
`results/local_nov08-17/summary.md` and `results/cross_opensky_20261105/cross_summary.md`.

## Folder layout

```
src/                        the pipeline (run every command from the project folder)
  adsbx_loader.py             receiver snapshots -> cleaned, flight-split positions.parquet
                                (named for the readsb/ADS-B Exchange file format it reads;
                                it is the loader for my own receiver's data)
  opensky_loader.py           OpenSky historical data -> the same format (cross-source test)
  spoof_generator.py          injects the 5 labeled attack types
  features.py                 per-message detection features (kinematics, signal strength, timing)
  train.py                    trains/evaluates Random Forest, gradient boosting, Isolation Forest
  alarm.py                    the "k of last m messages" alarm rule and alarm-level metrics
  cross_eval.py               own-receiver model tested on OpenSky data
  figures.py                  report figures (--paper for IEEE column width)
  score_new.py                scores a new recording with the saved models (no retraining)
  demo.py                     builds the self-contained HTML replay demo
scripts/
  render_demo_video.py        records the demo as an MP4 backup video
receiver/                   Raspberry Pi receiver (runs ON the Pi unless noted)
  pi_setup.sh                 installs the readsb decoder, tar1090 map and the logger service
  adsb_logger.py              saves a snapshot of all aircraft every 5 s
  pi_status.sh, range_report.py, opensky_feed_setup.sh
  antenna_mount.py, antenna_stand.py   3D-printable antenna mounts (run on the Mac)
results/                    metrics, tables, figures, demo (large model/score files are not in git)
docs/                       paper, proposal, schedule, findings
archive/                    early ADS-B Exchange download scripts (not used in the final results)
data/                       not in git (about 2.5 GB)
```

## Code map

Every source file starts with a header listing its inputs, outputs and main functions.
The pipeline runs in this order:

| Step | What it does | File | Main functions |
|---|---|---|---|
| 0 | Record live traffic on the Raspberry Pi (snapshot every 5 s) | `receiver/adsb_logger.py` | `save_snapshot` |
| 1 | Parse, clean and split receiver data into flights | `src/adsbx_loader.py` | `parse_file`, `clean_and_split`, `split_flights` |
| 1b | Download OpenSky data into the same format | `src/opensky_loader.py` | `download`, `to_raw`, `snapshot_thin` |
| 2 | Inject the five labeled attacks | `src/spoof_generator.py` | `Injector.ghost`, `.position_offset`, `.alt_vel`, `.icao_dup`, `.flood` |
| 3 | Compute the 40 detection features | `src/features.py` | `build_features` |
| 4 | Split data, train and evaluate the three models | `src/train.py` | `main`, `make_model`, `fit`, `score` |
| 4b | Alarm rule ("k of the last m messages") and alarm metrics | `src/alarm.py` | `Streams.alarm`, `Streams.evaluate`, `choose_rule` |
| 4c | Score a new recording with the saved models | `src/score_new.py` | `score_all` |
| 5 | Build the replay demo page | `src/demo.py` | `build_scenario`, `guided_stops`, `render_html` |
| 6 | Cross-source test on OpenSky | `src/cross_eval.py` | `main`, `retune_rule` |
| - | Paper figures | `src/figures.py` | one `fig_*` function per figure |

### Where to find a specific piece

| Question | Location |
|---|---|
| How are bad rows removed? | `adsbx_loader.py`: `apply_domain_limits`, `drop_repeated_positions`, `filter_flights` |
| How is a flight defined? | `adsbx_loader.py`: `split_flights` (600-s gap or takeoff after 120 s on the ground) |
| How is a ghost / drift / tampering / hijack / flood made? | `spoof_generator.py`: `Injector.ghost`, `position_offset`, `alt_vel`, `icao_dup`, `flood` |
| How are synthetic tracks made realistic? | `spoof_generator.py`: `Injector.synth_track`, `Injector.sample_dt`, `Injector.anchor` |
| What signal strength does the attacker get? | `spoof_generator.py`: `Injector.rssi_base`, `Injector.rssi` |
| How is leakage between train and test prevented? | `spoof_generator.py`: `Groups` (sets `split_group`); split in `train.py` `main` with `GroupShuffleSplit` |
| Implied speed and speed residual (paper Eqs. 1-2) | `features.py`: `build_features`, section `# ---- kinematic` |
| Dead-reckoning check (catches slow drift) | `features.py`: `build_features`, section `# ---- rolling consistency` (`dr_err_nm`) |
| ID-hijack check (impossible jumps, > 750 kt) | `features.py`: `build_features`, section `# ---- timing / identity` (`conflict_kt`) |
| RSSI corrected for range (paper Eq. 3) | `features.py`: `build_features`, section `# ---- signal strength` (`rssi_norm`) |
| Flood check (density, new tracks per cell) | `features.py`: `build_features`, section `# ---- density / flooding` |
| Model settings | `train.py`: `make_model` |
| Ablation feature sets | `train.py`: `feature_sets` |
| Alarm rule (paper Eq. 4) and how it is chosen | `alarm.py`: `Streams.alarm`, `choose_rule` |
| Attacks caught / clean-flight false alarms / delay | `alarm.py`: `Streams.evaluate` |
| Which 15 minutes the demo shows | `demo.py`: `rank_windows` |
| Guided-mode stops and captions | `demo.py`: `guided_stops` |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the paper

Raw data is not in the repository (about 2.5 GB). With it in `data/raw/`, these commands rebuild every
number, figure and the demo. The random seed (303) is fixed, so the results should come out the same.
The receiver's exact antenna location is kept out of the repository: put it in `receiver_location.json`
(`{"lat": ..., "lon": ...}`) in the project folder. Without it a rounded Daytona Beach location is used,
so range-based features, and the results, shift slightly (see `src/receiver_location.py`).

```bash
# 1. copy the receiver's snapshots from the Pi (one stream is much faster than ~150k small files)
ssh michael@adsb-pi.local 'cd adsb/raw/readsb-hist && tar -cf - 2026/11' | tar -xf - -C data/raw/local/readsb-hist

# 2. own-receiver pipeline (Nov 8-17)
python src/adsbx_loader.py data/raw/local/readsb-hist/2026/11 -o data/processed/local_nov08-17
python src/spoof_generator.py data/processed/local_nov08-17 -o data/labeled/local_nov08-17 --rssi on
python src/features.py data/labeled/local_nov08-17 -o data/features/local_nov08-17
python src/train.py data/features/local_nov08-17 --save-models        # -> results/local_nov08-17/

# 3. figures (add --paper for the column-width versions in results/figures_paper/)
python src/figures.py results/local_nov08-17 \
    --features data/features/local_nov08-17 --positions data/processed/local_nov08-17

# 4. cross-source test on OpenSky (needs an OpenSky account with historical-data access;
#    see the top of src/opensky_loader.py for the login setup). Times are UTC.
python src/opensky_loader.py --start "2026-11-05 14:00" --hours 6 -o data/processed/opensky_20261105
python src/spoof_generator.py data/processed/opensky_20261105 -o data/labeled/opensky_20261105 --rssi off
python src/features.py data/labeled/opensky_20261105 -o data/features/opensky_20261105 --rssi off
python src/cross_eval.py data/features/local_nov08-17 data/features/opensky_20261105

# 5. demo page and backup video: Dec 1-3 recording, scored by the Nov 8-17 models
mkdir -p data/raw/local/readsb-hist
ssh michael@adsb-pi.local 'cd adsb/raw/readsb-hist && tar -cf - 2026/12/01 2026/12/02 2026/12/03' | tar -xf - -C data/raw/local/readsb-hist
python src/adsbx_loader.py data/raw/local/readsb-hist/2026/12 -o data/processed/local_dec01-03
python src/spoof_generator.py data/processed/local_dec01-03 -o data/labeled/local_dec01-03 --rssi on --seed 303
python src/features.py data/labeled/local_dec01-03 -o data/features/local_dec01-03
python src/score_new.py data/features/local_dec01-03 -o results/local_dec01-03
python src/demo.py results/local_dec01-03 --labeled data/labeled/local_dec01-03 --start "2026-12-02 10:28"
python scripts/render_demo_video.py results/demo/replay_20261202_1028.html
```

Demo keys: Space play/pause, G guided mode, R reveal truth, 1/2/3 switch model, S results summary
(full list at the top of `src/demo.py`).

## Data sources

- **Own receiver** (all main results): FlightAware Pro Stick Plus and Raspberry Pi in Daytona Beach,
  FL, running readsb; snapshots every 5 s, with signal strength (RSSI).
- **OpenSky Network** historical state vectors (cross-source test only), https://opensky-network.org.
  M. Schäfer et al., "Bringing up OpenSky: A large-scale ADS-B sensor network for research," IPSN 2014.

Looked at early but not used in the final results: ADS-B Exchange sample data
(https://samples.adsbexchange.com) and Kaabouch, N., Ould Slimane, H., & Benouadah, S. (2022),
ADS-B Message Injection Attacks Dataset (V1), Mendeley Data, https://doi.org/10.17632/6fhw732ccz.1 (CC BY 4.0).
