# ADS-B Message Injection Attacks Dataset — source

Downloaded from Mendeley Data (identified Oct 29, 2026 by matching file names, row count and columns).

- Title: ADS-B Message Injection Attacks Dataset (Version 1)
- Authors: Hadjar Ould Slimane, Selma Benouadah, Naima Kaabouch — University of North Dakota
- Published: 17 March 2022, Mendeley Data
- DOI: 10.17632/6fhw732ccz.1
- URL: https://data.mendeley.com/datasets/6fhw732ccz/1
- License: CC BY 4.0 (free to use with attribution)

## Contents
- `Dataset.csv` — 22,316 messages. Legitimate messages from the OpenSky Network plus simulated injected messages.
  Columns: OpenSky state-vector fields + `rss` (received signal strength) + `doppler` (Doppler shift) + `label`.
- `Receiver messages.csv` — 270 raw messages from the selected receiver (no label).

## Labels (`label` column)
| Value | Meaning | Count |
|---|---|---|
| 0 | Legitimate | 11,158 |
| 1 | Path modification | 2,790 |
| 2 | Ghost aircraft injection | 5,579 |
| 3 | Velocity drift | 2,789 |

## Citation (APA)
Kaabouch, N., Ould Slimane, H., & Benouadah, S. (2022). *ADS-B Message Injection Attacks Dataset* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/6fhw732ccz.1
