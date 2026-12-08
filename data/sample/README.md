# Data sample

One day (Dec 2, 2026, UTC) of the Daytona Beach receiver's recording: the flights that
started that day, 296,909 positions from 2,415 flights. The full dataset is about 2.5 GB,
too large for the repository.

| File | Contents |
|---|---|
| `positions.parquet` | Cleaned genuine traffic (output of `src/adsbx_loader.py`) |
| `positions_labeled.parquet` | The same day with the five simulated attacks added (output of `src/spoof_generator.py`): 350,318 rows, 25% spoofed. `label` is 1 for spoofed rows; `attack_type` names the attack |
| `attacks.csv` | One row per simulated attack (950), with its parameters |
| `preview.csv` | 300 labeled rows (50 per class) to read in the browser |

Signal strength (`rssi`) is blank in this sample, because signal strength combined with aircraft
positions could be used to work out the antenna's private location. The published results
use it, so models trained on this sample will score differently.

## Using the sample

From the project folder, after the setup in the main README:

```bash
# rebuild the labeled file (optional)
python src/spoof_generator.py data/sample -o data/labeled/sample --rssi off --seed 303

# features, then training and evaluation
python src/features.py data/sample -o data/features/sample --rssi off
python src/train.py data/features/sample -o results/sample
```

To open a file directly:

```python
import pandas as pd
df = pd.read_parquet("data/sample/positions_labeled.parquet")
```

## Full dataset

The full set is rebuilt from the receiver's raw snapshots, which are stored off GitHub. The
commands are under "Reproducing the paper" in the [main README](../../README.md).
