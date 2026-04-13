# Hybrid IDS for Windows

This project trains a hybrid intrusion detection system on the official UNSW-NB15 train/test split, then uses the trained models to score live Windows network behavior in real time.

## What it does

- Trains a `RandomForestClassifier` to recognize known attack patterns.
- Trains an `IsolationForest` on normal traffic to flag suspicious behavioral deviations.
- Monitors live Windows activity using `psutil.net_connections()` and `psutil.net_io_counters()`.
- Produces one unified alert stream:
  - `HIGH`: known attack pattern predicted by the classifier
  - `MEDIUM`: behavioral anomaly detected by the anomaly model
  - `OK`: normal traffic

## Feature strategy

The training pipeline intentionally uses a subset of UNSW-NB15 features that can be approximated from live Windows telemetry:

- `dur`
- `spkts`
- `dpkts`
- `sbytes`
- `dbytes`
- `rate`
- `proto`
- `service`
- `connection_count`
- `established_connection_count`

The official UNSW split does not expose a raw destination-port column, so the final working model uses `service` instead. For the UNSW dataset, `connection_count` is learned from `ct_dst_ltm` and `established_connection_count` is approximated from `ct_srv_dst` (with fallbacks if needed). During live monitoring, `service` is inferred from the dominant remote port and the connection counters are approximated using current active and established socket counts.

## Project layout

- `build.py`: creates the folder structure and checks for dataset files
- `trainer.py`: trains the supervised and anomaly models
- `live_monitor.py`: extracts live Windows network features
- `hybrid_ids.py`: main integrated runtime loop
- `utils.py`: shared constants, preprocessing, metadata, and logging helpers
- `data/`: put the official CSV files here
- `models/`: saved model artifacts
- `logs/`: runtime alert logs

## Setup

1. Install Python 3.10.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Put these official UNSW files in `data/`:

- `UNSW_NB15_training-set.csv`
- `UNSW_NB15_testing-set.csv`

4. Bootstrap the folders if needed:

```bash
python build.py
```

## Train the models

```bash
python trainer.py
```

This saves:

- `models/preprocessor.pkl`
- `models/supervised_model.pkl`
- `models/anomaly_model.pkl`
- `models/metadata.json`
- `models/training_report.json`

## Run live detection

```bash
python hybrid_ids.py
```

For a short test run:

```bash
python hybrid_ids.py --interval 1 --max-iterations 5
```

Example output:

```text
Hybrid IDS Running...
[2026-04-12 14:20:10] [OK] Normal traffic
[2026-04-12 14:20:13] [MEDIUM] Behavioral anomaly detected
[2026-04-12 14:20:16] [HIGH] Reconnaissance attack suspected
```

Alerts are also appended to `logs/alerts.csv`.

## Demo HIGH Alerts (Safe, For Presentation)

This does not attack anything. It simply replays real UNSW-NB15 testing-set rows for an attack label through your trained models and prints `[HIGH]` alerts.

```bash
python hybrid_ids.py --demo-label Reconnaissance --interval 1 --max-iterations 15
```

## Web Dashboard

Run the IDS in one terminal, and the dashboard in another:

```bash
streamlit run dashboard.py
```

## Test Anomaly Detection

1. Terminal A (run the IDS):

```bash
python hybrid_ids.py --interval 1
```

2. Terminal B (generate abnormal traffic bursts):

HTTP burst (often triggers `MEDIUM` due to spikes in bytes/packets):

```bash
python traffic_test.py http-burst --url https://example.com --requests 800 --concurrency 40
```

TCP scan (often triggers `MEDIUM` due to unusual connection patterns):

```bash
python traffic_test.py tcp-scan --host 127.0.0.1 --ports 1-2048 --timeout 0.02
```

Then check Terminal A for `[MEDIUM] Behavioral anomaly detected`, and inspect `logs/alerts.csv`.

## Test All Decision Outcomes (Deterministic)

This replays rows from the official UNSW-NB15 **testing** split through your saved models, so you can see `OK`/`MEDIUM`/`HIGH` counts and confirm the decision logic works.

```bash
python replay_test.py --per-class 300
```

## Notes

- The live detector works on polling windows rather than packet capture, so it is lightweight and Windows-friendly.
- If the model files are missing, `hybrid_ids.py` automatically runs offline training first.
- Run the terminal with appropriate privileges if `psutil` cannot inspect some connections.
