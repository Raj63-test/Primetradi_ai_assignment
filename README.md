# MLOps Task 0 — OHLCV Batch Signal Job

A minimal, reproducible MLOps-style batch job that loads OHLCV data, computes a
rolling-mean-based binary trading signal, and writes structured metrics + logs.
Mirrors the batch-job pattern used in trading-signal pipelines (e.g. MetaStackerBandit).

## What it does

1. Loads and validates `config.yaml` (`seed`, `window`, `version`)
2. Sets the random seed for reproducibility
3. Loads and validates the input CSV (must contain a `close` column)
4. Computes a rolling mean on `close` over `window` rows
5. Derives a binary signal: `1` if `close > rolling_mean`, else `0`
6. Writes `metrics.json` (structured) and `run.log` (detailed logs)

## Requirements

- Python 3.9+
- `pip install -r requirements.txt`

## Local run

```bash
pip install -r requirements.txt
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

No paths are hard-coded — all four arguments are required and can point anywhere.

## Docker

Build:

```bash
docker build -t mlops-task .
```

Run:

```bash
docker run --rm mlops-task
```

The image bundles `data.csv` and `config.yaml` and runs the job with the exact
required CLI. It prints the final `metrics.json` contents to stdout and exits
`0` on success, non-zero on failure.

To use your own data/config with the same image:

```bash
docker run --rm -v $(pwd):/data mlops-task \
  python run.py --input /data/my_data.csv --config /data/my_config.yaml \
  --output /data/metrics.json --log-file /data/run.log
```

## Output: `metrics.json`

Success:

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 21,
  "seed": 42,
  "status": "success"
}
```

Error (always written, even on failure — file/CSV/config errors are caught and
reported, never left as an uncaught exception):

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found in input data"
}
```


## Files

| File | Purpose |
|---|---|
| `run.py` | Main batch job |
| `config.yaml` | Reproducibility config (`seed`, `window`, `version`) |
| `data.csv` | Sample OHLCV input (10,000 rows) |
| `requirements.txt` | Python dependencies |
| `Dockerfile` | Container build definition |
| `metrics.json` | Sample output from a successful run |
| `run.log` | Sample log from a successful run |