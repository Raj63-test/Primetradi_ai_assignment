
import argparse
import io
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
REQUIRED_CONFIG_KEYS = ("seed", "window", "version")





def setup_logging(log_file:str) -> logging.Logger:
    logger = logging.getLogger("mlops_task")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt = "%Y-%m-%d %H:%M:%S"
    )
    file_handler = logging.FileHandler(log_file,mode="w")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    return logger

def write_metrics(output_path: str, payload: dict) -> None:
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


def load_and_validate_config(config_path: str, logger: logging.Logger) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise ValueError(f"Config file not found: {config_path}")

    try:
        with open(path, "r") as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML in config file: {e}")

    if not isinstance(config, dict):
        raise ValueError("Invalid config structure: expected a YAML mapping/object")

    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in config]
    if missing:
        raise ValueError(f"Config missing required field(s): {', '.join(missing)}")

    if not isinstance(config["seed"], int):
        raise ValueError("Config field 'seed' must be an integer")
    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError("Config field 'window' must be a positive integer")
    if not isinstance(config["version"], str) or not config["version"]:
        raise ValueError("Config field 'version' must be a non-empty string")

    logger.info(
        "Config loaded + validated: seed=%s window=%s version=%s",
        config["seed"], config["window"], config["version"],
    )
    return config


def load_and_validate_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise ValueError(f"Input file not found: {input_path}")

    if path.stat().st_size == 0:
        raise ValueError(f"Input file is empty: {input_path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise ValueError(f"Input file is empty or has no parsable columns: {input_path}")
    except pd.errors.ParserError as e:
        raise ValueError(f"Invalid CSV format: {e}")

   
    if df.shape[1] == 1 and "," in str(df.columns[0]):
        logger.info(
            "Detected quoted-whole-row CSV format; re-parsing with outer quotes stripped"
        )
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            raw_lines = f.read().splitlines()

        cleaned_lines = []
        for line in raw_lines:
            stripped = line.strip()
            if len(stripped) >= 2 and stripped[0] == '"' and stripped[-1] == '"':
                stripped = stripped[1:-1]
            cleaned_lines.append(stripped)

        try:
            df = pd.read_csv(io.StringIO("\n".join(cleaned_lines)))
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
            raise ValueError(f"Invalid CSV format after quote-stripping: {e}")

    if df.empty:
        raise ValueError(f"Input file has no data rows: {input_path}")

    if "close" not in df.columns:
        raise ValueError("Required column 'close' not found in input data")

    if not pd.api.types.is_numeric_dtype(df["close"]):
        try:
            df["close"] = pd.to_numeric(df["close"])
        except (ValueError, TypeError):
            raise ValueError("Column 'close' contains non-numeric values")

    logger.info("Rows loaded: %d", len(df))
    return df


def process(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.Series:
    
  
    logger.info("Computing rolling mean (window=%d) on 'close'", window)
    rolling_mean = df["close"].rolling(window=window, min_periods=window).mean()

    logger.info("Generating binary signal (close > rolling_mean)")
    signal = (df["close"] > rolling_mean).astype(float)
    signal[rolling_mean.isna()] = np.nan 

    return signal


def main():
    parser = argparse.ArgumentParser(description="MLOps-style OHLCV batch signal job")
    parser.add_argument("--input", required=True, help="Path to input OHLCV CSV")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--output", required=True, help="Path to write metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to write run log")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)
    start_time = time.perf_counter()
    logger.info("Job start")

    version_fallback = "unknown"

    try:
        config = load_and_validate_config(args.config, logger)
        version_fallback = config["version"]

        np.random.seed(config["seed"])
        logger.info("Random seed set: %d", config["seed"])

        df = load_and_validate_dataset(args.input, logger)

        signal = process(df, config["window"], logger)

        rows_processed = len(df)
        signal_rate = float(signal.dropna().mean()) if signal.notna().any() else 0.0
        latency_ms = int(round((time.perf_counter() - start_time) * 1000))

        metrics = {
            "version": config["version"],
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": config["seed"],
            "status": "success",
        }

        logger.info(
            "Metrics summary: rows_processed=%d signal_rate=%.4f latency_ms=%d",
            rows_processed, signal_rate, latency_ms,
        )

        write_metrics(args.output, metrics)
        logger.info("Job end | status=success")
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as e:
        logger.exception("Job failed: %s", e)
        error_metrics = {
            "version": version_fallback,
            "status": "error",
            "error_message": str(e),
        }
        write_metrics(args.output, error_metrics)
        logger.info("Job end | status=error")
        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()