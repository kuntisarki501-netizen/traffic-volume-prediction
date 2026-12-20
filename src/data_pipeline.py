"""
Data pipeline: raw traffic data -> clean dataset.

Usage (from the project root):
    python src/data_pipeline.py
    python src/data_pipeline.py --input data/raw/Metro_Interstate_Traffic_Volume.csv \
                                --output data/processed/traffic_clean.csv
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths (pathlib, relative to the project root, so it works on any computer)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "traffic_clean.csv"

# ---------------------------------------------------------------------------
# Cleaning rules (all in one place, easy to change and document)
# ---------------------------------------------------------------------------
EXPECTED_COLUMNS = [
    "holiday", "temp", "rain_1h", "snow_1h", "clouds_all",
    "weather_main", "weather_description", "date_time", "traffic_volume",
]
MIN_VALID_TEMP_K = 200.0   # about -73 °C; anything lower is a sensor error
MAX_VALID_RAIN_MM = 100.0  # more than 100 mm of rain in one hour is not realistic

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("data_pipeline")


def load_raw(path: Path) -> pd.DataFrame:
    """Read the raw CSV and check that the expected columns exist."""
    log.info("Loading raw data from %s", path)
    df = pd.read_csv(path, parse_dates=["date_time"])
    missing_cols = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Raw data is missing columns: {missing_cols}")
    log.info("Loaded %d rows, %d columns", *df.shape)
    return df


def remove_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that are completely identical."""
    before = len(df)
    df = df.drop_duplicates()
    log.info("Removed %d exact duplicate rows", before - len(df))
    return df


def mark_invalid_values(df: pd.DataFrame) -> pd.DataFrame:
    """Turn impossible sensor values into missing values (NaN) so they can be filled later."""
    df = df.copy()
    bad_temp = df["temp"] < MIN_VALID_TEMP_K
    bad_rain = df["rain_1h"] > MAX_VALID_RAIN_MM
    df.loc[bad_temp, "temp"] = np.nan
    df.loc[bad_rain, "rain_1h"] = np.nan
    log.info("Marked %d impossible temperatures and %d impossible rain values as missing",
             bad_temp.sum(), bad_rain.sum())
    return df


def spread_holidays(df: pd.DataFrame) -> pd.DataFrame:
    """The raw data labels a holiday only on its first hour (midnight).
    Copy the label to every hour of that date, and add an is_holiday flag."""
    df = df.copy()
    df["date"] = df["date_time"].dt.date
    holiday_by_date = (df.dropna(subset=["holiday"])
                         .drop_duplicates("date")
                         .set_index("date")["holiday"])
    df["holiday"] = df["date"].map(holiday_by_date).fillna("No holiday")
    df["is_holiday"] = (df["holiday"] != "No holiday").astype(int)
    log.info("Holiday labels spread to %d rows (%d holiday dates)",
             df["is_holiday"].sum(), holiday_by_date.size)
    return df.drop(columns="date")


def one_row_per_hour(df: pd.DataFrame) -> pd.DataFrame:
    """Some hours appear several times with different weather descriptions.
    Keep one row per hour: average the numbers, keep the first weather label."""
    before = len(df)
    df = (df.sort_values("date_time")
            .groupby("date_time", as_index=False)
            .agg(holiday=("holiday", "first"),
                 is_holiday=("is_holiday", "first"),
                 temp=("temp", "mean"),
                 rain_1h=("rain_1h", "mean"),
                 snow_1h=("snow_1h", "mean"),
                 clouds_all=("clouds_all", "mean"),
                 weather_main=("weather_main", "first"),
                 weather_description=("weather_description", "first"),
                 traffic_volume=("traffic_volume", "first")))
    log.info("Merged repeated hours: %d rows -> %d rows (one per hour)", before, len(df))
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values with a clear rule for each column."""
    df = df.copy()
    log.info("Missing values before filling:\n%s", df.isna().sum()[df.isna().sum() > 0])

    # Target: rows without a target cannot be used for training
    df = df.dropna(subset=["traffic_volume"])

    # Temperature: interpolate from neighbouring hours (time-aware), then median as a fallback
    df = df.set_index("date_time")
    df["temp"] = df["temp"].interpolate(method="time", limit_direction="both")
    df = df.reset_index()
    df["temp"] = df["temp"].fillna(df["temp"].median())

    # Rain, snow, clouds: no measurement usually means none, so 0
    for col in ["rain_1h", "snow_1h", "clouds_all"]:
        df[col] = df[col].fillna(0)

    # Text columns
    df["holiday"] = df["holiday"].fillna("No holiday")
    df["weather_main"] = df["weather_main"].fillna("Unknown")
    df["weather_description"] = df["weather_description"].fillna("unknown")

    remaining = int(df.isna().sum().sum())
    log.info("Missing values after filling: %d", remaining)
    return df


def remove_suspicious_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Zero cars in an hour on a major highway is almost certainly a counter failure."""
    before = len(df)
    df = df[df["traffic_volume"] > 0]
    log.info("Removed %d hours with zero traffic", before - len(df))
    return df


def report_gaps(df: pd.DataFrame) -> None:
    """Log gaps in the timeline. Gaps are not filled (we do not invent traffic counts)."""
    gaps = df["date_time"].sort_values().diff()
    n_gaps = int((gaps > pd.Timedelta("1h")).sum())
    log.info("Timeline gaps (> 1 hour): %d; largest gap: %s", n_gaps, gaps.max())


def save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    log.info("Saved clean data: %d rows, %d columns -> %s", *df.shape, path)


def run_pipeline(input_path: Path = RAW_PATH, output_path: Path = PROCESSED_PATH) -> pd.DataFrame:
    """Run every cleaning step in order and save the result."""
    df = load_raw(input_path)
    df = remove_exact_duplicates(df)
    df = mark_invalid_values(df)
    df = spread_holidays(df)
    df = one_row_per_hour(df)
    df = handle_missing_values(df)
    df = remove_suspicious_rows(df)
    report_gaps(df)
    save(df, output_path)
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean the raw traffic dataset.")
    parser.add_argument("--input", type=Path, default=RAW_PATH, help="Path to the raw CSV")
    parser.add_argument("--output", type=Path, default=PROCESSED_PATH, help="Where to save the clean CSV")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args.input, args.output)