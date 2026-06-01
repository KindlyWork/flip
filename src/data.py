"""Load and clean traffic demand datasets."""

from __future__ import annotations

import pandas as pd

from .config import SAMPLE_SUB_PATH, TEST_PATH, TRAIN_DAY, TRAIN_PATH, VAL_DAY


def load_train() -> pd.DataFrame:
    return pd.read_csv(TRAIN_PATH)


def load_test() -> pd.DataFrame:
    return pd.read_csv(TEST_PATH)


def load_sample_submission() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_SUB_PATH)


def parse_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """Parse 'H:M' timestamp into hour, minute, and minutes since midnight."""
    out = df.copy()
    parts = out["timestamp"].astype(str).str.split(":", expand=True)
    out["hour"] = parts[0].astype(int)
    out["minute"] = parts[1].astype(int)
    out["minutes"] = out["hour"] * 60 + out["minute"]
    out["slot_15"] = (out["minutes"] // 15).astype(int)
    return out


def impute_categoricals(
    df: pd.DataFrame, fill_maps: dict | None = None
) -> tuple[pd.DataFrame, dict]:
    """Fill missing road/weather fields; return updated frame and fill maps for test."""
    out = df.copy()
    cat_cols = ["RoadType", "LargeVehicles", "Landmarks", "Weather"]
    maps = fill_maps or {}
    for col in cat_cols:
        if col not in out.columns:
            continue
        if col not in maps:
            mode = out[col].mode(dropna=True)
            maps[col] = mode.iloc[0] if len(mode) else "Unknown"
        out[col] = out[col].fillna(maps[col])
    if "NumberofLanes" in out.columns:
        if "NumberofLanes" not in maps:
            maps["NumberofLanes"] = int(out["NumberofLanes"].median())
        out["NumberofLanes"] = out["NumberofLanes"].fillna(maps["NumberofLanes"])
    return out, maps


def impute_temperature(
    df: pd.DataFrame, temp_fill: float | None = None
) -> tuple[pd.DataFrame, float]:
    out = df.copy()
    if temp_fill is None:
        temp_fill = float(out["Temperature"].median()) if out["Temperature"].notna().any() else 20.0
    out["Temperature"] = out["Temperature"].fillna(temp_fill)
    out["temp_missing"] = df["Temperature"].isna().astype(int)
    return out, temp_fill


def split_train_val(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Temporal split: day 48 train, day 49 validation (matches test distribution)."""
    d48 = train[train["day"] == TRAIN_DAY].copy()
    d49 = train[train["day"] == VAL_DAY].copy()
    return d48, d49
