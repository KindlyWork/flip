"""Spatial-temporal feature engineering for demand forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pygeohash as pgh

from .config import VAL_DAY


def add_geohash_coords(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    lats, lons = [], []
    for gh in out["geohash"].astype(str):
        try:
            decoded = pgh.decode(gh)
            if hasattr(decoded, "latitude"):
                lat, lon = decoded.latitude, decoded.longitude
            else:
                lat, lon = decoded[0], decoded[1]
        except Exception:
            lat, lon = np.nan, np.nan
        lats.append(lat)
        lons.append(lon)
    out["lat"] = lats
    out["lon"] = lons
    for n in (2, 3, 4, 5):
        out[f"geo_{n}"] = out["geohash"].str[:n]
    return out


def add_cyclical_time(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["slot_sin"] = np.sin(2 * np.pi * out["slot_15"] / 96)
    out["slot_cos"] = np.cos(2 * np.pi * out["slot_15"] / 96)
    out["is_peak"] = out["hour"].isin([7, 8, 9, 17, 18, 19]).astype(int)
    out["is_night"] = ((out["hour"] >= 21) | (out["hour"] <= 5)).astype(int)
    return out


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["lanes_x_large"] = out["NumberofLanes"] * (out["LargeVehicles"] == "Allowed").astype(int)
    out["peak_x_lanes"] = out["is_peak"] * out["NumberofLanes"]
    out["is_highway"] = (out["RoadType"] == "Highway").astype(int)
    return out


def build_lag_lookup(day48: pd.DataFrame) -> pd.DataFrame:
    """Same geohash + timestamp demand from day 48 (strong predictor for day 49)."""
    keys = ["geohash", "timestamp"]
    lag = day48[keys + ["demand"]].drop_duplicates(subset=keys)
    lag = lag.rename(columns={"demand": "demand_d48"})
    return lag


def merge_lag(df: pd.DataFrame, lag: pd.DataFrame) -> pd.DataFrame:
    """Attach day-48 demand at same (geohash, timestamp) only for day-49 / test rows."""
    out = df.copy()
    out["demand_d48"] = np.nan
    out["has_d48_match"] = 0
    if "day" in out.columns:
        mask = out["day"] == VAL_DAY
    else:
        mask = pd.Series(True, index=out.index)
    if not mask.any():
        return out
    merged = out.loc[mask, ["geohash", "timestamp"]].merge(
        lag, on=["geohash", "timestamp"], how="left"
    )
    out.loc[mask, "demand_d48"] = merged["demand_d48"].values
    out.loc[mask, "has_d48_match"] = merged["demand_d48"].notna().astype(int).values
    return out


def fit_aggregates(day48: pd.DataFrame) -> dict:
    """Location and time aggregates from training day only."""
    agg = {}
    agg["geo_mean"] = day48.groupby("geohash")["demand"].mean()
    agg["geo_std"] = day48.groupby("geohash")["demand"].std().fillna(0)
    agg["geo_hour_mean"] = day48.groupby(["geohash", "hour"])["demand"].mean()
    agg["geo_slot_mean"] = day48.groupby(["geohash", "slot_15"])["demand"].mean()
    agg["hour_mean"] = day48.groupby("hour")["demand"].mean()
    agg["slot_mean"] = day48.groupby("slot_15")["demand"].mean()
    agg["global_mean"] = float(day48["demand"].mean())
    return agg


def apply_aggregates(df: pd.DataFrame, agg: dict) -> pd.DataFrame:
    out = df.copy()
    out["geo_mean"] = out["geohash"].map(agg["geo_mean"])
    out["geo_std"] = out["geohash"].map(agg["geo_std"]).fillna(0)
    out = out.merge(
        agg["geo_hour_mean"].reset_index(name="geo_hour_mean"),
        on=["geohash", "hour"],
        how="left",
    )
    out = out.merge(
        agg["geo_slot_mean"].reset_index(name="geo_slot_mean"),
        on=["geohash", "slot_15"],
        how="left",
    )
    out["hour_mean"] = out["hour"].map(agg["hour_mean"])
    out["slot_mean"] = out["slot_15"].map(agg["slot_mean"])
    for col in ("geo_mean", "geo_hour_mean", "geo_slot_mean", "hour_mean", "slot_mean"):
        out[col] = out[col].fillna(agg["global_mean"])
    return out


def encode_categoricals(
    df: pd.DataFrame, cat_maps: dict | None = None
) -> tuple[pd.DataFrame, dict]:
    """Label-encode categoricals; build maps on first call."""
    out = df.copy()
    cat_cols = [
        "RoadType",
        "LargeVehicles",
        "Landmarks",
        "Weather",
        "geo_2",
        "geo_3",
        "geo_4",
        "geo_5",
    ]
    maps = cat_maps or {}
    for col in cat_cols:
        if col not in out.columns:
            continue
        out[col] = out[col].astype(str)
        if col not in maps:
            cats = sorted(out[col].unique())
            maps[col] = {c: i for i, c in enumerate(cats)}
        out[f"{col}_enc"] = out[col].map(maps[col]).fillna(-1).astype(int)
    return out, maps


FEATURE_COLS = [
    "hour",
    "minute",
    "minutes",
    "slot_15",
    "hour_sin",
    "hour_cos",
    "slot_sin",
    "slot_cos",
    "is_peak",
    "is_night",
    "lat",
    "lon",
    "NumberofLanes",
    "Temperature",
    "temp_missing",
    "lanes_x_large",
    "peak_x_lanes",
    "is_highway",
    "demand_d48",
    "has_d48_match",
    "geo_mean",
    "geo_std",
    "geo_hour_mean",
    "geo_slot_mean",
    "hour_mean",
    "slot_mean",
    "RoadType_enc",
    "LargeVehicles_enc",
    "Landmarks_enc",
    "Weather_enc",
    "geo_2_enc",
    "geo_3_enc",
    "geo_4_enc",
    "geo_5_enc",
]


def build_features(
    df: pd.DataFrame,
    day48: pd.DataFrame,
    *,
    cat_maps: dict | None = None,
    fill_maps: dict | None = None,
    temp_fill: float | None = None,
    lag: pd.DataFrame | None = None,
    agg: dict | None = None,
) -> tuple[pd.DataFrame, dict, dict, float, pd.DataFrame, dict]:
    """Full feature pipeline; returns frame + artifacts for test."""
    from .data import impute_categoricals, impute_temperature, parse_timestamp

    out, fill_maps = impute_categoricals(df, fill_maps)
    out, temp_fill = impute_temperature(out, temp_fill)
    out = parse_timestamp(out)
    out = add_geohash_coords(out)
    out = add_cyclical_time(out)
    out = add_interactions(out)

    if lag is None:
        lag = build_lag_lookup(day48)
    out = merge_lag(out, lag)

    day48_parsed = parse_timestamp(day48.copy())
    if agg is None:
        agg = fit_aggregates(day48_parsed)
    out = apply_aggregates(out, agg)

    out, cat_maps = encode_categoricals(out, cat_maps)

    if "demand_d48" in out.columns:
        fallback = out["geo_slot_mean"].fillna(out["geo_hour_mean"]).fillna(out["geo_mean"])
        out["demand_d48"] = out["demand_d48"].fillna(fallback)

    for col in FEATURE_COLS:
        if col not in out.columns:
            out[col] = 0.0
    out[FEATURE_COLS] = out[FEATURE_COLS].fillna(0)

    return out, cat_maps, fill_maps, temp_fill, lag, agg
