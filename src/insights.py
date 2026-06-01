"""Travel-pattern insights for dashboards and analysis."""

from __future__ import annotations

import json

import pandas as pd

from .config import INSIGHTS_DIR, OUTPUT_DIR, TRAIN_DAY
from .data import load_train, parse_timestamp


def generate_insights() -> dict:
    train = load_train()
    train = parse_timestamp(train)
    day48 = train[train["day"] == TRAIN_DAY]

    insights = {}

    hourly = day48.groupby("hour")["demand"].agg(["mean", "std", "count"]).reset_index()
    peak_hour = int(hourly.loc[hourly["mean"].idxmax(), "hour"])
    insights["peak_hour_day48"] = peak_hour
    insights["hourly_demand"] = hourly.to_dict(orient="records")

    top_geo = (
        day48.groupby("geohash")["demand"]
        .mean()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )
    insights["top_demand_locations"] = top_geo.to_dict(orient="records")

    weather = (
        day48.groupby("Weather")["demand"]
        .mean()
        .sort_values(ascending=False)
        .to_dict()
    )
    insights["demand_by_weather"] = weather

    road = day48.groupby("RoadType")["demand"].mean().sort_values(ascending=False).to_dict()
    insights["demand_by_road_type"] = road

  # Low-demand slots may correlate with trip drop-offs (proxy for cancellation pressure)
    low_slots = hourly.nsmallest(5, "mean")[["hour", "mean"]].to_dict(orient="records")
    insights["low_demand_hours_proxy_cancellation_risk"] = low_slots

    lag_coverage = day48.groupby(["geohash", "timestamp"]).size().shape[0]
    insights["unique_spatiotemporal_cells_day48"] = int(lag_coverage)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    INSIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    path = INSIGHTS_DIR / "travel_patterns.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(insights, f, indent=2)
    print(f"Insights written: {path}")
    return insights
