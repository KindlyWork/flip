# Traffic Demand Prediction — System Design

## 1. Problem mapping

| Hackathon ask | System component |
|---------------|------------------|
| Predict traffic **demand** | Regression ensemble (`src/train.py`, `src/predict.py`) |
| Travel **patterns** | Hourly / geohash aggregates (`src/insights.py`) |
| Booking / trip behavior (proxy) | Peak vs off-peak, road type, weather demand profiles |
| Trip cancellation (proxy) | Low-demand time slots flagged as cancellation-risk windows |

## 2. Architecture

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────────────┐
│ train.csv   │────▶│ Data layer       │────▶│ Feature engineering   │
│ test.csv    │     │ parse, impute    │     │ spatial + temporal    │
└─────────────┘     └──────────────────┘     └──────────┬──────────┘
                                                          │
                        ┌─────────────────────────────────┼────────────────────────┐
                        ▼                                 ▼                        ▼
                 ┌──────────────┐              ┌─────────────────┐        ┌────────────────┐
                 │ Insights JSON│              │ LightGBM        │        │ CatBoost       │
                 │ (patterns)   │              └────────┬────────┘        └───────┬────────┘
                 └──────────────┘                       │                          │
                                                        └──────────┬───────────────┘
                                                                   ▼
                                                        ┌─────────────────┐
                                                        │ Weighted blend  │
                                                        │ submission.csv  │
                                                        └─────────────────┘
```

## 3. Data strategy

- **Train / validation:** Day 48 → train, Day 49 → validation (matches test: all rows are day 49).
- **No random K-fold** — avoids optimistic scores when the test day is unseen.
- **No external datasets** — only competition `train.csv` / `test.csv`.

## 4. Feature engineering

| Feature group | Description |
|---------------|-------------|
| **Lag (day 48)** | `demand_d48` = demand at same `(geohash, timestamp)` on day 48 |
| **Spatial** | Decoded lat/lon, geohash prefixes (2–5 chars) |
| **Temporal** | Hour, 15-min slot, cyclical sin/cos, peak/night flags |
| **Aggregates** | Per-geohash, geohash×hour, geohash×slot means (from day 48 only) |
| **Context** | Road type, lanes, weather, temperature (imputed + missing flags) |
| **Interactions** | Peak × lanes, highway flag, lanes × large vehicles |

## 5. Models

- **LightGBM** + **CatBoost** regressors (~3500 trees, tuned depth/regularization).
- **Blend weight** chosen on day-49 validation to maximize R².
- Predictions clipped to ≥ 0.

## 6. Evaluation (local)

`score = max(0, 100 × R²)` on day-49 holdout from `train.csv`.

## 7. Outputs

| Path | Content |
|------|---------|
| `outputs/submission.csv` | 41,778 × 2 for HackerEarth upload |
| `outputs/insights/travel_patterns.json` | Peak hours, top locations, weather/road profiles |

## 8. How to run

```bash
pip install -r requirements.txt
python run_pipeline.py
```

## 9. Tools

Python 3.12, pandas, NumPy, scikit-learn, LightGBM, CatBoost, pygeohash.
