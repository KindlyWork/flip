# Traffic Demand Prediction System

End-to-end ML system for **Gridlock Hackathon 2.0** (Flipkart × HackerEarth): predict normalized traffic demand and export travel-pattern insights.

## Quick start

```bash
pip install -r requirements.txt
python run_pipeline.py
```

Outputs:

- `outputs/submission.csv` — upload to HackerEarth
- `outputs/insights/travel_patterns.json` — pattern summaries

See [APPROACH.md](APPROACH.md) for full system design.

## Project layout

```
flip/
├── data/dataset/          # train.csv, test.csv, sample_submission.csv
├── src/
│   ├── config.py          # paths and constants
│   ├── data.py            # load, parse time, impute
│   ├── features.py        # spatial-temporal features
│   ├── train.py           # LightGBM + CatBoost ensemble
│   ├── predict.py         # submission generation
│   └── insights.py        # travel-pattern analytics
├── run_pipeline.py        # main entry point
├── requirements.txt
└── APPROACH.md
```

## Metric

`score = max(0, 100 × R²(actual, predicted))`
