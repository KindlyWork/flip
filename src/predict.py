"""Generate competition submission from trained models."""

from __future__ import annotations

import pandas as pd

from .config import OUTPUT_DIR, SUBMISSION_PATH, TRAIN_DAY, VAL_DAY
from .data import load_test
from .features import FEATURE_COLS, build_features
from .train import TrainedModels, fit_full_and_validate, predict_ensemble, train_ensemble


def retrain_on_all_days(data: dict) -> TrainedModels:
    """Retrain on full train (day 48 + 49) for final test predictions."""
    import numpy as np

    from .data import parse_timestamp
    from .features import fit_aggregates

    full = data["full_train"]
    day48 = full[full["day"] == TRAIN_DAY]

    agg = fit_aggregates(parse_timestamp(day48.copy()))
    X_all, cat_maps, fill_maps, temp_fill, lag, _ = build_features(full, day48, agg=agg)
    y_all = full["demand"].values

    idx49 = np.where(full["day"].values == VAL_DAY)[0]
    n_val = max(500, int(0.15 * len(idx49)))
    val_idx = np.array(idx49[-n_val:])
    train_idx = np.setdiff1d(np.arange(len(full)), val_idx)

    X_tr = X_all.iloc[train_idx][FEATURE_COLS]
    y_tr = y_all[train_idx]
    X_va = X_all.iloc[val_idx][FEATURE_COLS]
    y_va = y_all[val_idx]

    models, _ = train_ensemble(X_tr, y_tr, X_va, y_va)
    data["cat_maps"] = cat_maps
    data["fill_maps"] = fill_maps
    data["temp_fill"] = temp_fill
    data["lag"] = lag
    data["agg"] = agg
    data["day48_raw"] = day48
    return models


def build_test_matrix(data: dict) -> pd.DataFrame:
    test = load_test()
    X_test, _, _, _, _, _ = build_features(
        test,
        data["day48_raw"],
        cat_maps=data["cat_maps"],
        fill_maps=data["fill_maps"],
        temp_fill=data["temp_fill"],
        lag=data["lag"],
        agg=data["agg"],
    )
    return X_test


def write_submission(models: TrainedModels, data: dict) -> pd.DataFrame:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X_test = build_test_matrix(data)
    preds = predict_ensemble(models, X_test[FEATURE_COLS])
    sub = pd.DataFrame({"Index": X_test["Index"].astype(int), "demand": preds})
    sub.to_csv(SUBMISSION_PATH, index=False)
    return sub


def run() -> dict:
    models, score, data = fit_full_and_validate()
    print(f"Day-49 validation R2: {data['val_r2']:.4f}")
    print(f"Estimated leaderboard score: {score:.2f}")

    final_models = retrain_on_all_days(data)
    sub = write_submission(final_models, data)
    print(f"Submission saved: {SUBMISSION_PATH} ({len(sub)} rows)")
    return {"val_score": score, "submission": sub, "data": data}
