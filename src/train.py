"""Train gradient-boosting ensemble with temporal validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import r2_score

from .config import RANDOM_STATE, TRAIN_DAY
from .data import load_test, load_train, split_train_val
from .features import FEATURE_COLS, build_features


@dataclass
class TrainedModels:
    lgbm: LGBMRegressor
    catboost: CatBoostRegressor
    lgbm_weight: float = 0.5


def _lgbm_params() -> dict:
    return dict(
        n_estimators=3500,
        learning_rate=0.03,
        max_depth=10,
        num_leaves=127,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )


def _catboost_params() -> dict:
    return dict(
        iterations=3500,
        learning_rate=0.03,
        depth=8,
        l2_leaf_reg=5,
        random_seed=RANDOM_STATE,
        verbose=0,
        loss_function="RMSE",
    )


def train_ensemble(
    X_train,
    y_train: np.ndarray,
    X_val,
    y_val: np.ndarray,
) -> tuple[TrainedModels, float]:
    lgbm = LGBMRegressor(**_lgbm_params())
    lgbm.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="l2",
        feature_name=list(FEATURE_COLS),
    )

    cat = CatBoostRegressor(**_catboost_params())
    cat.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=False)

    pred_l = lgbm.predict(X_val)
    pred_c = cat.predict(X_val)
    best_w = 0.5
    best_r2 = -1.0
    for w in np.arange(0.35, 0.66, 0.05):
        blend = w * pred_l + (1 - w) * pred_c
        r2 = r2_score(y_val, blend)
        if r2 > best_r2:
            best_r2 = r2
            best_w = float(w)

    models = TrainedModels(lgbm=lgbm, catboost=cat, lgbm_weight=best_w)
    return models, best_r2


def prepare_training_data():
    """Build features; validate on day-48 hours that match the test time window."""
    train = load_train()
    test = load_test()
    day48, day49 = split_train_val(train)
    test_slots = set(test["timestamp"].unique())
    d48_train = day48[~day48["timestamp"].isin(test_slots)].copy()
    d48_val = day48[day48["timestamp"].isin(test_slots)].copy()

    X_tr, cat_maps, fill_maps, temp_fill, lag, agg = build_features(d48_train, day48)
    X_va, _, _, _, _, _ = build_features(
        d48_val,
        day48,
        cat_maps=cat_maps,
        fill_maps=fill_maps,
        temp_fill=temp_fill,
        lag=lag,
        agg=agg,
    )

    return {
        "day48": day48,
        "day49": day49,
        "d48_train": d48_train,
        "d48_val": d48_val,
        "X_train": X_tr[FEATURE_COLS],
        "y_train": d48_train["demand"].values,
        "X_val": X_va[FEATURE_COLS],
        "y_val": d48_val["demand"].values,
        "cat_maps": cat_maps,
        "fill_maps": fill_maps,
        "temp_fill": temp_fill,
        "lag": lag,
        "agg": agg,
        "full_train": train,
        "day48_raw": train[train["day"] == TRAIN_DAY],
    }


def predict_ensemble(models: TrainedModels, X) -> np.ndarray:
    pred = models.lgbm_weight * models.lgbm.predict(X) + (1 - models.lgbm_weight) * models.catboost.predict(X)
    return np.clip(pred, 0, None)


def fit_full_and_validate() -> tuple[TrainedModels, float, dict]:
    data = prepare_training_data()
    models, val_r2 = train_ensemble(data["X_train"], data["y_train"], data["X_val"], data["y_val"])
    score = max(0.0, 100.0 * val_r2)
    data["models"] = models
    data["val_r2"] = val_r2
    data["val_score"] = score
    return models, score, data
