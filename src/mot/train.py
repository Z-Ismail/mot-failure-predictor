"""Trains on 2024, compares on early 2025, and keeps the better model.

The final months of 2025 are never read here. They are scored once, by a separate step.
"""

import json
import time
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds

from mot import metrics
from mot.features import CAR, FEATURES, MODEL

ROUNDS = 800
STOP_AFTER = 25
SEED = 0
# A gap smaller than this in log loss counts as a tie, and XGBoost wins ties.
TIE = 0.0005

XGB = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "eta": 0.08,
    "max_depth": 8,
    "min_child_weight": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "seed": SEED,
}
LGB = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.08,
    "num_leaves": 255,
    "min_data_in_leaf": 100,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "feature_fraction": 0.8,
    "seed": SEED,
    "verbose": -1,
}


def load(path: str, columns: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Reads one split into a single float32 array, a batch at a time to keep memory flat."""
    data = ds.dataset(path, format="parquet", exclude_invalid_files=True)
    x = np.empty((data.count_rows(), len(columns)), dtype=np.float32)
    y = np.empty(len(x), dtype=np.float32)
    at = 0
    for batch in data.to_batches(columns=[*columns, "failed"], batch_size=500_000):
        end = at + batch.num_rows
        for i, name in enumerate(columns):
            x[at:end, i] = batch.column(name).to_numpy(zero_copy_only=False)
        y[at:end] = batch.column("failed").to_numpy(zero_copy_only=False)
        at = end
    return x, y


def fit_xgboost(train, tune, names: list[str]):
    import xgboost as xgb

    learn = xgb.QuantileDMatrix(train[0], train[1], feature_names=names)
    check = xgb.QuantileDMatrix(tune[0], tune[1], feature_names=names, ref=learn)
    model = xgb.train(
        XGB,
        learn,
        ROUNDS,
        evals=[(check, "tune")],
        early_stopping_rounds=STOP_AFTER,
        verbose_eval=50,
    )
    model = model[: model.best_iteration + 1]
    return model, model.predict(check)


def fit_lightgbm(train, tune, names: list[str]):
    import lightgbm as lgb

    learn = lgb.Dataset(train[0], train[1], feature_name=names)
    check = lgb.Dataset(tune[0], tune[1], reference=learn, feature_name=names)
    stop = lgb.early_stopping(STOP_AFTER, verbose=False)
    model = lgb.train(LGB, learn, ROUNDS, valid_sets=[check], callbacks=[stop])
    return model, model.predict(tune[0])


def choose(results: dict[str, dict]) -> str:
    gap = results["xgboost"]["log_loss"] - results["lightgbm"]["log_loss"]
    return "lightgbm" if gap > TIE else "xgboost"


def run(rows: str, out: str) -> dict:
    train = load(f"{rows}/split=train", FEATURES)
    tune = load(f"{rows}/split=tune", FEATURES)
    print(f"learning from {len(train[1]):,} tests, comparing on {len(tune[1]):,}", flush=True)

    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    results: dict = {}
    for name, fit in (("xgboost", fit_xgboost), ("lightgbm", fit_lightgbm)):
        started = time.monotonic()
        model, risk = fit(train, tune, FEATURES)
        results[name] = metrics.summary(tune[1], risk) | {"seconds": time.monotonic() - started}
        print(name, results[name], flush=True)
        if name == "xgboost":
            model.save_model(folder / "xgboost.json")
            results["calibration"] = metrics.calibration(tune[1], risk)
        else:
            (folder / "lightgbm.txt").write_text(model.model_to_string())
        del model

    # The same model without the car's own history shows what the history is worth.
    short = [*CAR, *MODEL]
    keep = len(short)  # they come first in FEATURES
    _, risk = fit_xgboost((train[0][:, :keep], train[1]), (tune[0][:, :keep], tune[1]), short)
    results["without_history"] = metrics.summary(tune[1], risk)
    print("without_history", results["without_history"], flush=True)

    results["chosen"] = choose(results)
    (folder / "comparison.json").write_text(json.dumps(results, indent=2))
    print(f"chosen: {results['chosen']}")
    return results
