"""Trains on 2024, compares on early 2025, and keeps the better model.

The final months of 2025 are never read here. They are scored once, by a separate step.
"""

import json
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds

from mot import metrics
from mot.features import CAR, FEATURES, MODEL

SLICE = 1_000_000
ROUNDS = 500
STOP_AFTER = 25
SEED = 0
# A gap smaller than this in log loss counts as a tie, and XGBoost wins ties.
TIE = 0.0005


class Rows(NamedTuple):
    x: np.ndarray
    y: np.ndarray


XGB = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "eta": 0.1,
    "max_depth": 8,
    "min_child_weight": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "seed": SEED,
}
LGB = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.1,
    "num_leaves": 255,
    "min_data_in_leaf": 100,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "feature_fraction": 0.8,
    "seed": SEED,
    "verbose": -1,
}


def load(path: str, columns: list[str], scratch: str) -> Rows:
    """Copies one split to a flat file on local disk and maps it.

    All the rows together are bigger than the memory of a small machine. A mapped file lets the
    system keep only the pages in use.
    """
    data = ds.dataset(path, format="parquet", exclude_invalid_files=True)
    shape = (data.count_rows(), len(columns))
    x = np.memmap(Path(scratch) / f"{Path(path).name}.f32", np.float32, "w+", shape=shape)
    y = np.empty(shape[0], dtype=np.float32)
    at = 0
    for batch in data.to_batches(columns=[*columns, "failed"], batch_size=500_000):
        end = at + batch.num_rows
        for i, name in enumerate(columns):
            x[at:end, i] = batch.column(name).to_numpy(zero_copy_only=False)
        y[at:end] = batch.column("failed").to_numpy(zero_copy_only=False)
        at = end
    x.flush()
    del data
    pa.default_memory_pool().release_unused()
    return Rows(x, y)


def report_memory(stage: str) -> None:
    status = Path("/proc/self/status")
    if status.exists():
        kb = dict(line.split(":", 1) for line in status.read_text().splitlines() if ":" in line)
        held = int(kb["RssAnon"].split()[0]) / 1024**2
        print(f"{stage}: holding {held:.1f} GB", flush=True)


def _binned(rows: Rows, names: list[str], ref=None):
    """Hands XGBoost a slice at a time, so it only ever stores its one-byte version."""
    import xgboost as xgb

    class Slices(xgb.DataIter):
        def __init__(self):
            super().__init__()
            self.at = 0

        def next(self, input_data) -> bool:
            if self.at >= len(rows.y):
                return False
            end = self.at + SLICE
            input_data(
                data=np.array(rows.x[self.at : end, : len(names)]),
                label=rows.y[self.at : end],
                feature_names=names,
            )
            self.at = end
            return True

        def reset(self) -> None:
            self.at = 0

    return xgb.QuantileDMatrix(Slices(), ref=ref)


def fit_xgboost(train: Rows, tune: Rows, names: list[str]):
    import xgboost as xgb

    learn = _binned(train, names)
    check = _binned(tune, names, ref=learn)
    report_memory("rows binned")
    model = xgb.train(
        XGB,
        learn,
        ROUNDS,
        evals=[(check, "tune")],
        early_stopping_rounds=STOP_AFTER,
        verbose_eval=25,
    )
    report_memory("trained")
    model = model[: model.best_iteration + 1]
    return model, model.predict(check)


def fit_lightgbm(train: Rows, tune: Rows, names: list[str]):
    import lightgbm as lgb

    learn = lgb.Dataset(train.x, train.y, feature_name=names)
    check = lgb.Dataset(tune.x, tune.y, reference=learn, feature_name=names)
    calls = [lgb.early_stopping(STOP_AFTER, verbose=False), lgb.log_evaluation(25)]
    model = lgb.train(LGB, learn, ROUNDS, valid_sets=[check], callbacks=calls)
    report_memory("trained")
    parts = [model.predict(tune.x[i : i + SLICE]) for i in range(0, len(tune.y), SLICE)]
    return model, np.concatenate(parts)


def choose(results: dict[str, dict]) -> str:
    gap = results["xgboost"]["log_loss"] - results["lightgbm"]["log_loss"]
    return "lightgbm" if gap > TIE else "xgboost"


MODELS = {
    "xgboost": (fit_xgboost, FEATURES),
    "lightgbm": (fit_lightgbm, FEATURES),
    # The same model without the car's own history shows what the history is worth.
    "without_history": (fit_xgboost, [*CAR, *MODEL]),
}


def fit(name: str, rows: str, out: str) -> dict:
    """Trains one model and saves it with its results. Each runs as its own job task."""
    fitter, names = MODELS[name]
    started = time.monotonic()
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        train = load(f"{rows}/split=train", names, scratch)
        tune = load(f"{rows}/split=tune", names, scratch)
        print(f"learning from {len(train.y):,} tests, comparing on {len(tune.y):,}", flush=True)
        report_memory("rows loaded")
        model, risk = fitter(train, tune, names)
    if name == "lightgbm":
        (folder / f"{name}.txt").write_text(model.model_to_string())
        trees = model.best_iteration
    else:
        (folder / f"{name}.json").write_bytes(bytes(model.save_raw("json")))
        trees = model.num_boosted_rounds()
    result = metrics.summary(tune.y, risk) | {
        "trees": trees,
        "seconds": round(time.monotonic() - started),
        "calibration": metrics.calibration(tune.y, risk),
    }
    (folder / f"{name}.results.json").write_text(json.dumps(result, indent=2))
    print(name, json.dumps(result), flush=True)
    return result


def compare(out: str) -> dict:
    folder = Path(out)
    results = {n: json.loads((folder / f"{n}.results.json").read_text()) for n in MODELS}
    results["chosen"] = choose(results)
    (folder / "comparison.json").write_text(json.dumps(results, indent=2))
    for name in MODELS:
        shown = {k: v for k, v in results[name].items() if k != "calibration"}
        print(name, json.dumps(shown))
    print(f"chosen: {results['chosen']}")
    return results
