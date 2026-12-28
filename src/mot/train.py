"""Trains on 2024 and stops on January to March 2025.

The months used for checking are never read here. They are scored once, by a separate step.
"""

import json
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from mot import metrics
from mot.defects import AREAS
from mot.features import CAR, FEATURES, MODEL

SLICE = 1_000_000
ROUNDS = 600
STOP_AFTER = 25
# The eight fault models learn from every fourth car, about 8 million tests, to keep the run short.
SHARE = 4


class Rows(NamedTuple):
    x: np.ndarray
    y: np.ndarray  # one column per answer


SETTINGS = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "eta": 0.1,
    "max_depth": 8,
    "min_child_weight": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "seed": 0,
}
MODELS = {
    "xgboost": FEATURES,
    # The same model without the car's own history shows what the history is worth.
    "without_history": [*CAR, *MODEL],
}


def load(
    path: str,
    columns: list[str],
    scratch: str,
    answers: tuple[str, ...] = ("failed",),
    where: pc.Expression | None = None,
) -> Rows:
    """Copies one split to a flat file on local disk and maps it.

    All the rows together are bigger than the memory of a small machine. A mapped file lets the
    system keep only the pages in use.
    """
    data = ds.dataset(path, format="parquet", exclude_invalid_files=True)
    shape = (data.count_rows(filter=where), len(columns))
    x = np.memmap(Path(scratch) / f"{Path(path).name}.f32", np.float32, "w+", shape=shape)
    y = np.empty((shape[0], len(answers)), dtype=np.float32)
    at = 0
    wanted = [*columns, *answers]
    for batch in data.to_batches(columns=wanted, batch_size=500_000, filter=where):
        end = at + batch.num_rows
        for target, names in ((x, columns), (y, answers)):
            for i, name in enumerate(names):
                target[at:end, i] = batch.column(name).to_numpy(zero_copy_only=False)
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
                data=np.array(rows.x[self.at : end]),
                label=rows.y[self.at : end, 0],
                feature_names=names,
            )
            self.at = end
            return True

        def reset(self) -> None:
            self.at = 0

    return xgb.QuantileDMatrix(Slices(), ref=ref)


def _fit(learn, stop, settings: dict):
    """Trains until the stopping months get no better, then corrects the overall level."""
    import xgboost as xgb

    model = xgb.train(
        settings,
        learn,
        ROUNDS,
        evals=[(stop, "tune")],
        early_stopping_rounds=STOP_AFTER,
        verbose_eval=25,
    )
    model = model[: model.best_iteration + 1]
    score = model.predict(stop, output_margin=True)
    # Fail rates drift from year to year, so risks learned from 2024 sit a little high in 2025.
    model.set_attr(shift=repr(metrics.level_shift(stop.get_label(), score)))
    return model, metrics.chance(score + float(model.attr("shift")))


def predict(model, x: np.ndarray) -> np.ndarray:
    """Risks for many rows, a slice at a time, with the level correction applied."""
    import xgboost as xgb

    # Models from the first version have no correction.
    shift = float(model.attr("shift") or 0)
    parts = [
        model.predict(
            xgb.DMatrix(np.array(x[i : i + SLICE]), feature_names=model.feature_names),
            output_margin=True,
        )
        for i in range(0, len(x), SLICE)
    ]
    return metrics.chance(np.concatenate(parts) + shift)


def _save(model, name: str, folder: Path) -> None:
    (folder / f"{name}.ubj").write_bytes(bytes(model.save_raw("ubj")))


def fit(name: str, rows: str, out: str) -> dict:
    """Trains one model and saves it with its results. Each runs as its own job task."""
    names = MODELS[name]
    started = time.monotonic()
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        train = load(f"{rows}/split=train", names, scratch)
        tune = load(f"{rows}/split=tune", names, scratch)
        print(f"learning from {len(train.y):,} tests, stopping on {len(tune.y):,}", flush=True)
        learn = _binned(train, names)
        stop = _binned(tune, names, ref=learn)
        report_memory("rows binned")
        model, risk = _fit(learn, stop, SETTINGS)
    _save(model, name, folder)
    failed = tune.y[:, 0]
    result = metrics.summary(failed, risk) | {
        "trees": model.num_boosted_rounds(),
        "shift": float(model.attr("shift")),
        "seconds": round(time.monotonic() - started),
        "calibration": metrics.calibration(failed, risk),
    }
    (folder / f"{name}.results.json").write_text(json.dumps(result, indent=2))
    print(name, json.dumps(result), flush=True)
    return result


def fit_faults(rows: str, out: str) -> dict:
    """One model per area of the car: the chance that it fails on its brakes, its tyres, ..."""
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    answers = tuple(f"failed_{a}" for a in AREAS)
    some = pc.equal(pc.bit_wise_and(pc.field("vehicle_id"), SHARE - 1), 0)
    settings = SETTINGS | {"max_depth": 6}
    results = {}
    with tempfile.TemporaryDirectory() as scratch:
        train = load(f"{rows}/split=train", FEATURES, scratch, answers, some)
        tune = load(f"{rows}/split=tune", FEATURES, scratch, answers, some)
        print(f"learning from {len(train.y):,} tests, stopping on {len(tune.y):,}", flush=True)
        learn = _binned(train, FEATURES)
        stop = _binned(tune, FEATURES, ref=learn)
        report_memory("rows binned")
        for i, area in enumerate(AREAS):
            learn.set_label(train.y[:, i])
            stop.set_label(tune.y[:, i])
            model, risk = _fit(learn, stop, settings)
            _save(model, f"faults_{area}", folder)
            results[area] = metrics.summary(tune.y[:, i], risk) | {
                "learned_rate": float(train.y[:, i].mean()),
                "trees": model.num_boosted_rounds(),
            }
            print(area, json.dumps(results[area]), flush=True)
    (folder / "faults.results.json").write_text(json.dumps(results, indent=2))
    return results
