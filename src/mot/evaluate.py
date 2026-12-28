"""Compares the new version with the first one on April to June 2025. Runs once.

Neither version learned from these tests. The first version did use them to decide when to stop
training, which can only flatter it. Cars from the early trials are left out for both.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from mot import metrics, train
from mot.defects import AREAS
from mot.features import FAULT_RATES, FEATURES, FUELS

GROUP = ["make", "model", "age_band"]
# A group is blended with this many average tests of its age, so a rare one isn't taken at its word.
PRIOR = 20


def lookup_risk(rows: str, split: str = "check") -> np.ndarray:
    """The simple rival: how often this make, model and age failed in 2024."""
    learn = ds.dataset(f"{rows}/split=train", format="parquet", exclude_invalid_files=True)
    counts = (
        learn.to_table(columns=[*GROUP, "failed"])
        .group_by(GROUP)
        .aggregate([("failed", "sum"), ("failed", "count")])
        .to_pandas()
    )
    by_age = counts.groupby("age_band")[["failed_sum", "failed_count"]].sum()
    average = by_age["failed_sum"] / by_age["failed_count"]
    usual = counts["age_band"].map(average)
    counts["risk"] = (counts["failed_sum"] + PRIOR * usual) / (counts["failed_count"] + PRIOR)
    table = counts.set_index(GROUP)["risk"]

    test = ds.dataset(f"{rows}/split={split}", format="parquet", exclude_invalid_files=True)
    parts = []
    for batch in test.to_batches(columns=GROUP, batch_size=1_000_000):
        cars = batch.to_pandas()
        risk = table.reindex(list(cars.itertuples(index=False, name=None))).to_numpy()
        usual = cars["age_band"].map(average).to_numpy()
        parts.append(np.where(np.isnan(risk), usual, risk))
    return np.concatenate(parts)


def by_group(names: pa.Array, failed: np.ndarray, risk: np.ndarray, least: int) -> list[dict]:
    """Actual and predicted fail rates per group, to show where the model is off."""
    table = pa.table({"group": names, "failed": failed, "risk": risk})
    done = table.group_by("group").aggregate(
        [("failed", "mean"), ("risk", "mean"), ("failed", "count")]
    )
    rows = [
        {
            "group": r["group"],
            "tests": r["failed_count"],
            "actual": r["failed_mean"],
            "predicted": r["risk_mean"],
        }
        for r in done.to_pylist()
        if r["failed_count"] >= least
    ]
    return sorted(rows, key=lambda r: -r["tests"])


def score_first_version(rows: str, models: str) -> tuple[np.ndarray, np.ndarray]:
    """The first version's risks for the same tests, from the rows it was built with."""
    import xgboost as xgb

    model = xgb.Booster(model_file=str(Path(models) / "xgboost.json"))
    trial_cars = pc.equal(
        pc.subtract(pc.field("vehicle_id"), pc.multiply(pc.divide(pc.field("vehicle_id"), 25), 25)),
        3,
    )
    same_tests = (pc.field("month") >= 4) & ~trial_cars
    with tempfile.TemporaryDirectory() as scratch:
        test = train.load(f"{rows}/split=tune", model.feature_names, scratch, where=same_tests)
        return test.y[:, 0], train.predict(model, test.x)


def score_faults(models: str, x: np.ndarray) -> np.ndarray:
    import xgboost as xgb

    risks = np.empty((len(x), len(AREAS)), dtype=np.float32)
    for i, area in enumerate(AREAS):
        model = xgb.Booster(model_file=str(Path(models) / f"faults_{area}.ubj"))
        risks[:, i] = train.predict(model, x)
    return risks


def run(rows: str, models: str, first_rows: str, first_models: str, least: int = 5_000) -> dict:
    import xgboost as xgb

    saved = Path(models) / "check.json"
    if saved.exists():
        raise RuntimeError(f"{saved} exists: the check has already been run")

    path = f"{rows}/split=check"
    results: dict = {}
    failed, risk = score_first_version(first_rows, first_models)
    results["first_version"] = metrics.summary(failed, risk)
    tests = len(failed)

    answers = ("failed", *[f"failed_{a}" for a in AREAS])
    with tempfile.TemporaryDirectory() as scratch:
        test = train.load(path, FEATURES, scratch, answers)
        if len(test.y) != tests:
            raise RuntimeError(f"the versions differ in tests: {tests:,} and {len(test.y):,}")
        failed, failed_on = test.y[:, 0], test.y[:, 1:]
        best = train.predict(xgb.Booster(model_file=str(Path(models) / "xgboost.ubj")), test.x)
        by_area = score_faults(models, test.x)
        of_model = np.array(test.x[:, [FEATURES.index(n) for n in FAULT_RATES]])
    results["new_version"] = metrics.summary(failed, best)
    results["calibration"] = metrics.calibration(failed, best)

    names = train.MODELS["without_history"]
    with tempfile.TemporaryDirectory() as scratch:
        test = train.load(path, names, scratch)
        model = xgb.Booster(model_file=str(Path(models) / "without_history.ubj"))
        results["without_history"] = metrics.summary(failed, train.predict(model, test.x))
    results["lookup"] = metrics.summary(failed, lookup_risk(rows))

    learned = json.loads((Path(models) / "faults.results.json").read_text())
    usual = np.array([learned[a]["learned_rate"] for a in AREAS], dtype=np.float32)
    results["faults"] = {
        "areas": {a: metrics.summary(failed_on[:, i], by_area[:, i]) for i, a in enumerate(AREAS)},
        "model": metrics.best_guesses(failed_on, by_area),
        # Two simple rivals: the commonest faults of all cars, and of this make and model.
        "commonest": metrics.best_guesses(failed_on, np.tile(usual, (tests, 1))),
        "commonest_for_model": metrics.best_guesses(failed_on, usual + of_model),
    }

    groups = ds.dataset(path, format="parquet", exclude_invalid_files=True)
    columns = groups.to_table(columns=["make", "age_band", "fuel_code"])
    results["by_make"] = by_group(columns["make"].combine_chunks(), failed, best, least)
    results["by_age"] = by_group(columns["age_band"].combine_chunks(), failed, best, least)
    fuel = pa.array([*FUELS, "other"]).take(
        pc.cast(columns["fuel_code"].combine_chunks(), pa.int32())
    )
    results["by_fuel"] = by_group(fuel, failed, best, least)

    saved.write_text(json.dumps(results, indent=2))
    for name in ("first_version", "new_version", "without_history", "lookup"):
        print(name, json.dumps(results[name]), flush=True)
    print("faults", json.dumps(results["faults"]), flush=True)
    return results
