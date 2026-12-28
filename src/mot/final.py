"""The one final test, on July to December 2025. Refuses to run a second time."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from mot import metrics, train
from mot.features import FUELS

GROUP = ["make", "model", "age_band"]
# A group is blended with this many average tests of its age, so a rare one isn't taken at its word.
PRIOR = 20


def lookup_risk(rows: str, split: str = "final") -> np.ndarray:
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


def run(rows: str, models: str, split: str = "final", least: int = 5_000) -> dict:
    import xgboost as xgb

    saved = Path(models) / "final.json"
    if saved.exists():
        raise RuntimeError(f"{saved} exists: the final test has already been run")

    path = f"{rows}/split={split}"
    results: dict = {}
    failed = None
    for name in ("xgboost", "without_history"):
        model = xgb.Booster(model_file=str(Path(models) / f"{name}.json"))
        names = train.MODELS[name][1]
        with tempfile.TemporaryDirectory() as scratch:
            test = train.load(path, names, scratch)
            risk = np.concatenate(
                [
                    model.predict(
                        xgb.DMatrix(np.array(test.x[i : i + train.SLICE]), feature_names=names)
                    )
                    for i in range(0, len(test.y), train.SLICE)
                ]
            )
        results[name] = metrics.summary(test.y, risk)
        if name == "xgboost":
            failed, best = test.y, risk
            results["calibration"] = metrics.calibration(failed, risk)
    results["lookup"] = metrics.summary(failed, lookup_risk(rows, split))

    groups = ds.dataset(path, format="parquet", exclude_invalid_files=True)
    columns = groups.to_table(columns=["make", "age_band", "fuel_code"])
    fuels = pa.array([*FUELS, "other"])
    results["by_make"] = by_group(columns["make"].combine_chunks(), failed, best, least)
    results["by_age"] = by_group(columns["age_band"].combine_chunks(), failed, best, least)
    fuel = fuels.take(pc.cast(columns["fuel_code"].combine_chunks(), pa.int32()))
    results["by_fuel"] = by_group(fuel, failed, best, least)

    saved.write_text(json.dumps(results, indent=2))
    for name in ("xgboost", "without_history", "lookup"):
        print(name, json.dumps(results[name]), flush=True)
    return results
