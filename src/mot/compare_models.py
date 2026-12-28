"""Fail rates and usual faults per car model, at the same age and mileage."""

import json
from pathlib import Path

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from mot.defects import AREAS
from mot.features import FAULT_RATES

AGES = [(3, 5), (6, 8), (9, 11), (12, 14), (15, 19)]
MILES = [(0, 30), (30, 60), (60, 90), (90, 120), (120, 200)]  # thousands
# With 500 tests, chance alone moves a fail rate by about 4 points either way.
LEAST_TESTS = 500
RECENT = "split NOT IN ('history_only', 'rates')"


def _band(value: Column, bands: list[tuple[int, int]], last_included: bool) -> Column:
    out = F.lit(None).cast("int")
    for i, (low, high) in enumerate(bands):
        top = value < (high + 1 if last_included else high)
        out = F.when((value >= low) & top, i).otherwise(out)
    return out


def compare(yearly: DataFrame, defects: DataFrame) -> DataFrame:
    """One row per model, age band and mileage band. Uses the 2024 and 2025 tests."""
    recent = yearly.where(RECENT).where("model <> 'UNCLASSIFIED'")
    banded = (
        recent.withColumn("age", _band(F.col("age_days") / 365.25, AGES, True))
        .withColumn("mileage", _band(F.col("miles") / 1000, MILES, False))
        .where("age IS NOT NULL AND mileage IS NOT NULL")
        .select("test_id", "make", "model", "age", "mileage", "failed")
    )
    faults = defects.select("test_id", *[f"faults_{a}" for a in AREAS])
    joined = banded.join(faults, "test_id", "left")
    # Of the cars that failed, how many had a fault in this area.
    reasons = [
        F.round(
            F.count_if((F.col("failed") == 1) & (F.col(f"faults_{a}") > 0))
            / F.greatest(F.sum("failed"), F.lit(1)),
            4,
        ).alias(a)
        for a in AREAS
    ]
    return (
        joined.groupBy("age", "mileage", "make", "model")
        .agg(F.count("*").alias("tests"), F.round(F.avg("failed"), 4).alias("rate"), *reasons)
        .where(F.col("tests") >= LEAST_TESTS)
    )


def average(yearly: DataFrame) -> DataFrame:
    """The same bands for all cars together, as the line to compare against."""
    recent = yearly.where(RECENT)
    return (
        recent.withColumn("age", _band(F.col("age_days") / 365.25, AGES, True))
        .withColumn("mileage", _band(F.col("miles") / 1000, MILES, False))
        .where("age IS NOT NULL AND mileage IS NOT NULL")
        .groupBy("age", "mileage")
        .agg(F.count("*").alias("tests"), F.round(F.avg("failed"), 4).alias("rate"))
    )


def export(rows: DataFrame, overall: DataFrame, rates: dict[str, DataFrame], out: str) -> None:
    """Small files the app reads, so it never has to start a warehouse."""
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    models = {
        "ages": AGES,
        "miles": MILES,
        "areas": list(AREAS),
        "average": [list(r) for r in overall.orderBy("age", "mileage").collect()],
        "rows": [list(r) for r in rows.orderBy("make", "model", "age", "mileage").collect()],
    }
    (folder / "models.json").write_text(json.dumps(models, separators=(",", ":")))
    known = rows.select("make", "model").distinct()
    model_rate = rates["model_rate"].join(known, ["make", "model"])
    # Garages have typed thousands of odd makes. The app only offers the ones compared above.
    make_rate = rates["make_rate"].join(known.select("make").distinct(), "make")
    lookups = {
        "model_rate": [
            [r.make, r.model, *[round(r[n], 5) for n in ("model_rate", *FAULT_RATES)]]
            for r in model_rate.orderBy("make", "model").collect()
        ],
        "make_rate": [list(r) for r in make_rate.orderBy("make").collect()],
        "area_rate": [list(r) for r in rates["area_rate"].orderBy("postcode_area").collect()],
    }
    (folder / "rates.json").write_text(json.dumps(lookups, separators=(",", ":")))
