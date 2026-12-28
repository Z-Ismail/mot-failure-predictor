"""Turns yearly tests into the numbers a model learns from."""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from mot.history import DEFECT_COLUMNS

CAR = ["age_years", "miles", "miles_per_year", "engine_cc", "month"]
MODEL = ["model_rate", "make_rate", "area_rate", "fuel_code"]
HISTORY = [
    "past_tests",
    "past_fails",
    "days_since_last",
    "miles_since_last",
    "last_failed",
    *[f"last_{c}" for c in DEFECT_COLUMNS],
]
FEATURES = [*CAR, *MODEL, *HISTORY]

FUELS = {"PE": 0, "DI": 1, "HY": 2, "EL": 3, "ED": 4}
MAX_AGE_BAND = 25
# How many average tests a group is blended with, so a rare model stays near the average.
PRIOR = 50


# Stands for "not known", such as the last mileage of a car with no earlier test. A real number
# instead of a gap lets XGBoost store one byte per value, which is what makes every row fit.
UNKNOWN = -1.0
RATES = ("model_rate", "make_rate", "area_rate")


def filled(name: str) -> float:
    """What a gap becomes: average for a group rate, otherwise unknown."""
    return 0.0 if name in RATES else UNKNOWN


def _with_age(rows: DataFrame) -> DataFrame:
    years = F.col("age_days") / 365.25
    band = F.least(F.floor(years), F.lit(MAX_AGE_BAND)).cast("int")
    return rows.withColumn("age_years", years).withColumn("age_band", F.coalesce(band, F.lit(-1)))


def group_rates(past: DataFrame, keys: list[str], name: str) -> DataFrame:
    """How much more or less often a group failed than other cars of the same age.

    Ages are compared like with like, so an old-fashioned model isn't marked down for being old.
    """
    by_age = past.groupBy("age_band").agg(F.avg("failed").alias("expected"))
    joined = past.join(F.broadcast(by_age), "age_band")
    extra = F.sum(F.col("failed") - F.col("expected"))
    return joined.groupBy(*keys).agg((extra / (F.count("*") + F.lit(PRIOR))).alias(name))


def rate_tables(yearly: DataFrame) -> dict[str, DataFrame]:
    """Group rates from 2022 and 2023 only, so no learning or testing row feeds them."""
    past = _with_age(yearly.where("split = 'history_only'"))
    return {
        "model_rate": group_rates(past, ["make", "model"], "model_rate"),
        "make_rate": group_rates(past, ["make"], "make_rate"),
        "area_rate": group_rates(past, ["postcode_area"], "area_rate"),
    }


def model_rows(yearly: DataFrame, rates: dict[str, DataFrame]) -> DataFrame:
    rows = _with_age(yearly.where("split <> 'history_only'"))
    rows = rows.join(F.broadcast(rates["model_rate"]), ["make", "model"], "left")
    rows = rows.join(F.broadcast(rates["make_rate"]), ["make"], "left")
    rows = rows.join(F.broadcast(rates["area_rate"]), ["postcode_area"], "left")
    fuel = F.lit(len(FUELS))
    for code, number in FUELS.items():
        fuel = F.when(F.col("fuel_type") == code, number).otherwise(fuel)
    rows = (
        rows.withColumn("miles_per_year", F.col("miles") / F.greatest("age_years", F.lit(1.0)))
        .withColumn("month", F.month("test_date"))
        .withColumn("fuel_code", fuel)
    )
    return rows.select(
        "test_id",
        "vehicle_id",
        "split",
        "make",
        "model",
        "age_band",
        F.col("failed").cast("int"),
        *[
            F.coalesce(F.col(c).cast("float"), F.lit(filled(c)).cast("float")).alias(c)
            for c in FEATURES
        ],
    )
