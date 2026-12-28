"""Bronze to silver: typed values, one row per car test, impossible values set aside."""

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

CAR_CLASS = "4"
FULL_TEST = "NT"
# PRS means the car failed but was fixed within the hour, so as presented it was a fail.
FAILED = ("F", "PRS")
DECIDED = ("P", *FAILED)

# One vehicle_id holds over 1,400 tests of unrelated vehicles, so it can't be one car.
SHARED_VEHICLE_IDS = (223981155,)

MAX_MILES = 500_000


def _int(name: str) -> Column:
    return F.expr(f"try_cast(trim({name}) AS INT)")


def _long(name: str) -> Column:
    return F.expr(f"try_cast(trim({name}) AS BIGINT)")


def _date(name: str) -> Column:
    return F.expr(f"try_cast(trim({name}) AS DATE)")


def clean_results(bronze: DataFrame) -> DataFrame:
    """All decided tests on cars and light vans, first tests and retests alike."""
    miles = _int("test_mileage")
    cc = _int("cylinder_capacity")
    first_use = _date("first_use_date")
    typed = bronze.select(
        _long("test_id").alias("test_id"),
        _long("vehicle_id").alias("vehicle_id"),
        _date("test_date").alias("test_date"),
        F.trim("test_class_id").alias("test_class_id"),
        F.trim("test_type").alias("test_type"),
        F.trim("test_result").alias("test_result"),
        # Zero means the odometer wasn't read.
        F.when((miles > 0) & (miles <= MAX_MILES), miles).alias("miles"),
        F.trim("postcode_area").alias("postcode_area"),
        F.upper(F.trim("make")).alias("make"),
        F.upper(F.trim("model")).alias("model"),
        F.trim("fuel_type").alias("fuel_type"),
        F.when(cc > 0, cc).alias("engine_cc"),
        first_use.alias("first_use_date"),
        "source_year",
    )
    # 1 January 1971 is the licensing agency's stand-in for an unknown date.
    known = (F.col("first_use_date") != F.lit("1971-01-01").cast("date")) & (
        F.col("first_use_date") <= F.col("test_date")
    )
    return (
        typed.where(F.col("test_class_id") == CAR_CLASS)
        .where(F.col("test_result").isin(*DECIDED))
        .where(~F.col("vehicle_id").isin(*SHARED_VEHICLE_IDS))
        .withColumn("first_use_date", F.when(known, F.col("first_use_date")))
        .withColumn("age_days", F.datediff("test_date", "first_use_date"))
        .withColumn("failed", F.col("test_result").isin(*FAILED).cast("int"))
        .withColumn("is_full_test", F.col("test_type") == FULL_TEST)
        .drop("test_class_id")
    )
