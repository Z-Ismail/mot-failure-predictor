"""What was already known about a car on the morning of each test."""

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from mot.defects import AREAS

LOOKBACK_DAYS = 1826  # five years, so a test in 2024 can look back to 2019
# A second full test soon after a fail is a repair check, not the car's yearly test.
FOLLOW_UP_DAYS = 60

DEFECT_COLUMNS = ["faults", "warnings", "dangerous_faults"] + [
    f"{kind}_{area}" for area in AREAS for kind in ("faults", "warnings")
]
# What is kept from the test before the last one.
BEFORE = ["failed", "faults", "warnings"]


def add_history(tests: DataFrame, defects: DataFrame) -> DataFrame:
    """One row per yearly test, with features drawn only from tests on earlier days.

    The window ends the day before the test, so neither the test itself nor another test on the
    same day can reach its own features.
    """
    full = tests.where("is_full_test").join(defects, "test_id", "left")
    # A test with no fault or warning lines has none recorded, which means zero.
    full = full.fillna(0, subset=DEFECT_COLUMNS).withColumn(
        "day", F.datediff("test_date", F.lit("2000-01-01").cast("date"))
    )
    past = Window.partitionBy("vehicle_id").orderBy("day").rangeBetween(-LOOKBACK_DAYS, -1)
    # test_id breaks ties when a car has two tests on the same earlier day.
    fixed = (F.col("test_result") == "PRS").cast("int").alias("fixed")
    latest = F.max(F.struct("day", "test_id", "failed", "miles", fixed, *DEFECT_COLUMNS)).over(past)
    # The one before the last is what the last test itself could look back on.
    its_last = F.struct("last.day", *[f"last.{c}" for c in BEFORE]).alias("its_last")
    before = F.max(F.struct("day", "test_id", its_last)).over(past)["its_last"]
    remembered = F.col("day") - F.col("before.day") <= LOOKBACK_DAYS

    out = (
        full.withColumn("past_tests", F.count("test_id").over(past))
        .withColumn("past_fails", F.coalesce(F.sum("failed").over(past), F.lit(0)))
        .withColumn("last", latest)
        .withColumn("before", before)
        .withColumn("before", F.when(remembered, F.col("before")))
    )
    days_since = F.col("day") - F.col("last.day")
    miles_since = F.col("miles") - F.col("last.miles")
    follow_up = (F.col("last.failed") == 1) & (days_since <= FOLLOW_UP_DAYS)
    return (
        out.withColumn("days_since_last", days_since)
        # A lower reading than last time is a typing error or a changed odometer.
        .withColumn("miles_since_last", F.when(miles_since >= 0, miles_since))
        .withColumn("last_failed", F.col("last.failed"))
        .withColumn("last_fixed", F.col("last.fixed"))
        .withColumns({f"last_{c}": F.col(f"last.{c}") for c in DEFECT_COLUMNS})
        .withColumns({f"before_{c}": F.col(f"before.{c}") for c in BEFORE})
        # What this test itself failed on: the answers, never used as features.
        .withColumns({f"failed_{a}": (F.col(f"faults_{a}") > 0).cast("int") for a in AREAS})
        .withColumn("is_follow_up", F.coalesce(follow_up, F.lit(False)))
        .where(~F.col("is_follow_up"))
        .drop("last", "before", "day", "is_follow_up", "is_full_test", *DEFECT_COLUMNS)
    )


def add_split(features: DataFrame) -> DataFrame:
    """Which job each test has. Time always runs forwards, from learning to checking.

    July to December 2025 was the final test of the first version. It has been seen, so nothing
    here may use it. Cars from the first exploratory trial are kept out of every check.
    """
    seen = F.col("vehicle_id") % 25 == 3
    day = F.col("test_date")
    split = (
        F.when(day < "2022-01-01", "history_only")
        .when(day < "2024-01-01", "rates")
        .when(day < "2025-01-01", "train")
        .when(day < "2025-04-01", "tune")
        .when(seen, "seen_in_trial")
        .when(day < "2025-07-01", "check")
        .otherwise("first_final")
    )
    return features.withColumn("split", split)
