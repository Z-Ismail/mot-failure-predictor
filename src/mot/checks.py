"""Checks that stop the pipeline instead of passing bad data on."""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


class CheckFailed(Exception):
    pass


def require(ok: bool, message: str) -> None:
    if not ok:
        raise CheckFailed(message)


def check_row_count(table: DataFrame, expected: int, name: str) -> int:
    actual = table.count()
    require(actual == expected, f"{name}: expected {expected:,} rows, found {actual:,}")
    return actual


def check_clean(tests: DataFrame) -> dict[str, int]:
    row = tests.agg(
        F.count("*").alias("rows"),
        F.count_if(F.col("test_id").isNull()).alias("no_test_id"),
        F.count_if(F.col("vehicle_id").isNull()).alias("no_vehicle_id"),
        F.count_if(F.col("test_date").isNull()).alias("no_date"),
        F.count_if(F.year("test_date") != F.col("source_year")).alias("wrong_year"),
    ).first()
    stats = row.asDict()
    require(stats["rows"] > 0, "clean tests: no rows")
    for key in ("no_test_id", "no_vehicle_id", "no_date", "wrong_year"):
        require(stats[key] == 0, f"clean tests: {stats[key]:,} rows with {key}")
    repeats = tests.groupBy("test_id").count().where("count > 1").limit(1).count()
    require(repeats == 0, "clean tests: the same test_id appears more than once")
    return stats


def check_areas(areas: DataFrame) -> None:
    named = areas.where("area <> 'other'").select("area").distinct().count()
    require(named == 8, f"rule areas: expected 8 named areas, found {named}")
