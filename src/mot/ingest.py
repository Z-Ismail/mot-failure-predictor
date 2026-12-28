"""Raw files to bronze tables: every value kept as text, one layout for all years."""

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from mot.sources import ITEM_COLUMNS, RESULT_COLUMNS, layout_for


def _read(spark: SparkSession, path: str, year: int) -> DataFrame:
    # Every column is read as text; the header decides the names, so column order can change.
    reader = spark.read.options(**layout_for(year).options()).option("inferSchema", "false")
    return reader.option("recursiveFileLookup", "true").csv(path)


def read_results(spark: SparkSession, path: str, year: int) -> DataFrame:
    raw = _read(spark, path, year)
    return raw.select(*RESULT_COLUMNS, F.lit(year).alias("source_year"))


def read_items(spark: SparkSession, path: str, year: int) -> DataFrame:
    raw = _read(spark, path, year)
    # The location column was renamed in 2024.
    raw = raw.withColumnRenamed("mot_test_rfr_location_type_id", "location_id")
    return raw.select(*ITEM_COLUMNS, F.lit(year).alias("source_year"))


def read_lookup(spark: SparkSession, path: str) -> DataFrame:
    return (
        spark.read.option("header", "true")
        .option("escape", '"')
        .option("multiLine", "true")
        .csv(path)
    )
