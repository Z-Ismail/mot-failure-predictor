"""Fault and warning lines rolled up to one row per test."""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from mot.clean import CAR_CLASS

# Section names changed with the 2018 rules; both spellings map to one area.
AREAS = {
    "brakes": ("brakes", "brake performance"),
    "tyres": ("tyres",),
    "suspension": ("suspension",),
    "steering": ("steering",),
    "lights": ("lamps, reflectors and electrical equipment",),
    "body": ("body, chassis, structure", "body, structure and general items"),
    "emissions": ("noise, emissions and leaks", "exhaust, fuel and emissions"),
    "visibility": ("visibility", "driver's view of the road"),
}

FAULT_CODES = ("F", "P")  # P: a fault repaired within the hour
WARNING_CODES = ("A", "M")  # advisories, and minor defects that don't fail the car


def rule_areas(item_detail: DataFrame, item_group: DataFrame) -> DataFrame:
    """Which area of the car each rejection reason belongs to."""
    detail = item_detail.where(F.trim("test_class_id") == CAR_CLASS).select(
        F.expr("try_cast(rfr_id AS INT)").alias("rfr_id"),
        F.expr("try_cast(test_item_set_section_id AS INT)").alias("section_id"),
    )
    group = item_group.where(F.trim("test_class_id") == CAR_CLASS).select(
        F.expr("try_cast(test_item_id AS INT)").alias("section_id"),
        F.lower(F.trim("item_name")).alias("section"),
    )
    area = F.lit("other")
    for name, sections in AREAS.items():
        area = F.when(F.col("section").isin(*sections), F.lit(name)).otherwise(area)
    return (
        detail.dropDuplicates(["rfr_id"])
        .join(group.dropDuplicates(["section_id"]), "section_id", "left")
        .select("rfr_id", area.alias("area"))
    )


def defects_per_test(items: DataFrame, areas: DataFrame) -> DataFrame:
    typed = items.select(
        F.expr("try_cast(trim(test_id) AS BIGINT)").alias("test_id"),
        F.expr("try_cast(trim(rfr_id) AS INT)").alias("rfr_id"),
        F.trim("rfr_type_code").alias("code"),
        (F.trim("dangerous_mark") == "D").alias("dangerous"),
    ).join(F.broadcast(areas), "rfr_id", "left")

    fault = F.col("code").isin(*FAULT_CODES)
    warning = F.col("code").isin(*WARNING_CODES)
    counts = [
        F.count_if(fault).alias("faults"),
        F.count_if(warning).alias("warnings"),
        F.count_if(F.coalesce("dangerous", F.lit(False))).alias("dangerous_faults"),
    ]
    for name in AREAS:
        here = F.col("area") == name
        counts.append(F.count_if(fault & here).alias(f"faults_{name}"))
        counts.append(F.count_if(warning & here).alias(f"warnings_{name}"))
    return typed.groupBy("test_id").agg(*counts)
