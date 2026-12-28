import pytest

from mot import checks, clean, defects
from mot.sources import RESULT_COLUMNS

BASE = {
    "test_id": "1",
    "vehicle_id": "10",
    "test_date": "2024-03-01",
    "test_class_id": "4",
    "test_type": "NT",
    "test_result": "P",
    "test_mileage": "50000",
    "postcode_area": "LS",
    "make": "FORD",
    "model": "FIESTA",
    "colour": "BLUE",
    "fuel_type": "PE",
    "cylinder_capacity": "1242",
    "first_use_date": "2014-03-01",
}


def bronze(spark, *changes):
    rows = [{**BASE, "test_id": str(i + 1), **c} for i, c in enumerate(changes)]
    schema = ", ".join(f"{c} STRING" for c in RESULT_COLUMNS) + ", source_year INT"
    data = [tuple(r[c] for c in RESULT_COLUMNS) + (int(r["test_date"][:4]),) for r in rows]
    return spark.createDataFrame(data, schema)


def cleaned(spark, *changes):
    return clean.clean_results(bronze(spark, *changes)).orderBy("test_id").collect()


def test_a_car_fixed_within_the_hour_counts_as_failed(spark):
    got = cleaned(spark, {"test_result": "P"}, {"test_result": "F"}, {"test_result": "PRS"})
    assert [r.failed for r in got] == [0, 1, 1]


def test_keeps_only_decided_tests_on_real_cars(spark):
    got = cleaned(
        spark,
        {},
        {"test_class_id": "2"},
        {"test_result": "ABR"},
        {"vehicle_id": "223981155"},
    )
    assert [r.test_id for r in got] == [1]


def test_impossible_values_become_unknown(spark):
    got = cleaned(
        spark,
        {"test_mileage": "0"},
        {"test_mileage": "999999"},
        {"test_mileage": ""},
        {"first_use_date": "1971-01-01"},
        {"first_use_date": "2030-01-01"},
        {"cylinder_capacity": ""},
    )
    assert [r.miles for r in got[:3]] == [None, None, None]
    assert [r.age_days for r in got[3:5]] == [None, None]
    assert got[5].engine_cc is None
    assert got[0].age_days == 3653


def test_checks_stop_on_a_repeated_test(spark):
    rows = clean.clean_results(bronze(spark, {"test_id": "5"}, {"test_id": "5"}))
    with pytest.raises(checks.CheckFailed, match="more than once"):
        checks.check_clean(rows)


def test_checks_stop_on_a_date_that_cannot_be_read(spark):
    rows = bronze(spark, {}).withColumn("test_date", clean.F.lit("not a date"))
    with pytest.raises(checks.CheckFailed, match="no_date"):
        checks.check_clean(clean.clean_results(rows))


def test_defects_are_counted_by_area_across_old_and_new_rules(spark):
    detail = spark.createDataFrame(
        [("1", "4", "5430"), ("2", "4", "20003"), ("3", "4", "20449"), ("4", "4", "501")],
        "rfr_id STRING, test_class_id STRING, test_item_set_section_id STRING",
    )
    group = spark.createDataFrame(
        [
            ("5430", "4", "Brakes"),
            ("20003", "4", "Brakes"),
            ("20449", "4", "Tyres"),
            ("501", "4", "Towbars"),
        ],
        "test_item_id STRING, test_class_id STRING, item_name STRING",
    )
    items = spark.createDataFrame(
        [
            ("9", "1", "F", None),
            ("9", "2", "P", "D"),
            ("9", "3", "A", None),
            ("9", "4", "M", None),
            ("9", "77", "F", None),
        ],
        "test_id STRING, rfr_id STRING, rfr_type_code STRING, dangerous_mark STRING",
    )
    got = defects.defects_per_test(items, defects.rule_areas(detail, group)).first()
    assert (got.faults, got.warnings, got.dangerous_faults) == (3, 2, 1)
    assert (got.faults_brakes, got.warnings_brakes, got.warnings_tyres) == (2, 0, 1)
