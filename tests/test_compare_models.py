import json

from mot import compare_models
from mot.defects import AREAS
from mot.features import FAULT_RATES


def test_models_are_compared_within_a_band_and_rare_ones_left_out(spark, tmp_path, monkeypatch):
    monkeypatch.setattr(compare_models, "LEAST_TESTS", 4)
    rows, faults = [], []
    cars = [
        ("FORD", "KA", 3650, 70_000, 4),
        ("FORD", "KA", 1500, 70_000, 3),
        ("KIA", "RIO", 4300, 89_999, 4),
        ("FORD", "KA", 3650, 250_000, 9),
    ]
    for make, model, age, miles, count in cars:
        for _ in range(count):
            i = len(rows) + 1
            rows.append((i, make, model, age, miles, i % 2, "train"))
            faults.append((i, *[int(a == "brakes") for a in AREAS]))
    yearly = spark.createDataFrame(
        rows,
        "test_id INT, make STRING, model STRING, age_days INT, miles INT, failed INT, split STRING",
    )
    defects = spark.createDataFrame(
        faults, "test_id INT, " + ", ".join(f"faults_{a} INT" for a in AREAS)
    )
    got = compare_models.compare(yearly, defects)
    found = {(r.make, r.age, r.mileage): r for r in got.collect()}
    # 3 tests is too few, and 250,000 miles is outside every band.
    assert set(found) == {("FORD", 2, 2), ("KIA", 2, 2)}
    assert (found["FORD", 2, 2].rate, found["FORD", 2, 2].brakes) == (0.5, 1.0)

    rates = {
        "model_rate": spark.createDataFrame(
            [("FORD", "KA", 0.1, *[0.01] * 8), ("X", "Y", 0.2, *[0.02] * 8)],
            "make STRING, model STRING, model_rate DOUBLE, "
            + ", ".join(f"{n} DOUBLE" for n in FAULT_RATES),
        ),
        "make_rate": spark.createDataFrame(
            [("FORD", 0.1), ("FROD", 0.3)], "make STRING, make_rate DOUBLE"
        ),
        "area_rate": spark.createDataFrame([("LS", 0.1)], "postcode_area STRING, area_rate DOUBLE"),
    }
    compare_models.export(got, compare_models.average(yearly), rates, str(tmp_path))
    saved = json.loads((tmp_path / "models.json").read_text())
    assert len(saved["rows"]) == 2 and len(saved["average"]) == 2
    lookups = json.loads((tmp_path / "rates.json").read_text())
    assert lookups["model_rate"] == [["FORD", "KA", 0.1, *[0.01] * 8]]
    assert lookups["make_rate"] == [["FORD", 0.1]]
