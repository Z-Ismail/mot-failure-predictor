from datetime import date

import numpy as np
from pyspark.sql import functions as F

from mot import features, metrics, train
from mot.features import FEATURES


def test_group_rates_compare_cars_of_the_same_age(spark):
    # Both makes fail exactly as often as others of their age, but OLD only has old cars.
    rows = [("OLD", 15, i % 2) for i in range(400)]
    rows += [("NEW", 3, int(i % 10 == 0)) for i in range(400)]
    rows += [("BAD", 3, int(i % 10 < 5)) for i in range(400)]
    past = spark.createDataFrame(rows, "make STRING, age_band INT, failed INT")
    got = {r.make: r.rate for r in features.group_rates(past, ["make"], "rate").collect()}
    assert abs(got["OLD"]) < 1e-9
    assert got["BAD"] > 0.1 > -0.1 > got["NEW"]


def test_rates_use_only_the_years_before_learning(spark):
    cols = "make STRING, model STRING, postcode_area STRING, age_days INT, failed INT, split STRING"
    rows = [("A", "X", "LS", 3000, i % 2, "history_only") for i in range(10)]
    same = features.rate_tables(spark.createDataFrame(rows, cols))
    more = rows + [("A", "X", "LS", 3000, 1, s) for s in ("train", "tune", "final")] * 5
    after = features.rate_tables(spark.createDataFrame(more, cols))
    for name in same:
        assert same[name].collect() == after[name].collect()


def test_top_tenth_and_calibration():
    failed = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0] * 10, dtype=float)
    risk = np.where(failed == 1, 0.9, 0.1)
    assert metrics.top_tenth(failed, risk) == 1.0
    low, high = metrics.calibration(failed, risk)
    assert (low["cars"], low["actual"], high["cars"], high["actual"]) == (80, 0.0, 20, 1.0)


def test_xgboost_wins_a_tie():
    def result(x, y):
        return {"xgboost": {"log_loss": x}, "lightgbm": {"log_loss": y}}

    assert train.choose(result(0.5003, 0.5000)) == "xgboost"
    assert train.choose(result(0.5010, 0.5000)) == "lightgbm"


def test_training_never_opens_the_final_months(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = np.random.default_rng(1)
    for split in ("train", "tune"):
        folder = tmp_path / "rows" / f"split={split}"
        folder.mkdir(parents=True)
        x = rng.random((600, len(FEATURES))).astype("float32")
        table = {name: x[:, i] for i, name in enumerate(FEATURES)}
        table["failed"] = (x[:, 0] > 0.6).astype("int32")
        pq.write_table(pa.table(table), folder / "part.parquet")
    (tmp_path / "rows" / "split=final").mkdir()
    (tmp_path / "rows" / "split=final" / "part.parquet").write_text("opening this would fail")

    monkeypatch.setattr(train, "ROUNDS", 5)
    out = str(tmp_path / "out")
    for name in train.MODELS:
        train.fit(name, str(tmp_path / "rows"), out)
    results = train.compare(out)
    assert results["chosen"] in ("xgboost", "lightgbm")
    assert (tmp_path / "out" / "xgboost.json").exists()


def test_model_rows_have_every_feature(spark):
    row = {
        "test_id": 1,
        "vehicle_id": 2,
        "split": "train",
        "make": "FORD",
        "model": "KA",
        "postcode_area": "LS",
        "age_days": 3652,
        "miles": 50_000,
        "engine_cc": 1200,
        "test_date": date(2024, 5, 1),
        "failed": 1,
        "fuel_type": "PE",
        **{name: 1.0 for name in features.HISTORY},
    }
    past = {**row, "split": "history_only"}
    df = spark.createDataFrame([row, past])
    got = features.model_rows(df, features.rate_tables(df)).collect()
    assert len(got) == 1
    assert got[0].month == 5 and got[0].fuel_code == 0
    assert round(got[0].miles_per_year) == 5001
    assert None not in [got[0][f] for f in FEATURES]


def test_gaps_become_unknown_but_an_unseen_model_is_average(spark):
    base = {
        "test_id": 1,
        "vehicle_id": 2,
        "split": "train",
        "make": "RARE",
        "model": "ONE",
        "postcode_area": "LS",
        "age_days": 3652,
        "miles": 50_000,
        "engine_cc": 1200,
        "test_date": date(2024, 5, 1),
        "failed": 1,
        "fuel_type": "PE",
        **{name: 1.0 for name in features.HISTORY},
    }
    past = {**base, "split": "history_only", "make": "FORD", "model": "KA"}
    df = spark.createDataFrame([base, past])
    row = df.where("split = 'train'").withColumn("miles_since_last", F.lit(None).cast("float"))
    got = features.model_rows(row, features.rate_tables(df)).first()
    assert (got.miles_since_last, got.model_rate, got.make_rate) == (-1.0, 0.0, 0.0)
