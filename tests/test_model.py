from datetime import date

import numpy as np
from pyspark.sql import functions as F

from mot import features, metrics, train
from mot.defects import AREAS
from mot.features import FEATURES


def answered(df):
    """Says every failed car failed on its brakes."""
    names = [f"failed_{a}" for a in AREAS]
    return df.withColumns({n: F.col("failed") * int(n == "failed_brakes") for n in names})


def test_group_rates_compare_cars_of_the_same_age(spark):
    # Both makes fail exactly as often as others of their age, but OLD only has old cars.
    rows = [("OLD", 15, i % 2) for i in range(400)]
    rows += [("NEW", 3, int(i % 10 == 0)) for i in range(400)]
    rows += [("BAD", 3, int(i % 10 < 5)) for i in range(400)]
    past = spark.createDataFrame(rows, "make STRING, age_band INT, failed INT")
    got = {
        r.make: r.rate for r in features.group_rates(past, ["make"], {"failed": "rate"}).collect()
    }
    assert abs(got["OLD"]) < 1e-9
    assert got["BAD"] > 0.1 > -0.1 > got["NEW"]


def test_rates_use_only_the_years_before_learning(spark):
    cols = "make STRING, model STRING, postcode_area STRING, age_days INT, failed INT, split STRING"
    rows = [("A", "X", "LS", 3000, i % 2, "rates") for i in range(10)]
    same = features.rate_tables(answered(spark.createDataFrame(rows, cols)))
    more = (
        rows
        + [("A", "X", "LS", 3000, 1, s) for s in ("history_only", "train", "tune", "check")] * 5
    )
    after = features.rate_tables(answered(spark.createDataFrame(more, cols)))
    for name in same:
        assert same[name].collect() == after[name].collect()


def test_top_tenth_and_calibration():
    failed = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0] * 10, dtype=float)
    risk = np.where(failed == 1, 0.9, 0.1)
    assert metrics.top_tenth(failed, risk) == 1.0
    # Every risk is 0.1 away from what happened.
    assert abs(metrics.calibration_error(failed, risk) - 0.1) < 1e-9
    got = metrics.summary(failed, risk)
    assert (got["lift_top_tenth"], got["auc"], got["pr_auc"]) == (5.0, 1.0, 1.0)
    assert abs(got["brier"] - 0.01) < 1e-9
    low, high = metrics.calibration(failed, risk)
    assert (low["cars"], low["actual"], high["cars"], high["actual"]) == (80, 0.0, 20, 1.0)


def test_level_shift_matches_the_average_and_keeps_the_order():
    rng = np.random.default_rng(2)
    score = rng.normal(size=5_000)
    failed = (rng.random(5_000) < 0.2).astype(float)
    moved = metrics.chance(score + metrics.level_shift(failed, score))
    assert abs(moved.mean() - failed.mean()) < 1e-6
    assert (np.argsort(moved) == np.argsort(score)).all()


def test_best_guesses_count_only_cars_that_failed():
    failed_on = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 0, 0]])
    risks = np.array([[0.9, 0.5, 0.1], [0.5, 0.1, 0.4], [0.5, 0.1, 0.4], [0.9, 0.1, 0.1]])
    got = metrics.best_guesses(failed_on, risks)
    assert got == {"cars": 3, "best_guess": 1 / 3, "best_two": 2 / 3}


def test_training_never_opens_the_checking_months(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = np.random.default_rng(1)
    for split in ("train", "tune"):
        folder = tmp_path / "rows" / f"split={split}"
        folder.mkdir(parents=True)
        x = rng.random((600, len(FEATURES))).astype("float32")
        table = {name: x[:, i] for i, name in enumerate(FEATURES)}
        table["failed"] = (x[:, 0] > 0.6).astype("int32")
        table |= {f"failed_{a}": table["failed"] for a in AREAS}
        table["share"] = np.arange(600) % 4
        pq.write_table(pa.table(table), folder / "part.parquet")
    (tmp_path / "rows" / "split=check").mkdir()
    (tmp_path / "rows" / "split=check" / "part.parquet").write_text("opening this would fail")

    monkeypatch.setattr(train, "ROUNDS", 5)
    out = str(tmp_path / "out")
    for name in train.MODELS:
        train.fit(name, str(tmp_path / "rows"), out)
    results = train.fit_faults(str(tmp_path / "rows"), out)
    assert results["brakes"]["tests"] == 150  # every fourth car
    assert (tmp_path / "out" / "xgboost.ubj").exists()
    assert (tmp_path / "out" / "faults_tyres.ubj").exists()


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
    past = {**row, "split": "rates"}
    df = answered(spark.createDataFrame([row, past]))
    got = features.model_rows(df, features.rate_tables(df)).collect()
    assert len(got) == 1
    assert (got[0].month, got[0].weekday, got[0].failed_brakes) == (5, 4, 1)
    assert got[0].fuel_code == 0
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
    past = {**base, "split": "rates", "make": "FORD", "model": "KA"}
    df = answered(spark.createDataFrame([base, past]))
    row = df.where("split = 'train'").withColumn("miles_since_last", F.lit(None).cast("float"))
    got = features.model_rows(row, features.rate_tables(df)).first()
    assert (got.miles_since_last, got.model_rate, got.make_rate) == (-1.0, 0.0, 0.0)


def test_shares_hold_similar_cars_when_vehicle_numbers_do_not(spark):
    """In the real data even vehicle numbers are older cars, so every share needs both kinds."""
    row = {
        "split": "train",
        "make": "FORD",
        "model": "KA",
        "postcode_area": "LS",
        "miles": 50_000,
        "engine_cc": 1200,
        "test_date": date(2024, 5, 1),
        "failed": 0,
        "fuel_type": "PE",
        **{name: 1.0 for name in features.HISTORY},
    }
    cars = [{**row, "test_id": i, "vehicle_id": i, "age_days": 365} for i in range(4_000)]
    df = answered(spark.createDataFrame(cars))
    past = answered(spark.createDataFrame([{**cars[0], "split": "rates"}]))
    rows = features.model_rows(df, features.rate_tables(past))
    got = rows.groupBy("share").agg(
        F.count("*").alias("n"), F.avg(F.col("vehicle_id") % 2).alias("odd")
    )
    shares = {r.share: r for r in got.collect()}
    assert sorted(shares) == [0, 1, 2, 3]
    assert all(850 < r.n < 1150 and 0.44 < r.odd < 0.56 for r in shares.values())
