import json
from datetime import date

import numpy as np
import pytest
import xgboost as xgb

import scoring
from mot import features, history
from mot.defects import AREAS
from mot.features import FAULT_RATES, FEATURES
from mot.history import DEFECT_COLUMNS


@pytest.fixture
def folder(tmp_path):
    rng = np.random.default_rng(5)
    x = rng.random((500, len(FEATURES))).astype("float32")
    data = xgb.DMatrix(x, (x[:, 0] + x[:, 1] > 1).astype(int), feature_names=FEATURES)
    model = xgb.train({"objective": "binary:logistic", "max_depth": 3}, data, 5)
    model.set_attr(shift="-0.1")
    for name in ("xgboost", *[f"faults_{a}" for a in AREAS]):
        model.save_model(tmp_path / f"{name}.ubj")
    rates = {
        "model_rate": [["FORD", "KA", 0.25, *[i / 64 for i in range(8)]]],
        "make_rate": [["FORD", 0.125]],
        "area_rate": [["LS", -0.0625]],
    }
    (tmp_path / "rates.json").write_text(json.dumps(rates))
    return tmp_path


def car(**changes):
    last = scoring.LastTest(366, 40_000, True, {"brakes": 1}, {"tyres": 2}, dangerous=1)
    base = {
        "make": "FORD",
        "model": "KA",
        "age_years": 3653 / 365.25,
        "miles": 52_000,
        "fuel": "Petrol",
        "engine_cc": 1200,
        "postcode_area": "LS",
        "month": 3,
        "weekday": 6,
        "last": last,
        "past_tests": 2,
        "past_fails": 2,
        "before": scoring.EarlierTest(True, 3, 0),
    }
    return scoring.Car(**{**base, **changes})


def test_the_app_builds_the_same_features_as_the_pipeline(spark, folder):
    tests = spark.createDataFrame(
        [
            (0, 10, date(2022, 3, 1), 30_000, 1, True, 2922),
            (1, 10, date(2023, 3, 1), 40_000, 1, True, 3287),
            (2, 10, date(2024, 3, 1), 52_000, 0, True, 3653),
            (3, 11, date(2024, 3, 1), 52_000, 0, True, 3653),
        ],
        "test_id LONG, vehicle_id LONG, test_date DATE, miles INT, failed INT, "
        "is_full_test BOOLEAN, age_days INT",
    ).selectExpr(
        "*",
        "'FORD' make",
        "'KA' model",
        "'LS' postcode_area",
        "'PE' fuel_type",
        "1200 engine_cc",
        "'F' test_result",
    )
    found = {
        "faults": 1,
        "faults_brakes": 1,
        "warnings": 2,
        "warnings_tyres": 2,
        "dangerous_faults": 1,
    }
    defects = spark.createDataFrame(
        [
            (0, *[3 * (c in ("faults", "faults_lights")) for c in DEFECT_COLUMNS]),
            (1, *[found.get(c, 0) for c in DEFECT_COLUMNS]),
        ],
        "test_id LONG, " + ", ".join(f"{c} LONG" for c in DEFECT_COLUMNS),
    )
    yearly = history.add_split(history.add_history(tests, defects))
    saved = json.loads((folder / "rates.json").read_text())
    rates = {
        "model_rate": spark.createDataFrame(
            saved["model_rate"],
            "make STRING, model STRING, model_rate DOUBLE, "
            + ", ".join(f"{n} DOUBLE" for n in FAULT_RATES),
        ),
        "make_rate": spark.createDataFrame(saved["make_rate"], "make STRING, make_rate DOUBLE"),
        "area_rate": spark.createDataFrame(
            saved["area_rate"], "postcode_area STRING, area_rate DOUBLE"
        ),
    }
    rows = {r.test_id: r for r in features.model_rows(yearly, rates).collect()}
    app = scoring.Scorer(folder)
    known, new = app.features(car()), app.features(car(last=None, before=None))
    for name in FEATURES:
        assert known[name] == pytest.approx(rows[2][name], rel=1e-6), name
        assert new[name] == pytest.approx(rows[3][name], rel=1e-6), name


def test_reasons_cover_every_feature_and_risk_matches_the_model(folder):
    app = scoring.Scorer(folder)
    grouped = [n for names in scoring.REASONS.values() for n in names]
    assert set(grouped) < set(FEATURES) and len(grouped) == len(set(grouped))
    assert scoring.AREAS == list(AREAS)
    risk, reasons = app.score(car())
    values = app.features(car())
    row = xgb.DMatrix(np.array([[values[n] for n in FEATURES]]), feature_names=FEATURES)
    score = float(app.model.predict(row, output_margin=True)[0]) - 0.1
    assert risk == pytest.approx(1 / (1 + np.exp(-score)), abs=1e-5)
    assert len(reasons) == len(scoring.REASONS) + 1
    assert {name for name, _ in app.faults(car())} == set(AREAS)
    assert app.faults(car())[0][1] == pytest.approx(risk, abs=1e-5)
