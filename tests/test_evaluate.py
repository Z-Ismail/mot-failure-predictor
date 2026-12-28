import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xgboost as xgb

from mot import evaluate, train
from mot.features import ANSWERS, CAR, FEATURES

TESTS = 4_000
FIRST = [*CAR[:5], "last_failed"]


@pytest.fixture
def folders(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    made = {}
    for split in ("train", "tune", "check"):
        folder = tmp_path / "rows" / f"split={split}"
        folder.mkdir(parents=True)
        x = rng.random((TESTS, len(FEATURES))).astype("float32")
        x[:, FEATURES.index("fuel_code")] = rng.integers(0, 6, TESTS)
        x[:, FEATURES.index("month")] = 5
        table = {name: x[:, i] for i, name in enumerate(FEATURES)}
        table["vehicle_id"] = np.arange(TESTS) * 25 + 4
        table["share"] = np.arange(TESTS) % 4
        table["make"] = rng.choice(["FORD", "KIA"], TESTS)
        table["model"] = ["ONLY HERE" if split == "check" and i == 0 else "X" for i in range(TESTS)]
        table["age_band"] = rng.integers(3, 6, TESTS).astype("int32")
        for i, answer in enumerate(ANSWERS):
            table[answer] = (x[:, 0 if i < 2 else 20 + i] > 0.6).astype("int32")
        made[split] = table
        pq.write_table(pa.table(table), folder / "part.parquet")
    # The first version's rows: the same tests, plus a trial car and a test from March.
    first = {k: np.append(v, v[:2]) for k, v in made["check"].items()}
    first["vehicle_id"][-1] = 28
    first["month"][-2] = 3
    folder = tmp_path / "first_rows" / "split=tune"
    folder.mkdir(parents=True)
    pq.write_table(pa.table(first), folder / "part.parquet")
    (tmp_path / "first").mkdir()
    x = np.column_stack([made["train"][n] for n in FIRST])
    data = xgb.DMatrix(x, made["train"]["failed"], feature_names=FIRST)
    xgb.train({"max_depth": 2, "objective": "binary:logistic"}, data, 5).save_model(
        tmp_path / "first" / "xgboost.json"
    )

    monkeypatch.setattr(train, "ROUNDS", 10)
    rows, out = str(tmp_path / "rows"), str(tmp_path / "out")
    for name in train.MODELS:
        train.fit(name, rows, out)
    train.fit_faults(rows, out)
    return rows, out, str(tmp_path / "first_rows"), str(tmp_path / "first")


def test_both_versions_are_compared_once_on_the_same_tests(folders):
    results = evaluate.run(*folders, least=1)
    assert results["new_version"]["tests"] == results["first_version"]["tests"] == TESTS
    assert results["new_version"]["auc"] > 0.9 > 0.65 > results["lookup"]["auc"]
    assert results["faults"]["areas"]["brakes"]["auc"] > 0.9
    assert results["faults"]["model"]["best_two"] > results["faults"]["commonest"]["best_two"]
    assert {g["group"] for g in results["by_make"]} == {"FORD", "KIA"}
    assert sum(g["tests"] for g in results["by_fuel"]) == TESTS
    with pytest.raises(RuntimeError, match="already been run"):
        evaluate.run(*folders, least=1)


def test_a_model_never_seen_gets_the_average_for_its_age(folders):
    risk = evaluate.lookup_risk(folders[0])
    assert not np.isnan(risk).any()
    assert 0.2 < risk[0] < 0.6
