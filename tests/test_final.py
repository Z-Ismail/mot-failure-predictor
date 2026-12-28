import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mot import final, train
from mot.features import FEATURES


@pytest.fixture
def folders(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    for split in ("train", "tune", "final"):
        folder = tmp_path / "rows" / f"split={split}"
        folder.mkdir(parents=True)
        x = rng.random((900, len(FEATURES))).astype("float32")
        x[:, FEATURES.index("fuel_code")] = rng.integers(0, 6, 900)
        table = {name: x[:, i] for i, name in enumerate(FEATURES)}
        table["make"] = rng.choice(["FORD", "KIA"], 900)
        table["model"] = ["ONLY HERE" if split == "final" and i == 0 else "X" for i in range(900)]
        table["age_band"] = rng.integers(3, 6, 900).astype("int32")
        table["failed"] = (x[:, 0] > 0.6).astype("int32")
        pq.write_table(pa.table(table), folder / "part.parquet")
    monkeypatch.setattr(train, "ROUNDS", 10)
    rows, out = str(tmp_path / "rows"), str(tmp_path / "out")
    for name in ("xgboost", "without_history"):
        train.fit(name, rows, out)
    return rows, out


def test_final_test_runs_once(folders):
    results = final.run(*folders, least=1)
    assert results["xgboost"]["tests"] == 900
    assert results["xgboost"]["auc"] > 0.9 > 0.65 > results["lookup"]["auc"]
    assert {g["group"] for g in results["by_make"]} == {"FORD", "KIA"}
    assert sum(g["tests"] for g in results["by_fuel"]) == 900
    with pytest.raises(RuntimeError, match="already been run"):
        final.run(*folders, least=1)


def test_a_model_never_seen_gets_the_average_for_its_age(folders):
    risk = final.lookup_risk(folders[0])
    assert not np.isnan(risk).any()
    assert 0.2 < risk[0] < 0.6
