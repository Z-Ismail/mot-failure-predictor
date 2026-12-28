"""Scores one car from typed-in details, with the same features the model was trained on."""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xgboost as xgb

AREAS = ["brakes", "tyres", "suspension", "steering", "lights", "body", "emissions", "visibility"]
UNKNOWN = -1.0
FUELS = {"Petrol": 0, "Diesel": 1, "Hybrid": 2, "Electric": 3, "Diesel hybrid": 4, "Other": 5}

# Features that say the same kind of thing are explained as one reason.
REASONS = {
    "Age": ["age_years"],
    "Mileage": ["miles", "miles_per_year"],
    "Make and model": ["model_rate", "make_rate"],
    "Engine and fuel": ["engine_cc", "fuel_code"],
    "Where it's tested": ["area_rate"],
    "Time of year": ["month"],
    "Past passes and fails": ["past_tests", "past_fails", "last_failed"],
    "Use since the last MOT": ["days_since_last", "miles_since_last"],
}
FAULTS_REASON = "Faults and warnings last time"


@dataclass
class LastTest:
    days_ago: int
    miles: int | None
    failed: bool
    faults: dict[str, int] = field(default_factory=dict)
    warnings: dict[str, int] = field(default_factory=dict)
    dangerous: int = 0


@dataclass
class Car:
    make: str
    model: str
    age_years: float
    miles: int
    fuel: str
    engine_cc: int | None
    postcode_area: str
    month: int
    last: LastTest | None = None
    past_tests: int = 0
    past_fails: int = 0


class Scorer:
    def __init__(self, folder: Path):
        self.model = xgb.Booster(model_file=str(folder / "model.ubj"))
        saved = json.loads((folder / "rates.json").read_text())
        self.model_rate = {(make, model): rate for make, model, rate in saved["model_rate"]}
        self.make_rate = dict(saved["make_rate"])
        self.area_rate = dict(saved["area_rate"])

    def features(self, car: Car) -> dict[str, float]:
        """An unlisted model, make or area counts as average, which is a rate of zero."""
        last = car.last
        out = {
            "age_years": car.age_years,
            "miles": car.miles,
            "miles_per_year": car.miles / max(car.age_years, 1.0),
            "engine_cc": car.engine_cc or UNKNOWN,
            "month": car.month,
            "model_rate": self.model_rate.get((car.make, car.model), 0.0),
            "make_rate": self.make_rate.get(car.make, 0.0),
            "area_rate": self.area_rate.get(car.postcode_area, 0.0),
            "fuel_code": FUELS[car.fuel],
            "past_tests": car.past_tests if last else 0,
            "past_fails": car.past_fails if last else 0,
            "days_since_last": last.days_ago if last else UNKNOWN,
            "miles_since_last": UNKNOWN,
            "last_failed": float(last.failed) if last else UNKNOWN,
            "last_faults": sum(last.faults.values()) if last else UNKNOWN,
            "last_warnings": sum(last.warnings.values()) if last else UNKNOWN,
            "last_dangerous_faults": last.dangerous if last else UNKNOWN,
        }
        if last and last.miles is not None and car.miles >= last.miles:
            out["miles_since_last"] = car.miles - last.miles
        for area in AREAS:
            out[f"last_faults_{area}"] = last.faults.get(area, 0) if last else UNKNOWN
            out[f"last_warnings_{area}"] = last.warnings.get(area, 0) if last else UNKNOWN
        return out

    def score(self, car: Car) -> tuple[float, list[tuple[str, float]]]:
        """The risk, and how many points each reason adds to it or takes away."""
        values = self.features(car)
        names = self.model.feature_names
        row = xgb.DMatrix(np.array([[values[n] for n in names]], "float32"), feature_names=names)
        parts = self.model.predict(row, pred_contribs=True)[0]
        total = float(parts.sum())
        by_name = dict(zip(names, parts[:-1], strict=True))

        grouped = {r: sum(float(by_name.pop(n)) for n in ns) for r, ns in REASONS.items()}
        grouped[FAULTS_REASON] = float(sum(by_name.values()))
        risk = _chance(total)
        reasons = [(name, risk - _chance(total - part)) for name, part in grouped.items()]
        return risk, sorted(reasons, key=lambda r: -abs(r[1]))


def _chance(log_odds: float) -> float:
    return 1 / (1 + math.exp(-log_odds))


class ModelTable:
    """Fail rates per car model, age band and mileage band."""

    def __init__(self, path: Path):
        saved = json.loads(path.read_text())
        self.ages, self.miles, self.areas = saved["ages"], saved["miles"], saved["areas"]
        self.average = {(a, m): (tests, rate) for a, m, tests, rate in saved["average"]}
        self.bands: dict[tuple[int, int], list[dict]] = {}
        for age, miles, make, model, tests, rate, *shares in saved["rows"]:
            self.bands.setdefault((age, miles), []).append(
                {"make": make, "model": model, "tests": tests, "rate": rate}
                | dict(zip(self.areas, shares, strict=True))
            )

    def band_of(self, age_years: float, miles: int) -> tuple[int, int] | None:
        age = next((i for i, (lo, hi) in enumerate(self.ages) if lo <= age_years < hi + 1), None)
        band = next((i for i, (lo, hi) in enumerate(self.miles) if lo <= miles / 1000 < hi), None)
        return None if age is None or band is None else (age, band)

    def cars(self) -> dict[str, list[str]]:
        found: dict[str, set[str]] = {}
        for rows in self.bands.values():
            for row in rows:
                found.setdefault(row["make"], set()).add(row["model"])
        return {make: sorted(models) for make, models in sorted(found.items())}
