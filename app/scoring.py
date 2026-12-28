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
    "Make and model": ["model_rate", "make_rate", *[f"model_rate_{a}" for a in AREAS]],
    "Engine and fuel": ["engine_cc", "fuel_code"],
    "Where it's tested": ["area_rate"],
    "When it's tested": ["month", "weekday"],
    "Past passes and fails": ["past_tests", "past_fails", "last_failed", "last_fixed"],
    "Use since the last MOT": ["days_since_last", "miles_since_last"],
    "The MOT before that": ["before_failed", "before_faults", "before_warnings"],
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
    fixed_at_once: bool = False


@dataclass
class EarlierTest:
    failed: bool
    faults: int
    warnings: int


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
    weekday: int  # Sunday is 1
    last: LastTest | None = None
    past_tests: int = 0
    past_fails: int = 0
    before: EarlierTest | None = None


class Scorer:
    def __init__(self, folder: Path):
        self.model = xgb.Booster(model_file=str(folder / "xgboost.ubj"))
        self.fault_models = {
            a: xgb.Booster(model_file=str(folder / f"faults_{a}.ubj")) for a in AREAS
        }
        saved = json.loads((folder / "rates.json").read_text())
        self.model_rate = {(make, model): rates for make, model, *rates in saved["model_rate"]}
        self.make_rate = dict(saved["make_rate"])
        self.area_rate = dict(saved["area_rate"])

    def features(self, car: Car) -> dict[str, float]:
        """An unlisted model, make or area counts as average, which is a rate of zero."""
        last, before = car.last, car.before
        model_rate, *fault_rates = self.model_rate.get((car.make, car.model), [0.0] * 9)
        out = {
            "age_years": car.age_years,
            "miles": car.miles,
            "miles_per_year": car.miles / max(car.age_years, 1.0),
            "engine_cc": car.engine_cc or UNKNOWN,
            "month": car.month,
            "weekday": car.weekday,
            "model_rate": model_rate,
            "make_rate": self.make_rate.get(car.make, 0.0),
            "area_rate": self.area_rate.get(car.postcode_area, 0.0),
            "fuel_code": FUELS[car.fuel],
            "past_tests": car.past_tests if last else 0,
            "past_fails": car.past_fails if last else 0,
            "days_since_last": last.days_ago if last else UNKNOWN,
            "miles_since_last": UNKNOWN,
            "last_failed": float(last.failed) if last else UNKNOWN,
            "last_fixed": float(last.fixed_at_once) if last else UNKNOWN,
            "before_failed": float(before.failed) if before else UNKNOWN,
            "before_faults": before.faults if before else UNKNOWN,
            "before_warnings": before.warnings if before else UNKNOWN,
            "last_faults": sum(last.faults.values()) if last else UNKNOWN,
            "last_warnings": sum(last.warnings.values()) if last else UNKNOWN,
            "last_dangerous_faults": last.dangerous if last else UNKNOWN,
        }
        if last and last.miles is not None and car.miles >= last.miles:
            out["miles_since_last"] = car.miles - last.miles
        for area, rate in zip(AREAS, fault_rates, strict=True):
            out[f"model_rate_{area}"] = rate
            out[f"last_faults_{area}"] = last.faults.get(area, 0) if last else UNKNOWN
            out[f"last_warnings_{area}"] = last.warnings.get(area, 0) if last else UNKNOWN
        return out

    def score(self, car: Car) -> tuple[float, list[tuple[str, float]]]:
        """The risk, and how many points each reason adds to it or takes away."""
        names = self.model.feature_names
        row = self._row(car)
        parts = self.model.predict(row, pred_contribs=True)[0]
        total = float(parts.sum()) + _shift(self.model)
        by_name = dict(zip(names, parts[:-1], strict=True))

        grouped = {r: sum(float(by_name.pop(n)) for n in ns) for r, ns in REASONS.items()}
        grouped[FAULTS_REASON] = float(sum(by_name.values()))
        risk = _chance(total)
        reasons = [(name, risk - _chance(total - part)) for name, part in grouped.items()]
        return risk, sorted(reasons, key=lambda r: -abs(r[1]))

    def faults(self, car: Car) -> list[tuple[str, float]]:
        """The chance of failing on each area of the car, likeliest first."""
        row = self._row(car)
        risks = {
            area: _chance(float(model.predict(row, output_margin=True)[0]) + _shift(model))
            for area, model in self.fault_models.items()
        }
        return sorted(risks.items(), key=lambda r: -r[1])

    def _row(self, car: Car) -> xgb.DMatrix:
        values, names = self.features(car), self.model.feature_names
        return xgb.DMatrix(np.array([[values[n] for n in names]], "float32"), feature_names=names)


def _shift(model: xgb.Booster) -> float:
    """The level correction that training saved with the model."""
    return float(model.attr("shift") or 0)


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
