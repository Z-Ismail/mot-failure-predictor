"""The web app: one small API over the saved models, and two plain pages that call it."""

import os
from datetime import date
from functools import cache
from pathlib import Path
from typing import Annotated, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from scoring import AREAS, FUELS, Car, EarlierTest, LastTest, ModelTable, Scorer

HERE = Path(__file__).parent
DAYS_A_MONTH = 30.4
Area = Literal["brakes", "tyres", "suspension", "steering", "lights", "body", "emissions",
               "visibility"]  # fmt: skip
Fuel = Literal["Petrol", "Diesel", "Hybrid", "Electric", "Diesel hybrid", "Other"]
Miles = Annotated[int, Field(ge=0, le=400_000)]

INITIALS = set("BMW MG DS LDV LEVC GT ST SE TT HEV MHEV PHEV EV CVT AWD CR-V HR-V C-MAX S-MAX "
               "B-MAX C-HR X-TRAIL".split())  # fmt: skip

app = FastAPI(title="MOT Failure Predictor", docs_url="/api/docs", redoc_url=None)


@cache
def scorer() -> Scorer:
    return Scorer(HERE / "data")


@cache
def table() -> ModelTable:
    return ModelTable(HERE / "data" / "models.json")


def nice(name: str) -> str:
    """BMW and MG stay as they are; FORD becomes Ford."""
    words = name.split()
    return " ".join(w if w in INITIALS or any(c.isdigit() for c in w) else w.title() for w in words)


class Last(BaseModel):
    result: Literal["F", "PRS", "P"]  # failed, failed but fixed on the spot, passed
    months_ago: int = Field(12, ge=1, le=36)
    miles: Miles | None = None
    faults: set[Area] = set()
    warnings: set[Area] = set()


class Earlier(BaseModel):
    """The yearly MOTs before the last one."""

    tests: int = Field(ge=1, le=6)
    fails: int = Field(0, ge=0)
    failed_latest: bool = False
    faults: int = Field(0, ge=0, le=20)
    warnings: int = Field(0, ge=0, le=20)

    @model_validator(mode="after")
    def check_fails(self):
        if self.fails > self.tests:
            raise ValueError("it can't have failed more MOTs than it had")
        if self.fails in (0, self.tests):
            self.failed_latest = self.fails > 0
        return self


class Question(BaseModel):
    make: str
    model: str
    age_years: float = Field(ge=3, le=25)
    miles: Miles
    fuel: Fuel = "Petrol"
    engine_cc: int | None = Field(None, ge=0, le=8_000)
    postcode_area: str = "B"
    test_date: date
    last: Last | None = None
    earlier: Earlier | None = None

    def car(self) -> Car:
        last = before = None
        past_tests = past_fails = 0
        if self.last:
            failed = self.last.result != "P"
            last = LastTest(
                days_ago=round(self.last.months_ago * DAYS_A_MONTH),
                miles=self.last.miles,
                failed=failed,
                faults=dict.fromkeys(self.last.faults, 1) if failed else {},
                warnings=dict.fromkeys(self.last.warnings, 1),
                fixed_at_once=self.last.result == "PRS",
            )
            past_tests, past_fails = 1, int(failed)
            if e := self.earlier:
                before = EarlierTest(failed=e.failed_latest, faults=e.faults, warnings=e.warnings)
                past_tests += e.tests
                past_fails += e.fails
        return Car(
            self.make,
            self.model,
            self.age_years,
            self.miles,
            self.fuel,
            self.engine_cc or None,
            self.postcode_area,
            self.test_date.month,
            self.test_date.isoweekday() % 7 + 1,  # Sunday is 1, as in the pipeline
            last,
            past_tests,
            past_fails,
            before,
        )


@app.get("/api/options")
def options() -> dict:
    """What the form offers. Only makes and models the app has figures for."""
    return {
        "cars": [
            {"make": make, "name": nice(make), "models": [[m, nice(m)] for m in models]}
            for make, models in table().cars().items()
        ],
        "fuels": list(FUELS),
        "areas": AREAS,
        "postcodes": sorted(set(scorer().area_rate) - {"XX"}),  # XX means not known
        "ages": table().ages,
        "miles": table().miles,
    }


@app.post("/api/check")
def check(question: Question) -> dict:
    """The chance that one car fails, what on, and why."""
    if question.model not in table().cars().get(question.make, []):
        raise HTTPException(404, "No figures for that make and model.")
    car = question.car()
    risk, reasons = scorer().score(car)
    band = table().band_of(car.age_years, car.miles)
    usual = table().average.get(band) if band else None
    return {
        "risk": risk,
        "average": usual[1] if usual else None,
        "faults": [{"area": area, "chance": chance} for area, chance in scorer().faults(car)],
        "reasons": [{"name": name, "change": change} for name, change in reasons],
    }


@app.get("/api/models")
def models(age: Annotated[int, Query(ge=0)], miles: Annotated[int, Query(ge=0)]) -> dict:
    """Every model's fail rate at one age and mileage band, highest first."""
    usual = table().average.get((age, miles))
    if usual is None:
        raise HTTPException(404, "No figures for that age and mileage.")
    rows = sorted(table().bands.get((age, miles), []), key=lambda r: -r["rate"])
    return {
        "average": usual[1],
        "areas": table().areas,
        "models": [
            {
                "name": f"{nice(r['make'])} {nice(r['model'])}",
                "tests": r["tests"],
                "rate": r["rate"],
                "faults": [r[a] for a in table().areas],
            }
            for r in rows
        ],
    }


@app.middleware("http")
async def always_check_for_new_files(request, call_next):
    response = await call_next(request)
    response.headers.setdefault("Cache-Control", "no-cache")
    return response


@app.get("/", include_in_schema=False)
def car_page() -> FileResponse:
    return FileResponse(HERE / "static" / "index.html")


@app.get("/models", include_in_schema=False)
def models_page() -> FileResponse:
    return FileResponse(HERE / "static" / "models.html")


app.mount("/static", StaticFiles(directory=HERE / "static"))

if __name__ == "__main__":
    scorer(), table()  # load before the first visitor, not during their request
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("DATABRICKS_APP_PORT", 8000)))
