from datetime import date

import pytest
from fastapi.testclient import TestClient

import app as web
from scoring import AREAS, Car, EarlierTest, LastTest

QUESTION = {
    "make": "VAUXHALL",
    "model": "CORSA",
    "age_years": 11,
    "miles": 84_000,
    "engine_cc": 1200,
    "test_date": "2026-12-28",  # a Monday
    "last": {"result": "F", "miles": 72_000, "faults": ["brakes"], "warnings": ["tyres"]},
}
client = TestClient(web.app)


def ask(**changes):
    return client.post("/api/check", json={**QUESTION, **changes})


def test_an_answer_is_what_the_models_say():
    last = LastTest(365, 72_000, True, {"brakes": 1}, {"tyres": 1})
    car = Car("VAUXHALL", "CORSA", 11, 84_000, "Petrol", 1200, "B", 12, 2, last, 1, 1)
    risk, reasons = web.scorer().score(car)
    got = ask().json()
    assert got["risk"] == pytest.approx(risk)
    assert [(r["name"], r["change"]) for r in got["reasons"]] == reasons
    assert [(f["area"], f["chance"]) for f in got["faults"]] == web.scorer().faults(car)
    assert {f["area"] for f in got["faults"]} == set(AREAS)
    assert got["average"] == pytest.approx(0.32, abs=0.005)


def test_earlier_tests_are_added_to_the_last_one():
    earlier = {"tests": 3, "fails": 3, "faults": 2, "warnings": 1}
    car = web.Question(**QUESTION, earlier=earlier).car()
    assert (car.past_tests, car.past_fails) == (4, 4)
    assert car.before == EarlierTest(failed=True, faults=2, warnings=1)


def test_a_pass_has_no_faults_and_a_car_can_have_no_history():
    passed = {"result": "P", "faults": ["brakes"], "warnings": []}
    car = web.Question(**{**QUESTION, "last": passed}).car()
    assert (car.last.failed, car.last.faults, car.past_fails) == (False, {}, 0)
    car = web.Question(**{**QUESTION, "last": None}, earlier={"tests": 2}).car()
    assert (car.last, car.before, car.past_tests) == (None, None, 0)


def test_the_weekday_counts_from_sunday():
    sunday = web.Question(**{**QUESTION, "test_date": date(2026, 12, 27)}).car()
    assert (sunday.weekday, sunday.month) == (1, 12)


def test_bad_answers_are_refused():
    assert ask(model="NOT A CAR").status_code == 404
    assert ask(age_years=40).status_code == 422
    assert ask(miles=-1).status_code == 422
    assert ask(earlier={"tests": 1, "fails": 2}).status_code == 422


def test_every_car_on_offer_gets_an_answer():
    for car in client.get("/api/options").json()["cars"]:
        code, _ = car["models"][0]
        assert 0 < ask(make=car["make"], model=code).json()["risk"] < 1, car["name"]


def test_models_are_ranked_and_pages_load():
    got = client.get("/api/models", params={"age": 2, "miles": 2}).json()
    rates = [m["rate"] for m in got["models"]]
    assert rates == sorted(rates, reverse=True) and len(rates) > 25
    assert client.get("/api/models", params={"age": 99, "miles": 0}).status_code == 404
    for path in ("/", "/models", "/static/car.js", "/static/style.css"):
        assert client.get(path).status_code == 200


def test_the_form_offers_only_what_the_api_takes():
    assert list(web.FUELS) == list(web.Fuel.__args__)
    assert list(web.Area.__args__) == AREAS
