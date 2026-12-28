import datetime as dt
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from scoring import AREAS, FUELS, Car, EarlierTest, LastTest, ModelTable, Scorer

DATA = Path(__file__).parent / "data"
OUTCOMES = {"F": "Failed", "PRS": "Failed, fixed on the spot", "P": "Passed"}
UP, DOWN, QUIET = "#c2410c", "#0f766e", "#94a3b8"

st.set_page_config(page_title="MOT Failure Predictor", layout="wide")


@st.cache_resource
def scorer() -> Scorer:
    return Scorer(DATA)


@st.cache_resource
def table() -> ModelTable:
    return ModelTable(DATA / "models.json")


INITIALS = {
    "BMW",
    "MG",
    "DS",
    "LDV",
    "GT",
    "ST",
    "SE",
    "TT",
    "CR-V",
    "HR-V",
    "C-MAX",
    "S-MAX",
    "B-MAX",
}


def nice(name: str) -> str:
    """BMW and MG stay as they are; FORD becomes Ford."""
    words = name.split()
    return " ".join(w if w in INITIALS or any(c.isdigit() for c in w) else w.title() for w in words)


def band_name(low: int, high: int, unit: str) -> str:
    return f"{low} to {high} {unit}"


def show_faults(faults: list[tuple[str, float]]) -> None:
    shown = pd.DataFrame(faults[:4], columns=["Area", "Chance"])
    shown["Area"] = shown["Area"].str.title()
    base = alt.Chart(shown).encode(
        y=alt.Y("Area:N", sort=None, title=None),
        x=alt.X("Chance:Q", title=None, axis=None, scale=alt.Scale(domainMin=0, padding=30)),
    )
    label = base.mark_text(align="left", dx=5).encode(text=alt.Text("Chance:Q", format=".0%"))
    chart = alt.layer(base.mark_bar(size=16, color=UP), label)
    st.altair_chart(chart.properties(height=34 * len(shown)), width="stretch")
    st.caption("The chance of failing on each. A car can fail on several.")


def show_reasons(reasons: list[tuple[str, float]]) -> None:
    shown = pd.DataFrame(
        [(n, round(v * 100, 1)) for n, v in reasons if abs(v) >= 0.005],
        columns=["Reason", "Points"],
    )
    shown["Label"] = shown["Points"].map("{:+.1f}".format)
    base = alt.Chart(shown).encode(
        y=alt.Y("Reason:N", sort=None, title=None, axis=alt.Axis(labelLimit=240)),
        x=alt.X(
            "Points:Q", title="Percentage points added or taken away", scale=alt.Scale(padding=30)
        ),
    )
    bars = base.mark_bar(size=16).encode(
        color=alt.condition("datum.Points > 0", alt.value(UP), alt.value(DOWN))
    )
    right = base.transform_filter("datum.Points > 0").mark_text(align="left", dx=5)
    left = base.transform_filter("datum.Points <= 0").mark_text(align="right", dx=-5)
    labels = [t.encode(text="Label:N") for t in (right, left)]
    st.altair_chart(
        alt.layer(bars, *labels).properties(height=34 * len(shown) + 40), width="stretch"
    )


def check_a_car() -> None:
    st.title("Will it pass its MOT?")
    cars = table().cars()
    makes = list(cars)
    form, result = st.columns([5, 6], gap="large")
    with form:
        a, b = st.columns(2)
        make = a.selectbox(
            "Make", makes, makes.index("VAUXHALL") if "VAUXHALL" in makes else 0, format_func=nice
        )
        models = cars[make]
        model = b.selectbox(
            "Model", models, models.index("CORSA") if "CORSA" in models else 0, format_func=nice
        )
        age = a.slider("Age in years", 3.0, 25.0, 11.0, 0.5, format="%g")
        miles = b.number_input("Mileage today", 0, 400_000, 84_000, 1_000)
        fuel = a.selectbox("Fuel", list(FUELS))
        cc = b.number_input(
            "Engine size in cc", 0, 8_000, 1_200, 100, help="Leave at 0 if you don't know it."
        )
        areas = sorted(set(scorer().area_rate) - {"XX"})  # XX means the area is not known
        area = a.selectbox(
            "Postcode area of the test centre", areas, areas.index("B") if "B" in areas else 0
        )
        day = b.date_input("Date of the test", dt.date.today(), format="DD/MM/YYYY")

        last = before = None
        past_tests = past_fails = 0
        if st.toggle("Add its last MOT", value=True):
            c, d = st.columns(2)
            outcome = c.radio("Result", list(OUTCOMES), format_func=OUTCOMES.get, horizontal=True)
            ago = d.slider("Months ago", 1, 36, 12)
            last_miles = c.number_input("Mileage then", 0, 400_000, 72_000, 1_000)
            failed = outcome != "P"
            faults = st.multiselect(
                "What it failed on",
                AREAS,
                ["brakes"],
                format_func=str.title,
                disabled=not failed,
            )
            warned = st.multiselect(
                "Warnings (advisories)", AREAS, ["tyres"], format_func=str.title
            )
            last = LastTest(
                days_ago=round(ago * 30.4),
                miles=last_miles,
                failed=failed,
                faults=dict.fromkeys(faults, 1) if failed else {},
                warnings=dict.fromkeys(warned, 1),
                fixed_at_once=outcome == "PRS",
            )
            past_tests, past_fails = 1, int(failed)

            if st.toggle("Add the MOTs before that"):
                st.caption("Only the yearly MOTs from the last five years count.")
                e, f = st.columns(2)
                earlier = e.number_input("How many", 1, 6, 1)
                earlier_fails = f.number_input("How many it failed", 0, earlier, 0)
                g, h = st.columns(2)
                before = EarlierTest(
                    failed=st.checkbox(
                        "It failed the latest of these",
                        value=earlier_fails == earlier,
                        disabled=earlier_fails in (0, earlier),
                    ),
                    faults=g.number_input("Faults at the latest of these", 0, 20, 0),
                    warnings=h.number_input("Warnings at the latest of these", 0, 20, 0),
                )
                past_tests += earlier
                past_fails += earlier_fails

    car = Car(
        make,
        model,
        age,
        miles,
        fuel,
        cc or None,
        area,
        day.month,
        day.isoweekday() % 7 + 1,  # Sunday is 1, as in the pipeline
        last,
        past_tests,
        past_fails,
        before,
    )
    risk, reasons = scorer().score(car)
    with result:
        st.metric("Chance of failing", f"{risk:.0%}")
        band = table().band_of(age, miles)
        usual = table().average.get(band) if band else None
        if usual:
            ages, mileage = table().ages[band[0]], table().miles[band[1]]
            st.markdown(
                f"On average, **{usual[1]:.0%}** of cars {ages[0]} to {ages[1]} years old with "
                f"{mileage[0]},000 to {mileage[1]},000 miles fail."
            )
        st.subheader("What it's most likely to fail on")
        show_faults(scorer().faults(car))
        st.subheader("What moves this car's risk")
        show_reasons(reasons)
        st.caption(
            "Compared with an average car. This predicts a test result. "
            "It doesn't say whether a car is safe to drive."
        )


def compare_models() -> None:
    st.title("Which models fail most?")
    data = table()
    a, b, c = st.columns([2, 2, 5])
    age = a.selectbox(
        "Age", range(len(data.ages)), 2, format_func=lambda i: band_name(*data.ages[i], "years")
    )
    miles = b.selectbox(
        "Mileage",
        range(len(data.miles)),
        2,
        format_func=lambda i: "{}k to {}k miles".format(*data.miles[i]),
    )
    rows = pd.DataFrame(data.bands.get((age, miles), []))
    if rows.empty:
        st.info("No model has enough tests at this age and mileage.")
        return
    rows["Car"] = [f"{nice(m)} {nice(n)}" for m, n in zip(rows.make, rows.model, strict=True)]
    rows = rows.sort_values("tests", ascending=False)
    picked = c.multiselect("Models", rows.Car.tolist(), placeholder="The 25 most tested")
    shown = rows[rows.Car.isin(picked)] if picked else rows.head(25)
    shown = shown.sort_values("rate", ascending=False)
    usual = data.average[(age, miles)][1]

    chart, faulty = st.container(), st.container()
    with chart:
        st.subheader("Share that failed")
        base = alt.Chart(shown).encode(
            y=alt.Y("Car:N", sort=None, title=None, axis=alt.Axis(labelLimit=240)),
            x=alt.X(
                "rate:Q",
                title=None,
                axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, max(0.5, float(shown.rate.max()) + 0.05)]),
            ),
            tooltip=[
                "Car",
                alt.Tooltip("rate:Q", format=".1%", title="Failed"),
                alt.Tooltip("tests:Q", format=",", title="Tests"),
            ],
        )
        bars = base.mark_bar(size=14).encode(
            color=alt.condition(f"datum.rate > {usual}", alt.value(UP), alt.value(DOWN))
        )
        text = base.mark_text(align="left", dx=4).encode(text=alt.Text("rate:Q", format=".0%"))
        line = (
            alt.Chart(pd.DataFrame({"x": [usual]}))
            .mark_rule(strokeDash=[4, 3], color=QUIET)
            .encode(x="x:Q")
        )
        st.altair_chart(
            (bars + text + line).properties(height=24 * len(shown) + 40), width="stretch"
        )
        st.caption(f"The dashed line is the average for this age and mileage, {usual:.0%}.")
    with faulty:
        st.subheader("What the failed cars failed on")
        faults = shown.set_index("Car")[data.areas] * 100
        faults.columns = [a.title() for a in data.areas]
        st.dataframe(
            faults.reset_index(),
            hide_index=True,
            height=min(36 * (len(faults) + 1) + 3, 660),
            column_config={"Car": st.column_config.TextColumn("Car", pinned=True, width=170)}
            | {
                n: st.column_config.NumberColumn(n, format="%.0f%%", width=70)
                for n in faults.columns
            },
        )
        st.caption("One car can fail on several things, so a row can add up to more than 100%.")
    st.caption(
        "MOT tests from 2024 and 2025. Models need at least 500 tests at this age and mileage. "
        "How owners drive and look after their cars plays a part too."
    )


page = st.navigation(
    [
        st.Page(check_a_car, title="Check a car", url_path="car", default=True),
        st.Page(compare_models, title="Compare models", url_path="models"),
    ],
    position="top",
)
page.run()
st.caption(
    "Contains public sector information licensed under the Open Government Licence v3.0. "
    "Source: Driver and Vehicle Standards Agency."
)
