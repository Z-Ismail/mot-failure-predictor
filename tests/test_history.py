import random
from datetime import date, timedelta

from mot import history
from mot.history import DEFECT_COLUMNS

TESTS = "test_id LONG, vehicle_id LONG, test_date DATE, miles INT, failed INT, is_full_test BOOLEAN"


def build(spark, tests, faults=()):
    t = spark.createDataFrame(tests, TESTS)
    d = spark.createDataFrame(
        [
            (i, *[n if c in ("faults", "faults_brakes") else 0 for c in DEFECT_COLUMNS])
            for i, n in faults
        ],
        "test_id LONG, " + ", ".join(f"{c} LONG" for c in DEFECT_COLUMNS),
    )
    return {r.test_id: r for r in history.add_history(t, d).collect()}


def test_features_describe_the_test_before(spark):
    got = build(
        spark,
        [
            (1, 10, date(2023, 3, 1), 40_000, 1, True),
            (2, 10, date(2024, 3, 1), 52_000, 0, True),
        ],
        faults=[(1, 2)],
    )
    second = got[2]
    assert (second.past_tests, second.past_fails, second.last_failed) == (1, 1, 1)
    assert (second.days_since_last, second.miles_since_last) == (366, 12_000)
    assert (second.last_faults, second.last_faults_brakes, second.last_warnings) == (2, 2, 0)
    assert (got[1].past_tests, got[1].last_failed) == (0, None)


def test_only_two_years_are_remembered(spark):
    got = build(
        spark,
        [
            (1, 10, date(2022, 1, 1), 1_000, 1, True),
            (2, 10, date(2024, 1, 1), 2_000, 0, True),
            (3, 11, date(2022, 1, 1), 1_000, 1, True),
            (4, 11, date(2024, 1, 2), 2_000, 0, True),
        ],
    )
    assert (got[2].past_tests, got[4].past_tests) == (1, 0)


def test_repair_checks_are_not_yearly_tests(spark):
    got = build(
        spark,
        [
            (1, 10, date(2024, 3, 1), 40_000, 1, True),
            (2, 10, date(2024, 3, 9), 40_010, 0, True),
            (3, 10, date(2024, 3, 2), 40_000, 0, False),
            (4, 11, date(2024, 3, 1), 40_000, 0, True),
            (5, 11, date(2024, 3, 9), 40_010, 0, True),
        ],
    )
    # 2 follows a fail and 3 is a retest. 5 follows a pass, so it stays.
    assert sorted(got) == [1, 4, 5]


def test_a_falling_odometer_gives_unknown_distance(spark):
    got = build(
        spark,
        [
            (1, 10, date(2023, 3, 1), 90_000, 0, True),
            (2, 10, date(2024, 3, 1), 9_100, 0, True),
        ],
    )
    assert got[2].miles_since_last is None


def test_nothing_from_the_day_itself_or_later_can_change_a_row(spark):
    """Rewrites every outcome from a cut-off day onwards and expects earlier facts to hold."""
    rng = random.Random(7)
    start = date(2022, 1, 1)
    tests, faults = [], []
    for i in range(1, 401):
        day = start + timedelta(days=rng.randrange(0, 1400))
        tests.append((i, i % 40, day, rng.randrange(1_000, 90_000), rng.randrange(2), True))
        faults.append((i, rng.randrange(4)))
    cut = date(2024, 1, 1)

    changed = [
        (i, v, d, m + 5_000, 1 - f, full) if d >= cut else (i, v, d, m, f, full)
        for i, v, d, m, f, full in tests
    ]
    days = {t[0]: t[2] for t in tests}
    changed_faults = [(i, n + 9) if days[i] >= cut else (i, n) for i, n in faults]

    before, after = build(spark, tests, faults), build(spark, changed, changed_faults)
    known = ["past_tests", "past_fails", "last_failed", "days_since_last", "last_faults"]
    # Each car's first test on or after the cut-off sees only untouched tests.
    first_after = {}
    for _i, v, d, *_ in tests:
        if d >= cut:
            first_after[v] = min(first_after.get(v, d), d)
    compared = 0
    for i, v, d, *_ in tests:
        if (d < cut or d == first_after[v]) and i in before:
            compared += d >= cut
            assert [before[i][c] for c in known] == [after[i][c] for c in known], i
    assert compared > 20


def test_split_keeps_time_order_and_leaves_out_trial_cars(spark):
    df = spark.createDataFrame(
        [
            (1, date(2023, 12, 31)),
            (1, date(2024, 12, 31)),
            (1, date(2025, 6, 30)),
            (1, date(2025, 7, 1)),
            (28, date(2025, 7, 1)),
            (28, date(2024, 7, 1)),
        ],
        "vehicle_id LONG, test_date DATE",
    )
    got = [r.split for r in history.add_split(df).collect()]
    assert got == ["history_only", "train", "tune", "final", "seen_in_trial", "train"]
