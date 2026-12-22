"""Reading a reporting triangle from CSV text, and its limits."""

import numpy as np
import pandas as pd
import pytest

import triangle as tr


def csv(rows, header="reference_date,report_date,count"):
    return "\n".join([header, *(",".join(map(str, r)) for r in rows)])


def daily(n=20, delays=3, start="2026-03-01", location=None):
    """Rows of `n` days, each reported over `delays` days."""
    days = pd.date_range(start, periods=n).strftime("%Y-%m-%d")
    return [
        (days[t], days[t + d], 10 - d, *([location] if location else []))
        for t in range(n)
        for d in range(delays)
        if t + d < n
    ]


def test_a_daily_triangle_holds_each_day_s_count_as_reported_so_far():
    tri = tr.read(csv(daily()))
    assert tri.step == "day"
    assert tri.places == ["All"]
    assert tri.dates[0] == pd.Timestamp("2026-03-01")
    assert tri.dates[-1] == pd.Timestamp("2026-03-20")
    assert tri.reported[0].tolist()[-3:] == [27, 19, 10]
    # Lag d is the total reported d days after the reference date.
    assert tri.partial[0, 0, :4].tolist() == [10, 19, 27, 27]
    assert np.isnan(tri.partial[0, -1, 1])


def test_totals_so_far_give_the_same_triangle_as_new_reports():
    rows = daily()
    total = [
        (a, b, sum(c for x, y, c in rows if x == a and y <= b))
        for a, b, _ in rows
    ]
    new = tr.read(csv(rows))
    cumulative = tr.read(csv(total), cumulative=True)
    np.testing.assert_array_equal(new.reported, cumulative.reported)
    np.testing.assert_array_equal(new.partial, cumulative.partial)


def test_reference_dates_on_one_weekday_are_weeks():
    weeks = pd.date_range("2026-01-03", periods=12, freq="7D")
    rows = [
        (weeks[t].date(), (weeks[t] + pd.Timedelta(days=7 * d + 3)).date(), 5)
        for t in range(12)
        for d in range(2)
        if t + d < 12
    ]
    tri = tr.read(csv(rows))
    assert tri.step == "week"
    assert len(tri.dates) == 12
    # Reports three days after a week's end are its first.
    assert tri.partial[0, 0, :2].tolist() == [5, 10]


def test_a_date_with_no_report_is_missing_not_zero():
    rows = [r for r in daily() if r[1] != "2026-03-10"]
    tri = tr.read(csv(rows))
    assert np.isnan(tri.partial[0, 9, 0])
    assert tri.partial[0, 8, 2] == tri.partial[0, 8, 0] + 8


def test_a_zero_row_marks_the_last_report_date():
    rows = [*daily(), ("2026-03-20", "2026-03-22", 0)]
    tri = tr.read(csv(rows))
    assert tri.dates[-1] == pd.Timestamp("2026-03-22")
    assert tri.reported[0, -1] == 0


def test_locations_are_read_and_sorted():
    rows = daily(location="South") + daily(location="North")
    tri = tr.read(csv(rows, "reference_date,report_date,count,location"))
    assert tri.places == ["North", "South"]
    assert tri.partial.shape[0] == 2


def test_a_negative_count_is_a_correction_until_the_total_is_below_zero():
    rows = [*daily(), ("2026-03-01", "2026-03-05", -7)]
    assert tr.read(csv(rows)).reported[0, 0] == 20
    rows = [*daily(), ("2026-03-01", "2026-03-05", -70)]
    with pytest.raises(tr.InputError, match="below zero"):
        tr.read(csv(rows))


def test_repeated_rows_are_added_and_said():
    rows = daily()
    tri = tr.read(csv([*rows, rows[0]]))
    assert tri.reported[0, 0] == 37
    assert any("added together" in n for n in tri.notes)


def as_totals(rows, every=False):
    """The rows as totals so far, for every date in every release if asked."""
    seen, out = {}, []
    for release in sorted({r[1] for r in rows}):
        now = [r for r in rows if r[1] == release]
        for a, _, c, *_ in now:
            seen[a] = seen.get(a, 0) + c
        dates = sorted(seen) if every else [r[0] for r in now]
        out += [(a, release, seen[a]) for a in dates]
    return out


def same(one, other):
    assert one.step == other.step
    np.testing.assert_array_equal(one.reported, other.reported)
    np.testing.assert_array_equal(one.partial, other.partial)


@pytest.mark.parametrize("every", [False, True])
def test_totals_are_converted_when_they_are_revised_down(every):
    rows = [*daily(), ("2026-03-02", "2026-03-06", -7)]
    tri = tr.read(csv(as_totals(rows, every)), cumulative=True)
    same(tri, tr.read(csv(rows)))
    assert tri.partial[0, 1, 2:5].tolist() == [27, 27, 20]


@pytest.mark.parametrize("every", [False, True])
def test_totals_are_converted_when_a_report_date_is_missing(every):
    # No release on the 10th, so its reports come out on the 11th.
    def moved(day):
        return "2026-03-11" if day == "2026-03-10" else day

    rows = {}
    for a, b, c in daily():
        rows[a, moved(b)] = rows.get((a, moved(b)), 0) + c
    rows = [(a, b, c) for (a, b), c in rows.items()]
    tri = tr.read(csv(as_totals(rows, every)), cumulative=True)
    same(tri, tr.read(csv(rows)))
    assert np.isnan(tri.partial[0, 8, 1])
    assert tri.partial[0, 8, 2] == 27


def weekly(offsets=(0, 3, 8)):
    """Weeks whose reports come out some days after each week's end."""
    ends = pd.date_range("2026-01-03", periods=14, freq="7D")
    return [
        (str(e.date()), str((e + pd.Timedelta(days=k)).date()), 9 - k)
        for e in ends
        for k in offsets
        if e + pd.Timedelta(days=k) <= ends[-1]
    ]


@pytest.mark.parametrize("every", [False, True])
def test_weekly_totals_given_within_a_week_are_converted(every):
    rows = weekly()
    tri = tr.read(csv(as_totals(rows, every)), cumulative=True)
    same(tri, tr.read(csv(rows)))
    assert tri.step == "week"
    # Two releases in the first week, then one in the next.
    assert tri.partial[0, 0, :3].tolist() == [15, 16, 16]


def test_totals_by_location_are_converted_apart():
    head = "reference_date,report_date,count,location"
    rows = [(*r, p) for p in "BA" for r in as_totals(daily())]
    tri = tr.read(csv(rows, head), cumulative=True)
    assert tri.reported[:, 0].tolist() == [27, 27]
    assert tri.partial[1, 0, :3].tolist() == [10, 19, 27]


def test_a_total_below_zero_is_said_plainly():
    rows = [*as_totals(daily()), ("2026-03-01", "2026-03-09", -1)]
    with pytest.raises(tr.InputError, match=r"below zero.*new reports"):
        tr.read(csv(rows), cumulative=True)


def test_totals_read_as_new_reports_are_pointed_out():
    # Totals can be revised down, so a few falls do not clear them.
    rows = [*daily(30, 6), ("2026-03-02", "2026-03-09", -7)]
    totals = csv(as_totals(rows))
    assert any("look like totals" in n for n in tr.read(totals).notes)
    assert tr.read(totals, cumulative=True).notes == []
    assert tr.read(csv(rows)).notes == []


def test_new_reports_read_as_totals_are_pointed_out():
    notes = tr.read(csv(daily(30, 6)), cumulative=True).notes
    assert any("look like new reports" in n for n in notes)


def text_of(cumulative):
    rows = [*daily(30, 6), ("2026-03-04", "2026-03-25", -5)]
    return csv(as_totals(rows) if cumulative else rows)


@pytest.mark.parametrize("cumulative", [False, True])
def test_an_earlier_nowcast_date_sees_only_what_was_reported_by_then(
    cumulative,
):
    text = text_of(cumulative)
    tri = tr.read(text, cumulative, date="2026-03-20")
    head, *rows = text.splitlines()
    then = [r for r in rows if r.split(",")[1] <= "2026-03-20"]
    same(tri, tr.read("\n".join([head, *then]), cumulative))
    assert tri.dates[-1] == pd.Timestamp("2026-03-20")
    assert tri.cutoff == pd.Timestamp("2026-03-20")
    assert tri.reported[0, -1] == 10
    assert tri.latest == pd.Timestamp("2026-03-30")


def settling():
    """Ninety days, 90 of 100 cases within 4 days and 98 by the 6th."""
    days = pd.date_range("2026-01-01", periods=90)
    share = {0: 40, 2: 30, 4: 20, 6: 8, 10: 2}
    return [
        (str(a.date()), str((a + pd.Timedelta(days=d)).date()), c)
        for a in days
        for d, c in share.items()
        if a + pd.Timedelta(days=d) <= days[-1]
    ]


@pytest.mark.parametrize("cumulative", [False, True])
def test_a_final_count_is_read_at_the_model_s_own_settling_delay(cumulative):
    rows = settling()
    text = csv(as_totals(rows) if cumulative else rows)
    tri = tr.read(text, cumulative, date="2026-03-01")
    # 98% of cases are reported within 6 days, as `truth_delay_days` has it.
    assert tri.settles == 6
    # The last 2 of 100 cases come later, so are not in the target.
    assert set(tri.final["All"]) == {98.0}
    # From the first date not settled on the nowcast date, to the last that
    # is by the last report date (31 March).
    assert tri.final.index[0] == pd.Timestamp("2026-02-24")
    assert tri.final.index[-1] == pd.Timestamp("2026-03-25")


def test_a_weekly_final_count_is_read_the_same_days_after_the_week():
    ends = pd.date_range("2026-01-03", periods=30, freq="7D")
    rows = [
        (str(e.date()), str((e + pd.Timedelta(days=d)).date()), c)
        for e in ends
        for d, c in ((3, 60), (10, 39), (17, 1))
        if e + pd.Timedelta(days=d) <= ends[-1]
    ]
    tri = tr.read(csv(rows), date="2026-05-06")
    assert tri.step == "week"
    assert tri.settles == 10
    assert set(tri.final["All"]) == {99.0}
    assert tri.final.index[0] == pd.Timestamp("2026-05-02")


def test_there_are_no_final_counts_at_the_last_report_date():
    assert tr.read(csv(settling())).final is None


def test_data_too_short_to_show_the_delay_have_no_final_counts():
    rows = [*daily(), ("2026-03-01", "2026-03-20", 1)]
    tri = tr.read(csv(rows), date="2026-03-15")
    assert tri.settles is None
    assert tri.final is None


def test_the_nowcast_date_is_the_latest_report_date_unless_given():
    text = csv(daily())
    tri = tr.read(text)
    assert tri.cutoff == tri.latest == pd.Timestamp("2026-03-20")
    for date in ("", None, "2026-03-20"):
        again = tr.read(text, date=date)
        same(again, tri)


def test_a_nowcast_date_with_no_reports_uses_the_latest_before_it():
    rows = [r for r in daily() if r[1] != "2026-03-15"]
    tri = tr.read(csv(rows), date="2026-03-15")
    assert tri.cutoff == tri.dates[-1] == pd.Timestamp("2026-03-14")
    assert any("15 March 2026" in n for n in tri.notes)


def test_a_weekly_nowcast_date_within_a_week_leaves_out_its_later_reports():
    tri = tr.read(csv(weekly()), date="2026-03-23")
    # Of 21 March's week, the reports three days after its end are later.
    assert tri.cutoff == pd.Timestamp("2026-03-22")
    assert tri.dates[-1] == pd.Timestamp("2026-03-21")
    assert tri.reported[0, -1] == 9


def test_a_place_first_reported_later_is_left_out_and_said():
    head = "reference_date,report_date,count,location"
    rows = [(*r, p) for p in "BA" for r in daily()]
    rows.append(("2026-03-18", "2026-03-20", 5, "C"))
    tri = tr.read(csv(rows, head), date="2026-03-15")
    assert tri.places == ["A", "B"]
    assert any("in C" in n for n in tri.notes)


def many(n):
    rows = [r for k in range(n) for r in daily(location=f"P{k:02d}")]
    return csv(rows, "reference_date,report_date,count,location")


def test_a_file_over_the_location_limit_is_read_for_those_chosen():
    text = many(12)
    # The first ten until others are chosen.
    assert tr.read(text).places == [f"P{k:02d}" for k in range(10)]
    assert tr.read(text, places=["P11", "P02"]).places == ["P02", "P11"]
    with pytest.raises(tr.SettingError, match="at most 10"):
        tr.read(text, places=[f"P{k:02d}" for k in range(11)])


def test_choosing_fewer_locations_in_the_limit_still_reads_them_all():
    tri = tr.read(many(3), places=["P01"])
    assert tri.places == ["P00", "P01", "P02"]
    shown = tr.pick(tri, ["P01"])
    assert shown.places == ["P01"]
    np.testing.assert_array_equal(shown.reported, tri.reported[[1]])
    with pytest.raises(tr.SettingError, match="at least one location"):
        tr.pick(tri, [])


def test_what_was_loaded_says_what_can_be_chosen():
    has = tr.look(many(12))
    assert has.step == "day"
    assert len(has.places) == 12
    # Every report date with ten days up to it.
    assert has.dates[0] == "2026-03-10"
    assert has.dates[-1] == "2026-03-20"
    assert (str(has.first.date()), str(has.last.date())) == (
        "2026-03-01",
        "2026-03-20",
    )
    assert tr.look(csv(weekly())).step == "week"
    rows = [r for r in daily() if r[1] != "2026-03-15"]
    assert "2026-03-15" not in tr.look(csv(rows)).dates
    # Dates with too much before them for the model are not offered.
    long = tr.look(csv(daily(400, 1))).dates
    assert len(long) == tr.MAX_STEPS - tr.MIN_STEPS + 1


@pytest.mark.parametrize(
    ("date", "message"),
    [
        ("2026-03-21", "from 10 March 2026 to 20 March 2026"),
        ("2026-03-09", "from 10 March 2026 to 20 March 2026"),
        ("20/03/2026", "YYYY-MM-DD"),
    ],
)
def test_a_nowcast_date_that_cannot_be_used_says_which_can(date, message):
    with pytest.raises(tr.SettingError, match=message):
        tr.read(csv(daily()), date=date)


def test_a_nowcast_date_before_anything_was_reported_is_refused():
    rows = [(a, max(b, "2026-03-14"), c) for a, b, c in daily()]
    with pytest.raises(tr.SettingError, match="Nothing had been reported"):
        tr.read(csv(rows), date="2026-03-12")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "empty"),
        ("reference_date,count\n2026-01-01,3", "report_date"),
        ("reference_date,report_date,count", "no rows"),
        (csv([("01/02/2026", "2026-02-02", 3)]), "row 2.*YYYY-MM-DD"),
        (csv([("2026-02-01", "2026-02-02", "x")]), "row 2.*whole number"),
        (csv([("2026-02-01", "2026-02-02", 1.5)]), "row 2.*whole number"),
        (csv([("2026-02-03", "2026-02-02", 1)]), "row 2.*before"),
        (csv(daily(5)), "at least"),
        (csv([(a, b, 0) for a, b, _ in daily()]), "no cases"),
        ('reference_date,report_date,count\n"2026', "read"),
    ],
)
def test_a_bad_file_says_what_to_fix(text, message):
    with pytest.raises(tr.InputError, match=message):
        tr.read(text)


def test_a_blank_location_is_refused():
    rows = [*daily(location="A"), ("2026-03-01", "2026-03-04", 1, "")]
    with pytest.raises(tr.InputError, match="location"):
        tr.read(csv(rows, "reference_date,report_date,count,location"))


def test_the_limits_are_stated_when_passed():
    with pytest.raises(tr.InputError, match=f"{tr.MAX_CHARACTERS:,}"):
        tr.read("x" * (tr.MAX_CHARACTERS + 1))
    row = "2026-01-01,2026-01-02,1\n"
    with pytest.raises(tr.InputError, match=f"{tr.MAX_ROWS:,} rows"):
        tr.read("reference_date,report_date,count\n" + row * (tr.MAX_ROWS + 1))
    with pytest.raises(tr.InputError, match=f"{tr.MAX_STEPS} days"):
        tr.read(csv(daily(tr.MAX_STEPS + 1, 1)))


def test_a_date_far_from_the_rest_is_a_span_error_not_a_crash():
    rows = [*daily(), ("1900-01-01", "2026-03-05", 1)]
    with pytest.raises(tr.InputError, match="days"):
        tr.read(csv(rows))
