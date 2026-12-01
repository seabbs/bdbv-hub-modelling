"""Series variability statistics (workflow/scripts/series_variability.py)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "workflow" / "scripts"))
import series_variability as sv


def _long(final: np.ndarray, location: str, delay: int = 0) -> pd.DataFrame:
    """Return a triangle reporting `final` at one delay."""
    days = pd.date_range("2026-01-05", periods=len(final))
    return pd.DataFrame(
        {
            "location": location,
            "reference_date": days.strftime("%Y-%m-%d"),
            "report_date": (days + pd.Timedelta(days=delay)).strftime(
                "%Y-%m-%d"
            ),
            "count": final,
        }
    )


def test_steady_growth_gives_its_ratio_and_no_spread():
    final = 10 * np.exp(0.02 * np.arange(200))
    win = sv.change_windows(final)
    assert np.allclose(win["ratio_14"].dropna(), np.exp(0.28))
    assert np.allclose(win["ratio_28"].dropna(), np.exp(0.56))
    assert np.allclose(win["history_sd"], 0)
    stats, _ = sv.series_rows(_long(final, "a"))
    assert stats.loc[0, "iqr_14"] == pytest.approx(0)
    assert stats.loc[0, "series"] == "/a"


def test_windows_need_a_positive_history_and_the_floor():
    final = np.r_[np.zeros(30), np.full(100, 2.0)]
    win = sv.change_windows(final)
    # Under 21 a week throughout: no window.
    assert win.empty
    final = np.r_[np.zeros(30), np.full(100, 5.0)]
    win = sv.change_windows(final)
    # The first window has eight positive weekly sums behind it.
    assert win["t"].min() >= 30 + sv.HISTORY - 6


def test_a_series_that_turns_varies_more_than_a_steady_one():
    t = np.arange(240)
    steady = 50 * np.exp(0.005 * t)
    wave = 50 * np.exp(1.5 * np.sin(2 * np.pi * t / 120))
    long = pd.concat([_long(steady, "steady"), _long(wave, "wave")])
    stats, windows = sv.series_rows(long, outbreak="x")
    iqr = stats.set_index("series")["iqr_14"]
    assert iqr["x/wave"] > 10 * max(iqr["x/steady"], 0.01)
    assert set(windows["series"]) == {"x/steady", "x/wave"}


def test_poisson_noise_has_an_index_near_its_median():
    rng = np.random.default_rng(1)
    final = rng.poisson(8, size=7 * 400)
    noise = sv.weekly_noise(final)
    # The median of a chi-squared with one degree of freedom is 0.455.
    assert noise["noise"].median() == pytest.approx(0.455, abs=0.1)
    assert noise["noise"].mean() == pytest.approx(1, abs=0.2)


def test_completeness_and_delays_follow_the_triangle():
    final = np.full(150, 10.0)
    now = _long(final / 2, "a", delay=0)
    late = _long(final / 2, "a", delay=10)
    stats, _ = sv.series_rows(pd.concat([now, late]))
    row = stats.iloc[0]
    # Half of every day is known at once and the rest ten days later.
    assert row["completeness"] == pytest.approx(0.5)
    assert row["delay_q50"] == 0
    assert row["delay_q90"] == 10
    assert row["cases"] == 1500
    stats, _ = sv.series_rows(pd.concat([now, late]), delays=False)
    assert np.isnan(stats.loc[0, "completeness"])


def test_trim_leaves_out_the_last_days():
    final = np.r_[np.full(150, 10.0), np.zeros(21)]
    _, whole = sv.series_rows(_long(final, "a"))
    _, cut = sv.series_rows(_long(final, "a"), trim=21)
    assert whole["ratio_14"].min() < 0.5
    assert np.allclose(cut["ratio_14"].dropna(), 1)


def test_compare_reads_smooth_histories_from_the_first_source():
    t = np.arange(300)
    rng = np.random.default_rng(2)
    calm = [
        50 * np.exp(0.3 * np.sin(2 * np.pi * (t + s) / 150)) for s in (0, 40)
    ]
    wild = [
        50 * np.exp(a * np.sin(2 * np.pi * t / 90) + rng.normal(0, 0.1, 300))
        for a in (0.2, 2.0)
    ]
    reference = sv.series_rows(
        pd.concat([_long(y, f"c{i}") for i, y in enumerate(calm)])
    )
    other = sv.series_rows(
        pd.concat([_long(y, f"w{i}") for i, y in enumerate(wild)])
    )
    table = sv.compare({"reference": reference, "other": other})
    table = table.set_index("statistic")
    assert list(table.columns) == ["reference", "other"]
    assert table.loc["series", "other"] == 2
    assert table.loc["smooth_share", "reference"] == pytest.approx(
        1 / 3, abs=0.05
    )
    spread = table.loc["iqr_14_q90"] / table.loc["iqr_14_q10"]
    assert spread["other"] > 2 * spread["reference"]


def test_spread_is_split_within_and_between_outbreaks():
    t = np.arange(300)

    def outbreak(name: str, size: float) -> tuple[pd.DataFrame, pd.DataFrame]:
        # Six series sharing a wave of amplitude `size`, a little apart.
        return sv.series_rows(
            pd.concat(
                _long(
                    50 * np.exp(size * (1 + 0.05 * i) * np.sin(t / 15)),
                    f"p{i}",
                )
                for i in range(6)
            ),
            outbreak=name,
        )

    one = outbreak("a", 0.5)
    many = [outbreak(f"o{k}", s) for k, s in enumerate((0.1, 0.5, 2.5))]
    pooled = (
        pd.concat([m[0] for m in many], ignore_index=True),
        pd.concat([m[1] for m in many], ignore_index=True),
    )
    table = sv.compare({"one": one, "many": pooled}).set_index("statistic")
    assert table.loc["outbreaks", "one"] == 1
    assert table.loc["outbreaks", "many"] == 3
    # Series differ as much within an outbreak in both, and far more
    # between the outbreaks of the second.
    within = table.loc["within_outbreak_sd_log_iqr"]
    assert within["many"] == pytest.approx(within["one"], rel=0.5)
    assert table.loc["outbreak_iqr_14_q90", "one"] == pytest.approx(
        table.loc["outbreak_iqr_14_q10", "one"]
    )
    assert (
        table.loc["outbreak_iqr_14_q90", "many"]
        > 5 * table.loc["outbreak_iqr_14_q10", "many"]
    )


def test_sims_reads_a_round_and_keeps_delays_for_daily_reports(tmp_path):
    final = 30 + 10 * np.sin(np.arange(150) / 10)
    counts = pd.concat(
        [
            _long(final, "P01").assign(outbreak="1-0001-1"),
            _long(final, "P01").assign(outbreak="1-0002-1"),
        ]
    ).assign(timestep="day")
    counts.to_csv(tmp_path / "counts-1.csv.gz", index=False)
    pd.DataFrame(
        {"outbreak": ["1-0001", "1-0002"], "report_days": ["daily", "weekly"]}
    ).to_csv(tmp_path / "settings-1.csv", index=False)
    stats, windows = sv.sims(tmp_path)
    stats = stats.set_index("series")
    assert list(stats.index) == ["1-0001-1/P01", "1-0002-1/P01"]
    assert stats.loc["1-0001-1/P01", "completeness"] == pytest.approx(1)
    assert np.isnan(stats.loc["1-0002-1/P01", "completeness"])
    assert windows["series"].nunique() == 2


def test_command_line_writes_series_windows_and_the_comparison(tmp_path):
    final = 30 + 10 * np.sin(np.arange(200) / 10)
    _long(final, "a").to_csv(tmp_path / "tri.csv", index=False)
    out = tmp_path / "series.csv"
    sv.main(["triangle", str(tmp_path / "tri.csv"), str(out)])
    assert (tmp_path / "series.windows.csv").exists()
    sv.main(["compare", str(tmp_path / "cmp.csv"), f"a={out}", f"b={out}"])
    table = pd.read_csv(tmp_path / "cmp.csv")
    assert list(table.columns) == ["statistic", "a", "b"]
    assert np.allclose(table["a"], table["b"], equal_nan=True)
