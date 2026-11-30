"""The coupling evidence: trajectories by each coupling, scored jointly."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtri

from nowcasteval import coupling

N_SAMPLES = 300

LEVELS = np.array([0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975])


def _rows(n_origins=14, places=3, steps=6, rho=0.95, seed=0, lag=7):
    """Quantile rows of N(100, 10) cells; truths move together over steps."""
    rng = np.random.default_rng(seed)
    out = []
    first = pd.Timestamp("2021-11-01")
    for k in range(n_origins):
        origin = first + pd.Timedelta(days=7 * k)
        for p in range(places):
            z = rng.standard_normal()
            for h in range(-steps + 1, 1):
                z = rho * z + np.sqrt(1 - rho**2) * rng.standard_normal()
                end = origin + pd.Timedelta(days=h)
                for lv in LEVELS:
                    out.append(
                        {
                            "model": "m",
                            "origin": str(origin.date()),
                            "location": f"P{p}",
                            "target_end_date": str(end.date()),
                            "horizon": h,
                            "quantile": lv,
                            "value": 100 + 10 * ndtri(lv),
                            "truth": 100 + 10 * z,
                            "truth_vintage": str(
                                (end + pd.Timedelta(days=lag)).date()
                            ),
                        }
                    )
    return pd.DataFrame(out)


@pytest.fixture(scope="module")
def scores():
    return coupling.coupling_scores(_rows(), n_samples=N_SAMPLES, seed=2)


def test_every_origin_is_scored_by_every_coupling(scores):
    assert len(scores) == 14 * len(coupling.COUPLINGS)
    assert (scores["n_cells"] == 18).all()
    first = scores.loc[scores["origin"] == scores["origin"].min()]
    # The first origin has nothing earlier to fit from: independence.
    gauss = first.loc[first["coupling"] == "gaussian"].iloc[0]
    assert (gauss["rho"], gauss["s"]) == (0.0, 0.0)


def test_the_fitted_coupling_finds_steps_moving_together(scores):
    late = scores.loc[
        (scores["coupling"] == "gaussian")
        & (scores["origin"] > scores["origin"].min())
    ]
    assert late["rho"].iloc[-1] > 0.6
    table = coupling.summary(scores, n_boot=200)
    sums = table.loc[table["score"] == "sum_crps"].set_index("coupling")
    # Sums over steps that move together are wider than independent
    # draws give: both coupled draws score better there.
    assert sums.loc["independent", "ratio"] == pytest.approx(1.0)
    assert sums.loc["gaussian", "ratio"] < 0.95
    assert sums.loc["comonotone", "ratio"] < 0.9
    assert (sums["lower"] <= sums["ratio"]).all()
    assert (sums["ratio"] <= sums["upper"]).all()
    assert sums.loc["independent", "cover90"] < sums.loc["gaussian", "cover90"]


def test_the_fit_reads_only_truth_reported_by_the_origin():
    # Truth reported 100 days on: nothing has matured at any origin in
    # these 14 weeks, so every fit is independence.
    rows = _rows(lag=100)
    got = coupling.coupling_scores(rows, ["gaussian"], n_samples=50)
    assert (got["rho"] == 0.0).all()
    assert (got["s"] == 0.0).all()
    got = coupling.coupling_scores(rows, ["schaake"], n_samples=50)
    assert (got["n_windows"] == 0).all()


def test_schaake_orders_draws_as_matured_windows(scores):
    shuffled = scores.loc[scores["coupling"] == "schaake"].sort_values("origin")
    # The first origin has no matured window: independence. Later ones
    # take windows of the truth reported by then, up to one per draw.
    assert shuffled["n_windows"].iloc[0] == 0
    assert shuffled["n_windows"].iloc[-1] > 0
    assert (shuffled["n_windows"] <= N_SAMPLES).all()
    fixed = ~scores["coupling"].isin(["schaake", "online"])
    assert scores.loc[fixed, "n_windows"].isna().all()
    table = coupling.summary(scores, n_boot=200)
    sums = table.loc[table["score"] == "sum_crps"].set_index("coupling")
    # Past windows move together over steps, as the truth does.
    assert sums.loc["schaake", "ratio"] < 0.95


def _history(n_days=30, places=2, reported=10):
    """Truth rising on every day and place, reported `reported` days on."""
    days = np.arange(n_days, dtype=float)
    truth = np.tile(days, (places, 1)) + np.arange(places)[:, None]
    return truth, np.tile(days + reported, (places, 1))


def test_schaake_draws_follow_the_windows_order():
    truth, day = _history()
    # Every window rises with its end day, in every cell, so the draws
    # of any two cells are ordered alike.
    q = np.broadcast_to(100 + 10 * ndtri(LEVELS), (2, 5, len(LEVELS)))
    ok = np.ones((2, 5), dtype=bool)
    draws, n = coupling._schaake(
        q, ok, 100, LEVELS, (truth, day, np.arange(5)), 200, seed=1
    )
    assert n == 26
    a, b = draws[:, 0, 0], draws[:, 1, 4]
    assert (
        np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]
        > 0.95
    )


def test_schaake_windows_use_only_truth_reported_by_the_origin():
    truth, day = _history(reported=10)
    q = np.broadcast_to(100 + 10 * ndtri(LEVELS), (2, 5, len(LEVELS)))
    ok = np.ones((2, 5), dtype=bool)
    # At day 24, truth up to day 14 is reported: 15 days, 11 windows.
    _, n = coupling._schaake(
        q, ok, 24, LEVELS, (truth, day, np.arange(5)), 200, seed=1
    )
    assert n == 11


def test_an_origin_on_days_that_are_not_consecutive_is_an_error():
    truth, day = _history()
    q = np.broadcast_to(100 + 10 * ndtri(LEVELS), (2, 3, len(LEVELS)))
    ok = np.ones((2, 3), dtype=bool)
    with pytest.raises(ValueError, match="consecutive"):
        coupling._schaake(
            q, ok, 100, LEVELS, (truth, day, np.array([0, 1, 3])), 50, seed=1
        )


def test_schaake_windows_span_calendar_days_not_grid_columns():
    # Weekly origins of 6 days leave a day between spans: no window of 6
    # grid columns may join two spans.
    rows = _rows(n_origins=14, lag=7)
    got = coupling.coupling_scores(rows, ["schaake"], n_samples=50)
    got = got.sort_values("origin")
    # Each matured span is one window; spans are 6 of every 7 days.
    late = got["n_windows"].iloc[-1]
    assert 0 < late <= 13


def test_the_command_writes_scores_and_summary(tmp_path):
    unit = tmp_path / "unit"
    unit.mkdir()
    rows = _rows(n_origins=4)
    for o, g in rows.groupby("origin"):
        g.to_csv(unit / f"{o}.csv.gz", index=False, compression="gzip")
    coupling.main([str(unit), str(tmp_path / "s.csv"), str(tmp_path / "t.csv")])
    assert len(pd.read_csv(tmp_path / "s.csv")) == 4 * len(coupling.COUPLINGS)
    assert set(pd.read_csv(tmp_path / "t.csv")["coupling"]) == set(
        coupling.COUPLINGS
    )


def test_the_command_scores_the_hub_s_horizons_only(tmp_path, monkeypatch):
    # A unit's forecast days (horizon > 0) are for the page; the coupling
    # evidence stays on the hub's nowcast cells.
    unit = tmp_path / "unit"
    unit.mkdir()
    rows = _rows(n_origins=2)
    ahead = rows.assign(horizon=rows["horizon"] + 7)
    for o, g in pd.concat([rows, ahead]).groupby("origin"):
        g.to_csv(unit / f"{o}.csv.gz", index=False, compression="gzip")
    seen = []
    real = coupling.coupling_scores

    def scores(rows):
        seen.append(set(rows["horizon"]))
        return real(rows, n_samples=50, seed=1)

    monkeypatch.setattr(coupling, "coupling_scores", scores)
    coupling.main([str(unit), str(tmp_path / "s.csv"), str(tmp_path / "t.csv")])
    assert max(seen[0]) <= 0


def test_the_command_scores_the_7day_sums_only(tmp_path, monkeypatch):
    # A unit's daily counts are another view; the coupling evidence is on
    # the hub's 7-day sums.
    unit = tmp_path / "unit"
    unit.mkdir()
    rows = _rows(n_origins=2)
    both = pd.concat([rows.assign(target="7day"), rows.assign(target="daily")])
    for o, g in both.groupby("origin"):
        g.to_csv(unit / f"{o}.csv.gz", index=False, compression="gzip")
    seen = []
    real = coupling.coupling_scores

    def scores(rows):
        seen.append(set(rows["target"]))
        return real(rows, n_samples=50, seed=1)

    monkeypatch.setattr(coupling, "coupling_scores", scores)
    coupling.main([str(unit), str(tmp_path / "s.csv"), str(tmp_path / "t.csv")])
    assert seen == [{"7day"}]


def test_the_online_step_is_scored_as_the_foundation_model_uses_it(scores):
    online = scores.loc[scores["coupling"] == "online"].sort_values("origin")
    assert len(online) == 14
    # The first origin has nothing earlier: the gaussian with no evidence.
    assert online["chose"].iloc[0] == "gaussian-56"
    assert (online["rho"].iloc[0], online["s"].iloc[0]) == (0.0, 0.0)
    # Later ones choose among the gaussian windows, the shuffle and
    # comonotone draws.
    assert set(online["chose"]) <= {
        "gaussian-14",
        "gaussian-28",
        "gaussian-56",
        "schaake",
        "comonotone",
    }
    assert (scores.loc[scores["coupling"] != "online", "chose"] == "").all()
    table = coupling.summary(scores, n_boot=200)
    sums = table.loc[table["score"] == "sum_crps"].set_index("coupling")
    assert sums.loc["online", "ratio"] < 0.95


def test_the_online_step_reads_only_truth_reported_by_the_origin():
    got = coupling.coupling_scores(_rows(lag=100), ["online"], n_samples=50)
    assert (got["rho"].fillna(0.0) == 0.0).all()
    assert (got["s"].fillna(0.0) == 0.0).all()
    assert got["n_windows"].isna().all()


def test_joint_scores_read_only_the_cells_with_a_truth() -> None:
    # Two places and two days; the second place's second day has no
    # truth, so its draws do not enter any score.
    import numpy as np

    rng = np.random.default_rng(1)
    draws = rng.poisson(5.0, (40, 2, 2)).astype(float)
    truth = np.array([[4.0, 6.0], [5.0, np.nan]])
    horizon = np.array([[-1, 0], [-1, 0]])
    got = coupling.joint_scores(draws, truth, horizon)
    other = draws.copy()
    other[:, 1, 1] = 1e6
    assert coupling.joint_scores(other, truth, horizon) == got
    assert got["n_cells"] == 3
    # Each place's nowcast sum is over its cells with a truth.
    assert 0.0 <= got["sum_cover90"] <= 1.0
