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
    assert set(scores.columns) >= {"rho", "s"}
    assert not {"n_windows", "chose"} & set(scores.columns)


def test_the_couplings_are_the_copula_and_its_two_limits():
    assert coupling.COUPLINGS == ("independent", "comonotone", "gaussian")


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
