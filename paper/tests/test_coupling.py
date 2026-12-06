"""Chronos-2's Ebola trajectories scored under each coupling."""

import numpy as np
import pandas as pd
import pytest

from paperfigs.dummy import dummy_study
from paperfigs.truth import rolling_truth


@pytest.fixture(scope="module")
def ebola():
    fc, obs = dummy_study("ebola", seed=1, n_samples=40)
    return fc, rolling_truth(obs, 14, first_after=True)


def _levels(seed: int = 0, national: float = 100.0) -> pd.DataFrame:
    """Sample forecasts of the country, a province and a zone, with truth."""
    rows = []
    for k in range(4):
        origin = pd.Timestamp("2026-10-03") + pd.Timedelta(days=7 * k)
        for i, (loc, mean) in enumerate(
            (("CD", national), ("CD-NK", 10.0), ("CD-NK-BE", 3.0))
        ):
            # Each place its own stream, so one place's counts leave the
            # others' draws be.
            rng = np.random.default_rng([seed, k, i])
            for h in (-1, 0):
                target = origin + pd.Timedelta(days=7 * h)
                for s in range(30):
                    rows.append(
                        {
                            "study": "ebola",
                            "model": "foundation",
                            "location": loc,
                            "origin_date": origin,
                            "target_date": target,
                            "horizon": h,
                            "quantile_level": np.nan,
                            "sample_id": s,
                            "value": float(rng.poisson(mean)),
                            "truth": mean,
                        }
                    )
    return pd.DataFrame(rows)


def _truth(fc: pd.DataFrame) -> pd.DataFrame:
    return fc.drop_duplicates(["location", "target_date"])[
        ["location", "target_date", "truth"]
    ]


def test_the_rows_are_each_cell_s_samples_with_truth_and_level() -> None:
    from paperpipe.coupling import coupling_rows

    fc = _levels()
    rows = coupling_rows(fc.assign(truth=np.nan), _truth(fc))
    assert set(rows["model"]) == {"foundation"}
    assert dict(zip(rows["location"], rows["level"], strict=True)) == {
        "CD": "national",
        "CD-NK": "provinces",
        "CD-NK-BE": "zones",
    }
    assert rows["truth"].notna().all()
    # The trajectories as drawn: every sample of every cell.
    assert len(rows) == len(fc)


def test_the_bounds_keep_each_cell_s_own_draws() -> None:
    # Independent and comonotone reorder each cell's draws, so every cell
    # keeps the marginal the model drew; only the dependence changes.
    from paperpipe.coupling import recouple

    rng = np.random.default_rng(3)
    draws = rng.poisson(5.0, (50, 3, 4)).astype(float)
    for method in ("gaussian", "independent", "comonotone"):
        got = recouple(draws, method, np.random.default_rng(1))
        np.testing.assert_array_equal(
            np.sort(got, axis=0), np.sort(draws, axis=0)
        )
    np.testing.assert_array_equal(
        recouple(draws, "gaussian", np.random.default_rng(1)), draws
    )
    sorted_ = recouple(draws, "comonotone", np.random.default_rng(1))
    assert (np.diff(sorted_, axis=0) >= 0).all()


def test_each_level_is_scored_on_its_own_cells() -> None:
    # The national counts do not move a province's or a zone's scores.
    from paperpipe.coupling import coupling_rows, ebola_coupling

    small, large = _levels(national=100.0), _levels(national=5000.0)
    a, _ = ebola_coupling(coupling_rows(small, _truth(small)))
    b, _ = ebola_coupling(coupling_rows(large, _truth(large)))
    assert set(a["level"]) == {"national", "provinces", "zones"}
    keys = ["level", "origin", "coupling"]
    a, b = a.set_index(keys).sort_index(), b.set_index(keys).sort_index()
    below = a.index.get_level_values("level") != "national"
    pd.testing.assert_frame_equal(a.loc[below], b.loc[below])
    # One place a level here, two weeks each.
    assert (a["n_cells"] == 2).all()


def test_each_coupling_is_scored_against_the_trajectories_as_drawn(
    ebola,
) -> None:
    from paperpipe.coupling import coupling_rows, ebola_coupling

    fc, truth = ebola
    scores, summary = ebola_coupling(coupling_rows(fc, truth))
    assert set(scores["coupling"]) == {"gaussian", "independent", "comonotone"}
    assert "level" in summary
    assert "cover90" in summary
    # The dummy Ebola study has a country, provinces and zones.
    assert set(summary["level"]) == {"national", "provinces", "zones"}
    energy = summary.loc[
        (summary["score"] == "log_energy") & (summary["level"] == "provinces")
    ].set_index("coupling")["ratio"]
    assert energy["gaussian"] == pytest.approx(1.0)
    assert energy[["independent", "comonotone"]].notna().all()


def test_the_coupling_step_writes_its_scores_and_summary(
    ebola, tmp_path
) -> None:
    from paperpipe.__main__ import main

    fc, truth = ebola
    paths = {
        "forecasts": tmp_path / "forecasts.csv.gz",
        "truth": tmp_path / "truth.csv.gz",
    }
    fc.to_csv(paths["forecasts"], index=False)
    truth.to_csv(paths["truth"], index=False)
    main(
        [
            "coupling",
            *(f"--{k}={v}" for k, v in paths.items()),
            "--out-scores",
            str(tmp_path / "scores.csv.gz"),
            "--out",
            str(tmp_path / "coupling.csv"),
        ]
    )
    got = pd.read_csv(tmp_path / "coupling.csv")
    assert set(got["coupling"]) == {"gaussian", "independent", "comonotone"}
    assert set(got["level"]) == {"national", "provinces", "zones"}


def test_a_development_coupling_keeps_the_rounds_before_the_cut(
    ebola, tmp_path
) -> None:
    from paperpipe.__main__ import main

    fc, truth = ebola
    paths = {
        "forecasts": tmp_path / "forecasts.csv.gz",
        "truth": tmp_path / "truth.csv.gz",
    }
    fc.to_csv(paths["forecasts"], index=False)
    truth.to_csv(paths["truth"], index=False)
    origins = sorted(pd.to_datetime(fc["origin_date"]).unique())
    cut = origins[len(origins) // 2]
    main(
        [
            "coupling",
            *(f"--{k}={v}" for k, v in paths.items()),
            "--out-scores",
            str(tmp_path / "scores.csv.gz"),
            "--out",
            str(tmp_path / "coupling.csv"),
            "--before",
            f"{cut:%Y-%m-%d}",
        ]
    )
    got = pd.to_datetime(pd.read_csv(tmp_path / "scores.csv.gz")["origin_date"])
    assert not got.empty
    assert (got < cut).all()
