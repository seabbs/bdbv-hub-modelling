"""One simulation's reporting step (`reporting.simulate`).

The expected reports are replayed against epinowcast elsewhere
(`test_reporting_expectation.py`); here the counts are checked against
those expected reports over many observation draws, and the long format
and added values against their definitions. The reporting parts sample
their parameters from the grid; the tests fix them to the values below
(`components.parameters.fixed`), so each checks the same mechanism.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd
import pytest
import yaml
from numpyro import handlers
from test_reporting_effects import _design
from test_reporting_expectation import REPORT_VALUES, _report

from nowcastrenewal.components.parameters import fixed
from nowcastrenewal.reporting.simulate import (
    COUNT_COLUMNS,
    report_simulation,
    reporting_frame,
    reporting_model,
    tabulate,
)

GRID = yaml.safe_load(
    (
        Path(__file__).parents[3]
        / "packages/nowcastfoundation/config/finetune/grid.yaml"
    ).read_text()
)

T = 42
PLACES, AGES = ["P01", "P02"], ["A1", "A1"]
DESIGN = {
    **_design(delay_form="hybrid", delay_change="trend"),
    **_report(report_dow="yes"),
    "observation": "negbin1d",
    "n_places": 2,
    "n_ages": 1,
    "revisions": "no",
    "ascertainment_change": "static",
    "obs_strata": "pooled",
    "reporting_strata": "shared",
}
# The design-time structure the reporting parts read: the delay's trend
# rises, with no steps, and strata share the delay's and ascertainment's
# patterns.
STRUCTURE = {
    "delay_pattern": {"trend_sign": 1.0, "step_sign": [], "slow_weeks": 1},
    "delay_own_change": ["trend", "trend"],
    "delay_own_pattern": [],
    "asc_pattern": {"trend_sign": 1.0, "step_sign": []},
    "asc_own_change": ["static", "static"],
    "asc_own_pattern": [],
}
VALS = {
    **REPORT_VALUES,
    **STRUCTURE,
    "max_delay": 8,
    "offset": 3,
    "obs_family": ["negbin1d", "negbin1d"],
    "obs_sqrt_phi": [0.4, 0.6],
    "revise_move": [0.1, 0.1],
    "revise_keep": [4.0, 4.0],
}
ONSETS = np.stack([np.linspace(1, 30, T), np.linspace(5, 15, T)], axis=1)


def sites(values: dict[str, Any]) -> dict[str, Any]:
    """The parameter sites that give `values`' settings.

    The dispersion's strata are pooled, so each stratum's `obs_sqrt_phi`
    is the shared `sqrt_phi` times $e^{\\delta}$; the reporting strata
    share their revision settings.
    """
    phi = np.asarray(values["obs_sqrt_phi"], dtype=float)
    out = {
        "dow_sd": values["dow_sd"],
        "reference_dow_sd": values["reference_dow_sd"],
        "delay_trend_size": values["delay_trend"],
        "delay_periodic": values["delay_periodic"],
        "delay_slow_at": values["delay_slow_at"],
        "delay_slow_mult": values["delay_slow_mult"],
        "shock_at": values["shock_at"],
        "shock_mult": values["shock_mult"],
        "sqrt_phi": phi[0],
        "obs_phi_effect": np.log(phi / phi[0]),
        "revise_move_shared": values["revise_move"][0],
        "revise_keep_shared": values["revise_keep"][0],
        "withdraw_share_shared": 0.05,
        "withdraw_at_segment": [0.2],
        "withdraw_span_segment": [0.5],
    }
    for key in ("burst_at", "burst_mult"):
        if key in values:
            out[key] = values[key]
    return out


def report(
    design: dict[str, Any], values: dict[str, Any], seed: int, draws: int = 1
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """`report_simulation` with its parameters fixed to `values`'.

    Fixed inside the seed, so the fixed sites take no random keys: runs
    that differ only in parts whose parameters are all fixed (revisions,
    bursts) draw the same counts.
    """
    frame = reporting_frame(values, T, PLACES, AGES)
    with (
        jax.enable_x64(True),
        handlers.trace() as tr,
        handlers.seed(rng_seed=int(seed)),
        fixed(sites(values)),
    ):
        v = reporting_model(frame, design, values, ONSETS, draws, grid=GRID)
    return tabulate(tr, design, v, ONSETS, PLACES, AGES, draws)


@pytest.mark.slow
def test_counts_average_to_the_expected_reports() -> None:
    draws = 300
    frame = reporting_frame(VALS, T, PLACES, AGES)
    with (
        jax.enable_x64(True),
        handlers.trace() as tr,
        handlers.seed(rng_seed=9),
        fixed(sites(VALS)),
    ):
        reporting_model(frame, DESIGN, VALS, ONSETS, draws, grid=GRID)
    expected = np.exp(np.asarray(tr["expected::log_expected"]["value"]))
    counts = np.stack(
        [np.asarray(tr[f"draw_{k}::reported"]["value"]) for k in range(draws)]
    )
    t = np.arange(T)[:, None] + np.arange(8)[None, :]
    inside = t <= T - 1
    got = counts[:, :, inside].sum(axis=-1)  # draws by strata
    want = expected[:, inside].sum(axis=-1)
    se = got.std(axis=0) / np.sqrt(draws)
    assert np.all(np.abs(got.mean(axis=0) - want) < 5 * se)


def test_the_long_format_and_added_values() -> None:
    counts, added = report(DESIGN, VALS, seed=3, draws=2)
    assert list(counts.columns) == list(COUNT_COLUMNS)
    assert set(counts["draw"]) == {1, 2}
    assert set(counts["location"]) == {"P01", "P02"}
    assert (counts["count"] > 0).all()
    first = pd.Timestamp("2026-01-03") + pd.Timedelta(days=3)
    ref = pd.to_datetime(counts["reference_date"])
    rep = pd.to_datetime(counts["report_date"])
    assert ref.min() >= first
    assert (rep >= ref).all()
    assert (rep <= first + pd.Timedelta(days=T - 1)).all()
    assert added["stratum_location"] == ["P01", "P02"]
    assert added["low_start_days"] == 0
    assert added["lambda_hat"] == np.median(ONSETS[ONSETS >= 1])
    np.testing.assert_allclose(
        added["sqrt_phi_obs"],
        np.array([0.4, 0.6]) * np.sqrt(added["lambda_hat"] * added["sum_p2"]),
    )


def test_revisions_keep_each_reference_days_total() -> None:
    plain, _ = report(DESIGN, VALS, seed=5, draws=1)
    revised, _ = report({**DESIGN, "revisions": "yes"}, VALS, seed=5, draws=1)
    key = ["location", "reference_date"]
    a = plain.groupby(key)["count"].sum()
    b = revised.groupby(key)["count"].sum()
    pd.testing.assert_series_equal(a, b.reindex(a.index).fillna(0).astype(int))
    assert len(revised) > len(plain)


def test_revisions_keep_the_report_days() -> None:
    # Reports on Mondays and Thursdays only: the corrections are released
    # on them too, or on the triangle's last day.
    design = {
        **DESIGN,
        **_report(report_days="fixed_days"),
        "revisions": "yes",
    }
    vals = {**VALS, "revise_move": [0.3, 0.3]}
    revised, _ = report(design, vals, seed=5, draws=1)
    rep = pd.to_datetime(revised["report_date"])
    last = pd.Timestamp("2026-01-03") + pd.Timedelta(days=3 + T - 1)
    days = set(rep[rep != last].dt.day_name())
    assert days == {"Monday", "Thursday"}
    assert (revised["count"] < 0).any()


def test_multi_place_and_age_locations() -> None:
    design = {**DESIGN, "n_ages": 2}
    places, ages = ["P01", "P01"], ["A1", "A2"]
    with fixed(sites(VALS)):
        _, added = report_simulation(
            design, VALS, ONSETS, places, ages, seed=1, draws=1, grid=GRID
        )
    assert added["stratum_location"] == ["P01-A1", "P01-A2"]
