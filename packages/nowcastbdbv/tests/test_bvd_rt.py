"""The BVDOutbreakSize-informed variant (inflated weekly Rt prior)."""

import datetime as dt
import math
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import numpyro
import pandas as pd
import pytest
from bdbv_cases import PLACES, VINTAGES
from jax.scipy.stats import norm
from test_model import trace

from nowcastbdbv.data.delays import hub_delay_pmf
from nowcastrenewal.model import BVD, MAIN, build_model, model_args
from nowcastrenewal.model.inputs import (
    bvd_inputs,
    bvd_rows,
    vintage_from_tables,
)
from nowcastrenewal.model.rt_observation import RtPseudoObservation

DATA = Path(__file__).parent / "data"


def _shift(day: str, days: int) -> str:
    return (dt.date.fromisoformat(day) + dt.timedelta(days=days)).isoformat()


@pytest.fixture(scope="module")
def release():
    return bvd_rows(
        pd.read_csv(DATA / "bvd_3151_province_estimates.csv"),
        pd.read_csv(DATA / "bvd_3151_province_timeseries.csv"),
    )


def test_bvd_rows(release):
    assert len(release) == 9
    ituri = release.set_index("group").loc["Ituri"]
    assert ituri["members"] == "CD-IT"
    assert ituri["log_sd"] == pytest.approx(
        np.log(1.5194 / 0.7129) / 3.29, 1e-3
    )
    est = pd.read_csv(DATA / "bvd_3151_province_estimates.csv")
    est.loc[0, "province"] = "atlantis"
    with pytest.raises(ValueError, match="Unknown BVD patch"):
        bvd_rows(est, pd.read_csv(DATA / "bvd_3151_province_timeseries.csv"))


def test_bvd_inputs_map_and_mask(release):
    import datetime as dt

    names = ["CD-IT", "CD-NK", "CD-HU"]
    start = dt.date(2026, 5, 3)
    out = bvd_inputs(release, names, start)
    assert out["groups"].shape == (4, 3)  # national plus three patches
    assert out["kinds"].tolist() == [0, 1, 1, 1]
    week = (dt.date(2026, 10, 20) - start).days // 7
    assert out["weeks"].tolist() == [week] * 4
    assert np.all(out["scales"] >= 0.05)
    masked = bvd_inputs(release, names, start, masked=("CD-NK",))
    assert masked["kinds"].tolist() == [1, 1]


def test_pseudo_observation_density_is_analytic():
    rt = jnp.full((70, 2), 1.2).at[:, 1].set(0.8)
    inf = jnp.ones((70, 2)).at[:, 1].set(3.0)
    obs = RtPseudoObservation(
        "bvd",
        2.0,
        [2, 2],
        [[True, True], [False, True]],
        [0.1, -0.3],
        [0.2, 0.25],
        [0, 1],
    )
    with numpyro.handlers.trace() as tr:
        obs.sample(rt, inf, 14)
    national = jnp.log((1 + 3) / (1 / 1.2 + 3 / 0.8))
    model = jnp.array([national, jnp.log(0.8) - national])
    expect = norm.logpdf(
        jnp.array([0.1, -0.3]), model, 2.0 * jnp.array([0.2, 0.25])
    ).sum()
    got = tr["bvd_rt_obs"]["fn"].log_prob(tr["bvd_rt_obs"]["value"]).sum()
    assert float(got) == pytest.approx(float(expect), rel=1e-5)


def with_bvd(tables, table, release, config):
    day = VINTAGES[-1]
    target, delays = tables[day]
    rows = release.copy()
    rows["as_of"] = rows["date"] = _shift(day, -4)
    return vintage_from_tables(
        target,
        delays,
        day,
        PLACES,
        table,
        config,
        bvd=rows,
        imputation_delay=hub_delay_pmf(day),
    )


def test_an_infinite_sd_inflation_reproduces_main(tables, table, release):
    off = replace(BVD, bvd_sd_inflation=math.inf)
    data = with_bvd(tables, table, release, off)
    assert data.bvd is not None
    plain = build_model(data, MAIN)
    zero = build_model(data, off)
    tr = trace(plain, data)
    params = {
        k: v["value"]
        for k, v in tr.items()
        if v["type"] == "sample" and not v["is_observed"]
    }
    ld = [
        float(
            numpyro.infer.util.log_density(
                m.sample, (), model_args(m, data), params
            )[0]
        )
        for m in (plain, zero)
    ]
    assert ld[0] == ld[1]


def test_the_bvd_term_compares_rt_after_depletion(
    tables, table, release, monkeypatch
):
    # BVDOutbreakSize has no susceptible pool, so its Rt is effective Rt.
    # A small share at risk makes depletion visible.
    config = replace(BVD, effective_population=1e-4)
    data = with_bvd(tables, table, release, config)
    seen = {}
    log_group_rt = RtPseudoObservation.log_group_rt

    def spy(self, rt, *args, **kwargs):
        seen["rt"] = np.asarray(rt)
        return log_group_rt(self, rt, *args, **kwargs)

    monkeypatch.setattr(RtPseudoObservation, "log_group_rt", spy)
    tr = trace(build_model(data, config), data)
    adjusted = np.asarray(tr["latent::rt_subpop_adjusted"]["value"])
    raw = np.asarray(tr["latent::rt_subpop"]["value"])
    np.testing.assert_array_equal(seen["rt"], adjusted)
    assert not np.allclose(adjusted, raw)


def test_group_rt_sums_counts_not_per_resident():
    # Province 0 is ten times larger, so with equal infections per
    # resident it has ten times the infections and pressure and
    # dominates national Rt.
    rt = jnp.ones((70, 2)).at[:, 1].set(2.0)
    per_resident = jnp.ones((70, 2))
    obs = RtPseudoObservation(
        "bvd", 1.0, [2], [[True, True]], [0.0], [0.1], [0]
    )
    group, national, _ = obs.log_group_rt(
        rt, per_resident, 14, jnp.array([10 / 11, 1 / 11])
    )
    expect = jnp.log((10 + 1) / (10 / 1.0 + 1 / 2.0))
    assert float(group[0]) == pytest.approx(float(expect), rel=1e-5)
    assert float(national[0]) == pytest.approx(float(expect), rel=1e-5)


def test_fit_axis_reaches_the_last_bvd_week(tables, table, release):
    from nowcastrenewal.model.model import fit_weeks

    day = VINTAGES[-1]
    target, delays = tables[day]
    rows = release.copy()
    # BVD's as_of a week after ours puts s_b in a later week.
    rows["as_of"] = rows["date"] = _shift(day, 7)
    data = vintage_from_tables(
        target, delays, day, PLACES, table,
        BVD, bvd=rows,
        imputation_delay=hub_delay_pmf(day),
    )  # fmt: skip
    last = int(data.bvd["weeks"].max()) + 1
    assert last > data.n_weeks
    assert fit_weeks(data, BVD) == last
    model = build_model(data, BVD)
    tr = trace(model, data)
    assert np.isfinite(np.asarray(tr["bvd_log_rt_model"]["value"])).all()
    ld = numpyro.infer.util.log_density(
        model.sample,
        (),
        model_args(model, data),
        {
            k: v["value"]
            for k, v in tr.items()
            if v["type"] == "sample" and not v["is_observed"]
        },
    )[0]
    assert np.isfinite(float(ld))


def test_the_bvd_weight_is_an_sd_inflation_of_one_and_a_half():
    # The BVDOutbreakSize SDs are inflated by 1.5, a power prior with
    # tempering 1 / 1.5^2.
    assert BVD.bvd_sd_inflation == 1.5
    assert not hasattr(BVD, "bvd_alpha")


def test_bvd_inputs_give_one_term_per_group_and_week():
    # Ten days of a national series: days in the same model week are
    # averaged on the log scale into one term.
    start = dt.date(2026, 10, 4)  # a Sunday
    dates = [_shift("2026-10-04", d) for d in range(10)]
    rows = pd.DataFrame(
        {
            "group": "national",
            "members": "",
            "as_of": dates[-1],
            "date": dates,
            "log_mean": np.arange(10) / 10,
            "log_sd": 0.2,
            "ref_log_mean": np.arange(10) / 10,
            "ref_log_sd": 0.2,
        }
    )
    out = bvd_inputs(rows, ["CD-IT", "CD-NK"], start)
    assert out["weeks"].tolist() == [0, 1]
    assert out["values"].tolist() == pytest.approx([0.3, 0.8])
    assert out["scales"].tolist() == pytest.approx([0.2, 0.2])
    # Days before the model axis are dropped.
    late = bvd_inputs(rows, ["CD-IT", "CD-NK"], dt.date(2026, 10, 11))
    assert late["weeks"].tolist() == [0]
