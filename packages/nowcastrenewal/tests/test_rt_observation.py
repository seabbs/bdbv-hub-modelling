import math

import jax.numpy as jnp
import numpy as np
import numpyro
import pytest

from nowcastrenewal.model.rt_observation import RtPseudoObservation, group_rt

ARGS = {
    "weeks": [1, 1],
    "groups": [[True, True], [True, False]],
    "values": [0.0, 0.1],
    "scales": [0.1, 0.2],
    "kinds": [0, 1],
}


def sites(sd_inflation):
    obs = RtPseudoObservation("bvd", sd_inflation, **ARGS)
    rt = jnp.ones((21, 2))
    infections = jnp.ones((21, 2))
    with numpyro.handlers.trace() as tr, numpyro.handlers.seed(rng_seed=0):
        obs(rt=rt, infections=infections, n_init=0)
    return tr


def test_sites_are_named_from_the_name():
    tr = sites(1.5)
    assert set(tr) == {"bvd_log_rt_model", "bvd_z", "bvd_rt_obs"}
    assert tr["bvd_rt_obs"]["is_observed"]


def test_an_infinite_sd_inflation_adds_no_likelihood():
    assert "bvd_rt_obs" not in sites(math.inf)


def test_the_sd_inflation_multiplies_the_external_sds():
    tr = sites(1.5)
    scale = tr["bvd_rt_obs"]["fn"].base_dist.scale
    assert jnp.allclose(scale, 1.5 * jnp.asarray(ARGS["scales"]))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"sd_inflation": 0.9}, "sd_inflation"),
        ({"sd_inflation": math.nan}, "sd_inflation"),
        ({"weeks": [-1, 1]}, "weeks"),
        ({"weeks": [1]}, "weeks"),
        ({"groups": [True, False]}, "groups"),
        ({"values": [0.0]}, "values"),
        ({"scales": [0.1, 0.0]}, "positive"),
        ({"kinds": [0, 2]}, "kinds"),
    ],
)
def test_bad_inputs_raise(change, message):
    args = {"sd_inflation": 1.5, **ARGS, **change}
    with pytest.raises(ValueError, match=message):
        RtPseudoObservation("bvd", **args)


def test_repr_names_the_component():
    obs = RtPseudoObservation("bvd", 1.5, **ARGS)
    assert repr(obs) == (
        "RtPseudoObservation(name='bvd', sd_inflation=1.5, n_weeks=2, "
        "n_terms=2)"
    )


def test_group_rt_is_summed_infections_over_summed_pressure():
    from nowcastrenewal.model.rt_observation import group_rt

    infections = jnp.array([1.0, 6.0, 0.0])
    pressure = jnp.array([1.0, 3.0, 0.0])
    members = jnp.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    out = group_rt(infections, pressure, members)
    assert float(out[0]) == pytest.approx(7.0 / 4.0)
    assert math.isnan(float(out[1]))
    assert float(out[2]) == pytest.approx(7.0 / 4.0)


def test_each_term_takes_the_rt_of_its_own_week():
    # Rt is 1 in week 0 and 2 in week 1; each term reads its own week.
    rt = jnp.ones((14, 1)).at[7:].set(2.0)
    obs = RtPseudoObservation(
        "bvd", 1.0, [0, 1], [[True], [True]], [0.0, 0.0], [0.1, 0.1], [0, 0]
    )
    group, national, valid = obs.log_group_rt(rt, jnp.ones((14, 1)), 0)
    assert jnp.allclose(group, jnp.log(jnp.array([1.0, 2.0])))
    assert jnp.allclose(national, group)
    assert bool(valid.all())


def test_a_week_rt_is_its_infections_over_its_pressure():
    # Pressure is infections over the effective Rt: 3 / 4 + 4 / 1.
    rt = jnp.ones((7, 1)).at[:3].set(4.0)
    obs = RtPseudoObservation("bvd", 1.0, [0], [[True]], [0.0], [0.1], [0])
    group, _, _ = obs.log_group_rt(rt, jnp.ones((7, 1)), 0)
    assert float(group[0]) == pytest.approx(math.log(7 / 4.75), rel=1e-6)


def test_pooled_rt_is_summed_infections_over_summed_pressure():
    # Three places on 14 days; the terms read week 0, after 7 seeding
    # days. Infections are per resident, so both sums are in counts.
    rng = np.random.default_rng(1)
    rt = jnp.asarray(rng.uniform(0.5, 1.5, (14, 3)))
    infections = jnp.asarray(rng.uniform(0.1, 2.0, (14, 3)))
    fractions = jnp.array([0.5, 0.3, 0.2])
    obs = RtPseudoObservation(
        "bvd",
        1.0,
        [0, 0],
        [[True, True, True], [True, False, True]],
        [0.0, 0.0],
        [0.1, 0.1],
        [0, 1],
    )
    group, national, valid = obs.log_group_rt(rt, infections, 7, fractions)
    counts = np.asarray(infections[7:]) * np.asarray(fractions)
    pressure = counts / np.asarray(rt[7:])
    members = np.array([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
    expected = group_rt(counts.sum(0), pressure.sum(0), members)
    np.testing.assert_allclose(np.exp(group), expected, rtol=1e-5)
    np.testing.assert_allclose(np.exp(national), expected[0], rtol=1e-5)
    assert bool(valid.all())


def test_a_group_of_one_place_takes_that_place_rt():
    # Place 1 alone: its week's infections over its pressure, whatever
    # place 0 does. Its days alternate Rt 0.5 with 1 infection and Rt 1.5
    # with 4, on four and three days of week 0.
    rt = jnp.array([[2.0, 0.5], [1.0, 1.5]] * 4)[:7]
    infections = jnp.array([[3.0, 1.0], [1.0, 4.0]] * 4)[:7]
    obs = RtPseudoObservation(
        "bvd", 1.0, [0], [[False, True]], [0.0], [0.1], [1]
    )
    group, _, _ = obs.log_group_rt(rt, infections, 0, jnp.array([0.9, 0.1]))
    expected = (4 * 1.0 + 3 * 4.0) / (4 * 1.0 / 0.5 + 3 * 4.0 / 1.5)
    assert float(group[0]) == pytest.approx(math.log(expected), abs=1e-6)


def test_pooling_differing_growth_falls_below_the_infection_weighted_mean():
    # A small zone growing and a large one shrinking, from a renewal
    # with no depletion or mixing, so infections over the effective Rt
    # are each zone's infection pressure.
    gt = np.array([0.2, 0.5, 0.3])
    n_init, days = 7, 42
    rt = np.tile([1.4, 0.7], (days, 1))
    infections = _renewal(rt, np.tile([1.0, 50.0], (n_init, 1)), gt)
    weeks = list(range(1, (days - n_init) // 7))
    obs = RtPseudoObservation(
        "bvd",
        1.0,
        weeks,
        [[True, True]] * len(weeks),
        [0.0] * len(weeks),
        [0.1] * len(weeks),
        [0] * len(weeks),
    )
    group, _, _ = obs.log_group_rt(
        jnp.asarray(rt), jnp.asarray(infections), n_init
    )
    # BVDOutbreakSize's national Rt: the renewal ratio of the summed
    # infections.
    total = infections.sum(axis=1)
    pressure = np.array(
        [gt @ total[t - 1 : t - 1 - gt.size : -1] for t in range(n_init, days)]
    )
    by_week = total[n_init:].reshape(-1, 7).sum(1) / pressure.reshape(
        -1, 7
    ).sum(1)
    np.testing.assert_allclose(np.exp(group), by_week[weeks], rtol=1e-5)
    # Weighting each zone's Rt by its infections runs higher, most while
    # the zones are of a similar size.
    weekly = infections[n_init:].reshape(-1, 7, 2).sum(1)[weeks]
    weighted = (weekly * rt[0]).sum(1) / weekly.sum(1)
    pooled = np.exp(np.asarray(group))
    assert bool((pooled < weighted).all())
    assert weighted[0] - pooled[0] > 0.1


def test_a_term_with_no_infections_is_masked_out():
    # Place 1 has no infections in week 0, so its deviation there has
    # no Rt and adds nothing; in week 1 it does.
    infections = jnp.ones((14, 2)).at[:7, 1].set(0.0)
    obs = RtPseudoObservation(
        "bvd",
        1.0,
        [0, 1],
        [[False, True], [False, True]],
        [0.0, 0.0],
        [0.1, 0.1],
        [1, 1],
    )
    with numpyro.handlers.trace() as tr, numpyro.handlers.seed(rng_seed=0):
        obs(rt=jnp.ones((14, 2)), infections=infections, n_init=0)
    site = tr["bvd_rt_obs"]
    log_prob = site["fn"].log_prob(site["value"])
    assert float(log_prob[0]) == 0.0
    assert float(log_prob[1]) != 0.0
    assert jnp.isfinite(tr["bvd_log_rt_model"]["value"]).all()


def _renewal(rt, start, gt):
    """Infections of a renewal with no depletion or mixing."""
    days, n_init = rt.shape[0], start.shape[0]
    infections = np.vstack([start, np.zeros((days - n_init, start.shape[1]))])
    for t in range(n_init, days):
        pressure = gt @ infections[t - 1 : t - 1 - gt.size : -1]
        infections[t] = rt[t] * pressure
    return infections


def test_area_rt_is_the_renewal_ratio_of_the_summed_infections():
    from nowcastrenewal.model.model import weekly_rt_from_days
    from nowcastrenewal.model.rt_observation import group_rt

    # A small zone growing and a large one shrinking.
    gt = np.array([0.2, 0.5, 0.3])
    n_init, days = 7, 42
    rt = np.tile([1.4, 0.7], (days, 1))
    infections = _renewal(rt, np.tile([1.0, 50.0], (n_init, 1)), gt)
    out = weekly_rt_from_days(rt[None], infections[None], gt, n_init)
    area = np.asarray(
        group_rt(out["infections"], out["weight"], np.array([[1.0, 1.0]]))
    )[0, :, 0]
    # The area's Rt is what a renewal fitted to its summed infections
    # gives: its new infections over its infection pressure.
    total = infections.sum(axis=1)
    pressure = np.array(
        [gt @ total[t - 1 : t - 1 - gt.size : -1] for t in range(n_init, days)]
    )
    expected = total[n_init:].reshape(-1, 7).sum(1) / pressure.reshape(
        -1, 7
    ).sum(1)
    np.testing.assert_allclose(area[1:], expected, rtol=1e-10)
    # The seeding week has no renewal, so no Rt.
    assert np.isnan(area[0])
    # Each zone keeps its own Rt.
    np.testing.assert_allclose(
        out["rt"][0, 1:], rt[n_init:].reshape(-1, 7, 2)[:, 0]
    )
