import math

import jax.numpy as jnp
import numpyro
import pytest

from nowcastrenewal.model.rt_observation import RtPseudoObservation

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


def test_group_rt_weights_each_place_by_its_infections():
    from nowcastrenewal.model.rt_observation import group_rt

    rt = jnp.array([1.0, 2.0, 4.0])
    weight = jnp.array([1.0, 3.0, 0.0])
    members = jnp.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    out = group_rt(rt, weight, members)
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


def test_a_week_rt_is_the_geometric_mean_of_its_days():
    rt = jnp.ones((7, 1)).at[:3].set(4.0)
    obs = RtPseudoObservation("bvd", 1.0, [0], [[True]], [0.0], [0.1], [0])
    group, _, _ = obs.log_group_rt(rt, jnp.ones((7, 1)), 0)
    assert float(group[0]) == pytest.approx(3 / 7 * math.log(4.0), rel=1e-6)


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
