"""The within-place relations: `delays` and `agg_of`.

A place's rows have roles: its daily count row, its aggregate rows (7-day
sums, weekly or 3-day totals; target rows after its count row) and its
lag rows. `delays` ties every ordered pair of a place's daily count and
lag rows, its delays group. `agg_of` is directed: a place's aggregate row
reads its delays group, and nothing runs the other way. `up` and `down`
are by place, whatever the roles.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos")
pytest.importorskip("peft")

from chronos_toy import (  # noqa: E402
    LAG,
    N_PLACES,
    batch_of,
    tiny_model,
    toy_period_block,
)

from nowcastfoundation import series_bias as sb  # noqa: E402

OLD = ("same", "up", "down")
"""The relations of checkpoints trained before `delays` and `agg_of`."""


def masks(rows, pairs=sb.PAIRS):
    rows = torch.as_tensor(np.asarray(rows))
    return sb.pair_masks(rows[0], rows[1], rows[2], pairs)


def forecast(model, block, rows):
    batch = batch_of(block)
    with torch.no_grad(), sb.assigned(model, rows):
        return model(
            context=batch["context"],
            group_ids=batch["group_ids"],
            future_covariates=batch["future_covariates"],
            num_output_patches=batch["num_output_patches"],
        ).quantile_preds


def period_rows(block):
    return sb.block_rows(block["target_places"], N_PLACES * LAG, [-1, 0, 0])


def test_a_place_first_target_row_is_its_count_and_later_ones_aggregates():
    roles = sb.row_roles([0, 1, 0, 1], 6)
    assert list(roles) == [sb.COUNT] * 2 + [sb.AGGREGATE] * 2 + [sb.LAG] * 6
    # No aggregate rows (weekly or 3-day sources), no lags (complete).
    assert list(sb.row_roles([0, 1], 0)) == [sb.COUNT, sb.COUNT]


def test_block_rows_carry_each_rows_role_and_batching_keeps_it():
    rows = sb.block_rows([0, 1, 0, 1], 2 * 3, [-1, 0])
    assert rows.shape == (3, 10)
    place, parent, role = rows
    assert list(place) == [0, 1, 0, 1, 0, 0, 0, 1, 1, 1]
    assert list(parent) == [-1, 0, -1, 0, -1, -1, -1, 0, 0, 0]
    assert list(role) == [0, 0, 1, 1, 2, 2, 2, 2, 2, 2]
    both = sb.batch_rows([rows, rows])
    assert list(both[0, 10:]) == list(place + 2)
    assert list(both[2]) == list(role) * 2


def test_delays_ties_every_pair_of_a_place_s_count_and_lag_rows():
    # CD (0) and CD-NK (1): counts 0-1, 7-day sums 2-3, lags 4-6 and 7-9.
    delays = masks(sb.block_rows([0, 1, 0, 1], 2 * 3, [-1, 0]))["delays"]
    want = np.zeros((10, 10), dtype=bool)
    for group in ([0, 4, 5, 6], [1, 7, 8, 9]):
        want[np.ix_(group, group)] = True
    np.fill_diagonal(want, False)
    np.testing.assert_array_equal(delays.numpy(), want)


def test_agg_of_runs_from_an_aggregate_row_to_its_delays_group_only():
    agg_of = masks(sb.block_rows([0, 1, 0, 1], 2 * 3, [-1, 0]))["agg_of"]
    want = np.zeros((10, 10), dtype=bool)
    want[2, [0, 4, 5, 6]] = True
    want[3, [1, 7, 8, 9]] = True
    np.testing.assert_array_equal(agg_of.numpy(), want)


def test_no_within_place_relation_runs_from_a_daily_row_to_its_aggregate():
    # Counts 0-1 and lags 4-9 reading the 7-day sums 2-3.
    got = masks(sb.block_rows([0, 1, 0, 1], 2 * 3, [-1, 0]))
    daily = torch.as_tensor([0, 1, 4, 5, 6, 7, 8, 9])
    for name in ("delays", "agg_of"):
        assert not got[name][daily][:, 2:4].any()


def test_agg_of_is_empty_without_aggregate_rows_and_delays_is_the_place():
    got = masks(sb.block_rows([0, 1], 2 * 3, [-1, 0]))
    assert not got["agg_of"].any()
    place = torch.as_tensor([0, 1, 0, 0, 0, 1, 1, 1])
    same = (place[:, None] == place[None]) & ~torch.eye(8, dtype=torch.bool)
    assert torch.equal(got["delays"], same)


def test_up_and_down_are_by_place_whatever_the_roles():
    rows = sb.block_rows([0, 1, 2, 0, 1, 2], 3 * 4, [-1, 0, 0])
    got = masks(rows)
    place = torch.as_tensor(rows[0])
    parent = torch.as_tensor(rows[1])
    up = (parent[:, None] == place[None]) & (parent[:, None] >= 0)
    assert torch.equal(got["up"], up)
    assert torch.equal(got["down"], up.T)


def test_an_old_checkpoint_s_same_is_read_as_delays():
    rows = sb.block_rows([0, 1, 0, 1], 2 * 3, [-1, 0])
    got = masks(rows, ("same", "delays"))
    assert torch.equal(got["same"], got["delays"])


def test_rows_without_roles_are_refused():
    model = tiny_model()
    sb.attach(model, ("up", "down"))
    block = toy_period_block()
    with pytest.raises(ValueError, match="role"):
        forecast(model, block, period_rows(block)[:2])


def test_the_relations_start_at_zero_and_each_gets_a_gradient():
    model = tiny_model()
    sb.attach(model)
    module = getattr(model, sb.BIAS_MODULE)
    assert module.pairs == sb.PAIRS == ("delays", "agg_of", "up", "down")
    block = toy_period_block()
    batch = batch_of(block)
    model.train()
    with sb.assigned(model, period_rows(block)):
        loss = model(
            context=batch["context"],
            group_ids=batch["group_ids"],
            future_covariates=batch["future_covariates"],
            num_output_patches=batch["num_output_patches"],
            future_target=batch["future_target"],
        ).loss
        loss.backward()
    for name in sb.PAIRS:
        param = getattr(module, name)
        assert not param.detach().any(), name
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        assert float(param.grad.abs().sum()) > 0, name


def test_agg_of_is_inert_at_zero_and_changes_forecasts_once_learned():
    block = toy_period_block()
    rows = period_rows(block)

    def run(pairs, agg_of=0.0):
        model = tiny_model()
        sb.attach(model, pairs)
        if agg_of:
            getattr(model, sb.BIAS_MODULE).agg_of.data.fill_(agg_of)
        return forecast(model, block, rows)

    without = run(("delays", "up", "down"))
    assert torch.allclose(run(sb.PAIRS), without)
    assert not torch.allclose(run(sb.PAIRS, agg_of=2.0), without)


def test_an_old_checkpoint_loads_with_its_same_as_delays(tmp_path):
    """An adapter saved with `same`, `up` and `down` loads; its `same`
    values act as `delays` and it has no `agg_of`, so on a block with
    aggregate rows it forecasts as a new model with those values."""
    from peft import LoraConfig, get_peft_model

    block = toy_period_block()
    rows = period_rows(block)
    old = tiny_model()
    sb.attach(old, OLD)
    for k, name in enumerate(OLD):
        getattr(old, sb.BIAS_MODULE).get_parameter(name).data.fill_(k + 1.0)
    config = LoraConfig(
        r=2,
        lora_alpha=4,
        target_modules=["self_attention.q"],
        modules_to_save=[sb.BIAS_MODULE],
    )
    get_peft_model(old, config).save_pretrained(tmp_path / "old")
    assert sb.adapter_pairs(tmp_path / "old") == OLD
    loaded = sb.load_adapter(tiny_model(), tmp_path / "old")
    assert sb.model_pairs(loaded) == OLD
    new = tiny_model()
    sb.attach(new, ("delays", "up", "down"))
    for k, name in enumerate(("delays", "up", "down")):
        getattr(new, sb.BIAS_MODULE).get_parameter(name).data.fill_(k + 1.0)
    assert torch.allclose(
        forecast(loaded, block, rows), forecast(new, block, rows), atol=1e-5
    )


def test_training_and_inference_build_the_same_relations_by_series():
    """Parity: the trainer's and the forecaster's rows, matched by name.

    The trainer keeps the lags place by place (`layout_block`'s order);
    Chronos-2 takes covariates sorted by name. So each series' place,
    parent and role, and the relations between any two series, must
    agree once both are put in one order.
    """
    from nowcastfoundation.backends.chronos2 import _group_rows
    from nowcastfoundation.finetune import stream
    from nowcastfoundation.forecaster import (
        HubTriangle,
        layout_block,
        rolling_rows,
    )

    places = ["DE", "DE-BW", "DE-BY", "DE-BW-A00"]
    days = [f"2021-11-{d:02d}" for d in range(1, 29)]
    rng = np.random.default_rng(1)
    final = rng.poisson(20, (len(places), len(days))).astype(float)
    partial = np.repeat(final[:, :, None], 5, axis=2) * 0.5
    tri = HubTriangle(days, final, partial, last=len(days) - 1)
    for layout, period in [
        ("ragged", rolling_rows(tri, 7)),
        ("ragged", None),
        ("complete", rolling_rows(tri, 7)),
    ]:
        group = layout_block(tri, layout, places, 20, period=period)
        lags = list(group.get("past_covariates", {}))
        n_t = len(group["target_places"])
        target_names = [
            f"{places[p]}#{'count' if k < len(places) else 'agg'}"
            for k, p in enumerate(group["target_places"])
        ]
        train = stream.block_rows(
            [
                {
                    "n_targets": n_t,
                    "n_covariates": len(lags),
                    "places": tuple(places),
                    "target_places": list(group["target_places"]),
                }
            ]
        )
        infer = _group_rows(group)
        assert train.shape == infer.shape == (3, n_t + len(lags))
        train_names = target_names + lags
        infer_names = target_names + sorted(lags)
        order = [train_names.index(n) for n in infer_names]
        np.testing.assert_array_equal(train[:, order], infer)
        a = masks(train[:, order])
        b = masks(infer)
        for k in a:
            assert torch.equal(a[k], b[k]), (layout, period is None, k)
        assert bool(a["agg_of"].any()) == (period is not None)
        # Lag rows exist only in the ragged layout, and only they and the
        # count row make a delays group bigger than one row.
        assert bool(a["delays"].any()) == (layout == "ragged")
        # Rows that Chronos-2 repeats for long horizons keep their role:
        # an aggregate row and its repeat are in no within-place relation.
        twice = torch.as_tensor(infer).repeat_interleave(2, dim=-1)
        c = masks(twice)
        agg = torch.nonzero(twice[2] == sb.AGGREGATE).flatten()
        for name in ("delays", "agg_of"):
            assert not c[name][agg][:, agg].any()
