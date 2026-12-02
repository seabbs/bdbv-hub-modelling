"""The `parts` relation: a place's aggregate row reading its daily rows.

A place's rows have roles: its daily count row, its aggregate rows (7-day
sums, weekly or 3-day totals; target rows after its count row) and its
lag rows. `parts` is directed: the query is a place's aggregate row, the
keys are that place's daily count row and its lag rows. It sits beside
`same`, `up` and `down`, which are unchanged.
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

LEGACY = ("same", "up", "down")


def masks(rows, pairs=sb.PAIRS):
    rows = torch.as_tensor(np.asarray(rows))
    return sb.pair_masks(rows[0], rows[1], pairs, rows[2])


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


def test_parts_runs_from_an_aggregate_row_to_its_own_count_and_lags():
    # CD (0) and CD-NK (1): counts 0-1, 7-day sums 2-3, lags 4-6 and 7-9.
    rows = sb.block_rows([0, 1, 0, 1], 2 * 3, [-1, 0])
    parts = masks(rows)["parts"]
    want = np.zeros((10, 10), dtype=bool)
    want[2, [0, 4, 5, 6]] = True
    want[3, [1, 7, 8, 9]] = True
    np.testing.assert_array_equal(parts.numpy(), want)
    # Directed: no count or lag row reads its aggregate through it.
    assert not parts[:, 2:4].any()


def test_parts_is_empty_without_aggregate_rows():
    assert not masks(sb.block_rows([0, 1], 2 * 3, [-1, 0]))["parts"].any()


def test_parts_lies_within_same_and_leaves_the_old_relations_as_they_were():
    rows = sb.block_rows([0, 1, 2, 0, 1, 2], 3 * 4, [-1, 0, 0])
    got = masks(rows)
    assert not (got["parts"] & ~got["same"]).any()
    place = torch.as_tensor(rows[0])
    parent = torch.as_tensor(rows[1])
    me = torch.eye(len(place), dtype=torch.bool)
    assert torch.equal(got["same"], (place[:, None] == place[None]) & ~me)
    up = (parent[:, None] == place[None]) & (parent[:, None] >= 0)
    assert torch.equal(got["up"], up)
    assert torch.equal(got["down"], up.T)


def test_the_old_relations_need_no_roles_but_parts_does():
    rows = torch.as_tensor(sb.block_rows([0, 1, 0, 1], 2 * 3, [-1, 0]))
    old = sb.pair_masks(rows[0], rows[1], LEGACY)
    assert list(old) == list(LEGACY)
    with pytest.raises(ValueError, match="role"):
        sb.pair_masks(rows[0], rows[1], ("parts",))


def test_a_model_with_the_old_three_runs_on_rows_with_roles():
    model = tiny_model()
    sb.attach(model, LEGACY)
    block = toy_period_block()
    batch = batch_of(block)
    rows = sb.block_rows(block["target_places"], N_PLACES * LAG, [-1, 0, 0])
    with torch.no_grad(), sb.assigned(model, rows):
        model(
            context=batch["context"],
            group_ids=batch["group_ids"],
            future_covariates=batch["future_covariates"],
            num_output_patches=batch["num_output_patches"],
        )


def test_a_model_without_parts_runs_the_same_on_rows_without_roles():
    # `assigned` takes `[place, parent]` rows; only `parts` needs roles.
    block = toy_period_block()
    batch = batch_of(block)
    rows = sb.block_rows(block["target_places"], N_PLACES * LAG, [-1, 0, 0])
    model = tiny_model()
    sb.attach(model, LEGACY)
    for name in LEGACY:
        getattr(model, sb.BIAS_MODULE).get_parameter(name).data.fill_(1.0)
    out = []
    for given in (rows, rows[:2]):
        with torch.no_grad(), sb.assigned(model, given):
            out.append(
                model(
                    context=batch["context"],
                    group_ids=batch["group_ids"],
                    future_covariates=batch["future_covariates"],
                    num_output_patches=batch["num_output_patches"],
                ).quantile_preds
            )
    assert torch.equal(out[0], out[1])
    full = tiny_model()
    sb.attach(full)
    with (
        torch.no_grad(),
        sb.assigned(full, rows[:2]),
        pytest.raises(ValueError, match="role"),
    ):
        full(
            context=batch["context"],
            group_ids=batch["group_ids"],
            future_covariates=batch["future_covariates"],
            num_output_patches=batch["num_output_patches"],
        )


def test_parts_starts_at_zero_and_gets_a_gradient():
    model = tiny_model()
    sb.attach(model)
    module = getattr(model, sb.BIAS_MODULE)
    assert module.pairs == sb.PAIRS
    assert not module.parts.any()
    block = toy_period_block()
    batch = batch_of(block)
    rows = sb.block_rows(block["target_places"], N_PLACES * LAG, [-1, 0, 0])
    model.train()
    with sb.assigned(model, rows):
        loss = model(
            context=batch["context"],
            group_ids=batch["group_ids"],
            future_covariates=batch["future_covariates"],
            num_output_patches=batch["num_output_patches"],
            future_target=batch["future_target"],
        ).loss
        loss.backward()
    for name in sb.PAIRS:
        grad = getattr(module, name).grad
        assert grad is not None, name
        assert torch.isfinite(grad).all(), name
        assert float(grad.abs().sum()) > 0, name


def test_parts_is_inert_at_zero_and_changes_forecasts_once_learned():
    """At zero the model forecasts as without `parts`; a non-zero
    `parts` changes what an aggregate row reads, and so the forecasts
    (later layers carry the change to the other rows too)."""
    block = toy_period_block()
    batch = batch_of(block)
    rows = sb.block_rows(block["target_places"], N_PLACES * LAG, [-1, 0, 0])

    def forecast(pairs, parts=0.0):
        model = tiny_model()
        sb.attach(model, pairs)
        if parts:
            getattr(model, sb.BIAS_MODULE).parts.data.fill_(parts)
        with torch.no_grad(), sb.assigned(model, rows):
            return model(
                context=batch["context"],
                group_ids=batch["group_ids"],
                future_covariates=batch["future_covariates"],
                num_output_patches=batch["num_output_patches"],
            ).quantile_preds

    old = forecast(LEGACY)
    assert torch.allclose(forecast(sb.PAIRS), old)
    moved = forecast(sb.PAIRS, parts=2.0)
    assert not torch.allclose(moved, old)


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
        assert bool(a["parts"].any()) == (period is not None)
