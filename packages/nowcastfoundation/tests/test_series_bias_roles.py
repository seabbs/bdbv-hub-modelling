"""Each row's place, parent and role, and the pairs they make.

A place's rows are its count row and its lag rows. `delays` ties every
ordered pair of a place's rows; `up` and `down` are by place, whatever
the roles.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nowcastfoundation import series_bias as sb  # noqa: E402


def masks(rows, pairs=sb.PAIRS):
    rows = torch.as_tensor(np.asarray(rows))
    return sb.pair_masks(rows[0], rows[1], pairs)


def test_block_rows_carry_each_rows_role_and_batching_keeps_it():
    rows = sb.block_rows([0, 1], 2 * 3, [-1, 0])
    assert rows.shape == (3, 8)
    place, parent, role = rows
    assert list(place) == [0, 1, 0, 0, 0, 1, 1, 1]
    assert list(parent) == [-1, 0, -1, -1, -1, 0, 0, 0]
    assert list(role) == [sb.COUNT] * 2 + [sb.LAG] * 6
    both = sb.batch_rows([rows, rows])
    assert list(both[0, 8:]) == list(place + 2)
    assert list(both[2]) == list(role) * 2


def test_delays_ties_every_pair_of_a_place_s_count_and_lag_rows():
    # CD (0) and CD-NK (1): counts 0-1, lags 2-4 and 5-7.
    delays = masks(sb.block_rows([0, 1], 2 * 3, [-1, 0]))["delays"]
    want = np.zeros((8, 8), dtype=bool)
    for group in ([0, 2, 3, 4], [1, 5, 6, 7]):
        want[np.ix_(group, group)] = True
    np.fill_diagonal(want, False)
    np.testing.assert_array_equal(delays.numpy(), want)


def test_up_and_down_are_by_place_whatever_the_roles():
    rows = sb.block_rows([0, 1, 2], 3 * 4, [-1, 0, 0])
    got = masks(rows)
    place = torch.as_tensor(rows[0])
    parent = torch.as_tensor(rows[1])
    up = (parent[:, None] == place[None]) & (parent[:, None] >= 0)
    assert torch.equal(got["up"], up)
    assert torch.equal(got["down"], up.T)


def test_training_and_inference_build_the_same_pairs_by_series():
    """Parity: the trainer's and the forecaster's rows, matched by name.

    The trainer keeps the lags place by place (`layout_block`'s order);
    the pipeline takes covariates sorted by name. So each series' place,
    parent and role, and the pairs between any two series, must agree
    once both are put in one order.
    """
    from nowcastfoundation.backends.runtime import _group_rows
    from nowcastfoundation.finetune import stream
    from nowcastfoundation.forecaster import HubTriangle, layout_block

    places = ["DE", "DE-BW", "DE-BY", "DE-BW-A00"]
    days = [f"2021-11-{d:02d}" for d in range(1, 29)]
    rng = np.random.default_rng(1)
    final = rng.poisson(20, (len(places), len(days))).astype(float)
    partial = np.repeat(final[:, :, None], 5, axis=2) * 0.5
    tri = HubTriangle(days, final, partial, last=len(days) - 1)
    for layout in ("ragged", "complete"):
        group = layout_block(tri, layout, places, 20)
        lags = list(group.get("past_covariates", {}))
        n_t = np.atleast_2d(group["target"]).shape[0]
        target_places = list(group.get("target_places", range(n_t)))
        train = stream.block_rows(
            [
                {
                    "n_targets": n_t,
                    "n_covariates": len(lags),
                    "places": tuple(places),
                    "target_places": target_places,
                }
            ]
        )
        infer = _group_rows(group)
        assert train.shape == infer.shape == (3, n_t + len(lags))
        train_names = [places[p] for p in target_places] + lags
        infer_names = [places[p] for p in target_places] + sorted(lags)
        order = [train_names.index(n) for n in infer_names]
        np.testing.assert_array_equal(train[:, order], infer)
        a = masks(train[:, order])
        b = masks(infer)
        for k in a:
            assert torch.equal(a[k], b[k]), (layout, k)
        # Lag rows exist only in the ragged layout, and only they and the
        # count row make a place more than one row.
        assert bool(a["delays"].any()) == (layout == "ragged")
