"""One loc and scale per place for Chronos-2's inputs (`place_scale`)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos")

from chronos_toy import (  # noqa: E402
    LAG,
    N_PLACES,
    T,
    batch_of,
    tiny_model,
    toy_block,
    toy_period_block,
)

from nowcastfoundation import place_scale, series_bias  # noqa: E402
from nowcastfoundation.finetune import verify  # noqa: E402


def toy_rows(target_places=range(N_PLACES)):
    return series_bias.block_rows(
        list(target_places), N_PLACES * LAG, [-1, 0, 0]
    )


def encoded(model, block, rows=None):
    batch = batch_of(block)
    with series_bias.assigned(model, rows), torch.no_grad():
        _, loc_scale, _, _ = model.encode(
            context=batch["context"],
            group_ids=batch["group_ids"],
            future_covariates=batch["future_covariates"],
            num_output_patches=batch["num_output_patches"],
        )
    return loc_scale


def predict(model, block, rows=None):
    batch = batch_of(block)
    with series_bias.assigned(model, rows), torch.no_grad():
        out = model(
            context=batch["context"],
            group_ids=batch["group_ids"],
            future_covariates=batch["future_covariates"],
            num_output_patches=batch["num_output_patches"],
        )
    return out.quantile_preds


def placed_model():
    model = tiny_model()
    series_bias.attach(model)
    place_scale.apply(model, "place")
    return model


def pooled(block, place):
    """A place's count context and its lag rows' context and future."""
    x = block["context"]
    first = block["n_targets"] + place * LAG
    lags = x[first : first + LAG]
    values = np.concatenate([x[place, :T], lags.ravel()])
    values = values[~np.isnan(values)].astype(np.float64)
    return values.mean(), values.std()


def test_rows_of_a_place_share_one_loc_and_scale():
    block = toy_block()
    loc, scale = encoded(placed_model(), block, toy_rows())
    places = series_bias.row_places(N_PLACES, N_PLACES * LAG)
    for p in range(N_PLACES):
        at = places == p
        assert torch.unique(loc[at]).numel() == 1
        assert torch.unique(scale[at]).numel() == 1
        want_loc, want_scale = pooled(block, p)
        assert loc[at][0].item() == pytest.approx(want_loc, rel=1e-5)
        assert scale[at][0].item() == pytest.approx(want_scale, rel=1e-5)
    # The places differ, so their scales do.
    assert torch.unique(scale).numel() == N_PLACES


def test_aggregate_rows_take_their_place_s_scale_and_are_not_pooled():
    block = toy_period_block()
    rows = toy_rows([*range(N_PLACES), *range(N_PLACES)])
    loc, scale = encoded(placed_model(), block, rows)
    for p in range(N_PLACES):
        want_loc, want_scale = pooled(block, p)
        at = rows[0] == p
        assert torch.allclose(loc[at], loc[at][0])
        assert scale[at][0].item() == pytest.approx(want_scale, rel=1e-5)
        assert loc[at][0].item() == pytest.approx(want_loc, rel=1e-5)


def test_cases_only_in_the_lag_window_give_a_real_scale():
    # Place 0's counts are all zero up to the context's end, its cases
    # only in its lag rows' known future values.
    block = toy_block()
    x = block["context"]
    x[0, :T] = 0.0
    lag_rows = slice(N_PLACES, N_PLACES + LAG)
    x[lag_rows, :T] = 0.0
    x[lag_rows, T : T + 4] = [[3.0, 5.0, 2.0, 7.0], [4.0, 6.0, 3.0, 9.0]]
    loc, scale = encoded(placed_model(), block, toy_rows())
    want_loc, want_scale = pooled(block, 0)
    assert want_scale > 0.1
    assert scale[0].item() == pytest.approx(want_scale, rel=1e-5)
    assert loc[0].item() == pytest.approx(want_loc, rel=1e-5)
    # Chronos-2's own scale for that row is its eps.
    _, (_, row_scale) = tiny_model().instance_norm(batch_of(block)["context"])
    assert row_scale[0].item() == pytest.approx(1e-5)
    # The quantiles stay within a few multiples of the cases seen.
    q = predict(placed_model(), block, toy_rows())[0]
    assert torch.isfinite(q).all()
    assert q.abs().max().item() < 1e4


def test_target_future_values_never_reach_the_scale():
    block = toy_block()
    batch = batch_of(block)
    future = batch["future_covariates"].clone()
    future[:N_PLACES] = 1e6
    rows = torch.as_tensor(toy_rows())
    ctx = batch["context"]
    got = place_scale.shared_loc_scale(ctx, future, rows)
    want = place_scale.shared_loc_scale(ctx, batch["future_covariates"], rows)
    assert torch.equal(got[0], want[0])
    assert torch.equal(got[1], want[1])


def test_the_inverse_round_trips():
    model = placed_model()
    block = toy_block()
    batch = batch_of(block)
    rows = torch.as_tensor(toy_rows())
    loc_scale = place_scale.shared_loc_scale(
        batch["context"], batch["future_covariates"], rows
    )
    x = torch.nan_to_num(batch["context"], nan=0.0)
    scaled, _ = model.instance_norm(x, loc_scale)
    back = model.instance_norm.inverse(scaled, loc_scale)
    assert torch.allclose(back, x, rtol=1e-5, atol=1e-3)


def test_one_place_per_row_is_chronos_2_s_own_scale():
    batch = batch_of(toy_block())
    n = batch["context"].shape[0]
    rows = torch.stack(
        [
            torch.arange(n),
            torch.full((n,), -1),
            torch.full((n,), series_bias.COUNT),
        ]
    )
    got = place_scale.shared_loc_scale(batch["context"], None, rows)
    _, want = tiny_model().instance_norm(batch["context"])
    assert torch.allclose(got[0], want[0], rtol=1e-5)
    assert torch.allclose(got[1], want[1], rtol=1e-5)


def test_row_mode_is_chronos_2_bit_for_bit():
    block = toy_block()
    base = tiny_model()
    series_bias.attach(base)
    model = tiny_model()
    series_bias.attach(model)
    place_scale.apply(model, "row")
    assert not place_scale.installed(model)
    assert torch.equal(
        predict(model, block, toy_rows()), predict(base, block, toy_rows())
    )


def test_place_mode_changes_the_forecast():
    block = toy_block()
    base = tiny_model()
    series_bias.attach(base)
    placed = placed_model()
    assert place_scale.installed(placed)
    assert not torch.equal(
        predict(placed, block, toy_rows()), predict(base, block, toy_rows())
    )


def test_place_mode_needs_the_rows():
    with pytest.raises(ValueError, match="place"):
        predict(placed_model(), toy_block())


def test_unknown_mode_is_an_error():
    with pytest.raises(ValueError, match="scale"):
        place_scale.apply(tiny_model(), "column")


def test_only_place_mode_enters_the_settings_and_its_hash():
    assert place_scale.settings("row") == {}
    entry = place_scale.settings("place")
    assert entry["scale"] == "place"
    base = {"seed": 1, "note": "x"}
    assert verify.settings_hash(base | place_scale.settings("row")) == (
        verify.settings_hash(base)
    )
    assert verify.settings_hash(base | entry) != verify.settings_hash(base)
    assert place_scale.mode_of(base) == "row"
    assert place_scale.mode_of(base | entry) == "place"


def test_an_adapter_s_mode_is_read_from_its_settings(tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    (release / "settings.json").write_text(json.dumps({"scale": "place"}))
    assert place_scale.adapter_mode(release) == "place"
    segment = tmp_path / "n100"
    (segment / "finetuned-ckpt").mkdir(parents=True)
    (segment / "settings.json").write_text(json.dumps({"hash": "h"}))
    assert place_scale.adapter_mode(segment / "finetuned-ckpt") == "row"
    assert place_scale.adapter_mode(tmp_path / "none") == "row"


def test_a_copy_of_a_placed_model_scales_by_its_own_rows():
    import copy

    model = placed_model()
    twin = copy.deepcopy(model)
    assert twin.encode.__self__ is twin
    block = toy_block()
    assert torch.equal(
        predict(twin, block, toy_rows()), predict(model, block, toy_rows())
    )
