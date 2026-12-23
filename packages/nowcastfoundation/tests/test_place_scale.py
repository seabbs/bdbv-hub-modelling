"""One loc and scale per place for the model's inputs (`place_scale`)."""

import copy
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")

from chronos_toy import LAG, N_PLACES, T, tiny_model, toy_block  # noqa: E402

from nowcastfoundation import group_attention as ga  # noqa: E402
from nowcastfoundation import place_scale, series_bias  # noqa: E402
from nowcastfoundation.finetune import adapter as ft_adapter  # noqa: E402
from nowcastfoundation.finetune import verify  # noqa: E402


def rows():
    return series_bias.block_rows(
        list(range(N_PLACES)), N_PLACES * LAG, [-1, 0, 0]
    )


def inputs(block=None, target=False):
    """A toy block as the model's inputs: its lags' known future values."""
    x = toy_block()["context"] if block is None else block["context"]
    x = torch.from_numpy(x)
    future = x[:, T:].clone()
    future[:N_PLACES] = torch.nan
    out = {
        "context": x[:, :T],
        "group_ids": torch.zeros(x.shape[0], dtype=torch.long),
        "future_covariates": future,
        "num_output_patches": 1,
    }
    if target:
        out["future_target"] = x[:, T:]
    return out


def biased(seed=0):
    model = tiny_model(seed)
    series_bias.attach(model)
    return model


def placed(seed=0):
    model = biased(seed)
    place_scale.apply(model, "place")
    return model


def encoded(model, block=None):
    with series_bias.assigned(model, rows()), torch.no_grad():
        _, embedding = model.encode(**inputs(block))
    return embedding.loc_scale


def predict(model, block=None):
    with series_bias.assigned(model, rows()), torch.no_grad():
        return model(**inputs(block)).quantile_preds


def pooled(block, place):
    """A place's count context and its lag rows' context and future."""
    x = block["context"]
    first = N_PLACES + place * LAG
    values = np.concatenate([x[place, :T], x[first : first + LAG].ravel()])
    values = values[~np.isnan(values)].astype(np.float64)
    return values.mean(), values.std()


def test_row_is_upstream_s_scaling_exactly():
    model = biased()
    place_scale.apply(model, "row")
    assert not place_scale.installed(model)
    plain = biased()
    with series_bias.assigned(model, rows()), torch.no_grad():
        got = model(**inputs()).quantile_preds
    with series_bias.assigned(plain, rows()), torch.no_grad():
        want = plain(**inputs()).quantile_preds
    assert torch.equal(got, want)


def test_rows_of_a_place_share_one_loc_and_scale():
    block = toy_block()
    loc, scale, _ = encoded(placed(), block)
    places = rows()[0]
    for p in range(N_PLACES):
        at = places == p
        assert torch.unique(loc[at]).numel() == 1
        assert torch.unique(scale[at]).numel() == 1
        want_loc, want_scale = pooled(block, p)
        assert loc[at][0].item() == pytest.approx(want_loc, rel=1e-5)
        assert scale[at][0].item() == pytest.approx(want_scale, rel=1e-5)
    assert torch.unique(scale).numel() == N_PLACES
    # Upstream's own scaling gives each row its own.
    row_loc, _, _ = encoded(biased(), block)
    assert torch.unique(row_loc).numel() > N_PLACES


def test_the_place_scale_round_trips_through_the_output():
    # The quantiles are turned back by the same shared loc and scale, so
    # a place's inputs scaled by 10 give its quantiles times 10 and leave
    # every other row's as they were.
    model = placed()
    block = toy_block()
    with series_bias.assigned(model, rows()), torch.no_grad():
        q = model(**inputs(block)).quantile_preds
    scaled = copy.deepcopy(block)
    places = rows()[0]
    scaled["context"][places == 1] *= 10
    with series_bias.assigned(model, rows()), torch.no_grad():
        q10 = model(**inputs(scaled)).quantile_preds
    at = torch.as_tensor(places == 1)
    torch.testing.assert_close(q10[at], 10 * q[at], rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(q10[~at], q[~at], rtol=1e-4, atol=1e-4)


def test_place_needs_each_row_s_place():
    model = tiny_model()
    place_scale.apply(model, "place")
    with pytest.raises(ValueError, match="place"), torch.no_grad():
        model(**inputs())


def test_a_base_model_scaled_by_place_without_a_bias_takes_its_rows():
    # The base model beside a checkpoint (`finetune.evaluate.scaled`) has
    # the place scaling but no series bias: its rows still reach it.
    model = tiny_model()
    place_scale.apply(model, "place")
    assert not series_bias.model_pairs(model)
    assert series_bias.needs_rows(model)
    block = toy_block()
    loc, scale, _ = encoded(model, block)
    places = rows()[0]
    for p in range(N_PLACES):
        at = places == p
        want_loc, want_scale = pooled(block, p)
        assert loc[at][0].item() == pytest.approx(want_loc, rel=1e-5)
        assert scale[at][0].item() == pytest.approx(want_scale, rel=1e-5)
    assert torch.isfinite(predict(model, block)).all()


def test_the_slot_changes_no_forecast_of_a_model_with_a_bias():
    # Scaled after its bias, a model keeps the slot the bias made, as it
    # was; scaled before, the bias takes the slot. The same forecasts.
    model = biased()
    slot = getattr(model, series_bias.STATE)
    place_scale.apply(model, "place")
    assert getattr(model, series_bias.STATE) is slot
    other = tiny_model()
    place_scale.apply(other, "place")
    series_bias.attach(other)
    assert torch.equal(predict(other), predict(model))


def test_it_trains_with_the_bias_adapter_and_recompute():
    base = ft_adapter.lora_model(tiny_model(), bias=True)
    place_scale.apply(base, "place")
    assert place_scale.installed(base)
    recomputed = copy.deepcopy(base)
    ga.install(recomputed, recompute_above=1)
    grads = []
    for model in (base, recomputed):
        model.train()
        with series_bias.assigned(model, rows()):
            loss = model(**inputs(target=True)).loss
            loss.backward()
        assert torch.isfinite(loss)
        grads.append(
            {
                n: p.grad.clone()
                for n, p in model.named_parameters()
                if p.requires_grad and p.grad is not None
            }
        )
    assert grads[0]
    assert any(series_bias.BIAS_MODULE in n for n in grads[0])
    for name, g in grads[0].items():
        torch.testing.assert_close(grads[1][name], g, rtol=1e-4, atol=1e-6)


def test_a_place_checkpoint_forecasts_scaled_by_place(tmp_path, monkeypatch):
    from nowcastfoundation.backends import chronos3 as b3

    (tmp_path / "settings.json").write_text(
        json.dumps({"size": "tiny", **place_scale.settings("place")})
    )
    adapter = tmp_path / "finetuned-ckpt"
    adapter.mkdir()

    class Pipeline:
        def __init__(self, model):
            self.model = model

        @classmethod
        def from_pretrained(cls, *_, **__):
            return cls(biased())

    monkeypatch.setattr(b3, "_pipeline_class", lambda: Pipeline)
    monkeypatch.setattr(
        series_bias, "load_adapter", lambda model, _adapter: model
    )
    pipeline = b3.load(b3.weights_of(str(adapter), "tiny"), "cpu")
    assert place_scale.installed(pipeline.model)


def test_target_future_values_never_reach_the_scale():
    x = inputs()
    future = x["future_covariates"].clone()
    future[:N_PLACES] = 1e6
    found = torch.as_tensor(rows())
    ctx = x["context"]
    got = place_scale.shared_loc_scale(ctx, future, found)
    want = place_scale.shared_loc_scale(ctx, x["future_covariates"], found)
    assert torch.equal(got[0], want[0])
    assert torch.equal(got[1], want[1])


def test_place_mode_changes_the_forecast():
    model = placed()
    assert place_scale.installed(model)
    assert not torch.equal(predict(model), predict(biased()))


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
    model = placed()
    twin = copy.deepcopy(model)
    assert twin._embed.__self__ is twin
    assert torch.equal(predict(twin), predict(model))
