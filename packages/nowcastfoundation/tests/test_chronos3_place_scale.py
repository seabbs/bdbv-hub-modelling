"""One loc and scale per place for Chronos-3's inputs (`place_scale`)."""

import copy
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")

from chronos3_toy import tiny_model  # noqa: E402
from chronos_toy import LAG, N_PLACES, T, toy_block  # noqa: E402

from nowcastfoundation import group_attention as ga  # noqa: E402
from nowcastfoundation import place_scale, series_bias  # noqa: E402
from nowcastfoundation.chronos3 import finetune as ft3  # noqa: E402
from nowcastfoundation.chronos3 import group_attention as ga3  # noqa: E402
from nowcastfoundation.chronos3 import series_bias as bias3  # noqa: E402


def rows():
    return series_bias.block_rows(
        list(range(N_PLACES)), N_PLACES * LAG, [-1, 0, 0]
    )


def inputs(block=None, target=False):
    """A toy block as Chronos-3's inputs: its lags' known future values."""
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
    bias3.attach(model)
    return model


def placed(seed=0):
    model = biased(seed)
    place_scale.apply(model, "place")
    return model


def encoded(model, block=None):
    with series_bias.assigned(model, rows()), torch.no_grad():
        _, embedding = model.encode(**inputs(block))
    return embedding.loc_scale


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
    places = series_bias.row_places(N_PLACES, N_PLACES * LAG)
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
    places = series_bias.row_places(N_PLACES, N_PLACES * LAG)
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


def test_it_trains_with_the_bias_adapter_and_recompute():
    base = ft3.lora_model(tiny_model(), bias=True)
    place_scale.apply(base, "place")
    assert place_scale.installed(base)
    recomputed = copy.deepcopy(base)
    ga3.install(recomputed, ga.Settings(kernel="sdpa", recompute_above=1))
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
        json.dumps(
            {"backend": "chronos3-tiny", **place_scale.settings("place")}
        )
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
    monkeypatch.setattr(bias3, "load_adapter", lambda model, _adapter: model)
    pipeline = b3.load(b3.weights_of("chronos3-tiny", str(adapter)), "cpu")
    assert place_scale.installed(pipeline.model)
