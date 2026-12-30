"""The series bias at inference: masks by name, the loader and samplers."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")
pytest.importorskip("peft")

from chronos_toy import LAG, N_PLACES, H, T, tiny_model, toy_block  # noqa: E402
from test_series_bias import FORWARD_KEYS, predict, toy_rows  # noqa: E402

from nowcastfoundation import series_bias  # noqa: E402


def trained_bias(steps: int = 5, pairs=series_bias.PAIRS):
    """A tiny model whose bias (of `pairs`) and LoRA trained a few steps."""
    from chronos_toy import batch_of
    from peft import LoraConfig, get_peft_model

    model = tiny_model()
    series_bias.attach(model, pairs)
    config = LoraConfig(
        r=2,
        lora_alpha=4,
        target_modules=["self_attention.q"],
        modules_to_save=[series_bias.BIAS_MODULE],
    )
    peft_model = get_peft_model(model, config)
    params = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=0.1)
    batch = batch_of(toy_block())
    for _ in range(steps):
        with series_bias.assigned(peft_model, toy_rows()):
            loss = peft_model(
                **{k: batch[k] for k in FORWARD_KEYS},
                num_output_patches=batch["num_output_patches"],
                future_target=batch["future_target"],
            ).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    return peft_model.eval()


def test_germany_pairs_by_name():
    # Germany at inference: CD, CD-<state>, CD-A<i> (data/germany.py).
    places = ["CD", "CD-BY", "CD-BE", "CD-A0", "CD-A5"]
    parents = series_bias.parents_of(places)
    assert parents == [-1, 0, 0, 0, 0]
    rows = series_bias.block_rows(range(len(places)), 2 * len(places), parents)
    delays, up, down = series_bias.pair_masks(
        torch.as_tensor(rows[0]), torch.as_tensor(rows[1])
    ).values()
    place = rows[0]
    for q in range(len(place)):
        for k in range(len(place)):
            assert bool(delays[q, k]) == (place[q] == place[k] and q != k)
            assert bool(up[q, k]) == (place[q] != 0 and place[k] == 0)
            assert bool(down[q, k]) == (place[q] == 0 and place[k] != 0)
    # States and ages are siblings, not linked to each other.
    assert not up[1, 2]
    assert not down[1, 2]


def bdbv_places(n: int) -> list[str]:
    """CD, its provinces and their zones: `n` places in all."""
    places = ["CD"]
    p = 0
    while len(places) < n:
        province = f"CD-P{p:02d}"
        places.append(province)
        z = 0
        while len(places) < n and z < 30:
            places.append(f"{province}-{z:02d}")
            z += 1
        p += 1
    return places


@pytest.mark.parametrize("n", [600, 1000])
def test_bdbv_pairs_by_name_beyond_128_places(n):
    places = bdbv_places(n)
    parents = series_bias.parents_of(places)
    at = {p: i for i, p in enumerate(places)}
    for i, p in enumerate(places):
        if p == "CD":
            assert parents[i] == -1
        elif p.count("-") == 1:
            assert parents[i] == at["CD"]
        else:
            assert parents[i] == at[p.rsplit("-", 1)[0]]
    rows = series_bias.block_rows(range(n), 0, parents)
    assert rows[0].max() == n - 1
    delays, up, down = series_bias.pair_masks(
        torch.as_tensor(rows[0]), torch.as_tensor(rows[1])
    ).values()
    assert not delays.any()
    # Each place with a parent points up to it, and it down to the place.
    assert int(up.sum()) == int(down.sum()) == sum(q >= 0 for q in parents)
    assert torch.equal(up, down.T)


def test_a_1000_place_block_runs_with_the_bias():
    model = trained_bias()
    n = 1000
    rng = np.random.default_rng(0)
    target = rng.poisson(5.0, (n, T + H)).astype(np.float32)
    block = {
        "context": target,
        "n_targets": n,
        "n_covariates": 0,
        "n_future_covariates": 0,
        "prediction_length": H,
    }
    rows = series_bias.block_rows(
        range(n), 0, series_bias.parents_of(bdbv_places(n))
    )
    out = predict(model, block, rows)
    assert out.shape[0] == n
    assert torch.isfinite(out).all()


def test_a_block_with_no_parents_links_nothing():
    places = ["R1", "R2", "R3"]
    parents = series_bias.parents_of(places)
    assert parents == [-1, -1, -1]
    rows = series_bias.block_rows(range(3), 6, parents)
    _, up, down = series_bias.pair_masks(
        torch.as_tensor(rows[0]), torch.as_tensor(rows[1])
    ).values()
    assert not up.any()
    assert not down.any()


def test_a_bias_adapter_loads_through_the_strict_loader(tmp_path):
    model = trained_bias()
    model.save_pretrained(tmp_path / "bias")
    loaded = series_bias.load_adapter(tiny_model(), tmp_path / "bias")
    assert series_bias.has_bias(loaded)
    block = toy_block()
    want = predict(model, block, toy_rows())
    assert torch.allclose(predict(loaded, block, toy_rows()), want, atol=1e-5)


def test_an_adapter_loads_onto_its_model_s_device(tmp_path, monkeypatch):
    # An adapter loads onto its model's device, not PEFT's default, so
    # German scoring on the CPU never takes the trainer's GPU.
    from peft import PeftModel

    model = trained_bias()
    model.save_pretrained(tmp_path / "bias")
    seen = []
    load = PeftModel.from_pretrained.__func__

    def spy(cls, *args, **kwargs):
        seen.append(kwargs.get("torch_device"))
        return load(cls, *args, **kwargs)

    monkeypatch.setattr(PeftModel, "from_pretrained", classmethod(spy))
    series_bias.load_adapter(tiny_model(), tmp_path / "bias")
    assert seen == ["cpu"]


def test_a_dropped_bias_weight_is_an_error(tmp_path, monkeypatch):
    model = trained_bias()
    model.save_pretrained(tmp_path / "bias")
    # A loader that does not attach the bias would drop it silently.
    monkeypatch.setattr(series_bias, "adapter_has_bias", lambda _a: False)
    with pytest.raises(ValueError, match="has no place"):
        series_bias.load_adapter(tiny_model(), tmp_path / "bias")


def test_inference_gives_a_bias_model_its_rows_by_name(monkeypatch, tmp_path):
    from contextlib import contextmanager

    from nowcastfoundation import forecaster as foundation
    from nowcastfoundation.backends import chronos3 as backend3

    model = trained_bias()
    model.save_pretrained(tmp_path / "bias")
    loaded = series_bias.load_adapter(tiny_model(), tmp_path / "bias")
    monkeypatch.setattr(
        foundation,
        "_chronos",
        lambda _checkpoint=None: backend3._pipeline_class()(model=loaded),
    )
    seen = []
    real = series_bias.assigned

    @contextmanager
    def spy(m, rows, days=None):
        seen.append(np.asarray(rows))
        with real(m, rows, days):
            yield

    monkeypatch.setattr(series_bias, "assigned", spy)
    places = ["CD", "CD-KN", "CD-KN-01"]
    x = toy_block()["context"]
    names = [f"{p}_lag_{d}" for p in places for d in range(LAG)]
    lags = dict(zip(names, x[N_PLACES:], strict=True))
    group = {
        "target": x[:N_PLACES, :T],
        "past_covariates": {k: v[:T] for k, v in lags.items()},
        "future_covariates": {k: v[T:] for k, v in lags.items()},
        "places": places,
    }
    foundation.chronos_sampler([group], H, 5, 1)
    place, parent, _ = seen[-1]
    assert list(place[:N_PLACES]) == [0, 1, 2]
    assert list(parent[:N_PLACES]) == [-1, 0, 1]
    # Lags in the pipeline's sorted row order carry their own place.
    for k, name in enumerate(sorted(lags)):
        assert place[N_PLACES + k] == places.index(name.rsplit("_lag_", 1)[0])


def test_an_adapter_holds_and_states_its_pairs(tmp_path):
    trained_bias(1).save_pretrained(tmp_path / "bias")
    assert series_bias.adapter_pairs(tmp_path / "bias") == series_bias.PAIRS


def test_an_unknown_kind_of_pair_is_refused():
    with pytest.raises(ValueError, match="unknown series bias pairs"):
        series_bias.pairs_in([f"m.{series_bias.BIAS_MODULE}.sideways"])
    with pytest.raises(ValueError, match="unknown series bias pairs"):
        series_bias.attach(tiny_model(), ("sideways",))


def test_attach_for_gives_a_model_its_adapter_s_pairs(tmp_path):
    trained_bias(1).save_pretrained(tmp_path / "bias")
    model = tiny_model()
    assert series_bias.attach_for(model, tmp_path / "bias")
    assert series_bias.model_pairs(model) == series_bias.PAIRS


def test_chosen_pairs_are_put_in_their_order_and_checked():
    assert series_bias.chosen(["down", "delays"]) == ("delays", "down")
    for bad in (["sideways"], ["agg_of"], ["up", "up"]):
        with pytest.raises(ValueError, match="bias pairs"):
            series_bias.chosen(bad)
