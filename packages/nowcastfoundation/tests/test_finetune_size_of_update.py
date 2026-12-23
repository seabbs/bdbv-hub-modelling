"""How much of the model a run trains: LoRA's rank and layers, or all."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")
pytest.importorskip("peft")

from chronos_toy import ragged_inputs, tiny_model, two_block_rows  # noqa: E402

from nowcastfoundation import group_attention, series_bias  # noqa: E402
from nowcastfoundation.finetune import adapter  # noqa: E402
from nowcastfoundation.finetune import realdata as rd  # noqa: E402
from nowcastfoundation.finetune import stream as fs  # noqa: E402

ARMS = {
    "default": (),
    "rank": ("--lora-rank", "32", "--lora-alpha", "64"),
    "feed-forward": ("--lora-feed-forward",),
    "all": ("--train-all",),
}

STREAM = ("sims", "out", "--validation-seeds", "1", "2")
REAL = ("out", "--blocks", "b.pkl", "--until", "1000")


def size_of(*extra: str) -> adapter.Update:
    return adapter.Update.of(fs.build_parser().parse_args([*STREAM, *extra]))


def peft_model(update: adapter.Update, seed: int = 0):
    from peft import get_peft_model

    model = tiny_model(seed, aggregation=True)
    fs.attach_attention(model, True)
    return get_peft_model(
        model, adapter.lora_config(True, update=update, model=model)
    )


def trained(model) -> dict:
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def train(model, steps: int = 2):
    optimiser = fs.make_optimiser(model, 1e-3, 1e-2)
    for _ in range(steps):
        with series_bias.assigned(model, two_block_rows()):
            model(**ragged_inputs()).loss.backward()
        optimiser.step()
        optimiser.zero_grad()
    return optimiser


def quantiles(model):
    model.eval()
    with torch.no_grad(), series_bias.assigned(model, two_block_rows()):
        return model(**ragged_inputs()).quantile_preds


def test_a_run_that_names_no_size_trains_as_before():
    # The settings, and so every default checkpoint's hash, are unchanged.
    update = size_of()
    assert update == adapter.Update()
    assert adapter.lora_settings(False, update) == {"r": 8, "alpha": 16}
    assert adapter.lora_settings(True, update) == {
        "r": 8,
        "alpha": 16,
        "modules_to_save": ["series_bias"],
    }
    config = adapter.lora_config(True, update=update)
    assert config.to_dict() == adapter.lora_config(True).to_dict()
    assert (config.r, config.lora_alpha) == (8, 16)
    assert config.target_modules == adapter.LORA_TARGETS


@pytest.mark.parametrize("bias", [False, True])
def test_a_run_that_names_no_size_trains_bit_for_bit_as_before(bias):
    # Against LoRA of rank 8 and alpha 16 written out.
    from peft import LoraConfig, get_peft_model

    def trained_from(config):
        model = tiny_model(aggregation=True)
        fs.attach_attention(model, bias)
        torch.manual_seed(1)
        model = get_peft_model(model, config)
        train(model)
        return trained(model)

    want = trained_from(
        LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=adapter.LORA_TARGETS,
            modules_to_save=[series_bias.BIAS_MODULE] if bias else None,
        )
    )
    got = trained_from(adapter.lora_config(bias, update=size_of()))
    assert got.keys() == want.keys()
    for name, p in want.items():
        assert torch.equal(got[name], p), name


def test_a_run_takes_its_rank_and_alpha():
    update = size_of(*ARMS["rank"])
    assert adapter.lora_settings(True, update)["r"] == 32
    assert adapter.lora_settings(True, update)["alpha"] == 64
    params = trained(peft_model(update))
    ranks = {p.shape[0] for n, p in params.items() if "lora_A" in n}
    assert ranks == {32}


def test_the_feed_forward_layers_join_the_adapter():
    update = size_of(*ARMS["feed-forward"])
    assert adapter.lora_settings(True, update)["feed_forward"] is True

    def layers(update):
        names = trained(peft_model(update))
        return {n.split(".lora_A")[0] for n in names if ".lora_A" in n}

    added = layers(update) - layers(adapter.Update())
    assert {n.split("encoder.")[-1] for n in added} == {
        f"block.{b}.layer.2.mlp.{w}" for b in range(2) for w in ("wi", "wo")
    }
    assert layers(adapter.Update()) < layers(update)


def test_training_all_reaches_every_weight_the_loss_uses():
    update = size_of(*ARMS["all"])
    assert adapter.lora_settings(True, update) == {
        "all_weights": True,
        "modules_to_save": ["series_bias"],
    }
    model = peft_model(update)
    base = tiny_model(aggregation=True)
    left = {
        n
        for n, _ in base.named_parameters()
        if not n.startswith(("aggregation_head.", "text."))
    }
    names = {
        n.removeprefix("base_model.model.").replace(
            ".modules_to_save.default", ""
        )
        for n in trained(model)
        if series_bias.BIAS_MODULE not in n
    }
    assert names == left
    optimiser = train(model, 1)
    group = optimiser.param_groups[0]
    assert group["name"] == "lora"
    assert len(group["params"]) == len(left)


@pytest.mark.parametrize("arm", ARMS)
def test_a_saved_run_forecasts_as_the_trained_model(tmp_path, arm):
    # Saved, then merged as the evaluator and the forecasts load it.
    model = peft_model(size_of(*ARMS[arm]))
    before = quantiles(model)
    model.train()
    train(model)
    want = quantiles(model)
    assert not torch.allclose(want, before, rtol=1e-4)
    model.save_pretrained(tmp_path)
    fresh = tiny_model(aggregation=True)
    group_attention.install(fresh)
    got = quantiles(series_bias.load_adapter(fresh, tmp_path))
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
    json.loads((tmp_path / "adapter_config.json").read_text())


@pytest.mark.parametrize("arm", ARMS)
def test_a_run_resumes_with_its_weights(tmp_path, arm):
    model = peft_model(size_of(*ARMS[arm]))
    optimiser = train(model)
    fs.save_state(tmp_path / "state", model, optimiser, {"step": 2})
    again = peft_model(size_of(*ARMS[arm]))
    opt = fs.make_optimiser(again, 1e-3, 1e-2)
    fs.load_state(tmp_path / "state", again, opt)
    for name, p in trained(model).items():
        assert torch.equal(trained(again)[name], p), name


def test_a_run_does_not_resume_at_another_size():
    # A state from before the entry was kept is not checked for it.
    saved = {"recipe": {"batch_size": 256, "lora": size_of().recipe()}}
    want = {"batch_size": 256, "lora": size_of(*ARMS["rank"]).recipe()}
    with pytest.raises(ValueError, match="lora"):
        fs.check_recipe(saved, want, "state")
    fs.check_recipe({"recipe": {"batch_size": 256}}, want, "state")


def test_only_the_text_layers_the_loss_does_not_reach_stay_frozen():
    from torch import nn

    model = nn.ModuleDict(
        {
            "encoder": nn.Linear(2, 2),
            "aggregation_head": nn.Linear(2, 2),
            "text": nn.ModuleDict(
                {
                    "projector": nn.Linear(2, 2),
                    "sentinel": nn.Embedding(1, 2),
                    "tags": nn.Embedding(1, 2),
                }
            ),
        }
    )
    assert list(adapter._whole_modules(model)) == ["encoder", "text.sentinel"]


def test_training_all_takes_no_lora_size():
    with pytest.raises(ValueError, match="train-all"):
        size_of("--train-all", "--lora-rank", "32")
    with pytest.raises(ValueError, match="train-all"):
        size_of("--train-all", "--lora-feed-forward")


@pytest.mark.parametrize("arm", ARMS)
def test_the_real_data_trainer_takes_the_same_sizes(arm):
    args = rd.build_parser().parse_args([*REAL, *ARMS[arm]])
    assert adapter.Update.of(args) == size_of(*ARMS[arm])
