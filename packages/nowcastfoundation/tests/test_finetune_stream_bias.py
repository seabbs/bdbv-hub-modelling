"""The trainer's series bias (`finetune.stream --series-bias`)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos")
pytest.importorskip("peft")

from chronos_toy import HIER, LAG, N_PLACES, tiny_model, toy_block  # noqa: E402

from nowcastfoundation import series_bias  # noqa: E402
from nowcastfoundation.finetune import stream as fs  # noqa: E402


def padded(block: dict) -> dict:
    """A toy block as the trainer pads it: context then horizon."""
    return {**block, "levels": ["national", "leaf", "leaf"]}


@pytest.fixture
def short_context(monkeypatch):
    # The toy blocks have 48 steps of context, not the trainer's 288.
    monkeypatch.setattr(fs.ft, "CONTEXT", 48)


@pytest.mark.usefixtures("short_context")
def test_batches_carry_each_rows_place_and_parent():
    from chronos.chronos2.dataset import DatasetMode

    blocks = [padded(toy_block(0)), padded(toy_block(1))]
    data = fs.ByLength(blocks, 100, DatasetMode.TRAIN, bias=True)
    batch = data._build_batch([0, 1])
    place, parent, role = np.asarray(batch["series_rows"])
    per = N_PLACES * (1 + LAG)
    one = [series_bias.COUNT] * N_PLACES + [series_bias.LAG] * N_PLACES * LAG
    assert list(role) == one * 2
    assert len(place) == len(batch["context"]) == 2 * per
    rows = series_bias.row_places(N_PLACES, N_PLACES * LAG)
    assert list(place[:per]) == list(rows)
    assert list(place[per:]) == list(rows + N_PLACES)
    # Levels give the country as every other place's parent.
    assert list(parent[:N_PLACES]) == [-1, 0, 0]
    assert list(parent[per : per + N_PLACES]) == [-1, 3, 3]
    plain = fs.ByLength(blocks, 100, DatasetMode.TRAIN)._build_batch([0, 1])
    assert "series_rows" not in plain


def test_block_parents_come_from_place_names():
    block = {"n_targets": len(HIER), "n_covariates": 0, "places": HIER}
    _, parent, _ = fs.block_rows([block])
    assert list(parent) == series_bias.parents_of(HIER)


@pytest.mark.usefixtures("short_context")
def test_held_out_loss_with_a_zero_bias_is_base_chronos():
    block = padded(toy_block())
    model = tiny_model()
    series_bias.attach(model)
    assert fs.held_out_loss(model, [block], 100) == fs.held_out_loss(
        tiny_model(), [block], 100
    )


def test_lora_config_saves_the_bias_with_the_adapter():
    assert fs.lora_config(False).modules_to_save is None
    assert list(fs.lora_config(True).modules_to_save) == [
        series_bias.BIAS_MODULE
    ]


def test_bias_settings_enter_the_hash_only_when_on():
    assert fs.bias_settings(False) == {}
    on = fs.bias_settings(True, 1e-3)["series_bias"]
    assert on["init"] == "zero"
    assert on["learning_rate"] == 1e-3
    assert "nearest" in on["parent_rule"]
    # A checkpoint states its relations, so runs with others hash apart.
    assert on["relations"] == ["same", "up", "down", "parts"]


def test_a_subset_of_pairs_states_only_its_relations():
    on = fs.bias_settings(True, 1e-3, ("same",))["series_bias"]
    assert on["relations"] == ["same"]
    assert on["pairs"] == "same place (count and lag series)"
    # The three pairs before `parts` keep the settings they had as the
    # full set, so their checkpoints keep their hashes; the full set with
    # `parts` states it, so its checkpoints hash apart.
    old = fs.bias_settings(True, 1e-3, fs.LEGACY_PAIRS)["series_bias"]
    assert old["pairs"] == (
        "same place (count and lag series); parent and child either way round"
    )
    full = fs.bias_settings(True, 1e-3)["series_bias"]
    assert full["pairs"] != old["pairs"]
    assert full["pairs"].endswith(fs.PAIR_TEXT["parts"])


def _args(*extra: str):
    base = ["sims", "out", "--held-out-seeds", "1", "2", "--series-bias"]
    return fs.build_parser().parse_args([*base, *extra])


def test_the_bias_pairs_default_to_all_four():
    assert _args().bias_pairs == series_bias.PAIRS


@pytest.mark.parametrize(
    ("given", "want"),
    [(["same"], ("same",)), (["down", "up"], ("up", "down"))],
)
def test_a_run_with_bias_pairs_attaches_only_those(given, want):
    args = _args("--bias-pairs", *given)
    assert args.bias_pairs == want
    model = tiny_model()
    series_bias.attach(model, args.bias_pairs)
    assert series_bias.model_pairs(model) == want
    names = {
        n.rsplit(".", 1)[-1]
        for n, _ in model.named_parameters()
        if series_bias.BIAS_MODULE in n
    }
    assert names == set(want)


@pytest.mark.parametrize("given", [["sideways"], ["self_"], ["same", "same"]])
def test_unknown_or_repeated_bias_pairs_are_refused(given, capsys):
    with pytest.raises(SystemExit):
        _args("--bias-pairs", *given)
    assert "bias pairs" in capsys.readouterr().err


def test_the_bias_trains_in_its_own_group_at_its_own_rate():
    model = tiny_model()
    series_bias.attach(model)
    model = fs.lora_model(model, fs.lora_config(True))
    opt = torch.optim.AdamW(fs.param_groups(model, 1e-5, 1e-3))
    assert [g["lr"] for g in opt.param_groups] == [1e-5, 1e-3]
    bias = {
        id(p)
        for n, p in model.named_parameters()
        if series_bias.BIAS_MODULE in n and p.requires_grad
    }
    assert bias
    assert {id(p) for p in opt.param_groups[1]["params"]} == bias
    fs.set_learning_rates(opt, 50, 100)
    assert [g["lr"] for g in opt.param_groups] == [
        fs.learning_rate(50, 1e-5, 100),
        fs.learning_rate(50, 1e-3, 100),
    ]


def test_the_bias_round_trips_through_the_trainer_state(tmp_path):
    model = tiny_model()
    series_bias.attach(model)
    model = fs.lora_model(model, fs.lora_config(True))
    for n, p in model.named_parameters():
        if series_bias.BIAS_MODULE in n and p.requires_grad:
            p.data.fill_(0.25)
    opt = torch.optim.AdamW(fs.param_groups(model, 1e-5, 1e-3))
    fs.save_state(tmp_path / "state", model, opt, {"step": 3})
    fresh = tiny_model()
    series_bias.attach(fresh)
    fresh = fs.lora_model(fresh, fs.lora_config(True))
    opt2 = torch.optim.AdamW(fs.param_groups(fresh, 1e-5, 1e-3))
    assert fs.load_state(tmp_path / "state", fresh, opt2) == {"step": 3}
    got = [
        p
        for n, p in fresh.named_parameters()
        if series_bias.BIAS_MODULE in n and p.requires_grad
    ]
    assert got
    assert all(bool((p == 0.25).all()) for p in got)


def test_bias_summary_gives_each_pairs_values_by_layer_and_head():
    model = tiny_model()
    assert fs.bias_summary(model) == {}
    series_bias.attach(model)
    model = fs.lora_model(model, fs.lora_config(True))
    for n, p in model.named_parameters():
        if n.endswith(".same") and p.requires_grad:
            with torch.no_grad():
                p.copy_(torch.arange(p.numel(), dtype=p.dtype).view_as(p))
    summary = fs.bias_summary(model)
    assert set(summary) == set(series_bias.PAIRS)
    same = summary["same"]
    n = len(same["values"]) * len(same["values"][0])
    assert same["min"] == 0.0
    assert same["max"] == float(n - 1)
    assert same["mean"] == pytest.approx((n - 1) / 2)
    assert summary["up"]["max"] == 0.0


def test_each_group_reports_its_current_rate_by_name():
    model = tiny_model()
    series_bias.attach(model)
    model = fs.lora_model(model, fs.lora_config(True))
    opt = torch.optim.AdamW(fs.param_groups(model, 1e-5, 1e-3))
    fs.set_learning_rates(opt, 25, 100)
    assert fs.group_rates(opt) == {
        "lora": fs.learning_rate(25, 1e-5, 100),
        "bias": fs.learning_rate(25, 1e-3, 100),
    }


def test_a_places_period_totals_row_is_in_its_place():
    block = {
        "n_targets": 6,
        "n_covariates": 6,
        "places": ("CD", "CD-NK", "CD-IT"),
        "target_places": [0, 1, 2, 0, 1, 2],
    }
    place, parent, _ = fs.block_rows([block])
    assert list(place) == [0, 1, 2, 0, 1, 2, 0, 0, 1, 1, 2, 2]
    assert list(parent) == [-1, 0, 0, -1, 0, 0, -1, -1, 0, 0, 0, 0]


def test_the_bias_learning_rate_of_1e3_reaches_the_optimiser():
    parser = fs.build_parser()
    args = parser.parse_args(["sims", "out", "--held-out-seeds", "1", "2"])
    assert args.bias_lr == 1e-3
    model = tiny_model()
    series_bias.attach(model)
    model = fs.lora_model(model, fs.lora_config(True))
    opt = fs.make_optimiser(model, 1e-5, args.bias_lr)
    assert fs.group_rates(opt) == {"lora": 1e-5, "bias": 1e-3}


def test_neither_group_has_weight_decay():
    # As Chronos-2's own fit (the HF Trainer's default of 0).
    model = tiny_model()
    series_bias.attach(model)
    model = fs.lora_model(model, fs.lora_config(True))
    opt = fs.make_optimiser(model, 1e-5, fs.BIAS_LR)
    assert isinstance(opt, torch.optim.AdamW)
    decay = {g["name"]: g["weight_decay"] for g in opt.param_groups}
    assert decay == {"lora": 0.0, "bias": 0.0}


def test_a_state_with_other_pairs_is_not_resumed(tmp_path):
    # A run continues only with the bias it was trained with.
    other = (series_bias._SAVED_ONLY, *series_bias.PAIRS)
    model = tiny_model()
    series_bias.attach(model, other)
    model = fs.lora_model(model, fs.lora_config(True))
    opt = torch.optim.AdamW(fs.param_groups(model, 1e-5, 1e-3))
    fs.save_state(tmp_path / "state", model, opt, {"step": 3})
    fresh = tiny_model()
    series_bias.attach(fresh)
    peft = fs.lora_model(fresh, fs.lora_config(True))
    opt2 = torch.optim.AdamW(fs.param_groups(peft, 1e-5, 1e-3))
    with pytest.raises(ValueError, match="code it was trained with"):
        fs.load_state(tmp_path / "state", peft, opt2)


@pytest.mark.parametrize("checkpointed", [False, True])
def test_the_bias_added_in_time_chunks_trains_alike(monkeypatch, checkpointed):
    from chronos.chronos2.layers import GroupSelfAttention
    from chronos.chronos2.model import Chronos2EncoderBlock
    from chronos_toy import batch_of

    # Restored after the test, as the trainer's checkpointing patches it.
    monkeypatch.setattr(
        Chronos2EncoderBlock, "forward", Chronos2EncoderBlock.forward
    )
    if checkpointed:
        fs.checkpoint_large_batches(0)
    torch.manual_seed(0)
    model = tiny_model()
    series_bias.attach(model)
    with torch.no_grad():
        for p in getattr(model, series_bias.BIAS_MODULE).parameters():
            p.copy_(torch.randn_like(p))
    model.train()
    batch = batch_of(toy_block())
    rows = series_bias.block_rows(range(N_PLACES), N_PLACES * LAG, [-1, 0, 0])
    group = next(
        m for m in model.modules() if isinstance(m, GroupSelfAttention)
    )
    calls = []
    group.self_attention.q.register_forward_hook(lambda *_: calls.append(1))

    def step(chunk: int):
        monkeypatch.setattr(series_bias, "CHUNK_ELEMENTS", chunk)
        model.zero_grad()
        calls.clear()
        with series_bias.assigned(model, rows):
            loss = model(
                context=batch["context"],
                group_ids=batch["group_ids"],
                future_covariates=batch["future_covariates"],
                num_output_patches=batch["num_output_patches"],
                future_target=batch["future_target"],
            ).loss
            loss.backward()
        grads = {
            n: p.grad.clone()
            for n, p in model.named_parameters()
            if p.grad is not None
        }
        return loss.detach(), grads, len(calls)

    loss, grads, whole_calls = step(10**12)
    # One time step at a time: the group attention runs once a step.
    loss_c, grads_c, chunk_calls = step(1)
    assert chunk_calls > whole_calls
    torch.testing.assert_close(loss_c, loss)
    assert grads_c.keys() == grads.keys()
    assert any(series_bias.BIAS_MODULE in n for n in grads)
    for n in grads:
        torch.testing.assert_close(grads_c[n], grads[n], msg=n)


def test_each_chunk_s_attention_is_recomputed_in_backward(monkeypatch):
    # The mask plus bias of a chunk is rebuilt in backward, not kept, so
    # a layer never holds the whole (time, heads, rows, rows) sum; the
    # step trains as without it.
    from chronos.chronos2.layers import GroupSelfAttention
    from chronos_toy import batch_of

    torch.manual_seed(0)
    model = tiny_model()
    series_bias.attach(model)
    with torch.no_grad():
        for p in getattr(model, series_bias.BIAS_MODULE).parameters():
            p.copy_(torch.randn_like(p))
    model.train()
    batch = batch_of(toy_block())
    rows = series_bias.block_rows(range(N_PLACES), N_PLACES * LAG, [-1, 0, 0])
    group = next(
        m for m in model.modules() if isinstance(m, GroupSelfAttention)
    )
    calls = []
    group.self_attention.q.register_forward_hook(lambda *_: calls.append(1))
    monkeypatch.setattr(series_bias, "CHUNK_ELEMENTS", 1)

    def step(checkpointed: bool):
        model.zero_grad()
        calls.clear()
        with series_bias.assigned(model, rows, checkpoint=checkpointed):
            loss = model(
                context=batch["context"],
                group_ids=batch["group_ids"],
                future_covariates=batch["future_covariates"],
                num_output_patches=batch["num_output_patches"],
                future_target=batch["future_target"],
            ).loss
            loss.backward()
        grads = {
            n: p.grad.clone()
            for n, p in model.named_parameters()
            if p.grad is not None
        }
        return loss.detach(), grads, len(calls)

    loss, grads, kept_calls = step(False)
    loss_c, grads_c, recomputed_calls = step(True)
    assert recomputed_calls == 2 * kept_calls
    torch.testing.assert_close(loss_c, loss)
    assert grads_c.keys() == grads.keys()
    for n in grads:
        torch.testing.assert_close(grads_c[n], grads[n], msg=n)
