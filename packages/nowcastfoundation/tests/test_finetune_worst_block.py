"""The trainer runs its costliest step once before training
(`finetune.worstblock`, `finetune.stream.worst_block_check`)."""

import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")

from chronos_toy import tiny_model, toy_block  # noqa: E402

from nowcastfoundation import memory  # noqa: E402
from nowcastfoundation.finetune import adapter, verify  # noqa: E402
from nowcastfoundation.finetune import stream as fs  # noqa: E402
from nowcastfoundation.finetune import worstblock as wb  # noqa: E402

GB = 10**9
OOM = "CUDA out of memory. Tried to allocate 17.15 GiB."


@pytest.fixture
def short_context(monkeypatch):
    # The toy blocks have 48 steps of context, not the trainer's 288.
    monkeypatch.setattr(fs.ft, "CONTEXT", 48)


@pytest.fixture(autouse=True)
def fresh_process(monkeypatch):
    # Each test is a process that has not run the check yet.
    monkeypatch.setattr(fs, "_WORST_CHECKED", {"done": False})


def view(step: int, rows: int, tokens: int) -> wb.View:
    return wb.View(
        step, rows, tokens, memory.train_bytes(rows, tokens, size="tiny")
    )


class Meter:
    """A CUDA peak meter: `base` held at the start, `above` at the peak."""

    def __init__(self, base: int = 2 * GB, above: int = GB) -> None:
        self.base, self.above = base, above

    def start(self) -> None:
        pass

    def peak(self) -> int:
        return self.above


def test_the_costliest_view_is_taken_and_the_costliest_at_the_most_tokens():
    views = [view(0, 500, 27), view(1, 7137, 21), view(2, 800, 36)]
    chosen = wb.costliest(views)
    assert [v.step for v in chosen] == [1, 2]
    # One view both the costliest and at the most tokens is run once.
    same = [views[1], view(3, 100, 21)]
    assert [v.step for v in wb.costliest(same)] == [1]
    assert wb.costliest([]) == []


@pytest.mark.usefixtures("short_context")
def test_the_views_are_the_plan_s_steps_at_their_batch_s_tokens():
    from chronos.chronos2.dataset import DatasetMode

    short = toy_block(1)
    short["context"] = short["context"].copy()
    short["context"][:, :20] = np.nan
    blocks = [toy_block(0), short, toy_block(2)]
    data = fs.ByLength(blocks, 9, DatasetMode.TRAIN)
    plan = [(16, [1]), (16, [0, 2])]
    views = fs.plan_views(data, plan, "fp16", "tiny")
    assert [v.step for v in views] == [0, 1]
    for v, (_, indices) in zip(views, plan, strict=True):
        batch = data._build_batch(indices)
        assert v.rows == batch["context"].shape[0]
        assert v.tokens == fs.batch_tokens(batch)
        assert v.predicted == memory.train_bytes(
            v.rows, v.tokens, "fp16", "tiny"
        )
    assert views[1].predicted > views[0].predicted


def test_the_check_logs_the_peak_against_the_card_and_the_model():
    lines: list[str] = []
    ran: list[tuple[int, bool]] = []
    v = view(0, 7137, 21)
    predicted = memory.train_bytes(7137, 21, size="tiny")
    wb.check(
        [v],
        lambda w, recompute: ran.append((w.step, recompute)),
        needs_recompute=lambda _w: True,
        predict=lambda _w, _r: predicted,
        meter=Meter(above=predicted),
        total=48 * GB,
        clear=lambda: None,
        log=lines.append,
    )
    assert ran == [(0, True)]
    assert lines == [
        "worst-block check: 7,137 series × 21 tokens, peak "  # noqa: RUF001
        f"{(2 * GB + predicted) / GB:.2f} GB of 48.00 GB (model predicted "
        f"{(2 * GB + predicted) / GB:.2f} GB)"
    ]


def test_a_peak_above_the_model_warns_and_the_run_goes_on():
    lines: list[str] = []
    wb.check(
        [view(0, 100, 21)],
        lambda _w, _r: None,
        needs_recompute=lambda _w: False,
        predict=lambda _w, _r: GB,
        meter=Meter(above=2 * GB),
        total=48 * GB,
        clear=lambda: None,
        log=lines.append,
    )
    assert len(lines) == 2
    assert "WARNING" in lines[1]
    assert "memory model is optimistic" in lines[1]
    # Within the tolerance, no warning.
    lines.clear()
    wb.check(
        [view(0, 100, 21)],
        lambda _w, _r: None,
        needs_recompute=lambda _w: False,
        predict=lambda _w, _r: GB,
        meter=Meter(above=int(GB * (1 + wb.TOLERANCE / 2))),
        total=48 * GB,
        clear=lambda: None,
        log=lines.append,
    )
    assert len(lines) == 1


def test_running_out_even_recomputed_fails_at_once_with_the_fix():
    ran: list[bool] = []
    cleared: list[int] = []

    def run(_w: wb.View, recompute: bool) -> None:
        ran.append(recompute)
        raise RuntimeError(OOM)

    with pytest.raises(wb.WorstBlockError) as raised:
        wb.check(
            [view(0, 7137, 21)],
            run,
            needs_recompute=lambda _w: False,
            predict=lambda _w, _r: 20 * GB,
            meter=Meter(above=34 * GB),
            total=48 * GB,
            clear=lambda: cleared.append(1),
            log=lambda _line: None,
        )
    # Held as training would, then recomputed, then no more.
    assert ran == [False, True]
    assert cleared
    message = str(raised.value)
    assert "7,137 series × 21 tokens" in message  # noqa: RUF001
    assert "36.00 GB of 48.00 GB" in message
    assert "model predicted 22.00 GB" in message
    assert "memory model" in message
    assert "BLOCK_LIMIT" in message
    assert "finetune.block_limit" in message


def test_other_errors_are_not_taken_for_memory():
    def run(_w: wb.View, _recompute: bool) -> None:
        raise RuntimeError("shapes do not match")

    with pytest.raises(RuntimeError, match="shapes"):
        wb.check(
            [view(0, 10, 21)],
            run,
            needs_recompute=lambda _w: False,
            predict=lambda _w, _r: GB,
            meter=Meter(),
            total=48 * GB,
            clear=lambda: None,
            log=lambda _line: None,
        )


def test_the_random_state_is_restored():
    random.seed(1)
    np.random.seed(1)  # noqa: NPY002
    torch.manual_seed(1)
    before = (
        random.getstate(),
        np.random.get_state()[1].copy(),  # noqa: NPY002
        torch.get_rng_state(),
    )
    with wb.kept_rng():
        random.random()
        np.random.randint(10)  # noqa: NPY002
        torch.rand(3)
    assert random.getstate() == before[0]
    assert np.array_equal(np.random.get_state()[1], before[1])  # noqa: NPY002
    assert torch.equal(torch.get_rng_state(), before[2])


def cuda_rule() -> fs.MemoryRule:
    return fs.MemoryRule(48 * GB, GB)


def trainer(seed: int = 0):
    model = tiny_model(seed)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    return model, params, torch.optim.AdamW(params, lr=1e-3)


@pytest.mark.usefixtures("short_context")
def test_a_short_run_trains_the_same_with_and_without_the_check(monkeypatch):
    from chronos.chronos2.dataset import DatasetMode

    blocks = [toy_block(i) for i in range(4)]
    plan = [(16, [0, 1]), (16, [2]), (16, [3])]
    accepted = adapter.accepted_inputs()

    def run(checked: bool):
        np.random.seed(3)  # noqa: NPY002
        torch.manual_seed(3)
        model, params, optimiser = trainer()
        data = fs.ByLength(blocks, 18, DatasetMode.TRAIN)
        if checked:
            # The check's steps on the CPU, as on a card.
            real = fs.train_step

            def on_cpu(m, batch, acc, _device, *args, **kwargs):
                torch.rand(1)  # dropout would draw
                return real(m, batch, acc, "cpu", *args, **kwargs)

            monkeypatch.setattr(fs, "train_step", on_cpu)
            state = optimiser.state_dict()
            fs.worst_block_check(
                model,
                data,
                plan,
                accepted,
                "cuda",
                "fp32",
                cuda_rule(),
                params,
                meter=Meter(),
            )
            monkeypatch.setattr(fs, "train_step", real)
            assert optimiser.state_dict() == state
            assert all(p.grad is None for p in params)
        for _, indices in plan:
            optimiser.zero_grad()
            batch = data._build_batch(indices)
            loss = fs.train_step(model, batch, accepted, "cpu", 1.0)
            assert np.isfinite(loss)
            optimiser.step()
        return [p.detach().clone() for p in params], torch.rand(4)

    plain, plain_draw = run(False)
    checked, checked_draw = run(True)
    for a, b in zip(plain, checked, strict=True):
        assert torch.equal(a, b)
    assert torch.equal(plain_draw, checked_draw)


def test_the_check_is_skipped_without_cuda(capsys):
    model, params, _ = trainer()
    fs.worst_block_check(model, None, [], set(), "cpu", "fp32", None, params)
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1
    assert "[train] worst-block check skipped" in out[0]
    assert "no CUDA" in out[0]


def stepped(monkeypatch) -> list[int]:
    """Count the check's steps, none of them run."""
    calls: list[int] = []
    monkeypatch.setattr(
        fs, "train_step", lambda *_args, **_kwargs: calls.append(1) or 0.0
    )
    monkeypatch.setattr(fs, "free_memory", lambda _cache=True: None)
    return calls


class Data:
    """A `ByLength` of two toy blocks, built without running them."""

    def __init__(self) -> None:
        block = toy_block(0)
        self.inputs = [fs.tensors(block), fs.tensors(block)]
        self.lengths = [16, 16]

    def _build_batch(self, _indices: list[int]) -> dict:
        return {}


@pytest.mark.usefixtures("short_context")
def test_the_switch_turns_the_check_off(monkeypatch, capsys):
    calls = stepped(monkeypatch)
    model, params, _ = trainer()
    rule = cuda_rule()
    fs.worst_block_check(
        model,
        Data(),
        [(16, [0]), (16, [1])],
        set(),
        "cuda",
        "fp32",
        rule,
        params,
        enabled=False,
        meter=Meter(),
    )
    assert not calls
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1
    assert "worst-block check off" in out[0]
    argv = ["sims", "out", "--validation-seeds", "1", "2"]
    assert fs.build_parser().parse_args(argv).worst_block_check is True
    args = fs.build_parser().parse_args([*argv, "--no-worst-block-check"])
    assert args.worst_block_check is False
    # It never changes training, so it is outside the hash.
    assert "worst_block_check" in verify.NOT_HASHED


@pytest.mark.usefixtures("short_context")
def test_the_check_runs_once_a_process(monkeypatch):
    calls = stepped(monkeypatch)
    model, params, _ = trainer()
    for _ in range(2):
        fs.worst_block_check(
            model,
            Data(),
            [(16, [0])],
            set(),
            "cuda",
            "fp32",
            cuda_rule(),
            params,
            meter=Meter(above=0),
        )
    assert len(calls) == 1


def test_the_model_s_step_bytes_match_its_capacities():
    total = 48 * GB
    room = memory.room(total, size="tiny")
    fits = memory.training_capacity(total, precision="bf16", size="tiny")
    tokens = memory.TRAIN_TOKENS
    assert memory.train_bytes(fits, tokens, "bf16", "tiny") <= room
    assert memory.train_bytes(int(fits * 1.1), tokens, "bf16", "tiny") > room
    held = memory.held_capacity(total, precision="bf16", size="tiny")
    assert memory.train_bytes(held, tokens, "bf16", "tiny", False) <= room


def test_the_real_data_trainer_takes_the_switch():
    from nowcastfoundation.finetune import realdata

    argv = ["out", "--blocks", "b.pkl", "--until", "125"]
    assert realdata.build_parser().parse_args(argv).worst_block_check is True
    args = realdata.build_parser().parse_args([*argv, "--no-worst-block-check"])
    assert args.worst_block_check is False


@pytest.mark.usefixtures("short_context")
def test_the_real_data_check_takes_the_costliest_step_of_every_pass(
    monkeypatch,
):
    from nowcastfoundation.finetune import realdata

    ran: list[list[int]] = []

    class Built(Data):
        def _build_batch(self, indices: list[int]) -> dict:
            ran.append(indices)
            return {}

    monkeypatch.setattr(fs, "train_step", lambda *_a, **_k: 0.0)
    monkeypatch.setattr(fs, "free_memory", lambda _cache=True: None)
    lines: list[str] = []
    monkeypatch.setattr(fs, "log", lines.append)
    model, params, _ = trainer()
    # The second pass packs both blocks into one step: the costliest.
    plans = [[(16, [0]), (16, [1])], [(16, [0, 1])]]
    realdata.worst_block_check(
        model,
        Built(),
        plans,
        set(),
        "cuda",
        "fp32",
        cuda_rule(),
        params,
        size="tiny",
        meter=Meter(above=0),
    )
    assert ran == [[0, 1]]
    rows = 2 * toy_block(0)["context"].shape[0]
    assert lines[0].startswith(f"worst-block check: {rows} series")
    # Predicted at the real-data run's size, not the stream trainer's.
    tokens = fs.view_tokens(fs.tensors(toy_block(0)), 16)
    # Held, as the rule holds a step this small.
    assert not cuda_rule().needs_recompute(rows, tokens)
    step = memory.train_bytes(rows, tokens, "fp32", "tiny", recomputed=False)
    predicted = 2 * GB + step
    assert f"model predicted {predicted / GB:.2f} GB" in lines[0]


@pytest.mark.usefixtures("short_context")
def test_a_real_data_run_trains_the_same_with_and_without_the_check(
    monkeypatch,
):
    from chronos.chronos2.dataset import DatasetMode

    from nowcastfoundation.finetune import realdata

    blocks = [toy_block(i) for i in range(3)]
    plans = [[(16, [0, 1]), (16, [2])], [(16, [2]), (16, [1, 0])]]
    accepted = adapter.accepted_inputs()

    def run(checked: bool):
        monkeypatch.setattr(fs, "_WORST_CHECKED", {"done": False})
        np.random.seed(5)  # noqa: NPY002
        torch.manual_seed(5)
        model, params, optimiser = trainer()
        data = fs.ByLength(blocks, 18, DatasetMode.TRAIN)
        real = fs.train_step

        def on_cpu(m, batch, acc, _device, *args, **kwargs):
            torch.rand(1)
            return real(m, batch, acc, "cpu", *args, **kwargs)

        monkeypatch.setattr(fs, "train_step", on_cpu)
        realdata.worst_block_check(
            model,
            data,
            plans,
            accepted,
            "cuda",
            "fp32",
            cuda_rule(),
            params,
            enabled=checked,
            size="tiny",
            meter=Meter(),
        )
        monkeypatch.setattr(fs, "train_step", real)
        assert all(p.grad is None for p in params)
        assert optimiser.state_dict()["state"] == {}
        for plan in plans:
            for _, indices in plan:
                optimiser.zero_grad()
                batch = data._build_batch(indices)
                fs.train_step(model, batch, accepted, "cpu", 1.0)
                optimiser.step()
        return [p.detach().clone() for p in params], torch.rand(4)

    plain, plain_draw = run(False)
    checked, checked_draw = run(True)
    for a, b in zip(plain, checked, strict=True):
        assert torch.equal(a, b)
    assert torch.equal(plain_draw, checked_draw)
