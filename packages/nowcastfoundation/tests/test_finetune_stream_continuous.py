"""One trainer process for many prefixes (`--keep-states`, `--stop-by`).

A run trained in one process, and one stopped part way and resumed, save
the same checkpoints as one trained a segment (`--until`) at a time.
"""

import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
chronos = pytest.importorskip("chronos.chronos3")

sys.path.insert(0, str(Path(__file__).parent))

from chronos_toy import N_PLACES, T, tiny_model, toy_block  # noqa: E402

from nowcastfoundation.finetune import stream as fs  # noqa: E402

PER_OUTBREAK = 4
"""Toy blocks cut of each simulation."""


def _outbreaks(_sim_dir, seed):
    return [f"{seed}-{i:04d}" for i in (1, 2)]


def _ready(sim_dir, seeds):
    return [o for s in seeds for o in _outbreaks(sim_dir, s)]


def _cut(_sim_dir, ids, _seed, _per_simulation):
    # Each simulation's blocks are seeded by it alone, as `cut`'s are.
    pairs = []
    for simulation in ids:
        base = zlib.crc32(simulation.encode())
        for j in range(PER_OUTBREAK):
            block = toy_block(base + j)
            block |= {
                "source": "daily",
                "cadence": "daily",
                "cut": j,
                "mix": "toy",
                "levels": ["national"] + ["place"] * (N_PLACES - 1),
            }
            pairs.append((f"{simulation}-1", block))
    return pairs, []


def _base(*_args, **_kwargs):
    # The model trains with dropout: a resumed run must carry on the
    # random state the run had.
    model = tiny_model()
    dropout = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
    assert dropout
    for module in dropout:
        module.p = 0.1
    return model


@pytest.fixture
def toy(monkeypatch):
    monkeypatch.setattr(fs, "batch_outbreaks", _outbreaks)
    monkeypatch.setattr(fs, "ready_outbreaks", _ready)
    monkeypatch.setattr(fs, "seed_done", lambda *_: True)
    monkeypatch.setattr(fs, "sims_sha256", lambda *_: {})
    monkeypatch.setattr(fs, "code_commit", lambda: "c")
    monkeypatch.setattr(fs, "_cut_part", _cut)
    monkeypatch.setattr(fs, "cut_pool", lambda *_a, **_k: ThreadPoolExecutor(1))
    monkeypatch.setattr(fs.adapter, "load_base", _base)
    # The toy blocks' context is shorter than the trainer's.
    monkeypatch.setattr(fs.ft, "CONTEXT", T)

    def train(out: Path, *extra: str) -> None:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "finetune_stream",
                str(out.parent / "sims"),
                str(out),
                "--train-seeds", "1", "3",
                "--validation-seeds", "9", "9",
                "--holdout", "2",
                "--outbreaks", "6",
                "--prefixes", "2", "4",
                "--chunk", "1",
                "--batch-size", "2",
                "--device", "cpu",
                "--eval", "offload",
                "--eval-every", "1000",
                "--by-source-every", "1000",
                "--cut-workers", "1",
                *extra,
            ],
        )  # fmt: skip
        fs.main()

    return train


def _adapter(out: Path, n: int) -> bytes:
    return (
        out / f"n{n}" / "finetuned-ckpt" / "adapter_model.safetensors"
    ).read_bytes()


def _hash(out: Path, n: int) -> str:
    import json

    return json.loads((out / f"n{n}" / "settings.json").read_text())["hash"]


@pytest.mark.slow
def test_one_process_saves_the_checkpoints_segments_save(tmp_path, toy):
    segmented = tmp_path / "segmented" / "train"
    toy(segmented, "--until", "2")
    toy(segmented, "--until", "4")
    continuous = tmp_path / "continuous" / "train"
    toy(continuous, "--until", "4", "--keep-states")
    # Stopped after its first chunk, between prefixes, then resumed.
    stopped = tmp_path / "stopped" / "train"
    toy(stopped, "--until", "4", "--keep-states", "--stop-by", "0")
    state = (stopped / "state" / "state.json").read_text()
    assert '"done": 1' in state
    assert not (stopped / "n2").exists()
    toy(stopped, "--until", "4", "--keep-states")
    # The adapter moves between the prefixes.
    assert _adapter(segmented, 2) != _adapter(segmented, 4)
    for n in (2, 4):
        # Bit for bit: the adapters' bytes and the settings hash.
        assert _adapter(continuous, n) == _adapter(segmented, n), n
        assert _adapter(stopped, n) == _adapter(segmented, n), n
        assert _hash(continuous, n) == _hash(segmented, n), n
        assert _hash(stopped, n) == _hash(segmented, n), n
        # Each prefix keeps the state a segment keeps with it.
        for out in (continuous, stopped, segmented):
            kept = (out / f"n{n}" / "state" / "state.json").read_text()
            assert f'"done": {n}' in kept
    assert (continuous / "consumed.txt").read_text() == (
        segmented / "consumed.txt"
    ).read_text()


def test_a_run_stops_once_the_next_chunk_would_pass_its_time():
    now = time.time()
    assert not fs.stops_before(None, now, 1e9)
    # The slowest chunk took 100 s; 1.25 times it must fit.
    assert not fs.stops_before(now + 125, now, 100)
    assert fs.stops_before(now + 124, now, 100)
    assert np.isclose(fs.STOP_MARGIN, 1.25)


def test_the_trainer_starts_with_a_memory_rule(tmp_path, toy, monkeypatch):
    # On CUDA the trainer plans memory by its rule (`memory_rule`); here
    # one stands in on the CPU, so the start-up that reads it runs.
    made = []

    def rule(model, _device, state):
        made.append(fs.MemoryRule(16 * 2**30, fs.fixed_footprint(model), state))
        return made[-1]

    class Peak:  # the CPU has no CUDA peak to read
        def start(self):
            pass

        def peak(self):
            return 2**20

    monkeypatch.setattr(fs, "memory_rule", rule)
    monkeypatch.setattr(fs, "CudaPeak", Peak)
    out = tmp_path / "run"
    toy(out, "--until", "2")
    assert made
    assert (out / "n2" / "settings.json").exists()


@pytest.mark.slow
def test_an_offloaded_run_backfills_with_the_start_loss_it_scores(
    tmp_path, toy
):
    # The smoke variant's settings (workflow/variants/smoke.yaml): the
    # final prefix is the run's last outbreak, so the trainer backfills
    # its checkpoints with no evaluator's step 0 yet scored.
    import json

    out = tmp_path / "run" / "train"
    toy(
        out,
        "--train-seeds", "1", "10",
        "--validation-seeds", "90", "92",
        "--outbreaks", "20",
        "--prefixes", "10", "20",
        "--holdout", "5",
        "--cuts", "4",
        "--chunk", "10",
        "--eval-every", "10",
        "--by-source-every", "10",
        "--until", "20",
        "--keep-states",
    )  # fmt: skip
    step0 = json.loads((out / "evals" / "step-0000000.json").read_text())
    assert step0["kinds"] == ["start"]
    for n in (10, 20):
        got = json.loads((out / f"n{n}" / fs.sidecar.SIDECAR).read_text())
        assert got["held_out_loss_start"] == step0["held_out_loss"]
        assert np.isfinite(got["held_out_loss"])


@pytest.mark.slow
@pytest.mark.parametrize(
    ("options", "lora"),
    [
        (
            ("--lora-rank", "4", "--lora-alpha", "8"),
            {"r": 4, "alpha": 8},
        ),
        (
            ("--lora-feed-forward",),
            {"r": 8, "alpha": 16, "feed_forward": True},
        ),
        (("--train-all",), {"all_weights": True}),
    ],
)
def test_a_run_of_another_size_resumes_and_is_scored(
    tmp_path, toy, options, lora
):
    # Trained a segment at a time and in one process, then its checkpoints
    # loaded and scored as the evaluator scores them.
    import json

    runs = {"segments": tmp_path / "a" / "train", "one": tmp_path / "b/train"}
    size = ("--prefixes", "2", "6", *options)
    toy(runs["segments"], *size, "--until", "2")
    toy(runs["segments"], *size, "--until", "6")
    toy(runs["one"], *size, "--until", "6", "--keep-states")
    for n in (2, 6):
        assert _adapter(runs["one"], n) == _adapter(runs["segments"], n)
        assert _hash(runs["one"], n) == _hash(runs["segments"], n)
        where = runs["one"] / f"n{n}"
        assert json.loads((where / "settings.json").read_text())["lora"] == lora
        scored = json.loads((where / fs.sidecar.SIDECAR).read_text())
        assert np.isfinite(scored["held_out_loss"])
        assert scored["held_out_loss"] != scored["held_out_loss_start"]
    # A segment never carries on another size's state.
    with pytest.raises((ValueError, RuntimeError)):
        toy(runs["segments"], "--prefixes", "2", "6", "--until", "6")
