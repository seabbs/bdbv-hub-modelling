"""The runner of the evaluation rules (evaluate_offloaded.py)."""

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("chronos")

ROOT = Path(__file__).parents[2]


def runner():
    spec = importlib.util.spec_from_file_location(
        "evaluate_offloaded", ROOT / "workflow/scripts/evaluate_offloaded.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def snapshot(train, step, kinds):
    where = train / "evals" / f"step-{step:07d}"
    (where / "adapter").mkdir(parents=True)
    (where / "request.json").write_text(
        json.dumps({"step": step, "kinds": kinds, "n_validation": 2})
    )


@pytest.fixture
def fake(monkeypatch):
    mod = runner()
    calls = {"loads": 0, "evals": []}

    class Base:
        def to(self, _device):
            return self

    def load_base(_device):
        calls["loads"] += 1
        return Base()

    def evaluate(adapter, _base, _blocks, kinds, _batch, _split=None, real=()):
        calls["evals"].append((Path(adapter), list(kinds), len(real)))
        if "start" in kinds:
            return {"held_out_loss": 0.4}
        if "checkpoint" in kinds:
            return {"held_out_loss": 0.25, "held_out_loss_by_level": {}}
        return {"eval_loss": 0.3}

    monkeypatch.setattr(mod.fe, "load_base", load_base)
    monkeypatch.setattr(mod.fe, "evaluate", evaluate)
    monkeypatch.setattr(mod.fe, "load_blocks", lambda *_a, **_k: [{}, {}])
    monkeypatch.setattr(mod.fe.series_bias, "attach_for", lambda *_a: None)
    return mod, calls


def checkpoint_at(train, n, steps):
    where = train / f"n{n}"
    (where / "finetuned-ckpt").mkdir(parents=True)
    (where / "settings.json").write_text(
        json.dumps({"n_validation": 2, "n_outbreaks": n, "steps": steps})
    )
    return where


def test_checkpoint_writes_the_sidecar_with_the_start_loss(tmp_path, fake):
    mod, calls = fake
    train = tmp_path / "train"
    (train / "n500" / "finetuned-ckpt").mkdir(parents=True)
    (train / "n500" / "settings.json").write_text(
        json.dumps({"n_validation": 2, "n_outbreaks": 500, "steps": 31})
    )
    (train / "evals").mkdir()
    (train / "evals" / "step-0000000.json").write_text(
        json.dumps({"held_out_loss": 0.4})
    )
    out = train / "n500" / "held-out.json"
    mod.main(["checkpoint", str(train / "n500"), "--device", "cpu"])
    got = json.loads(out.read_text())
    assert got["held_out_loss"] == 0.25
    assert got["held_out_loss_start"] == 0.4
    assert calls["evals"][-1][1] == ["checkpoint"]
    assert calls["evals"][-1][0] == train / "n500" / "finetuned-ckpt"


def test_a_checkpoint_with_no_base_loss_fails_clearly(tmp_path, fake):
    mod, _calls = fake
    where = checkpoint_at(tmp_path / "train", 500, 31)
    with pytest.raises(SystemExit, match="base Chronos-2 loss"):
        mod.main(["checkpoint", str(where), "--device", "cpu"])


def test_base_scores_only_step_0_and_once(tmp_path, fake):
    mod, calls = fake
    train = tmp_path / "train"
    for step, kinds in ((0, ["start"]), (200, ["monitor"])):
        snapshot(train, step, kinds)
    first = checkpoint_at(train, 250, 200)
    mod.main(["base", str(first), "--device", "cpu"])
    assert [c[1] for c in calls["evals"]] == [["start"]]
    assert (train / "evals" / "step-0000000.json").exists()
    assert not (train / "evals" / "step-0000200.json").exists()
    mod.main(["base", str(first), "--device", "cpu"])
    assert len(calls["evals"]) == 1


def test_step_snapshots_are_not_scored(fake):
    # Only checkpoints are scored offloaded.
    mod, _ = fake
    with pytest.raises(SystemExit):
        mod.main(["steps", "n250", "--device", "cpu", "--eval-every", "200"])


def test_evaluation_logs_each_batch(tmp_path, fake, monkeypatch, capsys):
    mod, _ = fake
    train = tmp_path / "train"
    snapshot(train, 0, ["start"])

    def evaluate(*_a, **_k):
        mod.fs.report_batch(1, 2)
        mod.fs.report_batch(2, 2)
        return {"held_out_loss": 0.4}

    monkeypatch.setattr(mod.fe, "evaluate", evaluate)
    mod.main(["base", str(train / "n100"), "--device", "cpu"])
    out = capsys.readouterr().out
    assert "step-0000000: batch 1/2" in out
    assert "step-0000000: batch 2/2" in out
    # Outside an evaluation nothing is logged.
    mod.fs.report_batch(1, 2)
    assert "batch" not in capsys.readouterr().out


def test_base_chronos_2_s_step_0_is_cached_by_model_and_validation_set(
    tmp_path, fake
):
    mod, calls = fake
    cache = tmp_path / "cache"
    for run in ("a", "b"):
        train = tmp_path / run / "train"
        snapshot(train, 0, ["start"])
        (train / "held-out-blocks.json").write_text('{"outbreaks": [1]}')
        first = checkpoint_at(train, 250, 200)
        mod.main(["base", str(first), "--device", "cpu", "--cache", str(cache)])
        got = json.loads((train / "evals" / "step-0000000.json").read_text())
        assert got["held_out_loss"] == 0.4
    # Scored once: the second run takes the first's from the cache.
    assert [c[1] for c in calls["evals"]] == [["start"]]
    assert len(list(cache.glob("*.json"))) == 1


def test_the_runner_writes_the_same_results_over_workers(tmp_path, monkeypatch):
    # End to end on a tiny Chronos-2: step 0 and a checkpoint scored in
    # one process and over three workers write the same results, up to
    # float rounding from the workers' torch threads. The workers, fresh
    # interpreters, load the tiny model by name.
    monkeypatch.syspath_prepend(str(ROOT / "packages/nowcastfoundation/tests"))
    from chronos_toy import toy_base
    from test_finetune_offload import _approx, blocks, trained

    mod = runner()
    fs = mod.fs
    monkeypatch.setattr(mod.fe, "load_base", toy_base)
    out = {}
    for n in (1, 3):
        monkeypatch.setenv(mod.fe.WORKERS_ENV, str(n))
        train = tmp_path / f"w{n}" / "train"
        train.mkdir(parents=True)
        val = blocks(7)
        fs.save_blocks(val, train / fs.VALIDATION_SET)
        model = trained()
        request = {"n_validation": len(val), "batch_size": 2}
        fs.save_snapshot(
            model,
            train / "evals" / "step-0000000",
            {**request, "step": 0, "kinds": ["start"]},
        )
        where = train / "n500"
        model.save_pretrained(where / "finetuned-ckpt")
        (where / "settings.json").write_text(
            json.dumps({**request, "steps": 200})
        )
        mod.main(["base", str(where), "--device", "cpu"])
        mod.main(["checkpoint", str(where), "--device", "cpu"])
        out[n] = [
            {
                k: v
                for k, v in json.loads(path.read_text()).items()
                if k != "seconds"
            }
            for path in (
                train / "evals" / "step-0000000.json",
                where / "held-out.json",
            )
        ]
    assert out[3] == [_approx(r) for r in out[1]]


def test_the_runner_s_shards_gather_to_one_pass_s_results(
    tmp_path, monkeypatch
):
    # End to end on a tiny Chronos-2: step 0 and a checkpoint scored in
    # one pass, and in three shard jobs gathered, write the same results.
    monkeypatch.syspath_prepend(str(ROOT / "packages/nowcastfoundation/tests"))
    from chronos_toy import toy_base
    from test_finetune_offload import _approx, blocks, trained

    mod = runner()
    fs = mod.fs
    monkeypatch.setattr(mod.fe, "load_base", toy_base)
    monkeypatch.delenv(mod.fe.WORKERS_ENV, raising=False)
    drop = ("seconds", "shards")
    out = {}
    for sharded in (False, True):
        train = tmp_path / f"s{sharded}" / "train"
        train.mkdir(parents=True)
        val = blocks(7)
        fs.save_blocks(val, train / fs.VALIDATION_SET)
        model = trained()
        request = {"n_validation": len(val), "batch_size": 2}
        fs.save_snapshot(
            model,
            train / "evals" / "step-0000000",
            {**request, "step": 0, "kinds": ["start"]},
        )
        where = train / "n500"
        model.save_pretrained(where / "finetuned-ckpt")
        (where / "settings.json").write_text(
            json.dumps({**request, "steps": 200})
        )
        args = [str(where), "--device", "cpu"]
        if sharded:
            for what in ("base", "checkpoint"):
                files = [tmp_path / f"{what}-{k}.pkl" for k in range(3)]
                for k, f in enumerate(files):
                    shard = ["--shard", str(k), "--shards", "3"]
                    mod.main([what, *args, *shard, "--out", str(f)])
                mod.main([what, *args, "--gather", *map(str, files)])
        else:
            mod.main(["base", *args])
            mod.main(["checkpoint", *args])
        out[sharded] = [
            {
                k: v
                for k, v in json.loads(path.read_text()).items()
                if k not in drop
            }
            for path in (
                train / "evals" / "step-0000000.json",
                where / "held-out.json",
            )
        ]
    assert out[True] == [_approx(r) for r in out[False]]


def test_a_scored_step_0_s_shards_are_empty(tmp_path, fake):
    mod, calls = fake
    train = tmp_path / "train"
    snapshot(train, 0, ["start"])
    (train / "evals" / "step-0000000.json").write_text('{"held_out_loss": 1}')
    first = checkpoint_at(train, 250, 200)
    out = tmp_path / "shard.pkl"
    shard = ["--shard", "0", "--shards", "2", "--out", str(out)]
    mod.main(["base", str(first), "--device", "cpu", *shard])
    assert mod.read_shards([out])[0]["entries"] == {}
    assert calls["loads"] == 0


def test_a_pass_records_the_devices_its_shards_ran_on():
    mod = runner()
    assert mod.shard_devices(
        [{"device": "cuda"}, {"device": "cuda"}], "cpu"
    ) == ("cuda")
    assert mod.shard_devices([{"device": "cuda"}, {}], "cpu") == "cpu+cuda"
    assert mod.shard_devices([{}], "cpu") == "cpu"


def _main_base_key(mod, train, device):
    """Step 0's key as CPU caches were made with it."""
    import hashlib

    from nowcastfoundation.backends.chronos2 import inference_precision

    request = json.loads(
        (train / "evals/step-0000000/request.json").read_text()
    )
    key = {
        "model": mod.fe.CHRONOS_MODEL,
        "revision": mod.fe.CHRONOS_REVISION,
        "held_out": json.loads((train / mod.fs.VALIDATION_SET_KEY).read_text()),
        "request": {k: v for k, v in request.items() if k != "step"},
        "evaluator": hashlib.sha256(
            Path(mod.fe.__file__).read_bytes()
        ).hexdigest(),
        "precision": inference_precision(device),
    }
    text = json.dumps(key, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def test_step_0_s_cache_key_names_its_precision_not_its_device(
    tmp_path, monkeypatch
):
    # The CPU's keys stay as they were; a GPU at fp32 shares them, and a
    # step 0 scored at a reduced precision (MPS's bf16 by default) is
    # kept apart.
    mod = runner()
    train = tmp_path / "train"
    snapshot(train, 0, ["start"])
    (train / mod.fs.VALIDATION_SET_KEY).write_text('{"outbreaks": [1]}')
    monkeypatch.delenv("PRECISION", raising=False)
    cpu = mod.base_key(train, "cpu")
    assert cpu == _main_base_key(mod, train, "cpu")
    assert mod.base_key(train, "mps") != cpu
    monkeypatch.setenv("PRECISION", "fp32")
    assert mod.base_key(train, "mps") == cpu
    assert mod.base_key(train, "cuda") == cpu


def test_a_shard_records_its_device(tmp_path, fake):
    mod, _calls = fake
    train = tmp_path / "train"
    snapshot(train, 0, ["start"])
    (train / "evals" / "step-0000000.json").write_text('{"held_out_loss": 1}')
    first = checkpoint_at(train, 250, 200)
    out = tmp_path / "shard.pkl"
    shard = ["--shard", "0", "--shards", "2", "--out", str(out)]
    mod.main(["base", str(first), "--device", "cpu", *shard])
    assert mod.read_shards([out])[0]["device"] == "cpu"
