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

    def load_base(_device, _size="base"):
        calls["loads"] += 1
        return Base()

    def evaluate(adapter, _base, _blocks, kinds, _batch, _split=None, real=()):
        calls["evals"].append((Path(adapter), list(kinds), len(real)))
        if "start" in kinds:
            return {"held_out_loss": 0.4}
        if "checkpoint" in kinds:
            return {"held_out_loss": 0.25, "held_out_loss_by_level": {}}
        return {"eval_loss": 0.3}

    monkeypatch.setattr(mod.fa, "load_base", load_base)
    monkeypatch.setattr(mod.fe, "evaluate", evaluate)
    monkeypatch.setattr(mod.fe, "load_blocks", lambda *_a, **_k: [{}, {}])
    return mod, calls


def checkpoint_at(train, n, steps):
    key = train / "held-out-blocks.json"
    if not key.exists():
        key.parent.mkdir(parents=True, exist_ok=True)
        key.write_text('{"outbreaks": [0]}')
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
    with pytest.raises(SystemExit, match="base model loss"):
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


def test_base_model_s_step_0_is_cached_by_model_and_validation_set(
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
    # End to end on a tiny Chronos-3: step 0 and a checkpoint scored in
    # one process and over three workers write the same results, up to
    # float rounding from the workers' torch threads. The workers, fresh
    # interpreters, load the tiny model by name.
    monkeypatch.syspath_prepend(str(ROOT / "packages/nowcastfoundation/tests"))
    from chronos_toy import toy_base
    from test_finetune_offload import _approx, blocks, trained

    mod = runner()
    fs = mod.fs
    monkeypatch.setattr(mod.fa, "load_base", toy_base)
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


@pytest.mark.parametrize("scale", ["row", "place"])
def test_the_runner_s_shards_gather_to_one_pass_s_results(
    tmp_path, monkeypatch, scale
):
    # End to end on a tiny Chronos-3: step 0 and a checkpoint scored in
    # one pass, and in three shard jobs gathered, write the same results,
    # each scaled as the run trained.
    monkeypatch.syspath_prepend(str(ROOT / "packages/nowcastfoundation/tests"))
    from chronos_toy import toy_base
    from test_finetune_offload import _approx, blocks, trained

    from nowcastfoundation import place_scale

    mod = runner()
    fs = mod.fs
    monkeypatch.setattr(mod.fa, "load_base", toy_base)
    monkeypatch.delenv(mod.fe.WORKERS_ENV, raising=False)
    drop = ("seconds", "shards")
    out = {}
    for sharded in (False, True):
        train = tmp_path / f"s{sharded}" / "train"
        train.mkdir(parents=True)
        val = blocks(7)
        fs.save_blocks(val, train / fs.VALIDATION_SET)
        model = trained()
        place_scale.apply(model, scale)
        request = {"n_validation": len(val), "batch_size": 2}
        fs.save_snapshot(
            model,
            train / "evals" / "step-0000000",
            {**request, "step": 0, "kinds": ["start"]},
        )
        where = train / "n500"
        model.save_pretrained(where / "finetuned-ckpt")
        (where / "settings.json").write_text(
            json.dumps({**request, "steps": 200, **place_scale.settings(scale)})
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


@pytest.mark.parametrize("base_only", [False, True])
def test_validation_forecasts_are_scaled_as_the_run_trained(
    tmp_path, monkeypatch, base_only
):
    # The base model's forecasts beside a run scaled by place are scaled
    # by place too, as are its checkpoints'.
    monkeypatch.syspath_prepend(str(ROOT / "packages/nowcastfoundation/tests"))
    from chronos_toy import toy_base
    from test_finetune_offload import trained

    from nowcastfoundation import place_scale

    mod = runner()
    monkeypatch.setattr(mod.fa, "load_base", toy_base)
    monkeypatch.setattr(mod.fe, "load_blocks", lambda *_a, **_k: [{}])
    seen = []

    def forecasts(model, _blocks, _batch):
        seen.append(place_scale.installed(model))
        return []

    monkeypatch.setattr(mod.fe, "validation_forecasts", forecasts)
    where = tmp_path / "train" / "n500"
    trained().save_pretrained(where / "finetuned-ckpt")
    (where / "settings.json").write_text(
        json.dumps({"n_validation": 1, **place_scale.settings("place")})
    )
    mod.validation(where, "cpu", base_only=base_only)
    assert seen == [True]


def test_a_cached_step_0_s_shards_are_empty(tmp_path, fake):
    mod, calls = fake
    train = tmp_path / "train"
    snapshot(train, 0, ["start"])
    first = checkpoint_at(train, 250, 200)
    cache = tmp_path / "cache"
    cache.mkdir()
    key = mod.base_key(train)
    (cache / f"{key}.json").write_text('{"held_out_loss": 1, "kinds": []}')
    out = tmp_path / "shard.pkl"
    shard = ["--shard", "0", "--shards", "2", "--out", str(out)]
    mod.main(
        ["base", str(first), "--device", "cpu", *shard, "--cache", str(cache)]
    )
    got = mod.read_shards([out])[0]
    assert got["entries"] == {}
    assert got["cached"] == key
    assert calls["loads"] == 0


def test_a_pass_records_the_devices_its_shards_ran_on():
    mod = runner()
    assert mod.shard_devices(
        [{"device": "cuda"}, {"device": "cuda"}], "cpu"
    ) == ("cuda")
    assert mod.shard_devices([{"device": "cuda"}, {}], "cpu") == "cpu+cuda"
    assert mod.shard_devices([{}], "cpu") == "cpu"


def test_step_0_s_cache_key_names_its_model_size(tmp_path):
    # Neither the device nor the precision: a GPU's bf16 step 0 is the
    # CPU's fp32 one. Each size's base model has its own.
    mod = runner()
    train = tmp_path / "train"
    snapshot(train, 0, ["start"])
    (train / mod.fs.VALIDATION_SET_KEY).write_text('{"outbreaks": [1]}')
    assert mod.base_key(train) == mod.base_key(train, "base")
    assert mod.base_key(train, "mini") != mod.base_key(train)


def test_step_0_s_cache_key_follows_the_evaluator_s_stage_key(
    tmp_path, monkeypatch
):
    # Keyed on the evaluator's stage value, which maps proven no-op
    # changes back (`[[equivalence]]`), not on evaluate.py's bytes.
    mod = runner()
    train = tmp_path / "train"
    snapshot(train, 0, ["start"])
    (train / mod.fs.VALIDATION_SET_KEY).write_text('{"outbreaks": [1]}')
    monkeypatch.setattr(mod.stages, "stage_value", lambda *_a, **_k: "a")
    key = mod.base_key(train)
    edited = tmp_path / "evaluate.py"
    edited.write_text("# a no-op edit\n")
    monkeypatch.setattr(mod.fe, "__file__", str(edited))
    assert mod.base_key(train) == key
    monkeypatch.setattr(mod.stages, "stage_value", lambda *_a, **_k: "b")
    assert mod.base_key(train) != key


def test_a_shard_records_its_device(tmp_path, fake):
    mod, _calls = fake
    train = tmp_path / "train"
    snapshot(train, 0, ["start"])
    first = checkpoint_at(train, 250, 200)
    cache = tmp_path / "cache"
    cache.mkdir()
    key = mod.base_key(train)
    (cache / f"{key}.json").write_text('{"held_out_loss": 1, "kinds": []}')
    out = tmp_path / "shard.pkl"
    shard = ["--shard", "0", "--shards", "2", "--out", str(out)]
    mod.main(
        ["base", str(first), "--device", "cpu", *shard, "--cache", str(cache)]
    )
    assert mod.read_shards([out])[0]["device"] == "cpu"


@pytest.fixture
def sharded(fake, monkeypatch):
    """`fake` with shard scoring and joining stubbed."""
    mod, calls = fake
    calls["shards"] = []

    def shard_entries(_adapter, _base, _blocks, _kinds, _batch, _dev, k, n):
        calls["shards"].append(k)
        return {"entries": {k: 0.4}, "shard": k, "shards": n, "seconds": 1.0}

    def gather_shards(_blocks, _kinds, shards):
        if not any(s["entries"] for s in shards):
            raise ValueError("no shard scored validation blocks")
        return {"held_out_loss": 0.4}

    monkeypatch.setattr(mod.fe, "shard_entries", shard_entries)
    monkeypatch.setattr(mod.fe, "gather_shards", gather_shards)
    return mod, calls


def _shards(mod, first, files, cache):
    for k, f in enumerate(files):
        mod.main(
            [
                "base",
                str(first),
                "--device",
                "cpu",
                "--shard",
                str(k),
                "--shards",
                str(len(files)),
                "--out",
                str(f),
                "--cache",
                str(cache),
            ]
        )


def _gather(mod, first, files, cache):
    mod.main(
        ["base", str(first), "--device", "cpu", "--gather"]
        + [str(f) for f in files]
        + ["--cache", str(cache)]
    )


def test_a_re_key_scores_step_0_s_shards_once_and_then_reads_the_cache(
    tmp_path, sharded, monkeypatch
):
    # After a re-key Snakemake runs the shards while the old
    # step-0000000.json is still there, then removes it before the
    # gather. The shards score, the gather joins them, and the next pass
    # under the same key reads the cache.
    mod, calls = sharded
    train = tmp_path / "train"
    snapshot(train, 0, ["start"])
    first = checkpoint_at(train, 250, 200)
    cache = tmp_path / "cache"
    result = train / "evals" / "step-0000000.json"
    files = [tmp_path / f"{k}.pkl" for k in range(2)]
    monkeypatch.setattr(mod.stages, "stage_value", lambda *_a, **_k: "old")
    _shards(mod, first, files, cache)
    _gather(mod, first, files, cache)
    assert calls["shards"] == [0, 1]
    assert json.loads(result.read_text())["held_out_loss"] == 0.4
    # The evaluator's key moves; the old result is still there.
    monkeypatch.setattr(mod.stages, "stage_value", lambda *_a, **_k: "new")
    _shards(mod, first, files, cache)
    assert calls["shards"] == [0, 1, 0, 1]
    assert all(s["entries"] for s in mod.read_shards(files))
    result.unlink()
    _gather(mod, first, files, cache)
    assert json.loads(result.read_text())["held_out_loss"] == 0.4
    assert len(list(cache.glob("*.json"))) == 2
    # Under the same key again the shards are empty and the gather reads
    # the cache.
    result.unlink()
    _shards(mod, first, files, cache)
    assert calls["shards"] == [0, 1, 0, 1]
    assert all(s.get("cached") for s in mod.read_shards(files))
    _gather(mod, first, files, cache)
    assert json.loads(result.read_text())["held_out_loss"] == 0.4


def test_the_gather_never_joins_shards_that_skipped_scoring(tmp_path, sharded):
    # Shards that skipped, unmarked or on a cache entry since gone, are
    # removed so the next run scores them, and the gather fails rather
    # than joining them.
    mod, calls = sharded
    train = tmp_path / "train"
    snapshot(train, 0, ["start"])
    first = checkpoint_at(train, 250, 200)
    cache = tmp_path / "cache"
    files = [tmp_path / f"{k}.pkl" for k in range(3)]
    mod.write_shard(files[0], {"entries": {}, "shard": 0, "shards": 3})
    mod.write_shard(
        files[1], {"entries": {}, "shard": 1, "shards": 3, "cached": "x"}
    )
    mod.write_shard(
        files[2],
        {"entries": {2: 0.4}, "shard": 2, "shards": 3, "seconds": 1.0},
    )
    with pytest.raises(SystemExit, match="skipped"):
        _gather(mod, first, files, cache)
    assert not files[0].exists()
    assert not files[1].exists()
    assert files[2].exists()
    assert not (train / "evals" / "step-0000000.json").exists()
    assert calls["shards"] == []


def test_only_a_valid_cache_entry_skips_step_0_s_shards(tmp_path, sharded):
    mod, calls = sharded
    train = tmp_path / "train"
    snapshot(train, 0, ["start"])
    first = checkpoint_at(train, 250, 200)
    cache = tmp_path / "cache"
    cache.mkdir()
    kept = cache / f"{mod.base_key(train)}.json"
    kept.write_text('{"held_out_loss": 0.4}')
    assert mod.cached(train, cache) == kept
    assert mod.cached(train, None) is None
    bad = (
        "",
        "{",
        "{}",
        '{"held_out_loss": null}',
        '{"held_out_loss": NaN}',
        '{"held_out_loss": Infinity}',
        '{"held_out_loss": true}',
        "[1]",
    )
    for text in bad:
        kept.write_text(text)
        assert mod.cached(train, cache) is None, text
    # A shard scores past an invalid entry.
    _shards(mod, first, [tmp_path / "0.pkl"], cache)
    assert calls["shards"] == [0]
