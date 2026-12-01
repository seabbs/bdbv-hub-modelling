from pathlib import Path
from types import SimpleNamespace

import pytest
from flowlib import releases, rounds, runs, training


def _training(
    tmp_path: Path, sims_from: str = "local", **run
) -> training.Training:
    cfg = runs.load_config()
    cfg["runs"] = {"x": {"prefixes": [100, 200], "outbreaks": 200, **run}}
    cfg["train_runs"] = ["x"]
    local = {
        "ROOT": str(tmp_path),
        "HOST_NAME": "box",
        "REMOTE": "",
        "REMOTE_ROOT": "",
        "SIM_SEEDS": "",
        "SIMS_FROM": sims_from,
        "PUBLISH": "",
    }
    return training.Training(cfg, local, rounds.Rounds(cfg, local, None))


def _wc(**kw: str) -> SimpleNamespace:
    return SimpleNamespace(run="x", **kw)


def test_a_run_trains_in_its_own_folder(tmp_path: Path) -> None:
    t = _training(tmp_path)
    assert t.dir == f"{tmp_path}/runs"
    assert t.train_dir("x") == f"{tmp_path}/runs/x/train"
    assert t.trained_runs() == ["x"]
    assert t.ft("prefixes")(_wc()) == [100, 200]
    assert t.first_prefix("x") == 100


def test_a_machine_setting_wins_over_the_run_s(tmp_path: Path) -> None:
    t = _training(tmp_path)
    t.local = {**t.local, "CHRONOS_BATCH": "64"}
    assert t.local_or_ft("CHRONOS_BATCH", "outbreaks")(_wc()) == "64"
    assert t.local_or_ft("UNSET", "outbreaks")(_wc()) == 200


def test_a_checkpoint_reads_the_settings_before_it(tmp_path: Path) -> None:
    t = _training(tmp_path)
    train = t.train_dir("x")
    assert t.earlier_settings(_wc(n="200")) == [f"{train}/n100/settings.json"]


def test_validation_losses_are_asked_for_only_when_offloaded(
    tmp_path: Path,
) -> None:
    off = _training(tmp_path, eval="offload")
    train = off.train_dir("x")
    assert off.offloaded("x", 100) == [f"{train}/n100/held-out.json"]
    local = _training(tmp_path, eval="local")
    assert local.offloaded("x", 100) == []


def test_a_worker_copies_back_what_publishing_reads(tmp_path: Path) -> None:
    t = _training(tmp_path)
    back = t.segment_copy_back(_wc(n="100"))
    assert back[0] == f"{t.train_dir('x')}/n100/outbreaks.txt"
    assert len(back) == len(training.SEGMENT_COPY_BACK) + 2
    # And the segment's log and chunk timings over every attempt.
    assert back[-2:] == [
        f"{t.train_dir('x')}/n100.log",
        f"{t.train_dir('x')}/timings/n100.json",
    ]


def test_batches_come_from_local_rounds_only_when_the_run_reads_them(
    tmp_path: Path,
) -> None:
    t = _training(tmp_path, sims_from="local")
    seed = t.held_seeds("x")[0]
    got = t.fetch_source(_wc(seed=str(seed)))
    assert got["counts"].endswith(f"/sims/counts-{seed}.csv.gz")
    assert got["counts"].startswith(f"{tmp_path}/rounds/r")
    assert (
        _training(tmp_path, sims_from="release").fetch_source(
            _wc(seed=str(seed))
        )
        == []
    )


def test_the_held_out_seeds_are_one_range(tmp_path: Path) -> None:
    t = _training(tmp_path)
    seeds = t.held_seeds("x")
    assert t.held_range("x") == f"{seeds[0]} {seeds[-1]}"


def test_a_saved_checkpoint_is_final(tmp_path: Path) -> None:
    t = _training(tmp_path)
    done = Path(t.train_dir("x")) / "n100" / "settings.json"
    done.parent.mkdir(parents=True)
    done.write_text("{}")
    assert t.saved("x", 100)
    assert not t.saved("x", 200)
    assert t.segment_inputs(_wc(n="100")) == {}
    assert t.published_checkpoints(None) == [
        f"{t.train_dir('x')}/n100/{name}"
        for name in ("published.json", "held-out.json")
    ]


def test_released_batches_are_listed_once_per_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def seeds(_repo: str, round_: int) -> set[int]:
        calls.append(round_)
        return {round_}

    monkeypatch.setattr(releases, "release_seeds", seeds)
    t = _training(tmp_path, sims_from="release")
    first = t.listed_batches("x")
    asked = len(calls)
    assert t.listed_batches("x") == first
    assert len(calls) == asked
    record = Path(t.runs["x"].dir) / "available-batches.txt"
    assert record.read_text().split() == [str(s) for s in sorted(first)]


def test_a_run_trains_while_a_segment_in_reach_is_unsaved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = _training(tmp_path)
    monkeypatch.setattr(t, "trainable", lambda _run: [100, 200])
    assert t.still_training() == ["x"]
    for n in (100, 200):
        where = Path(t.train_dir("x")) / f"n{n}"
        where.mkdir(parents=True)
        (where / "settings.json").write_text("{}")
    assert t.still_training() == []
    # Nothing in reach (no batches yet): no trainer is planned either.
    monkeypatch.setattr(t, "trainable", lambda _run: [])
    assert t.still_training() == []


def test_the_next_segment_s_batches_go_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flowlib import compute

    t = _training(tmp_path)
    monkeypatch.setattr(t, "next_seeds", lambda: frozenset({30200, 30201}))
    first, second, later = (
        t.batch_priority(SimpleNamespace(seed=str(s)))
        for s in (30200, 30201, 30202)
    )
    # The next segment's above the held-out evaluation, earlier seeds first.
    assert first > second > compute.NEXT_BATCH_PRIORITY
    assert compute.BATCH_PRIORITY <= later < compute.BATCH_PRIORITY + 1


def test_the_main_run_promotes_only_its_newest_saved_checkpoint(
    tmp_path: Path,
) -> None:
    t = _training(tmp_path)
    t.config = {**t.config, "live_run": "x"}
    assert t.main_checkpoint() == []
    assert t.promoted() == []
    for n in (100, 200):
        where = Path(t.train_dir("x")) / f"n{n}"
        where.mkdir(parents=True)
        (where / "settings.json").write_text("{}")
    newest = f"{t.train_dir('x')}/n200/published.json"
    assert t.main_checkpoint() == [newest]
    assert t.main_record == f"{tmp_path}/runs/{training.MAIN_RECORD}"
    assert t.main_record in t.published_checkpoints(None)
    # An ablation run never promotes its checkpoints.
    t.config = {**t.config, "live_run": "other"}
    assert t.main_checkpoint() == []
    assert t.main_record not in t.published_checkpoints(None)


def test_the_main_run_promotes_its_reported_checkpoint_once_chosen(
    tmp_path: Path,
) -> None:
    # Newest while it trains; its lowest held-out loss once selected
    # (nowcastfoundation.selection).
    import json

    from nowcastfoundation import selection

    t = _training(tmp_path)
    t.config = {**t.config, "live_run": "x"}
    train = Path(t.train_dir("x"))
    for n, loss in ((100, 0.3), (200, 0.4)):
        (train / f"n{n}").mkdir(parents=True)
        (train / f"n{n}" / "settings.json").write_text(
            json.dumps({"held_out_loss": loss})
        )
    assert t.main_checkpoint() == [f"{train}/n200/published.json"]
    selection.write_selection(train, [100, 200])
    assert t.selected("x") == 100
    assert t.main_checkpoint() == [f"{train}/n100/published.json"]


def test_a_run_selects_once_its_last_checkpoint_is_in_reach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = _training(tmp_path)
    record = f"{t.train_dir('x')}/{training.SELECTION_FILE}"
    monkeypatch.setattr(t, "trainable", lambda _run: [100])
    assert record not in t.finetune_inputs(None)
    monkeypatch.setattr(t, "trainable", lambda _run: [100, 200])
    assert record in t.finetune_inputs(None)
    # Its inputs: every checkpoint's settings and, offloaded, sidecar.
    assert t.selection_inputs(_wc()) == [
        f
        for n in (100, 200)
        for f in [
            f"{t.train_dir('x')}/n{n}/settings.json",
            *t.offloaded("x", n),
        ]
    ]
    assert t.offloaded("x", 100)


def test_validation_scores_read_the_validation_round_never_the_test_seeds(
    tmp_path: Path,
) -> None:
    # Each checkpoint's WIS is on the run's validation simulations; the
    # test round and the paper's held-out seeds are never scored.
    import yaml

    t = _training(tmp_path)
    cfg = runs.load_config()
    seeds = t.validation_seeds("x")
    assert seeds == t.held_seeds("x")
    test = t.rounds.seeds_of(cfg["grid_rounds"]["test_round"])
    paper = yaml.safe_load(
        (
            Path(__file__).parents[2] / "paper" / "workflow" / "config.yaml"
        ).read_text()
    )["heldout"]["synthetic_seeds"]
    assert not set(seeds) & set(test)
    assert not set(seeds) & set(paper)
    assert set(paper) <= set(t.test_seeds())
    assert set(test) <= set(t.test_seeds())


def test_a_real_run_selects_on_its_own_held_out_dates_alone(
    tmp_path: Path,
) -> None:
    # Its held-out loss is the trainer's, on its held-out real dates:
    # never a simulated sidecar, whatever its evaluation setting.
    t = _training(tmp_path, data="real", eval="offload")
    assert t.runs["x"].real
    assert t.selection_inputs(_wc()) == [
        f"{t.train_dir('x')}/n{n}/settings.json" for n in (100, 200)
    ]


def test_a_seed_file_with_validation_or_test_seeds_fails(
    tmp_path: Path,
) -> None:
    # Training seeds are disjoint from the run's validation seeds and the
    # grid's test seeds, a `seed_file` override included.
    t = _training(tmp_path)
    assert not set(t.training_seeds("x")) & set(t.held_seeds("x"))
    for clash in (t.held_seeds("x")[0], t.test_seeds()[0]):
        seeds = tmp_path / f"seeds-{clash}.txt"
        seeds.write_text(f"{t.training_seeds('x')[0]}\n{clash}\n")
        bad = _training(tmp_path, seed_file=str(seeds))
        with pytest.raises(ValueError, match=str(clash)):
            bad.training_seeds("x")


def _three_runs(tmp_path: Path, gpus: str = "") -> training.Training:
    cfg = runs.load_config()
    run = {"prefixes": [100, 200], "outbreaks": 200}
    cfg["runs"] = {name: dict(run) for name in ("a", "b", "c")}
    cfg["train_runs"] = ["a", "b", "c"]
    local = {
        "ROOT": str(tmp_path),
        "HOST_NAME": "box",
        "REMOTE": "",
        "REMOTE_ROOT": "",
        "SIM_SEEDS": "",
        "SIMS_FROM": "local",
        "PUBLISH": "",
        "GPUS": gpus,
    }
    return training.Training(cfg, local, rounds.Rounds(cfg, local, None))


def _final(t: training.Training, run: str) -> str:
    return f"{t.train_dir(run)}/n200/settings.json"


def test_with_one_gpu_a_run_trains_after_the_run_before_it_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = _three_runs(tmp_path)
    monkeypatch.setattr(t, "segment_seeds", lambda _run, _n: [])
    # The first run waits on no other run.
    assert "before" not in t.segment_inputs(SimpleNamespace(run="a", n="100"))
    # Every unsaved segment of a later run waits on the final checkpoint
    # of the run before it, so the GPU trains one run to its end first.
    for n in ("100", "200"):
        got = t.segment_inputs(SimpleNamespace(run="b", n=n))
        assert got["before"] == _final(t, "a")
    got = t.segment_inputs(SimpleNamespace(run="c", n="100"))
    assert got["before"] == _final(t, "b")


def test_with_two_gpus_two_runs_train_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = _three_runs(tmp_path, gpus="0,1")
    monkeypatch.setattr(t, "segment_seeds", lambda _run, _n: [])
    for run in ("a", "b"):
        got = t.segment_inputs(SimpleNamespace(run=run, n="100"))
        assert "before" not in got
    got = t.segment_inputs(SimpleNamespace(run="c", n="100"))
    assert got["before"] == _final(t, "a")


def test_a_saved_checkpoint_waits_on_no_run(tmp_path: Path) -> None:
    t = _three_runs(tmp_path)
    done = Path(t.train_dir("b")) / "n100" / "settings.json"
    done.parent.mkdir(parents=True)
    done.write_text("{}")
    assert t.segment_inputs(SimpleNamespace(run="b", n="100")) == {}


def test_on_a_cluster_no_run_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = _three_runs(tmp_path)
    t.local = {**t.local, "COMPUTE": "slurm"}
    monkeypatch.setattr(t, "segment_seeds", lambda _run, _n: [])
    got = t.segment_inputs(SimpleNamespace(run="c", n="100"))
    assert "before" not in got
