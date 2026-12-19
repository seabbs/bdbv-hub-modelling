import dataclasses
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


def test_the_validation_seeds_are_one_range(tmp_path: Path) -> None:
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


def test_a_trainer_starts_on_its_first_segment_s_batches(
    tmp_path: Path,
) -> None:
    # The trainer streams its batches as they land, so its job waits on
    # its first segment's alone; each checkpoint's wait waits on its own
    # segment's, so they are simulated meanwhile, and on the trainer's,
    # so its clock starts only once the trainer can be queued. A saved
    # checkpoint waits on nothing.
    t = _training(tmp_path)
    first = t.segment_inputs(_wc(n="100"))
    trainer = t.run_inputs(_wc())
    assert trainer["sims"] == first["sims"]
    assert len(trainer["sims"]) < len(t.segment_inputs(_wc(n="200"))["sims"])
    got = t.await_inputs(_wc(n="200"))
    assert got["sims"] == t.segment_inputs(_wc(n="200"))["sims"]
    assert set(trainer["sims"]) <= set(got["sims"])
    assert "prev" not in got
    assert "before" not in got
    done = Path(t.train_dir("x")) / "n100" / "settings.json"
    done.parent.mkdir(parents=True)
    done.write_text("{}")
    assert t.await_inputs(_wc(n="100")) == {}
    assert t.run_inputs(_wc())["sims"] == t.await_inputs(_wc(n="200"))["sims"]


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


def test_batches_in_next_seeds_go_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flowlib import compute

    t = _training(tmp_path)
    monkeypatch.setattr(t, "next_seeds", lambda: frozenset({30200, 30201}))
    first, second, later = (
        t.batch_priority(SimpleNamespace(seed=str(s)))
        for s in (30200, 30201, 30202)
    )
    # Seeds in the set above the validation-loss evaluation, earlier
    # seeds first.
    assert first > second > compute.NEXT_BATCH_PRIORITY
    assert compute.BATCH_PRIORITY <= later < compute.BATCH_PRIORITY + 1


def test_every_unsaved_segment_s_batches_go_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flowlib import compute

    # Priorities are read once a DAG build, and one tick trains many
    # segments: the batches of segments after the next one rank above
    # the side jobs too, so the trainer never waits behind them.
    t = _training(tmp_path)
    monkeypatch.setattr(t, "trainable", lambda _run: [100, 200, 300])
    second = set(t.segment_seeds("x", 200)) - set(t.segment_seeds("x", 100))
    third = set(t.segment_seeds("x", 300)) - set(t.segment_seeds("x", 200))
    assert second
    assert third
    seed = min(second)
    got = t.batch_priority(SimpleNamespace(seed=str(seed)))
    assert compute.NEXT_BATCH_PRIORITY <= got < compute.NEXT_BATCH_PRIORITY + 2
    where = Path(t.train_dir("x")) / "n100"
    where.mkdir(parents=True)
    (where / "settings.json").write_text("{}")
    first = set(t.segment_seeds("x", 100))
    assert first | second | third <= t.next_seeds()
    t._next = None
    assert first | second | third <= t.next_seeds()
    # Every segment saved: no seeds are wanted first.
    for n in (200, 300):
        where = Path(t.train_dir("x")) / f"n{n}"
        where.mkdir(parents=True)
        (where / "settings.json").write_text("{}")
    t._next = None
    assert t.next_seeds() == frozenset()


def test_batches_are_wanted_until_the_trainer_s_are_simulated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = _training(tmp_path)
    monkeypatch.setattr(t, "unsaved_seeds", lambda _run: {30200, 30201})
    assert t.batches_wanted()
    for seed in (30200, 30201):
        sims = Path(t.rounds.dir) / f"r{t.rounds.round_of(seed)}" / "sims"
        sims.mkdir(parents=True, exist_ok=True)
        (sims / f"settings-{seed}.csv").write_text("seed\n")
    assert not t.batches_wanted()


def test_a_run_from_releases_waits_on_no_batches_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only a run reading this machine's rounds waits on its batches.
    t = _training(tmp_path, sims_from="release")
    monkeypatch.setattr(t, "unsaved_seeds", lambda _run: {30200})
    assert not t.batches_wanted()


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


def test_a_real_run_selects_on_its_own_validation_dates_alone(
    tmp_path: Path,
) -> None:
    # Its validation loss is the trainer's, on its validation dates:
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


def _three_runs(
    tmp_path: Path, gpus: str = "", order: tuple[str, ...] = ("a", "b", "c")
) -> training.Training:
    cfg = runs.load_config()
    run = {"prefixes": [100, 200], "outbreaks": 200}
    cfg["runs"] = {name: dict(run) for name in ("a", "b", "c")}
    cfg["train_runs"] = list(order)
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


def _before(t: training.Training, run: str, n: str = "100") -> str | None:
    return t.segment_inputs(SimpleNamespace(run=run, n=n)).get("before")


@pytest.fixture
def no_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        training.Training, "segment_seeds", lambda _self, _run, _n: []
    )


@pytest.mark.usefixtures("no_batches")
def test_with_one_gpu_a_run_trains_after_the_run_before_it_finishes(
    tmp_path: Path,
) -> None:
    t = _three_runs(tmp_path)
    assert _before(t, "a") is None
    assert _before(t, "b", "100") == _before(t, "b", "200") == _final(t, "a")
    assert _before(t, "c") == _final(t, "b")


@pytest.mark.usefixtures("no_batches")
def test_runs_wait_in_train_runs_order(tmp_path: Path) -> None:
    t = _three_runs(tmp_path, order=("c", "a", "b"))
    assert _before(t, "c") is None
    assert _before(t, "a") == _final(t, "c")
    assert _before(t, "b") == _final(t, "a")


@pytest.mark.usefixtures("no_batches")
def test_with_two_gpus_two_runs_train_at_once(tmp_path: Path) -> None:
    t = _three_runs(tmp_path, gpus="0,1")
    assert _before(t, "a") is None
    assert _before(t, "b") is None
    assert _before(t, "c") == _final(t, "a")


@pytest.mark.usefixtures("no_batches")
def test_a_run_on_real_data_alone_takes_its_turn_in_the_order(
    tmp_path: Path,
) -> None:
    # It trains after the run before it, as the others do, its wait an
    # input of each of its checkpoints (`real_inputs`).
    t = _three_runs(tmp_path)
    b = t.runs["b"]
    t.runs["b"] = dataclasses.replace(b, ft={**b.ft, "data": "real"})
    assert t.run_before("b") == "a"
    assert t.real_inputs(SimpleNamespace(run="b", n="100"))["before"] == (
        _final(t, "a")
    )
    assert _before(t, "c") == _final(t, "b")


def test_a_saved_checkpoint_waits_on_no_run(tmp_path: Path) -> None:
    t = _three_runs(tmp_path)
    done = Path(t.train_dir("b")) / "n100" / "settings.json"
    done.parent.mkdir(parents=True)
    done.write_text("{}")
    assert t.segment_inputs(SimpleNamespace(run="b", n="100")) == {}


@pytest.mark.usefixtures("no_batches")
def test_on_slurm_the_runs_wait_their_turn(tmp_path: Path) -> None:
    # One trainer at once by default: each run after the one before it,
    # however Slurm frees the GPU between a run's parts.
    t = _three_runs(tmp_path)
    t.local = {**t.local, "COMPUTE": "slurm"}
    assert t.run_before("a") is None
    assert t.run_before("c") == "b"
    t.local = {**t.local, "PARALLEL_RUNS": "2"}
    assert t.run_before("b") is None
    assert t.run_before("c") == "a"


@pytest.mark.usefixtures("no_batches")
@pytest.mark.parametrize(
    ("groups", "waits_on"), [("", None), ("train=g1", "a")]
)
def test_over_ssh_runs_share_the_pool_s_gpus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    groups: str,
    waits_on: str | None,
) -> None:
    import json

    state = tmp_path / "state"
    state.mkdir()
    budget = {"cores": 8, "mem_mb": 1000}
    (state / "budgets.json").write_text(
        json.dumps({"g1": {**budget, "gpu": 1}, "g2": {**budget, "gpu": 1}})
    )
    monkeypatch.setenv("REMOTE_STATE", str(state))
    t = _three_runs(tmp_path)
    t.local = {
        **t.local,
        "COMPUTE": "ssh",
        "WORKERS": "g1=h1:/r:/c g2=h2:/r:/c",
        "WORKER_GROUPS": groups,
    }
    # Both workers' GPUs, or only the train group's worker's one.
    assert _before(t, "b") == (_final(t, waits_on) if waits_on else None)


# How many runs train at once (`compute.parallel_runs`).


@pytest.mark.parametrize(
    ("cfg", "want"),
    [
        # One machine: a run a GPU, one where it has one GPU or none.
        ({"GPUS": "0"}, 1),
        ({"GPUS": "0,1"}, 2),
        ({"GPUS": "0,1", "PARALLEL_RUNS": "1"}, 1),
        ({"GPUS": "0,1,2", "PARALLEL_RUNS": "2"}, 2),
        # Never more than a GPU each.
        ({"GPUS": "0,1", "PARALLEL_RUNS": "4"}, 2),
        # Slurm: the share's GPUs less those kept for scoring.
        ({"COMPUTE": "slurm"}, 1),
        ({"COMPUTE": "slurm", "HPC_SHARE": "large"}, 1),
        (
            {"COMPUTE": "slurm", "HPC_SHARE": "large", "SLURM_SCORE_GPUS": "0"},
            2,
        ),
        (
            {
                "COMPUTE": "slurm",
                "HPC_SHARE": "large",
                "SLURM_SCORE_GPUS": "0",
                "PARALLEL_RUNS": "1",
            },
            1,
        ),
        ({"COMPUTE": "slurm", "MAX_GPUS": "4", "SLURM_SCORE_GPUS": "1"}, 3),
    ],
)
def test_runs_train_at_once_as_the_settings_give(
    cfg: dict[str, str], want: int
) -> None:
    from flowlib import compute

    assert compute.parallel_runs(cfg) == want


@pytest.mark.parametrize("bad", ["0", "-1", "two"])
def test_parallel_runs_is_a_positive_count(bad: str) -> None:
    from flowlib import compute

    with pytest.raises(ValueError, match="PARALLEL_RUNS"):
        compute.parallel_runs({"GPUS": "0", "PARALLEL_RUNS": bad})


@pytest.mark.usefixtures("no_batches")
def test_parallel_runs_one_trains_in_turn_on_two_gpus(tmp_path: Path) -> None:
    t = _three_runs(tmp_path, gpus="0,1")
    t.local = {**t.local, "PARALLEL_RUNS": "1"}
    assert _before(t, "a") is None
    assert _before(t, "b") == _final(t, "a")
    assert _before(t, "c") == _final(t, "b")


@pytest.mark.usefixtures("no_batches")
def test_parallel_runs_leaves_each_run_s_settings_as_they_are(
    tmp_path: Path,
) -> None:
    one = _three_runs(tmp_path, gpus="0,1")
    two = _three_runs(tmp_path, gpus="0,1")
    one.local = {**one.local, "PARALLEL_RUNS": "1"}
    assert one.runs == two.runs


def test_a_run_s_trainer_parts_wait_for_the_run_before_it(
    tmp_path: Path,
) -> None:
    # Under SLURM_TRAINER=run a run's parts are queued only once the run
    # before it has saved its last checkpoint.
    t = _three_runs(tmp_path)
    t.local = {**t.local, "COMPUTE": "slurm"}
    assert t.turn_come("a")
    assert not t.turn_come("b")
    done = Path(_final(t, "a"))
    done.parent.mkdir(parents=True)
    done.write_text("{}")
    assert t.turn_come("b")
