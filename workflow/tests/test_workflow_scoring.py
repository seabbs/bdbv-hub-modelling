"""Scoring units' commands and the German report's arguments."""

import dataclasses
from pathlib import Path

from flowlib import scoring


def test_a_unit_scores_and_stamps():
    got = scoring.unit_shell("germany", "{params.segment} ")
    assert got.startswith("mkdir -p {params.copy_back} && env {params.env} ")
    assert (
        f"{scoring.EVALUATE} germany {{params.cache}} {{params.label}} " in got
    )
    assert got.endswith("{params.segment} > {log} 2>&1 && touch {output}")


def test_the_report_names_the_references_and_saved_checkpoints():
    got = scoring.report_args("finetuned", [100, 200], ["reference"], "/c/g")
    assert got == (
        "reference=Zero-shot "
        "'randomwalknowcast=Random walk nowcast' "
        "'n100=finetuned n100' 'n200=finetuned n200' "
        "--from reference=/c/g/reference"
    )


def test_a_size_s_report_takes_the_baseline_from_its_own_reference():
    # A size's reference unit runs randomwalknowcast too.
    got = scoring.report_args("tiny", [100], ["reference"], "/c/g", "tiny")
    assert got.endswith("--from reference=/c/g/reference-tiny")
    assert "/c/g/reference " not in f"{got} "


def test_a_size_s_run_needs_only_its_own_size_s_reference(tmp_path):
    s = _scoring(tmp_path, labels=[])
    s.training.runs["x"].ft["size"] = "tiny"
    unit = f"{tmp_path}/cache/{scoring.GERMANY_UNIT}"
    assert s.run_references("x") == [f"{unit}/ref-tiny.done"]


def _scoring(
    tmp_path, labels=None, listing=None, local_extra=None, score_extra=None
):
    from types import SimpleNamespace

    from flowlib import rounds, runs, training

    cfg = runs.load_config()
    cfg["runs"] = {"x": {"prefixes": [100, 200], "outbreaks": 200}}
    cfg["train_runs"] = ["x"]
    cfg["score"] = {
        **cfg["score"],
        "labels": labels,
        "reference": ["ref"],
        **(score_extra or {}),
    }
    local = {
        "ROOT": str(tmp_path),
        "HOST_NAME": "box",
        "REMOTE": "",
        "REMOTE_ROOT": "",
        "SIM_SEEDS": "",
        "SIMS_FROM": "local",
        "PUBLISH": "",
        "SCORE_CACHE": str(tmp_path / "cache"),
        "MIN_FREE_GB": "1",
        "MIN_DISK_GB": "2",
        "FORECAST_THREADS": "",
        **(local_extra or {}),
    }
    trained = training.Training(cfg, local, rounds.Rounds(cfg, local, None))
    listed = SimpleNamespace(output=[listing])
    checkpoints = SimpleNamespace(
        release_list=SimpleNamespace(get=lambda: listed)
    )
    return scoring.Scoring(cfg, local, trained, checkpoints)


def test_the_configured_labels_are_scored_with_the_references(tmp_path):
    s = _scoring(tmp_path, labels=["abc123"])
    assert s.checkpoint_labels() == ["abc123"]
    cache = tmp_path / "cache"
    assert s.unit_stamps() == [
        f"{cache}/{scoring.GERMANY_UNIT}/ref.done",
        f"{cache}/{scoring.GERMANY_UNIT}/abc123.done",
        f"{cache}/heldout/abc123.done",
    ]
    assert s.references() == [f"{cache}/{scoring.GERMANY_UNIT}/ref.done"]


def test_unlisted_labels_come_from_the_release_listing(tmp_path, monkeypatch):
    from flowlib import releases

    seen = []
    monkeypatch.setattr(
        releases, "chosen", lambda listing, _sc: seen.append(listing) or ["b"]
    )
    s = _scoring(tmp_path, listing="releases.json")
    assert s.checkpoint_labels() == ["b"]
    assert seen == ["releases.json"]


def test_a_unit_runs_its_evaluation_with_no_wait_or_prefix(tmp_path):
    s = _scoring(tmp_path, labels=[])
    assert s.unit_threads == 2
    shell = s.unit_shell("germany")
    assert shell.startswith("mkdir -p {params.copy_back} && env {params.env} ")
    for gone in ("wait_for_room", "nice", "{params.prefix}"):
        assert gone not in shell, gone


def test_a_run_is_scored_on_its_saved_checkpoints(tmp_path):
    s = _scoring(tmp_path, labels=[])
    done = tmp_path / "runs" / "x" / "train" / "n100" / "settings.json"
    done.parent.mkdir(parents=True)
    done.write_text("{}")
    unit = f"{tmp_path}/runs/x/scores/{scoring.GERMANY_UNIT}"
    assert s.run_units("x") == [f"{unit}/n100.done"]
    assert s.run_scores() == [f"{tmp_path}/runs/x/reports/german/index.html"]
    assert "'n100=x n100'" in s.report_names(type("W", (), {"run": "x"}))


def test_a_run_on_real_data_alone_has_no_german_development_scores(tmp_path):
    # It trains on that period.
    s = _scoring(tmp_path, labels=[])
    unit = f"/runs/x/scores/{scoring.GERMANY_UNIT}/"
    assert any(unit in u for u in s.finetune_scores())
    run = s.training.runs["x"]
    run = dataclasses.replace(run, ft={**run.ft, "data": "real"})
    assert run.real
    s.training.runs["x"] = run
    assert not any(unit in u for u in s.finetune_scores())
    assert s.run_scores() == []


def test_the_reference_unit_reruns_when_its_models_code_changes():
    # The reference's forecasts are shared by every run and depend only on
    # its models' code and the German config, so those are its inputs.
    files = scoring.reference_code("reference")
    assert "packages/nowcastgermany/config/germany.toml" in files
    assert any(f.endswith("nowcastbaselines/randomwalk.py") for f in files)
    assert any(f.endswith("nowcastfoundation/forecaster.py") for f in files)
    assert scoring.reference_code("abc123def456") == []
    # A digest of their contents, which the rule reruns on.
    key = scoring.reference_key("reference")
    assert len(key) == 12
    assert scoring.reference_key("abc123def456") == ""


def test_the_german_unit_is_given_its_fetched_triangle():
    got = scoring.unit_shell("germany")
    assert "GERMANY_TRIANGLE={input.germany} " in got
    assert "GERMANY_TRIANGLE" not in scoring.unit_shell("release")


def test_no_rule_keys_code_by_a_param_mtime_never_reads():
    from pathlib import Path

    rules = Path(__file__).parents[2] / "workflow" / "rules"
    text = "".join(p.read_text() for p in rules.glob("*.smk"))
    assert "code=lambda wc: scoring.reference_key" not in text
    assert "code=lambda wc: scoring.ft_check_key()" not in text


def test_a_key_is_a_file_made_once_per_code(tmp_path):
    # Every profile reruns on file times only (rerun-triggers: mtime), so
    # a code key reaches a rule as a file named by the key.
    folder = tmp_path / "keys"
    first = scoring.key_file(folder, "reference", "abc")
    assert first == str(folder / "reference-abc.key")
    # The first key is older than any output made before keys existed.
    assert Path(first).stat().st_mtime == 0
    assert scoring.key_file(folder, "reference", "abc") == first
    # Changed code: a new file, dated now, so the rule reruns once.
    changed = scoring.key_file(folder, "reference", "def")
    assert Path(changed).stat().st_mtime > 0
    # Checkouts with either code share the folder without rewriting it.
    assert scoring.key_file(folder, "reference", "abc") == first
    assert Path(first).stat().st_mtime == 0
    assert not list(folder.glob(".*"))


def test_the_reference_unit_reads_its_code_key_as_a_file(tmp_path):
    s = _scoring(tmp_path, labels=[])
    (ref,) = s.reference_key_input(scoring.REFERENCE)
    assert Path(ref).parent == tmp_path / "cache" / "keys"
    assert Path(ref).name.startswith(f"{scoring.REFERENCE}-")
    assert s.reference_key_input("abc123") == []


def test_the_references_then_the_evaluation_come_before_the_scoring():
    from types import SimpleNamespace

    from flowlib import compute, scoring

    s = scoring.Scoring.__new__(scoring.Scoring)
    new, old = SimpleNamespace(n="800"), SimpleNamespace(n="400")
    assert s.evaluation_priority(new) > s.evaluation_priority(old)
    assert s.evaluation_priority(new) < compute.NEXT_BATCH_PRIORITY
    # No relative score or loss exists before the references.
    assert s.evaluation_priority(new) < compute.REFERENCE_PRIORITY
    assert compute.REFERENCE_PRIORITY < compute.NOWCAST_PRIORITY
    assert s.evaluation_priority(old) > compute.CHECKPOINT_PRIORITY + 2
    # Step 0 first, which every checkpoint's evaluation needs.
    assert s.evaluation_priority(SimpleNamespace()) > s.evaluation_priority(new)
    assert not hasattr(compute, "BOUNDARY_PRIORITY")


def test_code_keys_ignore_modules_the_jobs_never_import():
    # A change to the trainer must not rerun the German reference or the
    # BDBV check, which never import it.
    from flowlib import scoring

    from nowcastutils import codekey

    for files in (
        scoring.reference_code("reference"),
        scoring.ft_check_code(),
    ):
        assert not any(f.endswith("finetune/stream.py") for f in files)
        assert not any(f.endswith("finetune/evaluate.py") for f in files)
    assert any(
        f.endswith("finetune/evaluate.py") for f in scoring.evaluator_code()
    )
    assert codekey.digest(scoring.evaluator_code())


def test_a_german_unit_splits_its_dates_over_its_threads():
    # Each of the rule's threads is a worker process of one thread, so
    # the scheduler counts the unit's cores as it runs them.
    got = scoring.unit_shell("germany")
    assert "SCORE_WORKERS={threads} " in got
    assert "SCORE_WORKERS" not in scoring.unit_shell("release")


def test_german_unit_workers_come_from_the_config_or_machine(tmp_path):
    s = _scoring(tmp_path, labels=[])
    assert s.score_workers == s.sc["workers"]
    s = _scoring(tmp_path, labels=[], local_extra={"SCORE_WORKERS": "3"})
    assert s.score_workers == 3
    # Each worker holds what one process held, and the coordinator its
    # own on top.
    assert (
        s.unit_memory_floor() == 3 * scoring.WORKER_MB + scoring.COORDINATOR_MB
    )


def test_a_german_unit_on_a_gpu_of_its_own_holds_one_model_server(
    tmp_path,
):
    # On a GPU of its own one model server holds the model for the unit's
    # workers, which hold no model: the server's memory once, and a CPU
    # worker's each.
    import dataclasses

    s = _scoring(tmp_path, labels=[], local_extra={"SCORE_WORKERS": "3"})
    s.germany_forecast = dataclasses.replace(s.germany_forecast, device="cuda")
    assert s.whole(s.germany_forecast.gpu)
    assert s.unit_memory_floor() == (
        scoring.GPU_SERVER_MB + 3 * scoring.WORKER_MB + scoring.COORDINATOR_MB
    )


def test_german_units_follow_the_scoring_device_by_default(
    tmp_path, monkeypatch
):
    # The config's `score.device: null`: with a GPU no run trains on, the
    # German units forecast Germany's whole block on it.
    monkeypatch.setattr(scoring.Scoring, "_gpus", lambda _self: 2)
    s = _scoring(tmp_path, labels=[], local_extra={"SCORE_WORKERS": "3"})
    assert s.sc["device"] is None
    assert s.germany_forecast == s.checkpoint_forecast
    assert s.germany_forecast.device == "cuda"


def test_german_units_stay_on_a_device_the_config_names(tmp_path, monkeypatch):
    monkeypatch.setattr(scoring.Scoring, "_gpus", lambda _self: 2)
    s = _scoring(
        tmp_path,
        labels=[],
        local_extra={"SCORE_WORKERS": "3"},
        score_extra={"device": "cpu"},
    )
    assert s.checkpoint_forecast.device == "cuda"
    assert s.germany_forecast.device == "cpu"
    assert s.germany_forecast.gpu == 0
    assert (
        s.unit_memory_floor() == 3 * scoring.WORKER_MB + scoring.COORDINATOR_MB
    )
    assert "DEVICE=cpu" in s.germany_env(None, 3, None)


def test_each_evaluation_job_takes_a_forecasting_job_s_threads(tmp_path):
    # Small jobs start on the cores a German unit frees, not on 8.
    s = _scoring(tmp_path, labels=[], local_extra={"SCORE_WORKERS": "3"})
    assert s.evaluation_threads == s.unit_threads


def test_an_evaluation_shard_s_memory_floor_is_one_process_s(tmp_path):
    s = _scoring(tmp_path, labels=[])
    assert s.evaluation_memory_floor() == (
        scoring.EVALUATION_WORKER_MB + scoring.EVALUATION_COORDINATOR_MB
    )


def test_the_shards_come_from_the_config_or_the_machine(tmp_path):
    s = _scoring(tmp_path, labels=[])
    assert s.eval_shards == s.sc["eval_shards"] >= 1
    s = _scoring(tmp_path, labels=[], local_extra={"EVAL_SHARDS": "3"})
    assert s.eval_shards == 3


def test_a_pass_s_shards_are_always_its_inputs(tmp_path):
    # So a new evaluator or validation set reruns the shards, then the
    # gather; a restart finds them done.
    from types import SimpleNamespace

    s = _scoring(tmp_path, labels=[], local_extra={"EVAL_SHARDS": "3"})
    train = Path(s.training.train_dir("x"))
    wc = SimpleNamespace(run="x", n="100")
    (train / "n100").mkdir(parents=True)
    (train / "n100" / "held-out.json").write_text("{}")
    assert len(s.base_shards(wc)) == 3
    assert s.checkpoint_shards(wc) == [
        str(train / "n100" / "held-out-shards" / f"{k}.pkl") for k in range(3)
    ]


def test_a_german_unit_s_shards_are_its_inputs(tmp_path):
    from types import SimpleNamespace

    s = _scoring(tmp_path, labels=[], local_extra={"GERMANY_SHARDS": "3"})
    ref = s.germany_shards(SimpleNamespace(label="reference"))
    assert ref == [
        f"{s.cache}/germany-days/shards/reference-{k}.done" for k in range(3)
    ]
    run = s.germany_shards(SimpleNamespace(run="x", n="100"))
    assert run == [
        f"{s.run_scores_dir('x')}/germany-days/shards/n100-{k}.done"
        for k in range(3)
    ]


def test_a_unit_s_shell_names_its_shard_or_its_check():
    each = scoring.unit_shell("germany", shard="each")
    assert "SCORE_SHARD={wildcards.shard}/{params.shards} " in each
    assert "SCORE_SHARD=check " in scoring.unit_shell("germany", shard="check")
    assert "SCORE_SHARD" not in scoring.unit_shell("germany")


def test_scoring_jobs_share_the_baselinenowcast_nowcasts(tmp_path):
    # Every checkpoint's German and Ebola jobs read the baselinenowcast
    # models' nowcasts from one folder of the score cache.
    s = _scoring(tmp_path, labels=[], local_extra={"SCORE_WORKERS": "3"})
    folder = f"{s.cache}/{scoring.NOWCAST_CACHE}"
    for env in (s.germany_env(None, 3, None), s.unit_env(None, 3, None)):
        assert f"BASELINENOWCAST_CACHE={folder}" in env


def test_forecasting_jobs_share_chronos_quantiles(tmp_path):
    # The BDBV check, the runs' Ebola forecasts, the synthetic validation
    # and the German units keep Chronos-3's quantiles in one folder.
    s = _scoring(tmp_path, labels=[], local_extra={"SCORE_WORKERS": "3"})
    folder = f"{s.cache}/{scoring.QUANTILE_CACHE}"
    for env in (
        s.germany_env(None, 3, None),
        s.unit_env(None, 3, None),
        s.checkpoint_env(None, 3, None),
    ):
        assert f"CHRONOS_QUANTILE_CACHE={folder}" in env


def test_a_run_finds_each_job_s_code_once(tmp_path, monkeypatch):
    # The workflow asks for the evaluator's key file once per evaluation
    # job, hundreds in a run; its imports are followed once, and its files
    # are still read each time, so an edit still moves the key.
    from nowcastutils import codekey

    walks = []
    module_files = codekey.module_files

    def counted(entries):
        walks.append(tuple(entries))
        return module_files(entries)

    monkeypatch.setattr(codekey, "module_files", counted)
    sc = _scoring(tmp_path)
    first = sc.evaluator_key_input()
    assert sc.evaluator_key_input() == first
    # Once, or not at all if an earlier test in this process followed them.
    assert len(walks) <= 1


def test_a_run_hashes_unchanged_code_once(tmp_path, monkeypatch):
    # Each job's key hashes its code; unchanged files are hashed once a
    # process, and an edited file is hashed again.
    from nowcastutils import codekey

    monkeypatch.setattr(codekey, "PACKAGES", tmp_path / "packages")
    code = tmp_path / "packages" / "mod.py"
    code.parent.mkdir()
    code.write_text("x = 1\n")
    hashed = []
    digest = codekey.digest

    def counted(files, root=None):
        hashed.append(list(files))
        return digest(files, root)

    monkeypatch.setattr(codekey, "digest", counted)
    one = scoring._digest(["packages/mod.py"])
    assert scoring._digest(["packages/mod.py"]) == one
    assert len(hashed) == 1
    code.write_text("x = 20\n")
    assert scoring._digest(["packages/mod.py"]) != one


def test_the_evaluation_rules_are_keyed_on_the_evaluator_s_stage_value(
    tmp_path, monkeypatch
):
    # A proven no-op change to the evaluator (`[[equivalence]]`) leaves
    # its key, so no evaluation reruns; a real change moves it. Its files
    # have their own name, whose first key is dated from the epoch.
    from flowlib import scoring

    monkeypatch.setattr(scoring.stages, "stage_value", lambda *_a: "aaa")
    sc = _scoring(tmp_path)
    (first,) = sc.evaluator_key_input()
    assert Path(first).name == f"{scoring.EVALUATOR_KEY}-aaa.key"
    assert not Path(first).name.startswith("evaluator-")
    assert Path(first).stat().st_mtime == 0
    assert sc.evaluator_key_input() == [first]
    monkeypatch.setattr(scoring.stages, "stage_value", lambda *_a: "bbb")
    (moved,) = sc.evaluator_key_input()
    assert moved != first
    assert Path(moved).stat().st_mtime > 0


def test_the_german_nowcasts_take_the_config_s_workers_unless_the_machine_s(
    tmp_path,
):
    from types import SimpleNamespace

    s = _scoring(tmp_path)
    assert s.nowcast_workers == s.sc["nowcast_workers"] > 1
    assert s.nowcast_memory_floor() > s.nowcast_workers * 1024
    s = _scoring(tmp_path, local_extra={"NOWCAST_WORKERS": "3"})
    assert s.nowcast_workers == 3
    wc = SimpleNamespace(label="aaa", shard="2")
    stamp = f"{s.cache}/{scoring.NOWCAST_SHARDS}/2.done"
    assert s.nowcast_shard(wc) == [stamp]
    # A done shard or unit takes none, so it does not run again.
    done = Path(s.cache) / scoring.GERMANY_UNIT / "aaa.done"
    done.parent.mkdir(parents=True)
    done.touch()
    assert s.nowcast_shard(wc) == []


def test_every_german_unit_reruns_when_its_code_key_moves(
    tmp_path, monkeypatch
):
    # A checkpoint's or a run's German shards take the same code key as
    # the reference's, so shards done on other code run again, and redo
    # the rows whose keys moved, before their gather checks them.
    from types import SimpleNamespace

    s = _scoring(tmp_path)
    ref = s.germany_key_input(SimpleNamespace(label="reference"))
    assert ref == s.reference_key_input("reference")
    label = s.germany_key_input(SimpleNamespace(label="slots-aaa"))
    run = s.germany_key_input(SimpleNamespace(run="x", n="100"))
    assert Path(label[0]).name.startswith("slots-aaa-")
    assert Path(run[0]).name.startswith("x-n100-")
    # The first key is dated from the epoch, so units already done stay.
    assert Path(run[0]).stat().st_mtime == 0
    monkeypatch.setattr(scoring, "_digest", lambda _files: "moved")
    again = s.germany_key_input(SimpleNamespace(run="x", n="100"))
    assert again != run
    assert Path(again[0]).stat().st_mtime > 0


def test_a_unit_s_inputs_no_unit_makes_are_its_key_and_the_german_data(
    tmp_path,
):
    # The paper on a machine that does not train reads a unit only when
    # its done stamp is no older than these, so its rules never rerun.
    from types import SimpleNamespace

    s = _scoring(tmp_path)
    local = {"ROOT": str(tmp_path), "SCORE_CACHE": str(tmp_path / "cache")}
    ref, data = scoring.unit_inputs(local, "reference")
    assert [ref] == s.germany_key_input(SimpleNamespace(label="reference"))
    assert data == f"{tmp_path}/{scoring.GERMANY_TRIANGLE}"
    run, _ = scoring.unit_inputs(local, "x-n100")
    assert [run] == s.germany_key_input(SimpleNamespace(run="x", n="100"))


def test_a_key_is_first_for_its_own_name_alone(tmp_path):
    # `reference-tiny`'s key is no earlier key of `reference`: base's
    # reference, keyed after it, is dated from the epoch and never reruns.
    scoring.key_file(tmp_path, "reference-tiny", "abc")
    path = scoring.key_file(tmp_path, "reference", "abc")
    assert Path(path).stat().st_mtime == 0


def test_a_whole_unit_waits_on_the_nowcasts_whatever_shard_ran_before(
    tmp_path,
):
    # A whole unit's one shard holds every date, so an older run's
    # shard 0 of several is no reason to skip the nowcasts it reads; only
    # the unit's own done file is.
    from types import SimpleNamespace

    s = _scoring(tmp_path, labels=[])
    s.germany_shard_count, s.nowcast_shard_count = 1, 8
    unit = Path(s.cache) / scoring.GERMANY_UNIT
    (unit / "shards").mkdir(parents=True)
    (unit / "shards" / "reference-tiny-0.done").touch()
    wc = SimpleNamespace(label="reference-tiny", shard="0")
    assert len(s.nowcast_shard(wc)) == 8
    (unit / "reference-tiny.done").touch()
    assert s.nowcast_shard(wc) == []


FORECASTER = (
    Path(__file__).parents[2]
    / "packages/nowcastfoundation/src/nowcastfoundation/forecaster.py"
)


def test_the_nowcast_stamps_rerun_only_when_the_nowcast_cache_key_moves(
    tmp_path,
):
    # The German nowcast shards' key follows only the code the nowcast
    # cache key hashes (`forecaster._nowcast_code`): an edit elsewhere in
    # the forecaster keeps it, so no shard reruns to find every nowcast
    # cached; an edit to a nowcast function moves it, as the cache does.
    source = tmp_path / "forecaster.py"
    text = FORECASTER.read_text()
    source.write_text(text)
    key = scoring.nowcast_code_key(source)
    assert key == scoring.nowcast_code_key()
    source.write_text(text + "\n\ndef elsewhere():\n    return 1\n")
    assert scoring.nowcast_code_key(source) == key
    inside = text.replace("def _pack(", "def _pack(  # edited\n", 1)
    assert inside != text
    source.write_text(inside)
    assert scoring.nowcast_code_key(source) != key


def test_the_nowcast_key_follows_the_cache_key_s_code():
    # The modules and functions are those the forecaster's nowcast cache
    # key hashes (`_nowcast_code`), read from its source, so one added
    # there must be added here too.
    import ast

    tree = ast.parse(FORECASTER.read_text())
    (code,) = (
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_nowcast_code"
    )
    (call,) = (
        n
        for n in ast.walk(code)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "module_files"
    )
    (loop,) = (n for n in ast.walk(code) if isinstance(n, ast.For))
    assert tuple(ast.literal_eval(call.args[0])) == scoring.NOWCAST_MODULES
    assert tuple(e.id for e in loop.iter.elts) == scoring.NOWCAST_FUNCTIONS


def test_the_report_says_a_real_run_trained_on_its_dates():
    args = ("realdata", [500], ["reference"], "/c/g")
    got = scoring.report_args(*args, real=True)
    assert "'n500=realdata n500, trained on these dates'" in got
    assert "trained on" not in scoring.report_args(*args)
