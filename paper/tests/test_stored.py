"""The paper's host-made outputs, staged, released and read back.

Each set is staged under the local root (`paperpipe.stored stage`) and
uploaded only by `release`, which refuses to replace the set's release
without force. `fetch` reads a staged set first, then the set's one
release `paper-<set>`, then the release its old pointer
`paper-<set>-main` names.
"""

from __future__ import annotations

import copy
import functools
import json
import tarfile
from pathlib import Path

import pandas as pd
import pytest
import yaml
from nowcastutils import endpoints, pointers

from paperpipe import stored
from paperpipe.flow import PaperFlow

CONFIG = yaml.safe_load(
    (Path(__file__).parents[1] / "workflow" / "config.yaml").read_text()
)


def _write(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def test_each_set_names_its_files_from_the_config() -> None:
    sets = stored.sets(CONFIG, "paper/results")
    assert set(sets) == {"synthetic", "finetune", "simulations", "germany"}
    assert set(sets["germany"]) == {
        "germany-forecasts.csv.gz",
        "germany-units.csv.gz",
        "germany-units.json",
    }
    # The development half's table only, never the held-out one.
    assert sets["germany"]["germany-forecasts.csv.gz"] == (
        f"{CONFIG['germany']['results']}/paper-forecasts.csv.gz"
    )
    # Our models' development forecasts from the fine-tuning workflow's
    # units (`nowcastgermany units`), which Site results reads too.
    assert sets["germany"]["germany-units.csv.gz"] == (
        f"{CONFIG['germany']['results']}/forecasts.csv.gz"
    )
    assert sets["germany"]["germany-units.json"] == (
        f"{CONFIG['germany']['results']}/units.json"
    )
    assert (
        sets["synthetic"]["synthetic-dev.csv.gz"]
        == (CONFIG["synthetic"]["forecasts"]["development"])
    )
    # The copula analyses are the Ebola hub's, never a stored input.
    assert not [n for files in sets.values() for n in files if "pairing" in n]
    runs = dict.fromkeys([CONFIG["live_run"], *CONFIG["comparisons"].values()])
    assert set(sets["finetune"]) == {
        "comparison.csv",
        "compare-daily.csv",
        "block-combinations.csv",
        *(
            f"progress/{run}/{name}"
            for run in runs
            for name in ("loss.csv", "seven-day.csv", "horizon-scores.csv")
        ),
    }
    sims = sets["simulations"]
    assert {"sim-diseases.csv", "sim-summaries.csv", "sim-realism.csv"} <= set(
        sims
    )
    # The examples' seeds, from their training round only.
    round_ = CONFIG["synthetic"]["examples"]["round"]
    examples = {n: f for n, f in sims.items() if n.startswith("examples/")}
    assert examples
    assert all(f"/r{round_}/sims/" in f for f in examples.values())
    assert "/r33/" not in json.dumps(sets)
    # Nothing from the held-out round or the paper run's forecasts.
    text = json.dumps(sets)
    assert "/r38/" not in text
    assert CONFIG["synthetic"]["forecasts"]["paper"] not in text


def test_the_finetune_set_holds_each_run_s_progress_tables() -> None:
    # From the run's reports, without the BDBV check's Ebola rows.
    config = copy.deepcopy(CONFIG)
    config["runs_dir"] = "/r/runs"
    found = stored.sets(config, "paper/results")["finetune"]
    run = config["live_run"]
    assert found[f"progress/{run}/loss.csv"] == (
        f"/r/runs/{run}/reports/progress/loss.csv"
    )
    assert found[f"progress/{run}/horizon-scores.csv"] == (
        f"/r/runs/{run}/reports/horizon-scores.csv"
    )
    assert not any("bdbv" in name for name in found)
    config["runs_dir"] = None
    found = stored.sets(config, "paper/results")["finetune"]
    assert not any(name.startswith("progress/") for name in found)


def test_the_hash_follows_the_contents_not_the_paths(tmp_path: Path) -> None:
    a = _write(tmp_path / "a" / "x.csv", pd.DataFrame({"v": [1]}))
    b = _write(tmp_path / "b" / "y.csv", pd.DataFrame({"v": [1]}))
    c = _write(tmp_path / "c" / "y.csv", pd.DataFrame({"v": [2]}))
    assert stored.content_hash({"x.csv": a}) == stored.content_hash(
        {"x.csv": b}
    )
    assert stored.content_hash({"x.csv": a}) != stored.content_hash(
        {"x.csv": c}
    )
    assert stored.tag("finetune", {"x.csv": a}).startswith("paper-finetune-")


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame({"study": ["ebola"], "v": [1]}),
        pd.DataFrame({"study": ["synthetic"], "location": ["33800-0001"]}),
        pd.DataFrame({"seed": [33801]}),
        pd.DataFrame({"study": ["germany"], "origin_date": ["2022-03-01"]}),
        pd.DataFrame({"study": ["germany"], "origin": ["2022-03-01"]}),
    ],
)
def test_held_out_rows_are_never_published(
    tmp_path: Path, frame: pd.DataFrame
) -> None:
    path = _write(tmp_path / "x.csv", frame)
    with pytest.raises(ValueError, match="held out"):
        stored.check_development({"x.csv": path}, CONFIG)


def test_development_rows_pass(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "study": ["synthetic", "germany"],
            "location": ["33300-0001", "DE"],
            "origin_date": ["2026-01-01", "2021-12-01"],
        }
    )
    stored.check_development(
        {"x.csv": _write(tmp_path / "x.csv", frame)}, CONFIG
    )


def test_a_bundle_unpacks_to_its_files_and_overlay(tmp_path: Path) -> None:
    files = {
        "progress/finetuned/loss.csv": _write(
            tmp_path / "h" / "v.csv", pd.DataFrame({"v": [1]})
        ),
        "comparison.csv": _write(
            tmp_path / "h" / "c.csv", pd.DataFrame({"v": [2]})
        ),
    }
    bundle = stored.bundle("finetune", files, tmp_path / "out")
    with tarfile.open(bundle) as tar:
        names = set(tar.getnames())
    assert {
        "manifest.json",
        "progress/finetuned/loss.csv",
        "comparison.csv",
    } <= (names)
    folder = stored.unpack(bundle, tmp_path / "stored" / "finetune")
    overlay = stored.overlay({"finetune": folder})
    assert overlay["stored"]["progress"] == str(folder / "progress")
    assert overlay["evidence"]["checkpoint_scores"] == {
        "file": str(folder / "comparison.csv")
    }
    # A file the set does not hold stays pending.
    assert "compare_daily" not in overlay["evidence"]


def _pointer(gh):  # type: ignore[no-untyped-def]
    return functools.partial(pointers.read, repo="owner/repo", run=gh)


def test_fetch_falls_back_to_the_release_each_set_s_pointer_names(
    tmp_path: Path, fake_releases
) -> None:
    # With no staged set and no `paper-<set>` release, the old pointer's
    # release; a newer release than its pointer names is never taken.
    gh = fake_releases(
        {
            "paper-finetune-aaa": {stored.ASSET: ""},
            "paper-finetune-bbb": {stored.ASSET: ""},
            "paper-finetune-main": {
                pointers.ASSET: json.dumps({"tag": "paper-finetune-aaa"})
            },
        }
    )
    files = {
        "comparison.csv": _write(
            tmp_path / "h" / "c.csv", pd.DataFrame({"v": [1]})
        )
    }
    asked = []

    def download(tag: str, dest: Path) -> Path:
        asked.append(tag)
        if tag not in gh.releases:
            raise FileNotFoundError(tag)
        return stored.bundle("finetune", files, dest)

    overlay = stored.fetch(tmp_path / "stored", _pointer(gh), download)
    assert "paper-finetune-aaa" in asked
    assert "paper-finetune-bbb" not in asked
    assert "checkpoint_scores" in overlay["evidence"]
    # A set never promoted is left out, so its results stay pending.
    assert "synthetic" not in json.dumps(overlay)


def _missing(tag: str, _dest: Path) -> Path:
    raise FileNotFoundError(tag)


def test_a_broken_pointer_fails_the_fetch(
    tmp_path: Path, fake_releases
) -> None:
    gh = fake_releases({"paper-germany-main": {pointers.ASSET: "{}"}})
    with pytest.raises(ValueError, match="paper-germany-main"):
        stored.fetch(
            tmp_path / "stored",
            _pointer(gh),
            _missing,
            ["germany"],
        )


def _germany_files(tmp_path: Path) -> dict[str, Path]:
    return {
        "germany-units.csv.gz": _write(
            tmp_path / "h" / "u.csv", pd.DataFrame({"v": [1]})
        )
    }


def test_staging_a_set_uploads_nothing(tmp_path: Path) -> None:
    record = stored.stage("germany", _germany_files(tmp_path))
    assert record["tag"] == "paper-germany"
    assert record["set"] == "germany"
    assert record["hash"]
    staged = endpoints.local_dir("paper-germany") / stored.ASSET
    assert Path(record["local"]) == staged
    assert staged.is_file()


def test_the_stage_command_runs_no_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(command, **_):  # type: ignore[no-untyped-def]
        if command[:2] == ["git", "rev-parse"]:
            import subprocess

            return subprocess.CompletedProcess(command, 0, "c0ffee\n", "")
        pytest.fail(f"ran {command}")

    monkeypatch.setattr(stored.subprocess, "run", run)
    path = _germany_files(tmp_path)["germany-units.csv.gz"]
    out = tmp_path / "staged" / "germany.json"
    heldout = json.dumps(CONFIG["heldout"])
    argv = ["stage", "germany", "--heldout", heldout, "--record", str(out)]
    assert stored.main([*argv, "--file", f"germany-units.csv.gz={path}"]) == 0
    assert json.loads(out.read_text())["tag"] == "paper-germany"


def test_a_set_is_released_to_its_one_release_only_when_forced(
    tmp_path: Path, fake_releases
) -> None:
    stored.stage("germany", _germany_files(tmp_path))
    gh = fake_releases({})
    stored.release("germany", run=gh)
    assert stored.ASSET in gh.releases["paper-germany"]
    with pytest.raises(endpoints.ReleaseExistsError):
        stored.release("germany", run=gh)
    before = dict(gh.releases["paper-germany"])
    stored.release("germany", force=True, dry_run=True, run=gh)
    assert gh.releases["paper-germany"] == before
    stored.release("germany", force=True, run=gh)


def test_a_set_never_staged_is_never_released(fake_releases) -> None:
    gh = fake_releases({})
    with pytest.raises(FileNotFoundError, match="stage"):
        stored.release("germany", run=gh)
    assert gh.releases == {}


def test_releasing_a_set_never_staged_fails(monkeypatch) -> None:
    # Each staged set is still released; the command then exits non-zero.
    released = []

    def release(name, **_):
        if name == "germany":
            raise FileNotFoundError("stage it")
        released.append(name)
        return f"paper-{name}"

    monkeypatch.setattr(stored, "release", release)
    assert stored.main(["release", "germany", "finetune", "--dry-run"]) == 1
    assert released == ["finetune"]
    assert stored.main(["release", "finetune", "--dry-run"]) == 0


def test_releasing_with_no_sets_takes_every_staged_set(monkeypatch) -> None:
    # No SETS: each staged set is released, and one staged is enough.
    staged = {"finetune"}
    released = []

    def release(name, **_):
        if name not in staged:
            raise FileNotFoundError("stage it")
        released.append(name)
        return f"paper-{name}"

    monkeypatch.setattr(stored, "release", release)
    assert stored.main(["release", "--dry-run"]) == 0
    assert released == ["finetune"]
    staged.clear()
    assert stored.main(["release", "--dry-run"]) == 1


def test_fetch_reads_a_staged_set_first(tmp_path: Path, fake_releases) -> None:
    stored.stage("germany", _germany_files(tmp_path))
    gh = fake_releases({})
    overlay = stored.fetch(
        tmp_path / "stored", _pointer(gh), _missing, names=("germany",)
    )
    assert (tmp_path / "stored" / "germany" / "germany-units.csv.gz").exists()
    assert overlay == {}
    assert gh.calls == []


def test_fetch_takes_the_set_s_one_release(
    tmp_path: Path, fake_releases
) -> None:
    gh = fake_releases({"paper-germany": {stored.ASSET: ""}})
    asked = []

    def download(tag: str, dest: Path) -> Path:
        asked.append(tag)
        return stored.bundle("germany", _germany_files(tmp_path), dest)

    stored.fetch(tmp_path / "stored", _pointer(gh), download, ["germany"])
    assert asked == ["paper-germany"]


def test_release_only_skips_a_staged_set(
    tmp_path: Path, fake_releases, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored.stage("germany", _germany_files(tmp_path))
    monkeypatch.setenv(endpoints.SOURCE_ENV, "release")
    asked = []

    def download(tag: str, dest: Path) -> Path:
        asked.append(tag)
        return stored.bundle("germany", _germany_files(tmp_path), dest)

    gh = fake_releases({})
    stored.fetch(tmp_path / "stored", _pointer(gh), download, ["germany"])
    assert asked == ["paper-germany"]


def test_local_only_never_downloads(
    tmp_path: Path, fake_releases, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(endpoints.SOURCE_ENV, "local")
    gh = fake_releases({"paper-germany": {stored.ASSET: ""}})

    def download(tag: str, _dest: Path) -> Path:
        raise AssertionError(tag)

    overlay = stored.fetch(
        tmp_path / "stored", _pointer(gh), download, ["germany"]
    )
    assert overlay == {}


def test_fetch_takes_only_the_sets_asked_for(
    tmp_path: Path, fake_releases
) -> None:
    # Site results reads the German set alone, through its pointer.
    gh = fake_releases(
        {
            "paper-germany-aaa": {stored.ASSET: ""},
            "paper-germany-bbb": {stored.ASSET: ""},
            "paper-germany-main": {
                pointers.ASSET: json.dumps({"tag": "paper-germany-bbb"})
            },
            "paper-finetune-c": {stored.ASSET: ""},
            "paper-finetune-main": {
                pointers.ASSET: json.dumps({"tag": "paper-finetune-c"})
            },
        }
    )
    files = {
        "germany-units.csv.gz": _write(
            tmp_path / "h" / "u.csv", pd.DataFrame({"v": [1]})
        )
    }
    asked = []

    def download(tag: str, dest: Path) -> Path:
        asked.append(tag)
        if tag not in gh.releases:
            raise FileNotFoundError(tag)
        return stored.bundle("germany", files, dest)

    stored.fetch(
        tmp_path / "stored", _pointer(gh), download, names=("germany",)
    )
    assert asked == ["paper-germany", "paper-germany-bbb"]
    assert (tmp_path / "stored" / "germany" / "germany-units.csv.gz").exists()
    out = tmp_path / "cli"
    args = ["fetch", str(out), "--overlay", str(tmp_path / "o.yml")]
    parsed = stored.parser().parse_args([*args, "--set", "germany"])
    assert parsed.set == ["germany"]


def test_stored_outputs_stand_in_for_the_host_rules() -> None:
    config = copy.deepcopy(CONFIG)
    config["final_run"] = None
    config["rounds_dir"] = None
    config["synthetic"]["simulations"]["development"] = None
    config["stored"] = {
        "sim_diseases": "s/sim-diseases.csv",
        "sim_summaries": "s/sim-summaries.csv",
        "sim_realism": "s/sim-realism.csv",
        "examples": "s/examples",
    }
    flow = PaperFlow(config, {}, "2026-08-01")
    files = flow.workflow_evidence()
    assert files["sim_diseases"] == "s/sim-diseases.csv"
    assert files["sim_realism"] == "s/sim-realism.csv"
    examples = flow.example_files()
    assert examples["counts"]
    assert all(f.startswith("s/examples/") for f in examples["counts"])


def test_every_row_of_the_german_set_is_german(tmp_path: Path) -> None:
    # A German table with no `study` column is held out by its dates.
    path = _write(
        tmp_path / "rho.csv", pd.DataFrame({"nowcast_date": ["2022-03-01"]})
    )
    with pytest.raises(ValueError, match="held out"):
        stored.check_development({"x.csv": path}, CONFIG, german=True)
    ok = _write(
        tmp_path / "ok.csv", pd.DataFrame({"nowcast_date": ["2022-01-01"]})
    )
    stored.check_development({"x.csv": ok}, CONFIG, german=True)


def test_the_stored_german_forecasts_stand_in_on_pages(tmp_path: Path) -> None:
    folder = tmp_path / "germany"
    folder.mkdir()
    (folder / "germany-forecasts.csv.gz").write_text("")
    overlay = stored.overlay({"germany": folder})
    path = overlay["stored"]["germany_forecasts"]
    config = copy.deepcopy(CONFIG)
    config["host_outputs"] = False
    config["stored"] = overlay["stored"]
    flow = PaperFlow(config, {}, "2026-08-01")
    assert flow.germany_tables("development")[0] == path
    # A workflow host reads its own benchmark's table.
    config["host_outputs"] = True
    flow = PaperFlow(config, {}, "2026-08-01")
    assert flow.germany_tables("development")[0].endswith(
        "results/germany/paper-forecasts.csv.gz"
    )


def test_the_finetune_set_carries_the_checkpoint_the_ft_models_loaded(
    tmp_path: Path,
) -> None:
    # Its record and settings, so Pages keeps the `_ft` rows of the
    # stored forecasts and names their checkpoint, with no run there.
    seg = tmp_path / "stage" / "n4800"
    seg.mkdir(parents=True)
    (seg / "published.json").write_text('{"hash": "abc"}')
    (seg / "settings.json").write_text('{"hash": "abc"}')
    config = copy.deepcopy(CONFIG)
    config["finetuned_record"] = str(seg / "published.json")
    found = stored.sets(config, "paper/results")["finetune"]
    assert found["checkpoint/n4800/published.json"] == str(
        seg / "published.json"
    )
    assert found["checkpoint/n4800/settings.json"] == str(seg / "settings.json")
    files = {k: v for k, v in found.items() if k.startswith("checkpoint/")}
    bundle = stored.bundle("finetune", files, tmp_path / "out")
    folder = stored.unpack(bundle, tmp_path / "stored" / "finetune")
    overlay = stored.overlay({"finetune": folder})
    assert overlay["finetuned_pin"] == str(folder / "checkpoint" / "n4800")
    # Without one, nothing.
    config["finetuned_record"] = None
    found = stored.sets(config, "paper/results")["finetune"]
    assert not any(name.startswith("checkpoint/") for name in found)


def test_the_finetune_set_carries_an_unstaged_checkpoint_s_settings(
    tmp_path: Path,
) -> None:
    # A development build's newest saved checkpoint has no release
    # record: the set carries its settings, which Pages pins.
    seg = tmp_path / "train" / "n4800"
    seg.mkdir(parents=True)
    (seg / "settings.json").write_text('{"hash": "abc"}')
    config = copy.deepcopy(CONFIG)
    config["finetuned_record"] = str(seg / "settings.json")
    found = stored.sets(config, "paper/results")["finetune"]
    files = {k: v for k, v in found.items() if k.startswith("checkpoint/")}
    assert files == {
        "checkpoint/n4800/settings.json": str(seg / "settings.json")
    }
    bundle = stored.bundle("finetune", files, tmp_path / "out")
    folder = stored.unpack(bundle, tmp_path / "stored" / "finetune")
    overlay = stored.overlay({"finetune": folder})
    assert overlay["finetuned_pin"] == str(folder / "checkpoint" / "n4800")


def test_a_pinned_checkpoint_stages_the_finetune_set(tmp_path: Path) -> None:
    # With no final run but a checkpoint the `_ft` models load (a pin),
    # the finetune set is staged, so Pages keeps their rows.
    seg = tmp_path / "stage" / "n4800"
    seg.mkdir(parents=True)
    (seg / "settings.json").write_text('{"hash": "abc"}')
    config = copy.deepcopy(CONFIG)
    config["final_run"] = None
    config["finetuned_record"] = str(seg / "settings.json")
    gates = {"synthetic": None, "simulations": None, "germany": False}
    found = stored.staged_sets(config, "paper/results", **gates)
    assert list(found) == ["finetune"]
    assert "checkpoint/n4800/settings.json" in found["finetune"]
    config["finetuned_record"] = None
    assert stored.staged_sets(config, "paper/results", **gates) == {}
