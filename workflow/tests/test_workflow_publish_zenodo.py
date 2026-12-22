"""`task workflow:publish-zenodo` gathers each record's files.

`sims`: one archive per round of the current grid, refusing an
incomplete round or a retired grid's. `checkpoints`: one archive per
trained run, refusing a run with no reported checkpoint. `outputs`: each
staged paper set, refusing a set not staged. Each record has a README
and its `sha256sums.txt`; a dry run uploads nothing.
"""

import hashlib
import importlib.util
import json
import shutil
import sys
import tarfile
from pathlib import Path

import pytest
from flowlib import zenodo
from zenodo_fake import TOKEN, FakeZenodo

ROOT = Path(__file__).parents[2]

GRID = {
    "rounds": [2, 3],
    "validation_round": 1,
    "test_round": 4,
    "topup_round": None,
}


@pytest.fixture
def pz():
    pytest.importorskip("pandas")
    path = ROOT / "workflow" / "scripts" / "publish_zenodo.py"
    spec = importlib.util.spec_from_file_location("publish_zenodo", path)
    module = importlib.util.module_from_spec(spec)
    # Its dataclass looks its module up by name.
    sys.modules["publish_zenodo"] = module
    spec.loader.exec_module(module)
    return module


def _config(tmp_path, **over):
    grid = tmp_path / "grid.yaml"
    grid.write_text("factors: {}\n")
    return {
        "grid_rounds": GRID,
        "retired_rounds": {"first": 9, "last": 10},
        "simulate": {
            "grid_file": str(grid),
            "seed_base": 30000,
            "batches": 2,
            "batch": 20,
            "draws": 1,
        },
        "train_runs": ["finetuned", "nobiases"],
        "live_run": "finetuned",
        **over,
    }


def _zsettings():
    return {
        "creators": [{"name": "Abbott, Sam", "orcid": "0000"}],
        "repository": "https://github.com/o/r",
        "code_doi": "10.5281/zenodo.1",
        "keywords": ["k"],
        "records": {
            "sims": {"record": None, "doi": None, "licence": "cc-by-4.0"},
            "checkpoints": {
                "record": None,
                "doi": "10.5281/zenodo.7",
                "licence": "apache-2.0",
            },
            "outputs": {"record": None, "doi": None, "licence": "cc-by-4.0"},
        },
    }


def _round(rounds, r, seeds, missing=()):
    d = rounds / f"r{r}"
    (d / "sims").mkdir(parents=True)
    (d / "records").mkdir()
    lines = ["seed,counts_sha256,settings_sha256"]
    for s in seeds:
        if s in missing:
            continue
        (d / "sims" / f"counts-{s}.csv.gz").write_bytes(b"c")
        settings = f"outbreak\n{s}-0001\n"
        (d / "sims" / f"settings-{s}.csv").write_text(settings)
        (d / "records" / f"record-{s}.csv").write_text("r\n")
        sums = [
            hashlib.sha256(x).hexdigest() for x in (b"c", settings.encode())
        ]
        lines.append(",".join([str(s), *sums]))
    (d / "manifest.csv").write_text("\n".join(lines) + "\n")


def _rounds(tmp_path, missing=()):
    rounds = tmp_path / "rounds"
    for r in (1, 2, 3, 4):
        base = 30000 + 100 * r
        _round(rounds, r, [base, base + 1], missing)
    return rounds


def test_sims_leaves_the_test_round_out(pz, tmp_path):
    # Not read either: its folder need not be there.
    rounds = _rounds(tmp_path)
    shutil.rmtree(rounds / "r4")
    record = pz.sims_record(_config(tmp_path), rounds, tmp_path / "out")
    assert [p.name for p in record.files] == [
        "sims-r1.tar",
        "sims-r2.tar",
        "sims-r3.tar",
        "README.md",
        "sha256sums.txt",
    ]
    readme = (tmp_path / "out" / "README.md").read_text()
    assert "| 4 |" not in readme
    assert "held back" in readme
    assert "held back" in record.description


def test_the_record_with_the_test_round_is_another_version(pz, tmp_path):
    rounds = _rounds(tmp_path)
    config = _config(tmp_path)
    without = pz.sims_record(config, rounds, tmp_path / "out")
    record = pz.sims_record(config, rounds, tmp_path / "out", test_round=True)
    assert record.version == f"{without.version}-test"


def test_sims_is_one_archive_per_round_of_the_grid(pz, tmp_path):
    record = pz.sims_record(
        _config(tmp_path), _rounds(tmp_path), tmp_path / "out", test_round=True
    )
    names = [p.name for p in record.files]
    assert names == [
        "sims-r1.tar",
        "sims-r2.tar",
        "sims-r3.tar",
        "sims-r4.tar",
        "README.md",
        "sha256sums.txt",
    ]
    with tarfile.open(record.files[0]) as tar:
        assert tar.getnames() == [
            "r1/manifest.csv",
            "r1/records/record-30100.csv",
            "r1/records/record-30101.csv",
            "r1/sims/counts-30100.csv.gz",
            "r1/sims/counts-30101.csv.gz",
            "r1/sims/settings-30100.csv",
            "r1/sims/settings-30101.csv",
        ]
    grid_hash = zenodo.sha256(Path(_config(tmp_path)["simulate"]["grid_file"]))
    assert record.version == f"grid-{grid_hash[:12]}-test"
    readme = (tmp_path / "out" / "README.md").read_text()
    assert grid_hash in readme
    assert "validation" in readme
    assert "test" in readme
    assert "30100" in readme
    sums = (tmp_path / "out" / "sha256sums.txt").read_text()
    assert "sims-r4.tar" in sums
    assert "README.md" in sums


def test_an_incomplete_round_is_refused(pz, tmp_path):
    rounds = _rounds(tmp_path, missing={30301})
    with pytest.raises(SystemExit, match="30301"):
        pz.sims_record(_config(tmp_path), rounds, tmp_path / "out")
    assert not (tmp_path / "out" / "sims-r1.tar").exists()


def test_a_round_with_no_records_is_archived_once_a_run_vouches_for_it(
    pz, tmp_path
):
    rounds = _rounds(tmp_path)
    shutil.rmtree(rounds / "r2" / "records")
    (rounds / "r2" / "manifest.csv").unlink()
    with pytest.raises(SystemExit, match="no manifest"):
        pz.sims_record(_config(tmp_path), rounds, tmp_path / "out")
    where = tmp_path / "runs" / "tiny" / "train" / "n8"
    where.mkdir(parents=True)
    (where / "outbreaks.txt").write_text("30200-0001\n30201-0001\n")
    # A vector setting can be longer than the csv module's field limit.
    long = ";".join(["0.125"] * 40_000)
    (rounds / "r2" / "sims" / "settings-30200.csv").write_text(
        f"outbreak,path\n30200-0001,{long}\n"
    )
    record = pz.sims_record(_config(tmp_path), rounds, tmp_path / "out")
    with tarfile.open(record.files[1]) as tar:
        assert tar.getnames() == [
            "r2/sims/counts-30200.csv.gz",
            "r2/sims/counts-30201.csv.gz",
            "r2/sims/settings-30200.csv",
            "r2/sims/settings-30201.csv",
        ]
    readme = (tmp_path / "out" / "README.md").read_text()
    assert "Round 2: its outbreaks are those" in readme


def test_a_retired_grid_s_round_is_refused(pz, tmp_path):
    config = _config(tmp_path, retired_rounds={"first": 1, "last": 2})
    with pytest.raises(SystemExit, match="earlier grid"):
        pz.sims_record(config, _rounds(tmp_path), tmp_path / "out")


def _run(root, name, cks, selected):
    train = root / "runs" / name / "train"
    for n, h in cks.items():
        ck = train / f"n{n}"
        (ck / "finetuned-ckpt").mkdir(parents=True)
        (ck / "finetuned-ckpt" / "adapter_config.json").write_text("{}")
        (ck / "finetuned-ckpt" / "adapter_model.safetensors").write_bytes(b"w")
        (ck / "settings.json").write_text(json.dumps({"hash": h}))
        (ck / "outbreaks.txt").write_text("1\n")
        (ck / "held-out.json").write_text("{}")
    if selected:
        (train / "selected.json").write_text(
            json.dumps({"checkpoint": f"n{selected}"})
        )


def test_checkpoints_is_one_archive_per_run(pz, tmp_path):
    _run(tmp_path, "finetuned", {100: "aaa", 200: "bbb"}, 200)
    _run(tmp_path, "nobiases", {100: "ccc"}, 100)
    record = pz.checkpoints_record(
        _config(tmp_path), tmp_path, tmp_path / "out"
    )
    assert [p.name for p in record.files] == [
        "checkpoints-finetuned.tar",
        "checkpoints-nobiases.tar",
        "README.md",
        "sha256sums.txt",
    ]
    with tarfile.open(record.files[0]) as tar:
        names = tar.getnames()
    assert "finetuned/n200/finetuned-ckpt/adapter_model.safetensors" in names
    assert "finetuned/n200/held-out.json" in names
    assert "finetuned/n100/outbreaks.txt" in names
    assert "finetuned/selected.json" in names
    readme = (tmp_path / "out" / "README.md").read_text()
    assert "finetuned/n200" in readme
    assert "nobiases/n100" in readme
    assert record.version.startswith("runs-")


def _real(root):
    """Add a run trained on real data; return its config."""
    _run(root, "finetuned", {100: "aaa"}, 100)
    _run(root, "realdata", {100: "ddd"}, 100)
    path = root / "runs" / "realdata" / "train" / "n100" / "settings.json"
    path.write_text(json.dumps({"hash": "ddd", "data": "real"}))
    return _config(
        root,
        train_runs=["finetuned", "realdata"],
        runs={"finetuned": {}, "realdata": {"data": "real"}},
    )


def test_a_real_data_run_is_left_out_unless_asked_for(pz, tmp_path):
    config = _real(tmp_path)
    record = pz.checkpoints_record(config, tmp_path, tmp_path / "out")
    names = [p.name for p in record.files]
    assert "checkpoints-realdata.tar" not in names
    assert "realdata" not in record.description
    readme = (tmp_path / "out" / "README.md").read_text()
    assert "| realdata |" not in readme
    assert "real data are not in this record" in readme
    asked = pz.checkpoints_record(
        config, tmp_path, tmp_path / "all", real_data=True
    )
    assert "checkpoints-realdata.tar" in [p.name for p in asked.files]
    assert asked.version != record.version


def test_a_real_checkpoint_in_another_run_is_refused(pz, tmp_path):
    config = {**_real(tmp_path), "runs": {}}
    with pytest.raises(SystemExit, match="real data"):
        pz.checkpoints_record(config, tmp_path, tmp_path / "out")


def test_a_run_with_no_reported_checkpoint_is_refused(pz, tmp_path):
    _run(tmp_path, "finetuned", {100: "aaa"}, 100)
    _run(tmp_path, "nobiases", {100: "ccc"}, None)
    with pytest.raises(SystemExit, match="nobiases"):
        pz.checkpoints_record(_config(tmp_path), tmp_path, tmp_path / "out")


def _stage(local_root, sets):
    for s in sets:
        d = local_root / f"paper-{s}"
        d.mkdir(parents=True)
        (d / "paper-inputs.tar.gz").write_bytes(s.encode())


def test_outputs_is_each_staged_paper_set(pz, tmp_path):
    _stage(tmp_path / "endpoints", pz.PAPER_SETS)
    record = pz.outputs_record(tmp_path / "endpoints", tmp_path / "out")
    assert [p.name for p in record.files] == [
        *(f"paper-{s}.tar.gz" for s in pz.PAPER_SETS),
        "README.md",
        "sha256sums.txt",
    ]
    assert record.version.startswith("outputs-")


def test_a_set_not_staged_is_refused(pz, tmp_path):
    _stage(tmp_path / "endpoints", pz.PAPER_SETS[:-1])
    with pytest.raises(SystemExit, match=pz.PAPER_SETS[-1]):
        pz.outputs_record(tmp_path / "endpoints", tmp_path / "out")


def test_metadata_links_the_code_and_the_other_records():
    meta = zenodo.metadata(_zsettings(), "sims", "T", "D")
    ids = {r["identifier"]: r["relation"] for r in meta["related_identifiers"]}
    assert ids == {
        "https://github.com/o/r": "isSupplementTo",
        "10.5281/zenodo.1": "isSupplementTo",
        "10.5281/zenodo.7": "isRelatedTo",
    }
    assert meta["license"] == "cc-by-4.0"
    meta = zenodo.metadata(_zsettings(), "checkpoints", "T", "D")
    assert meta["license"] == "apache-2.0"
    assert meta["creators"] == [{"name": "Abbott, Sam", "orcid": "0000"}]


def test_each_record_has_its_licence():
    # The checkpoints are Chronos-3's adapters, so under its licence.
    got = {what: zenodo.licence(what) for what in zenodo.RECORDS}
    assert got == {
        "sims": "cc-by-4.0",
        "checkpoints": "apache-2.0",
        "outputs": "cc-by-4.0",
    }


def test_each_readme_states_its_record_s_licence(pz, tmp_path):
    _run(tmp_path, "finetuned", {100: "aaa"}, 100)
    _run(tmp_path, "nobiases", {100: "ccc"}, 100)
    pz.checkpoints_record(_config(tmp_path), tmp_path, tmp_path / "cks")
    readme = (tmp_path / "cks" / "README.md").read_text()
    assert "Licence: Apache-2.0." in readme
    pz.sims_record(_config(tmp_path), _rounds(tmp_path), tmp_path / "sims")
    readme = (tmp_path / "sims" / "README.md").read_text()
    assert "Licence: CC-BY-4.0." in readme


@pytest.fixture
def fake():
    server = FakeZenodo()
    yield server
    server.close()


def _publish(pz, tmp_path, fake, *, token, dry_run, publish):
    _rounds(tmp_path)
    return pz.run(
        "sims",
        dry_run=dry_run,
        publish=publish,
        config=_config(tmp_path),
        local={"ROOT": str(tmp_path), "ZENODO_TOKEN": token},
        zsettings=_zsettings(),
        client=zenodo.Client(fake.url, token),
    )


def test_the_task_leaves_a_draft_unless_told_to_publish(pz, tmp_path, fake):
    got = _publish(
        pz, tmp_path, fake, token=TOKEN, dry_run=False, publish=False
    )
    assert not got["published"]
    (dep,) = fake.depositions.values()
    assert len(dep["files"]) == 5
    assert dep["metadata"]["version"].startswith("grid-")
    assert fake.records == {}


def test_the_task_s_dry_run_sends_nothing(pz, tmp_path, fake):
    got = _publish(pz, tmp_path, fake, token="", dry_run=True, publish=True)
    assert got["dry_run"]
    assert fake.calls == []


def test_the_task_without_a_token_is_refused(pz, tmp_path, fake):
    with pytest.raises(SystemExit, match="ZENODO_TOKEN"):
        _publish(pz, tmp_path, fake, token="", dry_run=False, publish=True)
    assert fake.calls == []


def test_the_sandbox_is_chosen_by_the_local_config(pz, monkeypatch):
    monkeypatch.delenv(zenodo.URL_ENV, raising=False)
    client = pz.client_for({"ZENODO_TOKEN": "t", "ZENODO_SANDBOX": "1"})
    assert client.base == zenodo.SANDBOX
    client = pz.client_for({"ZENODO_TOKEN": "t", "ZENODO_SANDBOX": ""})
    assert client.base == zenodo.ZENODO
