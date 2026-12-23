"""`task workflow:release-hf-data` builds the simulations' Hub dataset.

Parquet files of three configs (counts, latent and settings), split into
the grid's training and validation rounds, with a dataset card. The test
round is never read, and nothing reaches the Hub: the upload is stubbed.
"""

import gzip
import hashlib
import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pl = pytest.importorskip("polars")
pd = pytest.importorskip("pandas")

ROOT = Path(__file__).parents[2]
GRID = {
    "rounds": [2, 3],
    "validation_round": 1,
    "test_round": 4,
    "topup_round": None,
}
REPO = "org/sims"
NEEDS_TASK = pytest.mark.skipif(not shutil.which("task"), reason="needs task")


@pytest.fixture
def hd(monkeypatch):
    scripts = ROOT / "workflow" / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    path = scripts / "release_hf_data.py"
    spec = importlib.util.spec_from_file_location("release_hf_data", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "release_hf_data", module)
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
            "batch": 2,
            "draws": 1,
        },
        "huggingface": {"dataset": REPO, "dry_run": True, "scores": ""},
        **over,
    }


def _batch(sims, seed, odd):
    """Write a batch of two outbreaks of two places, as the simulator does."""
    counts, latent, settings = [], [], []
    for i in (1, 2):
        sim = f"{seed}-{i:04d}"
        for place, scale in (("P01", 1), ("P02", i + 1)):
            for day in pd.date_range("2026-01-03", periods=120):
                for d in (0, 2, 6):
                    counts.append(
                        {
                            "outbreak": f"{sim}-1",
                            "timestep": "day",
                            "location": place,
                            "reference_date": day.date(),
                            "report_date": (day + pd.Timedelta(days=d)).date(),
                            "count": scale,
                        }
                    )
        for day in range(5):
            latent.append(
                {
                    "day": day,
                    "infections": 0.1 + day,
                    "onsets": 1 / 3,
                    "r": None if day < 2 else 1.25,
                    "reff": None if day < 2 else 1.2,
                    "date": f"2026-01-0{day + 1}",
                    "location": "all",
                    "outbreak": sim,
                }
            )
        row = {
            "outbreak": sim,
            "trajectory": "growth",
            "n_places": 2,
            "n_ages": 1,
            "max_delay": 28,
            # One value in one batch, a vector in the other.
            "place_region": "1" if odd else "1;1",
            "gt_mean": 5 if odd else 4.25,
            "shift_reactive": "TRUE" if i == 1 else None,
            "never_drawn": None,
            "host": "node-7",
        }
        # A setting only some batches draw.
        settings.append({**row, "obs_phi_sd": 0.5} if odd else row)
    pd.DataFrame(counts).to_csv(sims / f"counts-{seed}.csv.gz", index=False)
    pd.DataFrame(latent).to_csv(sims / f"latent-{seed}.csv.gz", index=False)
    pd.DataFrame(settings).to_csv(sims / f"settings-{seed}.csv", index=False)


def _rounds(tmp_path):
    rounds = tmp_path / "rounds"
    for r in (1, 2, 3):
        d = rounds / f"r{r}"
        (d / "sims").mkdir(parents=True)
        (d / "records").mkdir()
        lines = ["seed,counts_sha256,settings_sha256"]
        for seed in (30000 + 100 * r, 30001 + 100 * r):
            _batch(d / "sims", seed, odd=seed % 2 == 1)
            (d / "records" / f"record-{seed}.csv").write_text("r\n")
            sums = [
                hashlib.sha256((d / "sims" / name).read_bytes()).hexdigest()
                for name in (f"counts-{seed}.csv.gz", f"settings-{seed}.csv")
            ]
            lines.append(",".join([str(seed), *sums]))
        (d / "manifest.csv").write_text("\n".join(lines) + "\n")
    return rounds


@pytest.fixture
def built(hd, tmp_path):
    folder = tmp_path / "out"
    hd.build(_config(tmp_path), _rounds(tmp_path), folder)
    return folder


def _read(folder, config, split):
    return pl.read_parquet(folder / config / split / "*.parquet")


def test_each_config_has_a_file_per_round_in_its_split(built):
    for config in ("counts", "latent", "settings"):
        assert sorted(
            p.relative_to(built / config).as_posix()
            for p in (built / config).rglob("*")
            if p.is_file()
        ) == [
            "train/r2.parquet",
            "train/r3.parquet",
            "validation/r1.parquet",
        ]


def test_the_configs_join_on_the_outbreak(built):
    settings = _read(built, "settings", "train")
    assert settings["outbreak"].is_unique().all()
    assert settings["outbreak"][0] == "30200-0001"
    for config in ("counts", "latent"):
        table = _read(built, config, "train")
        assert set(table["outbreak"]) == set(settings["outbreak"])
    counts = _read(built, "counts", "train")
    # The simulator's `<outbreak>-<draw>` is two columns.
    assert counts["draw"].unique().to_list() == [1]
    assert counts.schema["reference_date"] == pl.Date
    assert counts.schema["count"] == pl.Int32


def test_the_values_are_the_simulator_s(built, tmp_path):
    raw = pd.read_csv(tmp_path / "rounds/r1/sims/counts-30100.csv.gz")
    got = _read(built, "counts", "validation").filter(
        pl.col("outbreak").str.starts_with("30100-")
    )
    assert got["count"].to_list() == raw["count"].tolist()
    assert (
        got["report_date"].cast(pl.String).to_list()
        == raw["report_date"].tolist()
    )
    latent = _read(built, "latent", "validation")
    assert latent["onsets"][0] == 1 / 3
    assert latent["r"][0] is None


def test_a_setting_has_one_type_in_every_file(built):
    schemas = {
        p: pl.read_parquet_schema(p)
        for p in (built / "settings").rglob("*.parquet")
    }
    schema, *others = schemas.values()
    assert all(s == schema for s in others)
    assert schema["round"] == pl.Int64
    assert schema["n_places"] == pl.Int64
    assert schema["gt_mean"] == pl.Float64
    assert schema["place_region"] == pl.String
    assert schema["shift_reactive"] == pl.Boolean
    assert schema["never_drawn"] == pl.String
    # The machine that ran the batch is no part of the outbreak.
    assert "host" not in schema
    table = _read(built, "settings", "validation")
    assert table["obs_phi_sd"].to_list() == [None, None, 0.5, 0.5]
    assert table["shift_reactive"].to_list() == [True, None, True, None]


def test_the_test_round_is_never_read(hd, tmp_path, monkeypatch):
    rounds = _rounds(tmp_path)
    # Its files are there, but reading any of them would fail.
    sims = rounds / "r4" / "sims"
    sims.mkdir(parents=True)
    for seed in (30400, 30401):
        for name in ("counts", "latent"):
            (sims / f"{name}-{seed}.csv.gz").write_bytes(b"not gzip")
        (sims / f"settings-{seed}.csv").write_bytes(b"\xff")
    seen = []
    read = hd.pl.read_csv

    def spy(source, **kwargs):
        seen.append(str(source))
        return read(source, **kwargs)

    monkeypatch.setattr(hd.pl, "read_csv", spy)
    hd.build(_config(tmp_path), rounds, tmp_path / "out")
    assert seen
    assert not [p for p in seen if "/r4/" in p]
    assert not list((tmp_path / "out").rglob("r4*"))
    card = (tmp_path / "out" / "README.md").read_text()
    assert "test round is held back" in " ".join(card.split())


def test_a_test_round_listed_for_training_is_refused(hd):
    with pytest.raises(SystemExit, match="test round"):
        hd.splits({**GRID, "rounds": [2, 4]})


def test_a_top_up_round_is_trained_on(hd):
    got = hd.splits({**GRID, "topup_round": 5})
    assert got == {1: "validation", 2: "train", 3: "train", 5: "train"}


def test_an_incomplete_round_is_refused(hd, tmp_path):
    rounds = _rounds(tmp_path)
    (rounds / "r3" / "sims" / "latent-30301.csv.gz").unlink()
    with pytest.raises(SystemExit, match="30301"):
        hd.build(_config(tmp_path), rounds, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_round_with_no_record_is_refused(hd, tmp_path):
    rounds = _rounds(tmp_path)
    (rounds / "r3" / "records" / "record-30300.csv").unlink()
    with pytest.raises(SystemExit, match="30300"):
        hd.build(_config(tmp_path), rounds, tmp_path / "out")


def _forget(rounds, r):
    """Leave a round its batches only, as one whose records are lost."""
    shutil.rmtree(rounds / f"r{r}" / "records")
    (rounds / f"r{r}" / "manifest.csv").unlink()


def _trained(tmp_path, ids):
    where = tmp_path / "runs" / "tiny" / "train" / "n8"
    where.mkdir(parents=True)
    (where / "outbreaks.txt").write_text("\n".join(ids) + "\n")


def test_a_round_with_no_records_is_checked_by_what_a_run_trained_on(
    hd, tmp_path
):
    rounds = _rounds(tmp_path)
    _forget(rounds, 2)
    _trained(
        tmp_path,
        [f"{s}-{i:04d}" for s in (30200, 30201, 30300) for i in (1, 2)],
    )
    folder = hd.build(_config(tmp_path), rounds, tmp_path / "out")
    card = (folder / "README.md").read_text()
    assert "Rounds 1 and 3: the SHA-256" in card
    assert "Round 2: its outbreaks are those" in card


@pytest.mark.parametrize("ids", [[], ["30200-0001", "30200-0002"]])
def test_a_round_with_no_records_no_run_trained_on_is_refused(
    hd, tmp_path, ids
):
    rounds = _rounds(tmp_path)
    _forget(rounds, 2)
    if ids:
        _trained(tmp_path, ids)
    with pytest.raises(SystemExit, match="no manifest"):
        hd.build(_config(tmp_path), rounds, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_batch_changed_since_its_manifest_is_refused(hd, tmp_path):
    rounds = _rounds(tmp_path)
    path = rounds / "r2" / "sims" / "settings-30201.csv"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(SystemExit, match=r"30201.*SHA-256"):
        hd.build(_config(tmp_path), rounds, tmp_path / "out")


def test_the_card_lists_the_published_models_only(hd, tmp_path, monkeypatch):
    pin = hd.checkpoints.PUBLISHED["tiny"]
    monkeypatch.setattr(hd.checkpoints, "PUBLISHED", {"tiny": pin})
    hd.build(_config(tmp_path), _rounds(tmp_path), tmp_path / "out")
    card = (tmp_path / "out" / "README.md").read_text()
    assert f"https://huggingface.co/{pin.repo}" in card
    assert "chronos-3-mini-nowcast" not in card
    assert "chronos-3-base-nowcast" not in card
    assert "Models of size mini and base are in training." in card


def test_a_batch_whose_files_disagree_is_refused(hd, tmp_path):
    rounds = _rounds(tmp_path)
    path = rounds / "r2" / "sims" / "settings-30200.csv"
    path.write_text("\n".join(path.read_text().splitlines()[:2]) + "\n")
    with pytest.raises(SystemExit, match="30200"):
        hd.build(_config(tmp_path), rounds, tmp_path / "out")


def _card(folder):
    head, _, body = (
        (folder / "README.md").read_text().removeprefix("---\n")
    ).partition("\n---\n")
    return yaml.safe_load(head), body


def test_the_card_configures_the_viewer(built):
    front, body = _card(built)
    assert front["license"] == "cc-by-4.0"
    assert [c["config_name"] for c in front["configs"]] == [
        "counts",
        "latent",
        "settings",
    ]
    assert [c for c in front["configs"] if c.get("default")] == [
        front["configs"][0]
    ]
    for config in front["configs"]:
        files = {f["split"]: f["path"] for f in config["data_files"]}
        assert set(files) == {"train", "validation"}
        for split, path in files.items():
            assert list(built.glob(path)), (config, split)
    assert "@software{" in body
    assert "CC-BY-4.0" in body
    assert "seabbs/chronos-3-tiny-nowcast" in body
    # Every column of the two tables, and the outbreak's id.
    for name in ("counts", "latent"):
        for column in _read(built, name, "train").columns:
            assert f"`{column}`" in body


def test_the_card_opens_with_what_the_simulations_are_for(built):
    _, body = _card(built)
    opening, _, rest = body.partition("\n## ")
    title, heading, first = [x for x in opening.split("\n") if x][:3]
    assert title == "# Simulated outbreak reporting"
    assert heading == (
        "**Surveillance expertise, built into simulated outbreaks**"
    )
    assert first.startswith("The most recent counts in an outbreak are")
    # Three rounds of two batches of two outbreaks.
    assert "We simulated 12 outbreaks" in opening
    assert "No real case data are included." in opening
    assert "https://huggingface.co/spaces/seabbs/chronos-3-nowcast" in opening
    assert "<video controls" in opening
    footer = rest.rpartition("\n---\n")[2].strip()
    assert footer.startswith("**Support this project.**")
    assert footer.endswith("[Get in touch](mailto:contact@samabbott.co.uk)")


def test_the_sums_cover_every_file_but_the_card(built):
    lines = (built / "sha256sums.txt").read_text().splitlines()
    sums = {name: sha for sha, name in (x.split("  ") for x in lines)}
    files = {
        p.relative_to(built).as_posix()
        for p in built.rglob("*")
        if p.is_file() and p.name not in ("sha256sums.txt", "README.md")
    }
    assert set(sums) == files
    assert "grid.yaml" in files
    for name, sha in sums.items():
        assert hashlib.sha256((built / name).read_bytes()).hexdigest() == sha


def test_the_card_s_code_cuts_the_blocks_the_simulations_give(
    built, tmp_path, monkeypatch
):
    stream = pytest.importorskip("nowcastfoundation.finetune.stream")
    np = pytest.importorskip("numpy")
    _, body = _card(built)
    code = next(
        c for c in re.findall(r"```python\n(.*?)```", body, re.S) if "cut(" in c
    )
    assert f'"hf://datasets/{REPO}"' in code
    code = code.replace(f'"hf://datasets/{REPO}"', repr(str(built)))
    monkeypatch.chdir(tmp_path)
    scope: dict = {}
    exec(code, scope)
    ids = scope["ids"]
    raw = tmp_path / "rounds" / "r2" / "sims"
    want = stream.cut(raw, ids, seed=0, per_simulation=16)
    got = scope["blocks"]
    assert got
    assert [o for o, _ in got] == [o for o, _ in want]
    for (_, a), (_, b) in zip(got, want, strict=True):
        np.testing.assert_equal(a, b)


def _no_upload(*_, **__):
    raise AssertionError("a dry run uploaded")


def _run(hd, tmp_path, **kwargs):
    _rounds(tmp_path)
    return hd.run(
        config=_config(tmp_path), local={"ROOT": str(tmp_path)}, **kwargs
    )


def test_a_dry_run_builds_the_folder_only(hd, tmp_path, monkeypatch):
    monkeypatch.setattr(hd.hubpublish, "upload", _no_upload)
    monkeypatch.setattr(hd.hubpublish, "hub_token", lambda: "")
    record = _run(hd, tmp_path, dry_run=True)
    grid = hashlib.sha256((tmp_path / "grid.yaml").read_bytes()).hexdigest()
    folder = tmp_path / "huggingface" / "simulations"
    assert record == {
        "folder": str(folder),
        "tag": f"grid-{grid[:12]}",
        "repo": REPO,
        "dry_run": True,
    }
    assert (folder / "README.md").is_file()


def test_an_upload_needs_a_token(hd, tmp_path, monkeypatch):
    monkeypatch.setattr(hd.hubpublish, "upload", _no_upload)
    monkeypatch.setattr(hd.hubpublish, "hub_token", lambda: "")
    with pytest.raises(SystemExit, match=hd.hubpublish.HF_TOKEN_ENV):
        _run(hd, tmp_path, dry_run=False)
    # Nothing is built before the token is checked.
    assert not (tmp_path / "huggingface").exists()


def test_an_upload_is_the_grid_s_tagged_revision(hd, tmp_path, monkeypatch):
    seen = []

    def upload(folder, repo, tag, token, *, repo_type):
        seen.append((Path(folder), repo, tag, token, repo_type))
        return "c0ffee"

    monkeypatch.setattr(hd.hubpublish, "upload", upload)
    monkeypatch.setenv(hd.hubpublish.HF_TOKEN_ENV, "hf_secret")
    record = _run(hd, tmp_path, dry_run=False)
    folder = tmp_path / "huggingface" / "simulations"
    assert seen == [(folder, REPO, record["tag"], "hf_secret", "dataset")]
    assert record["revision"] == "c0ffee"
    assert "hf_secret" not in str(record)


def test_the_card_alone_is_refreshed(hd, tmp_path, monkeypatch):
    seen = []

    def refresh(folder, repo, tag, token, *, repo_type):
        seen.append((Path(folder), repo, tag, token, repo_type))
        return "ca4d"

    monkeypatch.setattr(hd.hubpublish, "upload", _no_upload)
    monkeypatch.setattr(hd.hubpublish, "refresh_card", refresh)
    monkeypatch.setenv(hd.hubpublish.HF_TOKEN_ENV, "hf_secret")
    record = _run(hd, tmp_path, dry_run=False, card_only=True)
    folder = tmp_path / "huggingface" / "simulations"
    assert seen == [(folder, REPO, record["tag"], "hf_secret", "dataset")]
    assert record["card_revision"] == "ca4d"


def test_a_built_folder_replaces_the_last(hd, tmp_path):
    folder = tmp_path / "out"
    config, rounds = _config(tmp_path), _rounds(tmp_path)
    hd.build(config, rounds, folder)
    (folder / "counts" / "train" / "r8.parquet").write_bytes(b"old")
    hd.build(config, rounds, folder)
    assert not (folder / "counts" / "train" / "r8.parquet").exists()
    # The batches' own files are gone too.
    assert not list(folder.rglob("*.tmp*"))
    with gzip.open(rounds / "r2/sims/counts-30200.csv.gz") as f:
        assert f.readline()


@NEEDS_TASK
@pytest.mark.parametrize(
    ("given", "dry"),
    [([], False), (["DRY_RUN=1"], True), (["DRY_RUN=0"], False)],
)
def test_the_task_dry_runs_only_with_1(given, dry):
    out = subprocess.run(
        ["task", "--dry", "workflow:release-hf-data", *given],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    text = out.stdout + out.stderr
    assert "release_hf_data.py" in text
    assert ("--dry-run" in text) is dry
