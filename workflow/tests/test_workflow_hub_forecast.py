"""A hub round's base forecast, made on a GPU host and uploaded.

Nothing here submits a job, reaches a host or writes a release: `ssh`,
`sbatch`, `rsync` and `gh` all stand in.
"""

import base64
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "workflow" / "scripts"))

import hub_forecast  # noqa: E402

from bdbvhub import cli  # noqa: E402
from bdbvhub.store import round_forecast, store  # noqa: E402
from nowcastfoundation import forecaster  # noqa: E402
from nowcastutils import endpoints  # noqa: E402

ROUND, ORIGIN, KEY = "2026-12-26", "2026-12-20", "0123456789abcdef"
TAG = f"foundation-hub-submission-{ROUND}"
PARTITIONS = """partitions:
  cpu:
    max_threads: 64
  gpu-a:
    max_gpu: 2
  gpu-b:
    max_gpu: 1
"""


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """A machine's settings, its commands recorded in `cfg["calls"]`."""
    calls = []

    def run(cmd, *_a, **kw):
        calls.append((list(cmd), kw.get("env")))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    settings = {"ROOT": str(tmp_path / "root"), "HF_HOME": str(tmp_path / "hf")}
    monkeypatch.setattr(hub_forecast.localconfig, "read", lambda: settings)
    monkeypatch.setattr(hub_forecast.subprocess, "run", run)
    monkeypatch.setattr(hub_forecast.hpc, "_git", lambda *_: "c" * 40)
    monkeypatch.setattr(hub_forecast, "newest_origin", lambda o: o or ORIGIN)
    # `make` and `run` set these for their own process.
    for name in ("BDBV_OUTPUT_SOURCE", "HF_HOME", store.ROUND_ENV,
                 "CHRONOS_SIZE"):  # fmt: skip
        monkeypatch.setenv(name, "")
    return {"set": settings, "calls": calls}


@pytest.fixture
def ready(monkeypatch):
    """The release and the model fetched already."""
    monkeypatch.setattr(hub_forecast, "mirror", lambda *_: None)
    monkeypatch.setattr(hub_forecast, "fetch_model", lambda: None)


def _slurm(cfg, tmp_path):
    parts = tmp_path / "partitions.yaml"
    parts.write_text(PARTITIONS)
    cfg["set"].update(
        COMPUTE="slurm", SLURM_PARTITIONS=str(parts), SLURM_ACCOUNT="acct"
    )


@pytest.mark.usefixtures("ready")
def test_a_dry_run_prints_the_job_and_submits_nothing(cfg, tmp_path, capsys):
    _slurm(cfg, tmp_path)
    assert hub_forecast.main(["make", "--round", ROUND, "--dry-run"]) == 0
    assert cfg["calls"] == []
    out = capsys.readouterr().out
    assert "dry run: would run sbatch" in out
    assert f"--origin {ORIGIN}" in out


@pytest.mark.usefixtures("ready")
def test_the_job_asks_for_one_gpu_on_any_gpu_partition(cfg, tmp_path):
    _slurm(cfg, tmp_path)
    assert hub_forecast.main(["make", "--round", ROUND]) == 0
    ((line, env),) = cfg["calls"]
    assert line[0] == "sbatch"
    assert "--gpus=1" in line
    assert "--partition=gpu-a,gpu-b" in line
    assert "--account=acct" in line
    assert any(a.startswith("--mem=") for a in line)
    assert any(a.startswith("--time=") for a in line)
    # `task workflow:stop ALL=1` and a new controller leave it alone.
    prefix = hub_forecast.hpc.JOB_PREFIX
    assert not any(a.startswith(f"--job-name={prefix}") for a in line)
    wrap = next(a for a in line if a.startswith("--wrap="))
    assert f"run --round {ROUND} --origin {ORIGIN}" in wrap
    # Offline on the node, on its GPU, with the commit git gave here.
    assert env["HF_HUB_OFFLINE"] == env["UV_OFFLINE"] == "1"
    assert env["DEVICE"] == "cuda"
    assert env["GITHUB_SHA"] == "c" * 40
    assert env["HF_HOME"] == cfg["set"]["HF_HOME"]


@pytest.mark.usefixtures("ready")
def test_off_slurm_it_forecasts_at_once(cfg):
    cfg["set"]["DEVICE"] = "mps"
    assert hub_forecast.main(["make", "--round", ROUND]) == 0
    ((line, env),) = cfg["calls"]
    assert line[1:3] == [hub_forecast.SELF, "run"]
    assert env["DEVICE"] == "mps"


def test_from_a_laptop_it_runs_on_the_host_in_a_worktree(cfg, monkeypatch):
    cfg["set"]["CLUSTER"] = "h:repo"
    refs = []
    monkeypatch.setattr(
        hub_forecast.hpc,
        "pushed_commit",
        lambda ref: (refs.append(ref), ("a" * 40, "url"))[1],
    )
    args = ["make", "--round", ROUND, "--origin", ORIGIN, "--dry-run"]
    assert hub_forecast.main(args) == 0
    # The submission's code: main as it is now.
    assert refs == ["origin/main"]
    (fetch, _), (ssh, _) = cfg["calls"]
    assert fetch[:2] == ["git", "fetch"]
    assert ssh[:2] == ["ssh", "h"]
    assert "git worktree add" in ssh[2]
    assert "CLUSTER= uv run --no-sync python" in ssh[2]
    assert f"make --round {ROUND} --origin {ORIGIN} --dry-run" in ssh[2]
    assert "sbatch" not in ssh[2]


def test_a_date_that_is_no_round_is_refused(cfg):
    with pytest.raises(ValueError, match="reference date"):
        hub_forecast.main(["make", "--round", "2026-12-25"])
    assert cfg["calls"] == []


def _release(where, base="amazon/chronos-3-base"):
    where.mkdir(parents=True)
    files = {
        "adapter_model.safetensors": b"weights",
        "adapter_config.json": json.dumps(
            {"base_model_name_or_path": base}
        ).encode(),
        "settings.json": json.dumps({"hash": "abc"}).encode(),
    }
    for name, data in files.items():
        (where / name).write_bytes(data)
    (where / "sha256sums.txt").write_text(
        "".join(
            f"{hashlib.sha256(d).hexdigest()}  {n}\n" for n, d in files.items()
        )
    )


@pytest.fixture
def github(tmp_path, monkeypatch):
    """GitHub's releases, as a folder."""
    monkeypatch.setattr(forecaster, "FINETUNED_URL", (tmp_path / "gh").as_uri())
    monkeypatch.setattr(forecaster, "FINETUNED_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv(endpoints.SOURCE_ENV, "release")
    forecaster.resolve_checkpoint.cache_clear()
    yield tmp_path / "gh"
    forecaster.resolve_checkpoint.cache_clear()


def test_the_job_reads_the_copied_release_as_the_release_itself(
    cfg, github, monkeypatch
):
    _release(github / TAG)
    released = forecaster.round_checkpoint(ROUND)
    where = hub_forecast.folder(cfg["set"]["ROOT"], TAG)
    hub_forecast.mirror(ROUND, where / "release" / TAG)
    # On the node: no internet, and no checkpoint resolved yet.
    monkeypatch.setattr(forecaster, "FINETUNED_URL", "file:///nowhere")
    forecaster.resolve_checkpoint.cache_clear()
    seen = {}

    def fit(argv):
        with store.round_pin("foundation", ORIGIN):
            checkpoint = forecaster.finetuned_checkpoint()
        seen.update(argv=argv, checkpoint=checkpoint)
        seen["adapter"] = forecaster.finetuned_adapter(checkpoint)
        return 0

    monkeypatch.setattr(cli, "main", fit)
    args = ["run", "--round", ROUND, "--origin", ORIGIN]
    assert hub_forecast.main(args) == 0
    assert os.environ[store.ROUND_ENV] == f"{ORIGIN}={TAG}"
    # The same checkpoint, so the same key, and recorded as the release.
    assert repr(seen["checkpoint"]) == repr(released)
    assert seen["checkpoint"].tag == TAG
    assert seen["argv"][:4] == ["fit-store", "fit", "--model", "foundation"]
    assert seen["argv"][-1] == str(where / "store")


def test_a_release_not_of_chronos_3_stops_before_the_job(cfg, github):
    _release(github / TAG, base="amazon/chronos-2")
    with pytest.raises(ValueError, match="not a Chronos-3"):
        hub_forecast.main(["make", "--round", ROUND])
    assert cfg["calls"] == []


def test_a_round_with_no_release_stops_before_the_job(cfg, github):
    github.mkdir()
    with pytest.raises(LookupError, match="release-hub-checkpoint"):
        hub_forecast.main(["make", "--round", ROUND])
    assert cfg["calls"] == []


@pytest.fixture
def uploads(monkeypatch):
    """The arguments of each `endpoints.release`; the round has a release."""
    sent = []

    def release(tag, files, **kw):
        sent.append((tag, [Path(f).name for f in files], kw))

    monkeypatch.setattr(endpoints, "release", release)
    monkeypatch.setattr(endpoints, "gh_assets", lambda *_: set())
    monkeypatch.setattr(round_forecast, "load_tasks", lambda _: {})
    monkeypatch.setattr(round_forecast, "current_key", lambda *_: KEY)
    return sent


def _made(cfg, key=KEY, status="ok"):
    record = base64.b64encode(json.dumps({"tag": TAG}).encode()).decode()
    meta = {
        "model": "foundation",
        "origin": ORIGIN,
        "key": key,
        "status": status,
    }
    empty = pd.DataFrame()
    store.write_fit(
        hub_forecast.folder(cfg["set"]["ROOT"], TAG) / "store",
        store.StoredFit(
            meta, empty, empty, empty, {store.CHECKPOINT_FILE: record}
        ),
    )


def test_the_forecast_is_added_to_the_release_under_its_key(
    cfg, uploads, monkeypatch
):
    cfg["set"]["CLUSTER"] = "h:repo"
    _made(cfg)
    monkeypatch.setattr(hub_forecast.hpc, "remote_value", lambda *_: "/r")
    assert hub_forecast.main(["upload", "--round", ROUND]) == 0
    ((rsync, _),) = cfg["calls"]
    assert rsync[0] == "rsync"
    assert rsync[-2] == f"h:/r/hub-forecast/{TAG}/store/"
    ((tag, names, kw),) = uploads
    assert (tag, names) == (TAG, [round_forecast.asset_name(ORIGIN, KEY)])
    # Beside the checkpoint's files, never in place of them.
    assert not kw.get("exact")
    assert kw["force"] is False
    assert kw["dry_run"] is False


@pytest.mark.parametrize(
    ("made", "why"),
    [
        ({"key": "f" * 16}, "has changed since it ran"),
        ({"status": "failed"}, "not uploaded"),
    ],
)
def test_any_other_forecast_is_not_uploaded(cfg, uploads, made, why):
    _made(cfg, **made)
    with pytest.raises(SystemExit, match=why):
        hub_forecast.main(["upload", "--round", ROUND])
    assert uploads == []


def test_a_round_with_no_release_is_never_made_one(cfg, uploads, monkeypatch):
    def missing(*_):
        raise FileNotFoundError("no release")

    _made(cfg)
    monkeypatch.setattr(endpoints, "gh_assets", missing)
    with pytest.raises(SystemExit, match="release-hub-checkpoint"):
        hub_forecast.main(["upload", "--round", ROUND])
    assert uploads == []
