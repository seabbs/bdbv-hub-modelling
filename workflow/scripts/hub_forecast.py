"""Make a hub round's fine-tuned base forecast on a GPU host, and upload it.

CI cannot run Chronos-3 base, so the round's forecast comes from a GPU
host. It is the fit store's own fit (`bdbvhub fit-store fit --model
foundation`) at the round's origin, with the round's checkpoint release
`foundation-hub-submission-<date>`. The submission reads it from that
release (`bdbvhub.store.round_forecast`).

    hub_forecast.py make --round DATE [--origin DATE] [--ref REF]
                     [--dry-run]
        where the runs live (`CLUSTER` in config/local.env, else here):
        fetch the data, the release and Chronos-3, then submit one GPU
        job on Slurm, or forecast at once elsewhere. On another host it
        runs in a worktree at REF (origin/main), so nothing running
        moves. A dry run does all but the forecast and prints its command
    hub_forecast.py run --round DATE --origin DATE
        the forecast itself, in the job, with no internet
    hub_forecast.py upload --round DATE [--origin DATE] [--force]
                     [--dry-run]
        bring the forecast here and add it to the round's release with
        this machine's gh, if it is the one this checkout's code and data
        ask for

The origin is the newest release in the hub's data unless given. Files go
to `<ROOT>/hub-forecast/<release>/`.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CHECKOUT / "workflow"), str(CHECKOUT / "workflow/scripts")]

import hpc  # noqa: E402
from flowlib import compute, localconfig, machine  # noqa: E402

JOB = ("--gpus=1", "--cpus-per-task=8", "--mem=32G", "--time=120")
"""The forecast job's request: one GPU, and estimates of the rest. The
memory is what a BDBV check shard of a Chronos-3 model asks for
(`flowlib.memory.CLUSTER_FLOOR_MB`); the time (minutes) is not measured."""

SELF = "workflow/scripts/hub_forecast.py"


def folder(root: Path | str, tag: str) -> Path:
    """Return where a round's forecast is made under `root`."""
    return Path(root).expanduser() / "hub-forecast" / tag


def remote_command(
    path: str, commit: str, round_date: str, origin: str, dry_run: bool
) -> str:
    """Return the shell making the forecast on the host the runs live on."""
    args = ["make", "--round", round_date]
    args += ["--origin", origin] if origin else []
    args += ["--dry-run"] if dry_run else []
    return (
        f"{hpc.worktree_command(path, commit)}"
        f" && CLUSTER= uv run --no-sync python {SELF} {shlex.join(args)}"
    )


def run_command(round_date: str, origin: str) -> list[str]:
    """Return the command of the forecast itself (`run`)."""
    return [
        sys.executable, SELF, "run", "--round", round_date,
        "--origin", origin,
    ]  # fmt: skip


def sbatch_command(
    cfg: Mapping[str, str], tag: str, round_date: str, origin: str
) -> list[str]:
    """Return the sbatch line of the forecast's GPU job.

    On every GPU partition of `SLURM_PARTITIONS`. Its name does not start
    with the workflow's prefix, so no run waits for it or stops it.
    """
    gpu = [
        name
        for name, limits in compute.read_partitions(
            cfg.get("SLURM_PARTITIONS")
        ).items()
        if int(limits.get("max_gpu") or 0) >= 1
    ]
    account, nice = cfg.get("SLURM_ACCOUNT"), cfg.get("SLURM_NICE")
    return [
        "sbatch",
        f"--job-name=hub-forecast-{round_date}",
        *JOB,
        *([f"--partition={','.join(gpu)}"] if gpu else []),
        *([f"--account={account}"] if account else []),
        *([f"--nice={nice}"] if nice else []),
        f"--chdir={CHECKOUT}",
        f"--output={folder(cfg['ROOT'], tag)}/job-%j.log",
        "--export=ALL",
        f"--wrap={shlex.join(run_command(round_date, origin))}",
    ]


def newest_origin(origin: str) -> str:
    """Fetch the hub's data; return `origin`, or its newest release's."""
    from bdbvhub.store import round_forecast

    subprocess.run(
        [sys.executable, "-m", "bdbvhub.cli", "data"], cwd=CHECKOUT, check=True
    )
    tasks = round_forecast.load_tasks("data")
    if origin and origin not in tasks:
        raise SystemExit(f"--origin must be one of {', '.join(tasks)}")
    return origin or max(tasks)


def mirror(round_date: str, where: Path) -> None:
    """Copy the round's checkpoint release to `where`, checked.

    A job has no internet, so it reads this copy (`run`). A round with no
    release, or one not of Chronos-3, fails here, before a GPU is asked for.
    """
    from nowcastfoundation import forecaster

    checkpoint = forecaster.round_checkpoint(round_date)
    adapter = forecaster.finetuned_adapter(checkpoint)
    tag = forecaster.hub_release_tag(round_date)
    sums = forecaster._get(
        f"{forecaster.FINETUNED_URL}/{tag}/{forecaster.SUMS_FILE}"
    )
    shutil.rmtree(where, ignore_errors=True)
    shutil.copytree(adapter, where)
    (where / forecaster.SUMS_FILE).write_bytes(sums)


def fetch_model() -> None:
    """Download Chronos-3 base at its pinned revision, if not kept."""
    from huggingface_hub import snapshot_download

    from nowcastfoundation.backends import chronos3

    snapshot_download(
        chronos3.MODELS[chronos3.SIZE],
        revision=chronos3.REVISIONS[chronos3.SIZE],
    )


def make(o: argparse.Namespace) -> int:
    """Make the round's forecast where the runs live."""
    from nowcastfoundation.forecaster import hub_release_tag

    tag = hub_release_tag(o.round)
    cfg = localconfig.read()
    if there := hpc.where(cfg):
        host, path = there
        subprocess.run(
            ["git", "fetch", "-q", "origin"], cwd=CHECKOUT, check=True
        )
        commit, _ = hpc.pushed_commit(o.ref)
        command = remote_command(path, commit, o.round, o.origin, o.dry_run)
        return subprocess.run(
            ["ssh", host, f"bash -lc {shlex.quote(command)}"]
        ).returncode
    slurm = hpc.slurm(cfg)
    os.environ["BDBV_OUTPUT_SOURCE"] = "release"
    # Before huggingface_hub is imported, which reads it once.
    os.environ["HF_HOME"] = str(machine.hf_home(cfg))
    where = folder(cfg["ROOT"], tag)
    where.mkdir(parents=True, exist_ok=True)
    origin = newest_origin(o.origin)
    mirror(o.round, where / "release" / tag)
    fetch_model()
    env = {
        **os.environ,
        **hpc.OFFLINE,
        "DEVICE": "cuda" if slurm else machine.device(cfg),
        # The stored fit's commit, as a node may have no git.
        "GITHUB_SHA": hpc._git("rev-parse", "HEAD"),
    }
    line = (
        sbatch_command(cfg, tag, o.round, origin)
        if slurm
        else run_command(o.round, origin)
    )
    print(f"Forecast of {tag} at {origin}, into {where / 'store'}")
    if o.dry_run:
        print(f"dry run: would run {shlex.join(line)}")
        return 0
    return subprocess.run(line, cwd=CHECKOUT, env=env).returncode


def run(o: argparse.Namespace) -> int:
    """Forecast with the copied release; return the fit's exit code."""
    from bdbvhub import cli
    from bdbvhub.store.store import ROUND_ENV
    from nowcastfoundation import forecaster
    from nowcastfoundation.backends import chronos3

    tag = forecaster.hub_release_tag(o.round)
    where = folder(localconfig.read()["ROOT"], tag)
    os.environ[ROUND_ENV] = f"{o.origin}={tag}"
    os.environ[chronos3.SIZE_ENV] = chronos3.SIZE
    forecaster.FINETUNED_URL = (where / "release").resolve().as_uri()  # type: ignore[misc]
    return int(
        cli.main(
            [
                "fit-store", "fit", "--model", "foundation",
                "--origin", o.origin, "--store", str(where / "store"),
            ]
        )
        or 0
    )  # fmt: skip


def upload(o: argparse.Namespace) -> int:
    """Add the round's forecast to its release, if it is the one asked for."""
    from bdbvhub.store import round_forecast, store
    from nowcastfoundation.forecaster import hub_release_tag
    from nowcastutils import endpoints

    tag = hub_release_tag(o.round)
    cfg = localconfig.read()
    made = folder(cfg["ROOT"], tag) / "store"
    if there := hpc.where(cfg):
        host, path = there
        remote = folder(hpc.remote_value(host, path, "ROOT"), tag) / "store"
        made.mkdir(parents=True, exist_ok=True)
        subprocess.run(hpc.rsync_folder(host, str(remote), made), check=True)
    try:
        endpoints.gh_assets(subprocess.run, round_forecast.REPO, tag)
    except FileNotFoundError as err:
        raise SystemExit(
            f"{err}: task workflow:release-hub-checkpoint"
        ) from err
    origin = newest_origin(o.origin)
    pin = f"{origin}={tag}"
    key = round_forecast.current_key(pin, round_forecast.load_tasks("data"))
    path = store.store_path(made, round_forecast.MODEL, origin, key)
    if not path.is_file():
        found = [p.name for p in sorted(path.parent.glob("*.json.gz"))]
        raise SystemExit(
            f"no forecast at {origin} and key {key} under {made} (there: "
            f"{', '.join(found) or 'none'}). The job has not finished, or "
            "the code, data or checkpoint has changed since it ran"
        )
    if why := round_forecast.problem(path, pin, key):
        raise SystemExit(f"{path} is not uploaded: {why}")
    with tempfile.TemporaryDirectory() as tmp:
        asset = Path(tmp) / round_forecast.asset_name(origin, key)
        shutil.copyfile(path, asset)
        try:
            endpoints.release(
                tag, [asset], repo=round_forecast.REPO, force=o.force,
                dry_run=o.dry_run,
            )  # fmt: skip
        except endpoints.ReleaseExistsError:
            return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one step."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("make", "run", "upload"))
    parser.add_argument("--round", required=True, help="reference date")
    parser.add_argument("--origin", default="", help="default: the newest")
    parser.add_argument("--ref", default="origin/main")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    o = parser.parse_args(argv)
    os.chdir(CHECKOUT)
    return {"make": make, "run": run, "upload": upload}[o.step](o)


if __name__ == "__main__":
    raise SystemExit(main())
