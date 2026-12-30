"""Check this machine can run the workflow, before anything is submitted.

`task workflow:doctor` runs it where the workflow starts (a cluster's
login node). Each check says in plain words what it found and, for a
problem, the fix. It exits 1 if any check fails, so nothing starts that
would fail late on a node:

- the local config (config/local.env) reads, and on a cluster, whose
  login node has no GPU to find, sets the device and the card the
  real-data blocks are cut for (GPU_CARD_MB);
- ROOT can be written;
- git runs here and the simulator is committed (flowlib.codestate);
- the uv environment matches uv.lock;
- Chronos-3 is in the Hugging Face cache every job reads
  (`machine.hf_home`), and a cluster's shell runs jobs offline;
- the hub's data is under ROOT, or GitHub answers here over git;
- on Slurm: the partitions file reads, a partition takes the GPU jobs and
  Slurm lists it with GPUs, each job's runtime and memory fit, and the
  run's jobs and share keep under your Slurm limits;
- no GitHub token sits where jobs or other users can read it;
- the dashboards' state can be written and their port is free here.

The checks that read YAML or the Slurm plugin run in the project's
environment (`--env`), so the rest run with any python3.

    python3 workflow/flowlib/doctor.py
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).parents[1]))

from flowlib import codestate, hubdata, localconfig, machine, memory

OK, WARN, FAIL = "ok", "warn", "FAIL"
CHECKOUT = Path(__file__).parents[2]


def _profile_path(cfg: Mapping[str, str]) -> Path:
    """Return the config of the profile a run uses (`compute.args`).

    `SNAKEMAKE_PROFILE` if set, else `workflow/profiles/<COMPUTE>`.
    """
    profile = cfg.get("SNAKEMAKE_PROFILE") or (
        f"workflow/profiles/{cfg.get('COMPUTE') or 'single'}"
    )
    return CHECKOUT / profile / "config.yaml"


PROFILE = _profile_path({"COMPUTE": "slurm"})

GPU_RULES = frozenset({"train_segment", "train_run", "train_real"})
"""The trainers, which a GPU partition must take: `compute.GPU_RULES`
(tested), kept here so the doctor runs with the standard library."""
CONFIG = CHECKOUT / "workflow" / "config.yaml"
SIZE = "base"
"""The Chronos-3 size a machine fine-tunes unless MODEL_SIZE says
(`finetune.size`)."""
LOOPBACK = ("127.0.0.1", "localhost", "::1")


@dataclass(frozen=True)
class Check:
    """One check's result: its name, status, what it found and the fix."""

    name: str
    status: str
    detail: str
    fix: str = ""


def _slurm(cfg: Mapping[str, str]) -> bool:
    return (cfg.get("COMPUTE") or "single") == "slurm"


def free_port() -> int:
    """Return a TCP port free on this machine now."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def check_local_config(path: Path, environ: Mapping[str, str]) -> Check:
    """Check the local config exists and sets nothing unknown."""
    name = "local config"
    if not path.is_file():
        return Check(
            name,
            WARN,
            f"no {path}: every setting is its default (COMPUTE=single)",
            "cp config/local.env.example config/local.env, then edit it",
        )
    try:
        localconfig.check(path, environ)
        cfg = localconfig.read(path, environ)
    except ValueError as err:
        return Check(name, FAIL, str(err), "fix or remove the line it names")
    compute = cfg.get("COMPUTE") or "single"
    profile = CHECKOUT / "workflow" / "profiles" / compute
    if compute not in ("single", "ssh") and not profile.is_dir():
        return Check(
            name,
            FAIL,
            f"COMPUTE={compute} names no profile (workflow/profiles/)",
            "set COMPUTE to single, ssh or slurm",
        )
    return Check(name, OK, f"{path} (COMPUTE={compute})")


def check_root(cfg: Mapping[str, str]) -> Check:
    """Check ROOT exists, or can be made, and can be written."""
    root = Path(cfg["ROOT"]).expanduser()
    probe = root
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if os.access(probe, os.W_OK):
        return Check("ROOT", OK, f"{root} can be written")
    return Check(
        "ROOT",
        FAIL,
        f"{root} cannot be written ({probe} is not writable)",
        "set ROOT in config/local.env to a folder you own on the shared "
        "filesystem",
    )


def check_device(cfg: Mapping[str, str]) -> Check:
    """Check a cluster run names its training device."""
    device = cfg.get("DEVICE") or "auto"
    if _slurm(cfg) and device == "auto":
        return Check(
            "device",
            FAIL,
            "DEVICE=auto: the login node has no GPU, so the trainer would "
            "plan for the CPU",
            "set DEVICE=cuda (and FORECAST_DEVICE) in config/local.env",
        )
    return Check("device", OK, f"DEVICE={device}")


def check_gpu_card(cfg: Mapping[str, str]) -> Check:
    """Check a cluster run names the card the real-data blocks are cut for.

    They are cut on a CPU node, with no card to read (`machine.gpu_card_mb`):
    unset, they are cut with no limit, and `train_real` refuses them on the
    GPU node only once every run before it has trained.
    """
    card = cfg.get("GPU_CARD_MB") or ""
    if _slurm(cfg) and not card:
        return Check(
            "GPU card",
            FAIL,
            "GPU_CARD_MB is unset: the real-data blocks are cut on a CPU "
            "node, with no limit, and train_real refuses them days in",
            "set GPU_CARD_MB to one trainer card's memory in "
            "config/local.env (46068 on an A40, 40960 on an A100 40 GB)",
        )
    return Check("GPU card", OK, f"GPU_CARD_MB={card or 'the card here'}")


def check_code(
    checkout: Path | str,
    grid: str,
    engine: Iterable[str] = codestate.ENGINE,
) -> Check:
    """Check git runs here and the simulator and its grid are committed."""
    state = codestate.of(checkout, grid, engine=engine)
    if state is None:
        return Check(
            "code",
            FAIL,
            "git does not run here, or this is not a git checkout; the run "
            "checks the code here once and the nodes need no git",
            "start the workflow on a machine with git, from the clone",
        )
    if not state.sim:
        return Check(
            "code",
            FAIL,
            f"the simulator or its grid ({grid}) differs from HEAD, so every "
            "simulation batch would refuse to run",
            "commit the change, or `git checkout -- <file>` to drop it",
        )
    clean = "" if state.clean else "; other uncommitted changes"
    return Check("code", OK, f"at {state.commit[:12]}{clean}")


def check_uv(run: Callable[..., Any] = subprocess.run) -> Check:
    """Check the project's environment matches uv.lock."""
    try:
        got = run(
            ["uv", "sync", "--all-groups", "--locked", "--check"],
            cwd=CHECKOUT,
            capture_output=True,
            text=True,
        )
    except OSError:
        return Check(
            "uv environment",
            FAIL,
            "uv is not on PATH",
            "install uv (https://docs.astral.sh/uv/) on the shared filesystem",
        )
    if got.returncode:
        return Check(
            "uv environment",
            FAIL,
            "the environment differs from uv.lock: "
            + (got.stderr.strip().splitlines() or ["out of date"])[-1],
            "uv sync --all-groups (on the login node, with internet)",
        )
    return Check("uv environment", OK, "matches uv.lock, every group")


def chronos_model(cfg: Mapping[str, str]) -> str:
    """Return the Chronos-3 checkpoint this machine fine-tunes.

    Of its `MODEL_SIZE`, else `SIZE`.
    """
    return f"amazon/chronos-3-{cfg.get('MODEL_SIZE') or SIZE}"


def chronos_dir(cfg: Mapping[str, str], checkout: Path | str) -> Path:
    """Return the folder Chronos-3 is cached in (`machine.hf_home`)."""
    home = Path(machine.hf_home(cfg)).expanduser()
    if not home.is_absolute():
        home = Path(checkout) / home
    model = chronos_model(cfg)
    return home / "hub" / ("models--" + model.replace("/", "--"))


def check_chronos(cfg: Mapping[str, str], checkout: Path | str) -> Check:
    """Check Chronos-3's weights are in the cache every job reads."""
    where = chronos_dir(cfg, checkout)
    snaps = sorted(where.glob("snapshots/*"))
    whole = [
        s
        for s in snaps
        if (s / "config.json").exists() and list(s.glob("*.safetensors"))
    ]
    if whole:
        return Check("Chronos-3", OK, f"cached in {whole[-1]}")
    home = machine.hf_home(cfg)
    return Check(
        "Chronos-3",
        FAIL,
        f"not in {where} (HF_HOME={home}); jobs run offline and would fail "
        "to load it",
        f"HF_HOME={home} uv run --group chronos python -c "
        '"from huggingface_hub import snapshot_download; '
        f"snapshot_download('{chronos_model(cfg)}')\"  "
        "(where there is internet)",
    )


def check_offline_env(
    cfg: Mapping[str, str], environ: Mapping[str, str]
) -> Check:
    """Check a cluster's shell runs jobs offline and without syncing."""
    if not _slurm(cfg):
        return Check("job environment", OK, "this machine runs the jobs")
    missing = [
        k for k in ("UV_NO_SYNC", "HF_HUB_OFFLINE") if not environ.get(k)
    ]
    if missing:
        return Check(
            "job environment",
            WARN,
            f"{' and '.join(missing)} not set in this shell; jobs inherit it",
            "export UV_NO_SYNC=1 HF_HUB_OFFLINE=1 (and UV_OFFLINE=1 if the "
            "nodes have no internet) before starting the workflow",
        )
    return Check("job environment", OK, "UV_NO_SYNC and HF_HUB_OFFLINE set")


def check_hub_data(
    cfg: Mapping[str, str], reach: Callable[[], str | None] | None = None
) -> Check:
    """Check the hub's data is under ROOT, or GitHub answers here over git.

    The fetch reads no GitHub API (`flowlib.hubdata`), so it needs no
    token and is not held by the API's hourly limit.
    """
    target = Path(cfg["ROOT"]).expanduser() / "hub" / "data" / "target.csv"
    if target.is_file():
        return Check("hub data", OK, f"{target}")
    problem = (reach or hubdata.reachable)()
    if problem is not None:
        return Check(
            "hub data",
            FAIL,
            f"not under ROOT, and GitHub does not answer here over git "
            f"({problem})",
            "run the workflow once where there is internet, or copy "
            "<ROOT>/hub from a machine that has it",
        )
    return Check(
        "hub data",
        OK,
        "fetched here at the start, over git and GitHub's raw files (no "
        "API reads, no token needed)",
    )


def _limit(limits: Mapping[str, Any], key: str) -> float:
    value = limits.get(key)
    return float("inf") if value in (None, "") else float(value)


def check_partitions(
    cfg: Mapping[str, str],
    partitions: Mapping[str, Mapping[str, Any]] | str | None,
    profile: Mapping[str, Mapping[str, str]],
    sinfo: str | None,
) -> list[Check]:
    """Check the site's partitions take every job, the GPU ones on GPUs.

    `partitions` is the partitions file as the Slurm plugin reads it (or
    its error), `profile` the slurm profile's `set-resources` by rule and
    `sinfo` the output of `sinfo -h -o "%P %G"` (None without Slurm).
    """
    if not _slurm(cfg):
        return []
    name = "partitions"
    path = cfg.get("SLURM_PARTITIONS") or ""
    if not path:
        return [
            Check(
                name,
                WARN,
                "SLURM_PARTITIONS unset: every job goes to sinfo's default "
                "partition, GPU jobs too",
                "copy workflow/profiles/slurm/partitions.example.yaml, set "
                "the cluster's partitions and point SLURM_PARTITIONS at it",
            )
        ]
    if isinstance(partitions, str) or partitions is None:
        return [
            Check(
                name,
                FAIL,
                f"{path} does not read: {partitions or 'missing'}",
                "fix the file as partitions.example.yaml shows",
            )
        ]
    out = [Check(name, OK, f"{path}: {', '.join(partitions)}")]
    gpu = {n: p for n, p in partitions.items() if _limit(p, "max_gpu") >= 1}
    cuda = "cuda" in (cfg.get("DEVICE"), cfg.get("FORECAST_DEVICE"))
    if cuda and not gpu:
        out.append(
            Check(
                "GPU partition",
                FAIL,
                f"no partition in {path} has max_gpu, so the trainer cannot "
                "be placed",
                "add max_gpu: <GPUs per node> to the GPU partition",
            )
        )
    if gpu and sinfo is not None:
        listed = {}
        for line in sinfo.splitlines():
            part, _, gres = line.strip().partition(" ")
            listed[part.rstrip("*")] = gres
        for part in gpu:
            if part not in listed:
                out.append(
                    Check(
                        "GPU partition",
                        FAIL,
                        f"{part} is not a partition Slurm lists here "
                        f"({', '.join(listed) or 'none'})",
                        f"rename {part} in {path} to the cluster's name",
                    )
                )
            elif "gpu" not in listed[part]:
                out.append(
                    Check(
                        "GPU partition",
                        WARN,
                        f"Slurm lists {part} with no GPUs ({listed[part]})",
                        "check the GPU partition's name with sinfo -o '%P %G'",
                    )
                )
            else:
                out.append(
                    Check("GPU partition", OK, f"{part}: {listed[part]}")
                )
    for rule, need in sorted(profile.items()):
        pool = gpu if rule in GPU_RULES else partitions
        runtime = float(need.get("runtime") or 0)
        mem = float(need.get("mem_mb") or 0)
        fits = [
            n
            for n, p in pool.items()
            if runtime <= _limit(p, "max_runtime")
            and mem <= _limit(p, "max_mem_mb")
        ]
        if pool and not fits:
            out.append(
                Check(
                    f"{rule} size",
                    FAIL,
                    f"{rule} asks {int(runtime)} min and {int(mem)} MB, more "
                    "than any partition for it allows",
                    "raise the partition's limits, or set smaller ones in "
                    "a copy of the slurm profile (SNAKEMAKE_PROFILE)",
                )
            )
    return out


def profile_jobs(profile: Path = PROFILE) -> int:
    """Return the slurm profile's `jobs`: the most held in flight."""
    for line in profile.read_text().splitlines():
        if line.startswith("jobs:"):
            return int(line.split(":", 1)[1].split("#")[0])
    raise ValueError(f"{profile} sets no jobs")


def _tres(text: str) -> dict[str, int]:
    """Return the cores and GPUs of a TRES list (`cpu=64,gres/gpu=2`)."""
    out = {}
    for item in text.split(","):
        key, _, value = item.partition("=")
        name = {"cpu": "cpu", "gres/gpu": "gpu"}.get(key)
        if name and value.isdigit():
            out[name] = int(value)
    return out


def _least(found: dict[str, int], key: str, value: str) -> None:
    if value.strip().isdigit():
        n = int(value)
        found[key] = min(found.get(key, n), n)


def slurm_limits(
    user: str | None = None,
    account: str | None = None,
    run: Callable[..., Any] = subprocess.run,
) -> dict[str, int] | None:
    """Return the user's Slurm limits, or None where they cannot be read.

    From the user's associations (`sacctmgr show assoc`, the run's
    account's only if `account` is given) and their QOS: the least
    `MaxJobs` (running at once), `MaxSubmit` (queued and running), and
    the cores and GPUs (`cpu`, `gpu`) the association's `GrpTRES` allows.
    """
    user = user or os.environ.get("USER") or ""
    try:
        got = run(
            [
                "sacctmgr", "show", "assoc", f"user={user}",
                "format=Account,User,MaxJobs,MaxSubmit,GrpTRES,QOS",
                "-P", "-n",
            ],
            capture_output=True, text=True, timeout=30,
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return None
    if got.returncode or not got.stdout.strip():
        return None
    found: dict[str, int] = {}
    qos: set[str] = set()
    for line in got.stdout.splitlines():
        fields = line.split("|")
        if len(fields) < 6 or (account and fields[0] != account):
            continue
        _least(found, "MaxJobs", fields[2])
        _least(found, "MaxSubmit", fields[3])
        for key, n in _tres(fields[4]).items():
            found[key] = min(found.get(key, n), n)
        qos |= {q for q in fields[5].split(",") if q}
    if qos:
        try:
            got = run(
                [
                    "sacctmgr", "show", "qos", ",".join(sorted(qos)),
                    "format=Name,MaxJobsPU,MaxSubmitPU,MaxTRESPU",
                    "-P", "-n",
                ],
                capture_output=True, text=True, timeout=30,
            )  # fmt: skip
        except (OSError, subprocess.TimeoutExpired):
            got = None
        for line in (
            got.stdout if got and not got.returncode else ""
        ).splitlines():
            fields = line.split("|")
            if len(fields) < 3:
                continue
            _least(found, "MaxJobs", fields[1])
            _least(found, "MaxSubmit", fields[2])
            if len(fields) > 3:
                for key, n in _tres(fields[3]).items():
                    found[key] = min(found.get(key, n), n)
    return found


def check_simulations(cfg: Mapping[str, str]) -> Check:
    """Report the shape of a Slurm run's simulations and their memory."""
    from flowlib import compute, memory

    name = "simulations"
    try:
        cores = compute.slurm_sim_cores(cfg)
    except ValueError as e:
        return Check(name, FAIL, str(e), f"SLURM_SIM_CORES={compute.SIM_CORES}")
    jobs = compute.sim_jobs(cfg)
    per_job = compute.CHUNK_CORES * memory.cluster_mb("simulate_batch")
    return Check(
        name,
        OK,
        f"{jobs} jobs at once of {compute.CHUNK_SEEDS} batches on "
        f"{compute.CHUNK_CORES} cores ({cores} cores), {per_job // 1024} GB "
        f"a job, {jobs * per_job // 1024} GB in all",
    )


def check_job_limits(
    cfg: Mapping[str, str], jobs: int, limits: Mapping[str, int] | None
) -> Check:
    """Check the run's jobs and share keep under the user's Slurm limits.

    `jobs` is the most the run holds in flight (`SLURM_JOBS`, else the
    profile's). The controller is a Slurm job of its own, so it counts
    against a submit limit beside them.
    """
    from flowlib import compute

    name = "job limits"
    if limits is None:
        return Check(
            name,
            OK,
            f"{jobs} jobs at once; your limits could not be read here "
            "(sacctmgr show assoc), so check them with the site",
        )
    problems, fixes = [], []
    submit = limits.get("MaxSubmit")
    running = limits.get("MaxJobs")
    if submit is not None and jobs + 1 > submit:
        problems.append(
            f"{jobs} jobs and the controller job are more than the "
            f"{submit} you may have queued or running (MaxSubmit)"
        )
        fixes.append(f"SLURM_JOBS={max(1, submit - 1)}")
    if running is not None and jobs > running and submit is None:
        problems.append(
            f"{jobs} jobs are more than the {running} you may run at once "
            "(MaxJobs); the rest wait in the queue"
        )
        fixes.append(f"SLURM_JOBS={running}")
    cores, gpus = compute.share(cfg)
    if limits.get("cpu") is not None and cores > limits["cpu"]:
        problems.append(
            f"the run's share holds {cores} cores, more than the "
            f"{limits['cpu']} your group may use (GrpTRES)"
        )
        fixes.append(f"MAX_CORES={limits['cpu']}")
    if limits.get("gpu") is not None and gpus > limits["gpu"]:
        problems.append(
            f"the run's share holds {gpus} GPUs, more than the "
            f"{limits['gpu']} your group may use (GrpTRES)"
        )
        fixes.append(f"MAX_GPUS={limits['gpu']}")
    shown = ", ".join(f"{k} {v}" for k, v in sorted(limits.items()))
    if problems:
        return Check(
            name,
            WARN,
            "; ".join(problems) + f" (your limits: {shown or 'none'})",
            f"set {' and '.join(fixes)} in config/local.env",
        )
    return Check(
        name,
        OK,
        f"{jobs} jobs at once, within your limits ({shown or 'none set'})",
    )


TOKENS = ("GH_TOKEN", "GITHUB_TOKEN")
"""The variables a GitHub token is read from."""

TOKEN_FIX = (
    "no token is needed (the hub is public; one only lifts GitHub's 60 "
    "reads an hour). If you want one: a fine-grained token of your own, "
    "read-only, public repositories only, expiring in 30 to 90 days, "
    "stored with `gh auth login --with-token` on the login node; never in "
    "config/local.env, a job script, the profile or the jobs' environment"
)


def check_tokens(
    cfg: Mapping[str, str],
    local: Path,
    environ: Mapping[str, str],
    home: Path | str | None = None,
) -> Check:
    """Check no GitHub token is where jobs or other users can read it.

    On Slurm every job inherits the shell's environment, so a token set
    there sits in each job's environment on the nodes; one in the local
    config is read by every job too. A gh login is kept in
    `hosts.yml` in its folder under the home folder, which only its
    owner should read.
    """
    found = []
    if _slurm(cfg):
        found += [f"{k} in this shell" for k in TOKENS if environ.get(k)]
    if local.is_file():
        keys = {k for k, _ in localconfig.lines_of(local.read_text())}
        found += [f"{k} in {local.name}" for k in TOKENS if k in keys]
    if found:
        return Check(
            "GitHub token",
            WARN,
            f"{', '.join(found)}: every job would carry it",
            f"unset it (and drop it from {local.name}); {TOKEN_FIX}",
        )
    hosts = Path(home or Path.home()) / ".config" / "gh" / "hosts.yml"
    if hosts.is_file() and hosts.stat().st_mode & 0o077:
        return Check(
            "GitHub token",
            WARN,
            f"{hosts} (your gh login) can be read by other users",
            f"chmod 600 {hosts}; chmod go-rwx ~ {hosts.parent.parent} "
            f"{hosts.parent}",
        )
    return Check("GitHub token", OK, "none where jobs or others can read it")


def check_dashboard(cfg: Mapping[str, str]) -> list[Check]:
    """Check the dashboards' state can be written and their port is free."""
    root = Path(cfg.get("DASHBOARD_ROOT") or cfg["ROOT"]).expanduser()
    state = root / "dashboard"
    probe = state
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    out = [
        Check("dashboard state", OK, f"{state} can be written")
        if os.access(probe, os.W_OK | os.R_OK)
        else Check(
            "dashboard state",
            FAIL,
            f"{state} cannot be written",
            "set DASHBOARD_ROOT (or ROOT) to a folder you own",
        )
    ]
    # Every run writes the dashboards as files; `task workflow:dashboard`
    # serves them, here or from a machine whose CLUSTER names this one.
    snap = root / "reports" / "dashboard-snapshot" / "index.html"
    seen = "written" if snap.is_file() else "not written yet"
    out.append(
        Check(
            "dashboard snapshot",
            OK,
            f"{snap.parent} {seen}; view it with task workflow:dashboard",
        )
    )
    if _slurm(cfg):
        # Served from another machine, not the login node.
        return out
    host = cfg.get("DASHBOARD_HOST") or "127.0.0.1"
    if host not in LOOPBACK:
        out.append(
            Check(
                "dashboard host",
                WARN,
                f"DASHBOARD_HOST={host} serves it beyond this machine",
                "set DASHBOARD_HOST=127.0.0.1 and reach it through an SSH "
                "tunnel (workflow/README.md)",
            )
        )
    port = int(cfg.get("DASHBOARD_PORT") or 0)
    try:
        with socket.socket() as s:
            s.bind(("127.0.0.1", port))
    except OSError:
        out.append(
            Check(
                "dashboard port",
                WARN,
                f"port {port} is taken here (another user's, or a dashboard "
                "already serving)",
                f"set DASHBOARD_PORT={free_port()} in config/local.env",
            )
        )
    else:
        out.append(Check("dashboard port", OK, f"{port} is free"))
    return out


def grid_file(config: Path = CONFIG) -> str:
    """Return the grid the workflow simulates (`simulate.grid_file`)."""
    section = ""
    for line in config.read_text().splitlines():
        if line and not line.startswith((" ", "#")):
            section = line.split(":")[0]
        elif section == "simulate" and line.strip().startswith("grid_file:"):
            return line.split(":", 1)[1].split("#")[0].strip()
    raise ValueError(f"{config} names no simulate.grid_file")


def cluster_requests(
    profile: Mapping[str, Any],
) -> dict[str, dict[str, str]]:
    """Return each rule's runtime and memory requests on the cluster.

    The slurm profile's `set-resources` by rule, with each measured or
    estimated rule's memory (`memory.cluster_mb`, at its `set-threads`)
    where the profile sets none: what its jobs ask for at least.
    """
    out: dict[str, dict[str, str]] = {}
    for line in profile.get("set-resources", []):
        rule, value = line.split(":", 1)
        key, got = value.split("=", 1)
        out.setdefault(rule, {})[key] = got
    threads = dict(t.split("=", 1) for t in profile.get("set-threads", []))
    for rule in memory.cluster_rules():
        need = memory.cluster_mb(rule, int(threads.get(rule, 1)))
        out.setdefault(rule, {}).setdefault("mem_mb", str(need))
    return out


def env_facts(cfg: Mapping[str, str]) -> dict[str, Any]:
    """Return what needs the project's environment (YAML, the plugin).

    The partitions file as the Slurm plugin reads it (or its error) and
    the slurm profile's `set-resources` by rule.
    """
    import yaml

    facts: dict[str, Any] = {"partitions": None}
    profile = yaml.safe_load(PROFILE.read_text())
    facts["grouped"] = [g.split("=")[0] for g in profile.get("groups", [])]
    # One GPU job a checkpoint holds its scoring shards together.
    from flowlib import compute

    if compute.grouped_gpu(cfg):
        facts["grouped"] += sorted(compute.SCORE_SHARD_RULES)
    facts["profile"] = cluster_requests(profile)
    path = cfg.get("SLURM_PARTITIONS") or ""
    if path:
        try:
            from snakemake_executor_plugin_slurm.partitions import (
                read_partition_file,
            )

            facts["partitions"] = {
                p.name: {
                    "max_runtime": p.limits.max_runtime,
                    "max_mem_mb": p.limits.max_mem_mb,
                    "max_gpu": p.limits.max_gpu,
                }
                for p in read_partition_file(Path(path))
            }
        except Exception as err:  # the plugin's own message is the detail
            facts["partitions"] = f"{type(err).__name__}: {err}"
    return facts


def _env_facts_from_uv() -> dict[str, Any] | str:
    """Return `env_facts` read in the project's environment, or its error."""
    got = subprocess.run(
        ["uv", "run", "--no-sync", "python", __file__, "--env"],
        cwd=CHECKOUT,
        capture_output=True,
        text=True,
    )
    if got.returncode:
        return (got.stderr.strip().splitlines() or ["failed"])[-1]
    return json.loads(got.stdout)


def _sinfo() -> str | None:
    if not shutil.which("sinfo"):
        return None
    got = subprocess.run(
        ["sinfo", "-h", "-o", "%P %G"], capture_output=True, text=True
    )
    return got.stdout if got.returncode == 0 else None


def check_disk(
    cfg: Mapping[str, str],
    usage: Callable[[Any], Any] = shutil.disk_usage,
    home: Path | str | None = None,
) -> Check:
    """Check the home folder and ROOT are not nearly full.

    Under a tenth free, or under 20 GB, of either warns: a quota hit mid
    run fails jobs late.
    """
    tight = []
    for where in dict.fromkeys(
        [str(Path(home or Path.home())), str(Path(cfg["ROOT"]).expanduser())]
    ):
        probe = Path(where)
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        total, _used, free = usage(probe)
        if free < 0.1 * total or free < 20 * 2**30:
            tight.append(f"{where} ({free / 2**30:.0f} GB free)")
    if tight:
        return Check(
            "disk",
            WARN,
            "nearly full: " + ", ".join(tight),
            "put ROOT, HF_HOME and UV_CACHE_DIR on the project or scratch "
            "filesystem, and remove what can be remade "
            "(task workflow:hpc-clean)",
        )
    return Check("disk", OK, "home and ROOT have room")


def check_root_use(cfg: Mapping[str, str]) -> Check:
    """Report how much ROOT holds (`du`, given a minute at most)."""
    root = Path(cfg["ROOT"]).expanduser()
    if not root.exists():
        return Check("ROOT use", OK, "nothing yet")
    try:
        got = subprocess.run(
            ["du", "-sh", str(root)], capture_output=True, text=True, timeout=60
        )
        size = got.stdout.split()[0] if got.stdout else "unknown"
    except (OSError, subprocess.TimeoutExpired):
        size = "over a minute to count"
    return Check(
        "ROOT use",
        OK,
        f"{root} holds {size}; copy results back and clean when a run is "
        "done (task workflow:results, task workflow:hpc-clean)",
    )


def footprint(dry_run: str) -> dict[str, Any]:
    """Return a dry run's planned cluster jobs and what they ask for.

    Each `rule` or `checkpoint` block is a Slurm job (a `localrule` runs
    where the controller is): its threads times its runtime limit gives
    core-hours, its `gpu` times the limit GPU-hours, both upper bounds,
    the largest `disk_mb` the most one job may write and the largest
    `mem_mb` the most memory one job asks for.
    """
    out = {"jobs": 0, "local": 0, "core_hours": 0.0, "gpu_hours": 0.0}
    out["disk_mb"] = 0
    out["mem_mb"] = 0
    for block in dry_run.split("\n\n"):
        head = block.strip().split("\n", 1)[0]
        if head.startswith("localrule "):
            out["local"] += 1
            continue
        if not head.startswith(("rule ", "checkpoint ")):
            continue
        threads = int(_field(block, "threads") or 1)
        res = dict(
            kv.split("=", 1)
            for kv in (_field(block, "resources") or "").split(", ")
            if "=" in kv
        )
        hours = float(res.get("runtime", 60)) / 60
        out["jobs"] += 1
        out["core_hours"] += threads * hours
        out["gpu_hours"] += float(res.get("gpu", 0)) * hours
        disk = res.get("disk_mb", "0")
        out["disk_mb"] = max(out["disk_mb"], int(disk) if disk.isdigit() else 0)
        mem = res.get("mem_mb", "0")
        out["mem_mb"] = max(out["mem_mb"], int(mem) if mem.isdigit() else 0)
    return out


def _field(block: str, name: str) -> str:
    for line in block.splitlines():
        key, sep, value = line.strip().partition(": ")
        if sep and key == name:
            return value
    return ""


def footprint_check(
    found: Mapping[str, Any], cfg: Mapping[str, str] | None = None
) -> Check:
    """Report the planned footprint and the run's share of the cluster."""
    from flowlib import compute

    cfg = cfg or {}
    cores, gpus = compute.share(cfg)
    name = cfg.get("HPC_SHARE") or compute.SHARE
    wall = max(found["core_hours"] / cores, found["gpu_hours"] / max(gpus, 1))
    return Check(
        "planned footprint",
        OK,
        f"{found['jobs']} jobs ({found['local']} local steps on the "
        f"controller), at most {found['core_hours']:.0f} core-hours and "
        f"{found['gpu_hours']:.0f} GPU-hours (runtime limits, so upper "
        f"bounds), at most {found['disk_mb'] / 1024:.1f} GB written and "
        f"{found.get('mem_mb', 0) / 1024:.1f} GB of memory asked by one "
        f"job. Share of the cluster ({name}): at most {cores} cores and "
        f"{gpus} GPU(s) at once, so at least {wall:.0f} hours of "
        "wall time (HPC_SHARE=normal: one node's cores and one GPU)",
    )


def profile_threads(profile: Path = PROFILE) -> int:
    """Return the largest of a profile's `set-threads` (1 if none).

    Read line by line, as `profile_jobs` is, so the doctor needs no YAML
    parser outside the project's environment: the block list the shipped
    profiles use, one `- rule=threads` a line.
    """
    found = [1]
    inside = False
    for line in profile.read_text().splitlines():
        if line and not line.startswith((" ", "#")):
            inside = line.split(":")[0] == "set-threads"
        elif inside and line.strip().startswith("- "):
            value = line.strip()[2:].split("#")[0].strip()
            threads = value.partition("=")[2].strip()
            if threads.isdigit():
                found.append(int(threads))
    return max(found)


def plan(cfg: Mapping[str, str], target: str) -> Check:
    """Dry-run `target` with this machine's profile; report its footprint."""
    from flowlib import compute

    # A cluster run is not capped by this machine's cores, so plan its
    # jobs at the profile's threads (and the memory those ask).
    cores = (
        ["--cores", str(profile_threads(_profile_path(cfg)))]
        if (cfg.get("COMPUTE") or "single") not in compute.MODES
        else []
    )
    got = subprocess.run(
        [
            "uv", "run", "--no-sync", "--group", "paper", "snakemake", target,
            "-s", "workflow/Snakefile", "-n", *compute.args(cfg), *cores,
        ],
        cwd=CHECKOUT, capture_output=True, text=True,
    )  # fmt: skip
    if got.returncode:
        tail = (got.stderr.strip().splitlines() or ["failed"])[-1]
        return Check(
            "planned footprint",
            FAIL,
            f"the dry run of {target} failed: {tail}",
            f"task workflow:{target} -- -n shows the whole error",
        )
    return footprint_check(footprint(got.stdout), cfg)


SHORT_S = 300
"""Seconds under which a Slurm job is too short to be its own job."""


def check_short_jobs(
    cfg: Mapping[str, str], grouped: Iterable[str] = ()
) -> Check:
    """Flag rules whose measured median runtime is under `SHORT_S`.

    From the benchmark files under ROOT (Snakemake's `benchmark:`, the
    `s` column), for rules the profile does not group.
    """
    root = Path(cfg["ROOT"]).expanduser()
    times: dict[str, list[float]] = {}
    for tsv in root.glob("**/benchmarks/*/*.tsv"):
        rows = tsv.read_text().splitlines()
        if len(rows) > 1 and rows[0].split("\t")[0] == "s":
            try:
                times.setdefault(tsv.parent.name, []).append(
                    float(rows[1].split("\t")[0])
                )
            except ValueError:
                continue
    skip = set(grouped)
    short = sorted(
        rule
        for rule, ts in times.items()
        if rule not in skip and sorted(ts)[len(ts) // 2] < SHORT_S
    )
    if short:
        return Check(
            "short jobs",
            WARN,
            f"{', '.join(short)} took under {SHORT_S // 60} minutes a job",
            "group them in a copy of the slurm profile (`groups`, "
            "`group-components`; SNAKEMAKE_PROFILE)",
        )
    return Check("short jobs", OK, "no measured rule runs under 5 minutes")


def memory_figures(total: int) -> dict[str, int]:
    """Return what the training's `auto` resolves to on a card of `total`.

    The series a step fits with every block recomputed (`fits`), the
    block limit `auto` takes (`limit`, what memory fits) and
    the series above which a step recomputes its blocks (`held`). Needs
    `nowcastfoundation`, so it runs in the uv environment.
    """
    from nowcastfoundation import memory
    from nowcastfoundation.finetune import chronos as ft

    return {
        "fits": memory.training_capacity(total),
        "limit": ft.auto_block_limit(total),
        "held": memory.held_capacity(total),
    }


def _memory_figures_from_uv(total: int) -> dict[str, int] | None:
    """Return `memory_figures` worked out in the uv environment, or None."""
    try:
        got = subprocess.run(
            ["uv", "run", "--no-sync", "python", __file__, "--memory",
             str(total)],
            cwd=CHECKOUT, capture_output=True, text=True,
        )  # fmt: skip
    except OSError:
        return None
    if got.returncode:
        return None
    return json.loads(got.stdout)


BLOCK_LIMIT_FIX = (
    "speed settings only, apart from the block limit: `auto` takes more "
    "series a block on a card with more memory, which changes the blocks "
    "trained on and the settings hash, so set BLOCK_LIMIT in "
    "config/local.env to compare or resume a run trained on another card; "
    "Slurm gives each trainer a whole GPU, so train_runs sets how many "
    "train at once"
)
"""What the GPU report's figures change, and how to hold the one that
changes the training."""


def gpu_report(
    smi: str,
    from_uv: Callable[[int], dict[str, int] | None] = _memory_figures_from_uv,
) -> Check:
    """Report a GPU and what the training's `auto` picks there.

    `smi` is `nvidia-smi --query-gpu=name,memory.total,compute_cap
    --format=csv,noheader` run there. The memory figures need
    `nowcastfoundation` (`memory_figures`): where the doctor's plain
    `python3` cannot import it, they come `from_uv`, the uv environment,
    and without that the GPU, its memory and precision are reported
    alone, with how to get the rest.
    """
    name, mem, cc = (f.strip() for f in smi.strip().splitlines()[0].split(","))
    mem_gb = float(mem.split()[0]) / 1024
    total = int(float(mem.split()[0]) * 2**20)
    precision = "bf16" if float(cc) >= 8 else "fp16"
    card = (
        f"{name}, {mem_gb:.0f} GB, compute capability {cc}: precision auto: "
        f"{precision}"
    )
    try:
        figures = memory_figures(total)
    except ImportError:
        figures = from_uv(total)
    if figures is None:
        return Check(
            "GPU",
            OK,
            f"{card}; block_limit and checkpoint_above auto not worked out "
            "(nowcastfoundation is not importable here)",
            "for them, run it in the uv environment: "
            "uv run python workflow/flowlib/doctor.py --gpu",
        )
    return Check(
        "GPU",
        OK,
        f"{card}; block_limit auto: {figures['limit']:,} series (about "
        f"{figures['fits']:,} series fit); "
        f"checkpoint_above auto: {figures['held']:,} series "
        "(nowcastfoundation.memory)",
        BLOCK_LIMIT_FIX,
    )


SMI_QUERY = [
    "nvidia-smi", "--query-gpu=name,memory.total,compute_cap",
    "--format=csv,noheader",
]  # fmt: skip
"""The `nvidia-smi` query `gpu_report` reads."""


def local_gpu(
    which: Callable[[str], str | None] = shutil.which,
    run: Callable[..., Any] = subprocess.run,
    system: str | None = None,
    arch: str | None = None,
) -> Check:
    """Report this machine's GPU (`gpu_report`), off Slurm.

    Without `nvidia-smi`, the device `auto` takes instead (an Apple GPU,
    else the CPU) and the precision the trainer takes there.
    """
    if which("nvidia-smi"):
        got = run(SMI_QUERY, capture_output=True, text=True)
        if got.returncode == 0 and got.stdout.strip():
            return gpu_report(got.stdout)
    system = system or platform.system()
    arch = arch or platform.machine()
    if system == "Darwin" and arch == "arm64":
        return Check(
            "GPU",
            OK,
            "no NVIDIA GPU; the trainer runs on this Apple GPU (mps): "
            "precision auto: fp32; block_limit auto: block_limit_no_gpu",
        )
    return Check(
        "GPU",
        OK,
        "no GPU found; the trainer runs on the cpu: precision auto: fp32; "
        "block_limit auto: block_limit_no_gpu",
        "train where there is a GPU, or set DEVICE in config/local.env",
    )


def query_gpu(cfg: Mapping[str, str], partition: str) -> Check:
    """Run `nvidia-smi` in a two-minute job on `partition` (`gpu_report`)."""
    account = cfg.get("SLURM_ACCOUNT")
    got = subprocess.run(
        [
            "srun", f"--partition={partition}", "--gpus=1",
            "--cpus-per-task=1", "--mem=1G", "--time=2",
            *([f"--account={account}"] if account else []),
            *SMI_QUERY,
        ],
        capture_output=True, text=True,
    )  # fmt: skip
    if got.returncode or not got.stdout.strip():
        return Check(
            "GPU",
            WARN,
            f"no answer from a GPU job on {partition}: {got.stderr.strip()}",
            "check the GPU partition's name and your account",
        )
    return gpu_report(got.stdout)


def checks(environ: Mapping[str, str] | None = None) -> list[Check]:
    """Return every check of this machine."""
    env = os.environ if environ is None else environ
    path = Path(env.get("LOCAL_CONFIG") or localconfig.default_path())
    first = check_local_config(path, env)
    if first.status == FAIL:
        return [first, check_tokens({}, path, env)]
    cfg = localconfig.read(path, env)
    out = [
        first,
        check_root(cfg),
        check_device(cfg),
        check_gpu_card(cfg),
        check_code(CHECKOUT, grid_file()),
        check_uv(),
        check_chronos(cfg, CHECKOUT),
        check_offline_env(cfg, env),
        check_hub_data(cfg),
        check_disk(cfg),
        check_root_use(cfg),
    ]
    if _slurm(cfg):
        if not shutil.which("sbatch"):
            out.append(
                Check(
                    "Slurm",
                    FAIL,
                    "sbatch is not on PATH here",
                    "run the workflow on the cluster's login node",
                )
            )
        facts = (
            _env_facts_from_uv()
            if out[5].status == OK
            else "the uv environment is not ready"
        )
        if isinstance(facts, str):
            out.append(Check("partitions", FAIL, facts, "see uv environment"))
        else:
            out += check_partitions(
                cfg, facts["partitions"], facts["profile"], _sinfo()
            )
            out.append(check_short_jobs(cfg, facts.get("grouped", ())))
        out.append(check_simulations(cfg))
        jobs = int(cfg.get("SLURM_JOBS") or profile_jobs())
        account = cfg.get("SLURM_ACCOUNT") or None
        out.append(check_job_limits(cfg, jobs, slurm_limits(account=account)))
    out.append(check_tokens(cfg, path, env))
    out += check_dashboard(cfg)
    return out


def report(found: Iterable[Check]) -> tuple[str, int]:
    """Return the checks as text, and 1 if any failed, else 0."""
    lines, code = [], 0
    for c in found:
        lines.append(f"{c.status:<5} {c.name}: {c.detail}")
        if c.fix and c.status != OK:
            lines.append(f"      fix: {c.fix}")
        if c.status == FAIL:
            code = 1
    lines.append(
        "Ready to start." if code == 0 else "Fix the FAIL lines, then rerun."
    )
    return "\n".join(lines), code


def main(argv: list[str] | None = None) -> int:
    """Print every check; exit 1 if any failed.

    `--plan TARGET` adds a dry run of TARGET and its footprint; `--gpu`
    reports the GPU the trainer gets and what its `auto` settings take
    there: on Slurm a GPU node's, asked in a two-minute job, elsewhere
    this machine's (`local_gpu`). `--env` prints the facts read in the
    project's environment, and `--memory BYTES` the memory figures of a
    card of BYTES (`memory_figures`), both for the doctor's plain python3.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if args == ["--env"]:
        print(json.dumps(env_facts(localconfig.read())))
        return 0
    if args[:1] == ["--memory"]:
        print(json.dumps(memory_figures(int(args[1]))))
        return 0
    found = checks()
    cfg = localconfig.read()
    if "--plan" in args and not any(c.status == FAIL for c in found):
        found.append(plan(cfg, args[args.index("--plan") + 1]))
    if "--gpu" in args and _slurm(cfg):
        parts = _env_facts_from_uv()
        gpus = (
            [
                n
                for n, p in (parts.get("partitions") or {}).items()
                if not isinstance(parts, str) and _limit(p, "max_gpu") >= 1
            ]
            if isinstance(parts, dict)
            else []
        )
        if gpus:
            found.append(query_gpu(cfg, gpus[0]))
    elif "--gpu" in args:
        found.append(local_gpu())
    text, code = report(found)
    print(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
