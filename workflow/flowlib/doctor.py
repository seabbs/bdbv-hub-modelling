"""Check this machine can run the workflow, before anything is submitted.

`task workflow:doctor` runs it where the workflow starts (a cluster's
login node). Each check says in plain words what it found and, for a
problem, the fix. It exits 1 if any check fails, so nothing starts that
would fail late on a node:

- the local config (config/local.env) reads, and sets the device on a
  cluster, whose login node has no GPU to find;
- ROOT can be written;
- git runs here and the simulator is committed (flowlib.codestate);
- the uv environment matches uv.lock;
- Chronos-2 is in the Hugging Face cache every job reads
  (`machine.hf_home`), and a cluster's shell runs jobs offline;
- the hub's data is under ROOT, or GitHub answers here;
- on Slurm: the partitions file reads, a partition takes the GPU jobs and
  Slurm lists it with GPUs, and each job's runtime and memory fit;
- the `score` target's release listing has a gh login;
- no GitHub token sits where jobs or other users can read it;
- the dashboards' state can be written and their port is free here.

The checks that read YAML or the Slurm plugin run in the project's
environment (`--env`), so the rest run with any python3.

    python3 workflow/flowlib/doctor.py
"""

from __future__ import annotations

import json
import os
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

from flowlib import codestate, hubdata, localconfig, machine

OK, WARN, FAIL = "ok", "warn", "FAIL"
CHECKOUT = Path(__file__).parents[2]
PROFILE = CHECKOUT / "workflow" / "profiles" / "slurm" / "config.yaml"
CONFIG = CHECKOUT / "workflow" / "config.yaml"
CHRONOS = "amazon/chronos-2"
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


def chronos_dir(cfg: Mapping[str, str], checkout: Path | str) -> Path:
    """Return the folder Chronos-2 is cached in (`machine.hf_home`)."""
    home = Path(machine.hf_home(cfg)).expanduser()
    if not home.is_absolute():
        home = Path(checkout) / home
    return home / "hub" / ("models--" + CHRONOS.replace("/", "--"))


def check_chronos(cfg: Mapping[str, str], checkout: Path | str) -> Check:
    """Check Chronos-2's weights are in the cache every job reads."""
    where = chronos_dir(cfg, checkout)
    snaps = sorted(where.glob("snapshots/*"))
    whole = [
        s
        for s in snaps
        if (s / "config.json").exists() and list(s.glob("*.safetensors"))
    ]
    if whole:
        return Check("Chronos-2", OK, f"cached in {whole[-1]}")
    home = machine.hf_home(cfg)
    return Check(
        "Chronos-2",
        FAIL,
        f"not in {where} (HF_HOME={home}); jobs run offline and would fail "
        "to load it",
        f"HF_HOME={home} uv run --group chronos python -c "
        '"from huggingface_hub import snapshot_download; '
        f"snapshot_download('{CHRONOS}')\"  (where there is internet)",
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
    cfg: Mapping[str, str], left: Callable[[], int] | None = None
) -> Check:
    """Check the hub's data is under ROOT, or GitHub answers here."""
    target = Path(cfg["ROOT"]).expanduser() / "hub" / "data" / "target.csv"
    if target.is_file():
        return Check("hub data", OK, f"{target}")
    if left is None:
        token = os.environ.get("GITHUB_TOKEN") or _gh_token()

        def left() -> int:
            return hubdata.reads_left(token)

    try:
        n = left()
    except OSError as err:
        return Check(
            "hub data",
            FAIL,
            f"not under ROOT, and GitHub does not answer here ({err})",
            "run the workflow once where there is internet, or copy "
            "<ROOT>/hub from a machine that has it",
        )
    if n < hubdata.READS_NEEDED:
        return Check(
            "hub data",
            FAIL,
            f"not under ROOT, and GitHub allows {n} more reads this hour; "
            f"a fetch takes about {hubdata.READS_NEEDED}",
            "wait an hour, or export GITHUB_TOKEN (any GitHub token; no "
            "scope is needed)",
        )
    return Check(
        "hub data", OK, f"fetched here at the start ({n} GitHub reads left)"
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
        pool = gpu if rule in ("train_segment", "train_real") else partitions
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


def check_score_target(cfg: Mapping[str, str], logged_in: bool) -> Check:
    """Check the `score` target, which lists releases with gh, can."""
    if "score" not in (cfg.get("TARGETS") or "").split():
        return Check("score target", OK, "not in TARGETS")
    if logged_in:
        return Check("score target", OK, "gh is logged in")
    return Check(
        "score target",
        WARN,
        "TARGETS has score, whose release listing reads GitHub with gh, "
        "which is not logged in here",
        'gh auth login here, or set TARGETS="simulate finetune" in '
        "config/local.env (finetune scores its own checkpoints)",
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
    `~/.config/gh/hosts.yml`, which only its owner should read.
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
            f"chmod 600 {hosts}; chmod go-rwx ~ ~/.config ~/.config/gh",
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


def env_facts(cfg: Mapping[str, str]) -> dict[str, Any]:
    """Return what needs the project's environment (YAML, the plugin).

    The partitions file as the Slurm plugin reads it (or its error) and
    the slurm profile's `set-resources` by rule.
    """
    import yaml

    facts: dict[str, Any] = {"partitions": None, "profile": {}}
    for line in yaml.safe_load(PROFILE.read_text()).get("set-resources", []):
        rule, value = line.split(":", 1)
        key, got = value.split("=", 1)
        facts["profile"].setdefault(rule, {})[key] = got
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


def _gh_token() -> str | None:
    """Return the gh login's token, as the hub rules read it, or None."""
    if not shutil.which("gh"):
        return None
    got = subprocess.run(
        ["gh", "auth", "token"], capture_output=True, text=True
    )
    return got.stdout.strip() or None


def _gh_logged_in() -> bool:
    if not shutil.which("gh"):
        return False
    got = subprocess.run(["gh", "auth", "status"], capture_output=True)
    return got.returncode == 0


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
        check_code(CHECKOUT, grid_file()),
        check_uv(),
        check_chronos(cfg, CHECKOUT),
        check_offline_env(cfg, env),
        check_hub_data(cfg),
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
            if out[4].status == OK
            else "the uv environment is not ready"
        )
        if isinstance(facts, str):
            out.append(Check("partitions", FAIL, facts, "see uv environment"))
        else:
            out += check_partitions(
                cfg, facts["partitions"], facts["profile"], _sinfo()
            )
    if "score" in (cfg.get("TARGETS") or "").split():
        out.append(check_score_target(cfg, _gh_logged_in()))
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
    """Print every check; exit 1 if any failed (`--env`: the env facts)."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args == ["--env"]:
        print(json.dumps(env_facts(localconfig.read())))
        return 0
    text, code = report(checks())
    print(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
