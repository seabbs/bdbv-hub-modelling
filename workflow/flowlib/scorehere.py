"""Score a host's scoring shards on this machine, then hand them back.

`task workflow:score-here HOST=<name>` runs here the scoring shards a
host (the training machine) still needs: validation loss, the German
units, the Ebola rounds and the synthetic validation of one run's saved
checkpoints. The host's Snakemake owns the work; this machine only helps:

1. Plan. One call to the host (`flowlib.claims`, run there with the
   host's own `python3`) lists the saved checkpoints, the shard outputs
   that exist, the claims, and Snakemake's incomplete marks. A shard is
   left when neither it nor its join exists, no job marks it and no live
   claim holds it.
2. Claim. A shard is claimed on the host before anything runs, so the
   host's own job for it waits for this machine (`claims.guard`) and no
   two helpers take it.
3. Inputs. Each job runs in a folder of its own here, standing in for
   the host's ROOT. Snakemake's summary of the shard's output names the
   files it needs that no rule here may make; they are copied from the
   host read-only (rsync from it, never to it) into one cache and
   hard-linked into the job's folder, with the files the rule reads
   that no rule declares (its `copy_in`).
4. Run. This machine's Snakemake runs the shard's own rule, with the
   host's shard counts, its run settings and this machine's cores,
   niced; the plan must hold that one job or it does not run.
5. Hand back. The files the job wrote under the run's folder (its
   outputs, log, benchmark and side files) are pushed to the host's
   staging folder and moved into place there one rename each
   (`claims.commit`), the declared outputs last, dated now, with a
   record of the machine that made them.

Stopping (Ctrl-C, `task workflow:score-here-stop`, `--until`) ends the
jobs here and drops this machine's claims; nothing half-made reaches the
host's ROOT, and a later run starts again from what is left. A machine
that sleeps (a closed lid) stops beating its claims: after
`claims.STALE` seconds the host's jobs take its shards back, and what it
finishes later is refused.

Hosts are named in `SCORE_HOSTS` (`name=host:CHECKOUT`, as ssh names the
host, or `local` for a folder on this machine); the host's ROOT and
shard counts are read from the host checkout's own local config.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from flowlib import (
    claims,
    compute,
    grids,
    localconfig,
    machine,
    runs,
    scoring,
    variants,
)

CHECKOUT = Path(__file__).resolve().parents[2]
CLAIMS_PY = Path(claims.__file__)

KINDS = ("loss", "germany", "ebola", "validation")
"""What a helper scores (`WHAT`): `loss`, the validation loss on the
validation blocks (step 0 and each checkpoint), the German units, the
Ebola hub rounds and the synthetic validation (forecast scores on the
validation outbreaks) of the run's saved checkpoints."""

HUB_DATA = "hub/data/"
"""The hub's tidy data (`hub_data`), which an Ebola shard reads whole:
its rule declares only `target.csv`, but its forecasts read the delays,
health zones and hub config beside it."""

BEAT = 60.0
"""Seconds between heartbeats of this machine's claims."""

REPLAN = 600.0
"""Seconds between looks for new work while waiting for `--until`."""

JOB_MB = {"loss": 6000, "germany": 8000, "ebola": 16384, "validation": 4000}
"""The memory (MB) a shard is given room for here, near its peak on the
host (its benchmarks) with a margin."""

KEEP_MB = 8192
"""Memory left free for people on this machine when sizing the jobs."""

STATES = ("done", "running", "claimed", "left")
"""A shard's state on the host, in the status table's order."""


# Hosts and how to reach them.


@dataclass(frozen=True)
class Host:
    """A host to help: its name, ssh host (or `local`) and checkout."""

    name: str
    host: str
    checkout: str

    @property
    def local(self) -> bool:
        """Whether the host is a folder on this machine."""
        return self.host == "local"


def parse_hosts(value: str) -> dict[str, Host]:
    """Return the hosts of `SCORE_HOSTS` (`name=host:CHECKOUT ...`)."""
    out = {}
    for spec in value.split():
        name, sep, rest = spec.partition("=")
        host, colon, checkout = rest.partition(":")
        if not (sep and name and host and colon and checkout):
            raise ValueError(f"not a score host (name=host:CHECKOUT): {spec}")
        out[name] = Host(name, host, checkout)
    return out


def host_of(spec: str, cfg: Mapping[str, str]) -> Host:
    """Return host `spec`: a name in `SCORE_HOSTS`, or `host:CHECKOUT`."""
    hosts = parse_hosts(cfg.get("SCORE_HOSTS", ""))
    if spec in hosts:
        return hosts[spec]
    host, colon, checkout = spec.partition(":")
    if colon and host and checkout:
        return Host(host, host, checkout)
    known = ", ".join(hosts) or "none"
    raise SystemExit(
        f"no score host {spec!r} (SCORE_HOSTS names {known}): set "
        "SCORE_HOSTS=<name>=<ssh host>:<checkout> in config/local.env, "
        "or pass HOST=<ssh host>:<checkout>"
    )


def sockets() -> Path:
    """Return the folder of the shared ssh connections' sockets.

    Under /tmp, as a socket's path must be short (104 bytes on macOS),
    which a macOS TMPDIR is not; one per user, private.
    """
    path = Path("/tmp") / f"score-here-{os.getuid()}"
    path.mkdir(mode=0o700, exist_ok=True)
    return path


class Link:
    """Commands and copies to and from a host.

    Over one shared ssh connection (`ControlMaster`), so each step costs
    no new login; for a `local` host, the same commands run here.
    """

    def __init__(
        self, host: Host, sockets: Path, env: Mapping[str, str] | None = None
    ) -> None:
        self.host = host
        sockets.mkdir(parents=True, exist_ok=True)
        # A `local` host's commands run with this environment (its own
        # LOCAL_CONFIG, say); an ssh host's with its own login's.
        self.env = dict(env) if env is not None else None
        self.ssh = [
            *compute.SSH,
            "-o",
            "ControlMaster=auto",
            "-o",
            f"ControlPath={sockets}/%C",
            "-o",
            "ControlPersist=300",
            "-o",
            "ServerAliveInterval=30",
        ]

    def argv(self, command: str) -> list[str]:
        """Return the argv running shell `command` on the host."""
        if self.host.local:
            return ["bash", "-c", command]
        return [*self.ssh, self.host.host, command]

    def run(
        self, command: str, stdin: str | None = None, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        """Run shell `command` on the host; return the finished process."""
        got = subprocess.run(
            self.argv(command),
            input=stdin,
            capture_output=True,
            text=True,
            stdin=None if stdin is not None else subprocess.DEVNULL,
            env=self.env if self.host.local else None,
        )
        if check and got.returncode:
            raise RuntimeError(
                f"{self.host.name}: `{command[:80]}` failed: "
                f"{(got.stderr or got.stdout).strip()[-400:]}"
            )
        return got

    def helper(self, *args: str) -> dict[str, Any]:
        """Run a `flowlib.claims` command on the host; return its answer."""
        line = "python3 - " + " ".join(shlex.quote(a) for a in args)
        got = self.run(line, stdin=CLAIMS_PY.read_text())
        answer: dict[str, Any] = json.loads(got.stdout.strip().splitlines()[-1])
        return answer

    def values(self, *keys: str) -> dict[str, str]:
        """Return settings of the host checkout's own local config."""
        q = shlex.quote
        got = self.run(
            f"cd {q(self.host.checkout)} && "
            "python3 workflow/flowlib/localconfig.py " + " ".join(keys)
        )
        lines = got.stdout.split("\n")
        return {
            k: (lines[i] if i < len(lines) else "") for i, k in enumerate(keys)
        }

    def addr(self, path: str) -> str:
        """Return `path` on the host as rsync names it."""
        return path if self.host.local else f"{self.host.host}:{path}"

    def rsync(self, *args: str) -> subprocess.CompletedProcess[str]:
        """Run rsync over this link's ssh."""
        return subprocess.run(
            ["rsync", "-e", shlex.join(self.ssh), *args],
            capture_output=True,
            text=True,
        )

    def pull(self, root: str, rels: Iterable[str], dest: Path) -> None:
        """Copy `rels` (under the host's `root`) into `dest`, read-only.

        Links are copied as the files they point to; a folder (ending in
        `/`) with everything in it. Files the host lacks are skipped.
        """
        rels = sorted(set(rels))
        if not rels:
            return
        dest.mkdir(parents=True, exist_ok=True)
        listing = dest.parent / f".pull-{uuid.uuid4().hex[:8]}"
        listing.write_text("".join(r.rstrip("/") + "\n" for r in rels))
        try:
            got = self.rsync(
                "-a",
                "-r",
                "--copy-links",
                *compute.RSYNC_FLAGS,
                f"--files-from={listing}",
                self.addr(root.rstrip("/") + "/"),
                f"{dest}/",
            )
        finally:
            listing.unlink(missing_ok=True)
        if got.returncode not in (0, 23, 24):
            raise RuntimeError(
                f"cannot copy from {self.host.name}: {got.stderr}"
            )

    def push(self, src: Path, rels: Iterable[str], dest: str) -> None:
        """Copy `rels` (under `src` here) to the host's folder `dest`."""
        listing = src.parent / f".push-{uuid.uuid4().hex[:8]}"
        listing.write_text("".join(f"{r}\n" for r in sorted(rels)))
        try:
            self.run(f"mkdir -p {shlex.quote(dest)}")
            got = self.rsync(
                "-a",
                f"--files-from={listing}",
                f"{src}/",
                self.addr(dest + "/"),
            )
        finally:
            listing.unlink(missing_ok=True)
        if got.returncode:
            raise RuntimeError(f"cannot copy to {self.host.name}: {got.stderr}")


# The shards.


@dataclass(frozen=True)
class Shard:
    """One scoring shard of a run's checkpoint, as the host's rule makes it.

    Paths are relative to ROOT: its declared `outputs` (the first is its
    claim), its `log`, the `join` that gathers it with its siblings, and
    `extras`, files its rule reads that no rule declares.
    """

    kind: str
    rule: str
    run: str
    n: int | None
    shard: int
    outputs: tuple[str, ...]
    log: str
    join: str
    extras: tuple[str, ...] = ()

    @property
    def output(self) -> str:
        """The shard's first output, which names its claim."""
        return self.outputs[0]

    @property
    def label(self) -> str:
        """A short name for the shard in messages."""
        where = "step 0" if self.n is None else f"n{self.n}"
        return f"{self.kind} {self.run} {where} shard {self.shard}"


@dataclass(frozen=True)
class Counts:
    """The host's shard counts, as its rules split each pass."""

    loss: int
    germany: int
    ebola: int
    validation: int


def workflow_config(
    variant: str = "", only: Sequence[str] = ()
) -> dict[str, Any]:
    """Return the workflow config as the Snakefile reads it.

    workflow/config.yaml with paper/workflow/config.yaml on top, and the
    variant's overlay (`flowlib.variants`).
    """
    config: dict[str, Any] = yaml.safe_load(runs.CONFIG.read_text())
    paper = yaml.safe_load(runs.PAPER_CONFIG.read_text()) or {}
    _merge(config, paper)
    if config.get("rounds") is None:
        config["rounds"] = grids.all_rounds(config["grid_rounds"])
    if variant or only:
        config = variants.apply(config, variant, list(only))
    return config


def _merge(base: dict[str, Any], over: Mapping[str, Any]) -> None:
    for key, value in over.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value


def counts_of(config: Mapping[str, Any], host: Mapping[str, str]) -> Counts:
    """Return the shard counts on a host with settings `host`.

    Its `EVAL_SHARDS`, `GERMANY_SHARDS` and `VALIDATION_SHARDS` where
    set, else the config's (`flowlib.scoring.Scoring`).
    """
    sc = config["score"]
    validation = min(
        int(host.get("VALIDATION_SHARDS") or sc["validation"]["shards"]),
        int(sc["validation"]["outbreaks"]),
    )
    return Counts(
        loss=int(host.get("EVAL_SHARDS") or sc["eval_shards"]),
        germany=int(host.get("GERMANY_SHARDS") or sc["germany_shards"]),
        ebola=int(config["ebola_dev"]["shards"]),
        validation=validation,
    )


def run_of(config: Mapping[str, Any], name: str) -> runs.Run:
    """Return run `name` of the config (folders relative to ROOT)."""
    found = runs.resolve(config, {"ROOT": ".", "SIMS_FROM": ""})
    if name not in found:
        raise SystemExit(
            f"no run {name!r} in the config (runs: {', '.join(found)}); "
            "a variant's runs need VARIANT="
        )
    return found[name]


def _rel(path: str) -> str:
    return path[2:] if path.startswith("./") else path


def shards(
    run: runs.Run,
    saved: Sequence[int],
    counts: Counts,
    kinds: Sequence[str] = KINDS,
) -> list[Shard]:
    """Return every shard of `kinds` for the run's `saved` checkpoints.

    As the host's rules name them (rules/evaluate.smk, score.smk,
    ebola.smk): validation loss only for a run that evaluates
    offloaded, and the Ebola rounds and synthetic validation only for a
    run on simulations.
    """
    from nowcastfoundation.sidecar import (
        SIDECAR,
        VALIDATION_SET,
        VALIDATION_SET_KEY,
    )

    train, rd = _rel(run.train), _rel(run.dir)
    prefixes = list(run.ft["prefixes"])
    first = next(n for n, p in run.prev.items() if p is None)
    unit = f"{rd}/scores/{scoring.GERMANY_UNIT}"
    out: list[Shard] = []
    blocks = (f"{train}/{VALIDATION_SET}", f"{train}/{VALIDATION_SET_KEY}")
    if "loss" in kinds and run.ft["eval"] == "offload":
        if first in saved:
            for k in range(counts.loss):
                out.append(
                    Shard(
                        "loss",
                        "evaluate_base_shard",
                        run.name,
                        None,
                        k,
                        (f"{train}/evals/step-0000000-shards/{k}.pkl",),
                        f"{train}/logs/evaluate-base-shard-{k}.log",
                        f"{train}/evals/step-0000000.json",
                        (
                            f"{train}/evals/step-0000000/",
                            f"{train}/n{first}/finetuned-ckpt/",
                            *blocks,
                        ),
                    )
                )
        for n in saved:
            earlier = tuple(
                f"{train}/n{p}/{SIDECAR}" for p in prefixes if p < n
            )
            for k in range(counts.loss):
                out.append(
                    Shard(
                        "loss",
                        "evaluate_checkpoint_shard",
                        run.name,
                        n,
                        k,
                        (f"{train}/n{n}/held-out-shards/{k}.pkl",),
                        f"{train}/logs/evaluate-checkpoint-n{n}-shard-{k}.log",
                        f"{train}/n{n}/{SIDECAR}",
                        (f"{train}/n{n}/finetuned-ckpt/", *blocks, *earlier),
                    )
                )
    for n in saved:
        ckpt = (f"{train}/n{n}/finetuned-ckpt/",)
        if "germany" in kinds:
            for k in range(counts.germany):
                out.append(
                    Shard(
                        "germany",
                        "score_run_germany_shard",
                        run.name,
                        n,
                        k,
                        (f"{unit}/shards/n{n}-{k}.done",),
                        f"{rd}/scores/log/{scoring.GERMANY_UNIT}-n{n}-shard-{k}.log",
                        f"{unit}/n{n}.done",
                        ckpt,
                    )
                )
        if run.real:
            continue
        if "ebola" in kinds:
            for k in range(counts.ebola):
                out.append(
                    Shard(
                        "ebola",
                        "ebola_run_forecast_shard",
                        run.name,
                        n,
                        k,
                        (f"{rd}/scores/ebola-forecasts/shards/n{n}-{k}.done",),
                        f"{rd}/scores/log/ebola-forecast-n{n}-shard-{k}.log",
                        f"{rd}/scores/ebola-forecasts/n{n}.done",
                        (*ckpt, HUB_DATA),
                    )
                )
        if "validation" in kinds:
            for k in range(counts.validation):
                stem = f"{train}/n{n}/validation-synthetic-shards/{k}"
                out.append(
                    Shard(
                        "validation",
                        "validation_synthetic_shard",
                        run.name,
                        n,
                        k,
                        (
                            f"{stem}.csv.gz",
                            f"{stem}-observations.csv",
                            f"{stem}-factors.csv",
                            f"{stem}-timings.csv",
                        ),
                        f"{train}/logs/validation-synthetic-n{n}-shard-{k}.log",
                        f"{train}/n{n}/validation-synthetic.csv.gz",
                        ckpt,
                    )
                )
    return out


def saved_globs(run: runs.Run) -> list[str]:
    """Return the globs naming a run's saved checkpoints on a host."""
    train = _rel(run.train)
    return [
        f"{train}/n*/settings.json",
        f"{train}/n*/finetuned-ckpt/adapter_model.safetensors",
    ]


def saved_of(run: runs.Run, found: Mapping[str, list[str]]) -> list[int]:
    """Return the run's checkpoints a host holds whole (`saved_globs`)."""
    settings, adapters = (set(found.get(g, [])) for g in saved_globs(run))
    train = _rel(run.train)
    return [
        n
        for n in run.ft["prefixes"]
        if f"{train}/n{n}/settings.json" in settings
        and f"{train}/n{n}/finetuned-ckpt/adapter_model.safetensors" in adapters
    ]


@dataclass
class Plan:
    """A run's shards on a host, each with its state (`STATES`)."""

    shards: list[Shard]
    state: dict[str, str]
    holder: dict[str, str] = field(default_factory=dict)
    done_here: dict[str, dict[str, Any]] = field(default_factory=dict)

    def left(self) -> list[Shard]:
        """Return the shards nobody has made, is making or holds."""
        return [s for s in self.shards if self.state[s.output] == "left"]

    def table(self) -> dict[str, dict[str, int]]:
        """Return the count of shards in each state, by kind."""
        out: dict[str, dict[str, int]] = {}
        for s in self.shards:
            row = out.setdefault(s.kind, dict.fromkeys(STATES, 0))
            row[self.state[s.output]] += 1
        return out


def classify(
    found: Sequence[Shard], answer: Mapping[str, Any], me: str = ""
) -> Plan:
    """Return each shard's state from a host's `claims.state` answer.

    `done` when it or its join exists; `running` when a Snakemake job
    marks it or a host job holds it; `claimed` when a helper holds it
    (this machine's own claims, `me`, count as left, so a run started
    again takes them back); else `left`.
    """
    exists = set(answer["exists"])
    marked = set(answer["incomplete"])
    held = {c["rel"]: c for c in answer["claims"].values() if c.get("live")}
    done_here = {r["rel"]: r for r in answer.get("done", {}).values()}
    state, holder = {}, {}
    for s in found:
        claim = held.get(s.output)
        if s.join in exists or all(o in exists for o in s.outputs):
            state[s.output] = "done"
        elif marked & set(s.outputs) or (claim and claim["owner"] == "host"):
            state[s.output] = "running"
        elif claim and not (me and claim.get("owner") == me):
            state[s.output] = "claimed"
            holder[s.output] = claim["owner"]
        else:
            state[s.output] = "left"
    return Plan(list(found), state, holder, done_here)


def plan(
    link: Link,
    root: str,
    run: runs.Run,
    counts: Counts,
    kinds: Sequence[str],
    checkpoints: Sequence[int] = (),
    me: str = "",
) -> Plan:
    """Return the run's shards on the host and their states.

    Two calls: the saved checkpoints, then the shards' files, claims and
    marks. `checkpoints` limits the checkpoints (all saved by default).
    """
    co = link.host.checkout
    first = link.helper(
        "state", root, co, json.dumps({"globs": saved_globs(run)})
    )
    saved = saved_of(run, first["globs"])
    if checkpoints:
        saved = [n for n in saved if n in set(checkpoints)]
    found = shards(run, saved, counts, kinds)
    paths = sorted({p for s in found for p in (*s.outputs, s.join)})
    spec = json.dumps({"paths": paths})
    return classify(found, link.helper("state", root, co, spec), me)


# The code the shards run must be the host's.


def code_files(kinds: Sequence[str], checkout: Path = CHECKOUT) -> list[str]:
    """Return the repository files the shards of `kinds` read as code.

    The modules each one's command imports (`nowcastutils.codekey`), its
    script and config, and the two workflow configs, repo-relative.
    """
    from nowcastutils import codekey

    def mods(*entries: str) -> list[str]:
        return [
            str(Path(f).relative_to(checkout))
            for f in codekey.module_files(entries)
            if Path(f).is_relative_to(checkout)
        ]

    files = {"workflow/config.yaml", "paper/workflow/config.yaml"}
    if "loss" in kinds:
        files |= set(scoring.evaluator_code())
    if "germany" in kinds:
        files |= set(mods(scoring.REFERENCE_ENTRY)) | set(
            scoring.REFERENCE_FILES
        )
    if "ebola" in kinds:
        files |= set(scoring.ft_check_code())
        files.add("packages/nowcastfoundation/config/finetune.toml")
    if "validation" in kinds:
        files |= set(mods("nowcastfoundation.forecaster"))
        paper = (
            "paper/scripts/run_synthetic.py",
            "paper/paperdata",
            "paper/paperpipe",
        )
        listed = subprocess.run(
            ["git", "-C", str(checkout), "ls-files", *paper],
            capture_output=True, text=True, check=True,
        ).stdout.split()  # fmt: skip
        files |= set(listed)
    return sorted(files)


def blobs_command(checkout: str, files: Sequence[str]) -> str:
    """Return the shell command printing the files' blobs at HEAD.

    It prints `DIRTY` too if any differs from HEAD in the checkout.
    """
    q = shlex.quote
    names = " ".join(q(f) for f in files)
    return (
        f"cd {q(checkout)} && git ls-tree HEAD -- {names} && "
        f"(git diff --quiet HEAD -- {names} || echo DIRTY)"
    )


def same_code(link: Link, kinds: Sequence[str]) -> str | None:
    """Return why the host's shard code differs from this checkout's.

    None when every file of `code_files` is the same blob at both HEADs
    and changed in neither checkout.
    """
    files = code_files(kinds)
    here = subprocess.run(
        ["bash", "-c", blobs_command(str(CHECKOUT), files)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    there = link.run(blobs_command(link.host.checkout, files)).stdout
    if "DIRTY" in here.split():
        return "this checkout has uncommitted changes to the scoring code"
    if "DIRTY" in there.split():
        return f"{link.host.name}'s checkout has uncommitted scoring code"
    if here != there:
        mine, theirs = set(here.splitlines()), set(there.splitlines())
        differ = sorted({line.split("\t")[-1] for line in mine ^ theirs})
        return (
            f"the scoring code differs from {link.host.name}'s: "
            + ", ".join(differ[:5])
        )
    return None


def guarded(link: Link) -> bool:
    """Return whether the host's shard rules take a claim first.

    Its checkout's evaluate rules call `claims.guard`. Without it, a host
    job planned before a helper hands a shard back would make it again.
    """
    rules = f"{link.host.checkout}/workflow/rules/evaluate.smk"
    got = link.run(f"grep -q 'claims.guard' {shlex.quote(rules)}", check=False)
    return got.returncode == 0


# Provenance.


def provenance(
    device: str, threads: int, precision: str = "fp32"
) -> dict[str, Any]:
    """Return what records the machine and device a shard was made on.

    The machine's name, platform and processor, the device, the
    precision the jobs forecast in and, on CUDA, the GPU's name (from
    `nowcastfoundation.backends.chronos2.device_provenance`, where this
    checkout has it).
    """
    out: dict[str, Any] = {
        "machine": socket.gethostname().split(".")[0],
        "platform": platform.platform(),
        "processor": platform.machine(),
        "python": platform.python_version(),
        "device": device,
        "precision": precision,
        "threads": threads,
        "made": time.time(),
    }
    with contextlib.suppress(Exception):
        from nowcastfoundation.backends import chronos2

        gpu = chronos2.device_provenance(device).get("gpu")  # type: ignore[attr-defined]
        if gpu:
            out["gpu"] = gpu
    return out


# Running a shard here.


def summary_pending(text: str, root: Path, rule: str) -> list[str]:
    """Return the files a Snakemake `--summary` would make but `rule`'s.

    Relative to `root` (the job's stand-in ROOT): what must come from
    the host. A file outside it raises `ValueError`.
    """
    out = []
    for line in text.splitlines():
        cols = line.split("\t")
        if len(cols) < 6 or cols[0] == "output_file":
            continue
        path, made_by, plan_ = cols[0], cols[2], cols[-1]
        if made_by == rule or "update pending" not in plan_:
            continue
        p = Path(path)
        if not p.is_relative_to(root):
            raise ValueError(
                f"{path} is outside ROOT: it cannot come from the host"
            )
        out.append(str(p.relative_to(root)))
    return out


def link_tree(cache: Path, root: Path, rels: Iterable[str]) -> set[str]:
    """Hard-link `rels` (files or folders) from `cache` into `root`.

    Returns every file linked, relative to `root`.
    """
    linked: set[str] = set()
    for rel in rels:
        src = cache / rel.rstrip("/")
        if src.is_dir():
            files = [p for p in src.rglob("*") if p.is_file()]
        elif src.is_file():
            files = [src]
        else:
            continue
        for f in files:
            dst = root / f.relative_to(cache)
            linked.add(str(f.relative_to(cache)))
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(f, dst)
    return linked


def keep_rule_log(root: Path, shard: Shard, log: Path) -> Path | None:
    """Copy a failed job's rule log beside its Snakemake log `log`.

    The job's folder `root` is removed after it, so the rule's own log
    (`shard.log`) is kept as `<id>-rule.log` next to `log`. Returns the
    copy, or None when the rule wrote no log.
    """
    src = root / shard.log
    if not src.is_file():
        return None
    dest = log.with_name(f"{log.stem}-rule.log")
    shutil.copyfile(src, dest)
    return dest


def written(root: Path, run: str, linked: set[str]) -> list[str]:
    """Return the files a job wrote under the run's folder in `root`.

    Every file there but its inputs (`linked`) and the run's
    `variant.json`, which a run here may record.
    """
    base = root / "runs" / run
    out = []
    for p in sorted(base.rglob("*")) if base.is_dir() else []:
        rel = str(p.relative_to(root))
        keep = rel not in linked and rel != f"runs/{run}/variant.json"
        if keep and p.is_file() and not p.is_symlink():
            out.append(rel)
    return out


@dataclass
class Settings:
    """How this machine runs the host's shards."""

    root: Path
    """This machine's folder for the host: inputs, jobs, logs, state."""
    host_root: str
    counts: Counts
    variant: str = ""
    device: str = "cpu"
    precision: str = "fp32"
    """What the jobs forecast in (`PRECISION`), on any device: the
    host's (`host_precision`), so shards made here share its keys."""
    threads: int = 2
    nice: int = 10
    snakemake: Sequence[str] = ("uv", "run", "--group", "paper", "snakemake")

    @property
    def cache(self) -> Path:
        """The host's input files copied here, shared by the jobs."""
        return self.root / "inputs"

    @property
    def score_cache(self) -> Path:
        """Return the score cache of the jobs here (never handed back)."""
        return self.root / "scores"


def host_precision(host: Mapping[str, str]) -> str:
    """Return the precision the host scores in, for the jobs here.

    The host's `PRECISION` where it names one, else fp32: what `auto`
    gives on the host's scoring device, the CPU. Score keys hold the
    precision, never the device (`chronos2.precision_key`), so shards
    made here on any device at that precision count on the host.
    """
    precision = host.get("PRECISION") or "auto"
    return "fp32" if precision == "auto" else precision


def job_env(s: Settings, root: Path, run: str) -> dict[str, str]:
    """Return the environment a shard's Snakemake runs with here.

    This machine's settings, with ROOT the job's own folder, the host's
    shard counts and variant, scoring on `device` at the host's
    `precision` with `threads`, and no training, monitor or dashboard.
    """
    env = dict(os.environ)
    env.update(
        {
            "ROOT": str(root),
            "SCORE_CACHE": str(s.score_cache),
            "DASHBOARD_ROOT": str(root),
            "TARGETS": "score",
            "COMPUTE": "single",
            "TRAINER_CORES": "0",
            "EVAL_SHARDS": str(s.counts.loss),
            "GERMANY_SHARDS": str(s.counts.germany),
            "VALIDATION_SHARDS": str(s.counts.validation),
            "FORECAST_DEVICE": s.device,
            "PRECISION": s.precision,
            "FORECAST_THREADS": str(s.threads),
            "VARIANT": s.variant,
            "RUNS": run,
            "MONITOR_URL": "",
            "NOTIFY": "",
            "PUBLISH": "",
            "WORKFLOW_JOB": "1",
        }
    )
    return env


def snakemake_argv(s: Settings, target: Path, *extra: str) -> list[str]:
    """Return the argv of this machine's Snakemake making `target`."""
    return [
        *s.snakemake,
        str(target),
        "-s",
        "workflow/Snakefile",
        "--workflow-profile",
        "workflow/profiles/default",
        "--cores",
        str(s.threads),
        "--nolock",
        "--retries",
        "0",
        *extra,
    ]


class StoppedError(Exception):
    """The run was asked to stop."""


@dataclass
class Job:
    """A shard running here, and its process while it has one."""

    shard: Shard
    proc: subprocess.Popen[bytes] | None = None
    status: str = "starting"
    linked: set[str] = field(default_factory=set)


class Session:
    """One helping run: its claims, jobs and heartbeat.

    Parameters
    ----------
    link
        The host.
    settings
        How the shards run here.
    owner
        This machine's name in the claims.
    say
        Where progress lines go.
    """

    def __init__(
        self,
        link: Link,
        settings: Settings,
        owner: str,
        say: Callable[[str], None] = print,
    ) -> None:
        self.link = link
        self.s = settings
        self.owner = owner
        self.token = f"{owner}-{uuid.uuid4().hex[:10]}"
        self.say = say
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.committed: list[str] = []
        self.failed: list[str] = []

    # Claims.

    def claim(self, shard: Shard) -> bool:
        """Claim `shard` on the host; return whether this run holds it."""
        got = self.link.helper(
            "claim",
            self.s.host_root,
            self.link.host.checkout,
            shard.output,
            self.owner,
            self.token,
        )
        return bool(got["status"] == "ok")

    def beat(self) -> None:
        """Refresh the claims; end the jobs whose claim was lost."""
        held = set(
            self.link.helper("beat", self.s.host_root, self.token)["held"]
        )
        with self.lock:
            jobs = list(self.jobs.values())
        for job in jobs:
            if job.status == "running" and job.shard.output not in held:
                self.say(f"{job.shard.label}: claim lost; stopping it")
                job.status = "lost"
                self._kill(job)

    def release(self) -> None:
        """Drop every claim of this run and its staging on the host."""
        with contextlib.suppress(Exception):
            self.link.helper("release", self.s.host_root, self.token)

    # Jobs.

    def _kill(self, job: Job) -> None:
        proc = job.proc
        if proc is None or proc.poll() is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)

    def _snakemake(
        self, job: Job, root: Path, *extra: str, log: Path | None = None
    ) -> subprocess.CompletedProcess[str]:
        """Run this machine's Snakemake for the job's shard, niced."""
        if self.stop.is_set() or job.status == "lost":
            raise StoppedError
        argv = [
            "nice", "-n", str(self.s.nice),
            *snakemake_argv(self.s, root / job.shard.output, *extra),
        ]  # fmt: skip
        out = log.open("ab") if log else subprocess.PIPE
        try:
            job.proc = subprocess.Popen(
                argv,
                cwd=CHECKOUT,
                env=job_env(self.s, root, job.shard.run),
                stdout=out,
                stderr=subprocess.STDOUT if log else subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            got_out, got_err = job.proc.communicate()
        finally:
            if log and hasattr(out, "close"):
                out.close()
        rc = job.proc.returncode
        job.proc = None
        if self.stop.is_set() or job.status == "lost":
            raise StoppedError
        text = (got_out or b"").decode() + (got_err or b"").decode()
        return subprocess.CompletedProcess(argv, rc, text, "")

    def inputs(self, job: Job, root: Path) -> None:
        """Copy the shard's inputs from the host and link them in.

        Its `extras` first, then whatever Snakemake's summary says must
        exist that no rule here may make, until it names none.
        """
        shard = job.shard
        self.link.pull(self.s.host_root, shard.extras, self.s.cache)
        job.linked |= link_tree(self.s.cache, root, shard.extras)
        pulled: set[str] = set()
        for _ in range(6):
            got = self._snakemake(job, root, "--summary")
            if got.returncode:
                raise RuntimeError(f"summary failed: {got.stdout[-800:]}")
            need = summary_pending(got.stdout, root, shard.rule)
            if not need:
                return
            fresh = [r for r in need if r not in pulled]
            if not fresh:
                raise RuntimeError(
                    f"{self.link.host.name} has not made, or not brought up "
                    "to date, the shard's inputs: " + ", ".join(need[:4])
                )
            self.link.pull(self.s.host_root, fresh, self.s.cache)
            job.linked |= link_tree(self.s.cache, root, fresh)
            pulled |= set(fresh)
        raise RuntimeError("the shard's inputs did not settle")

    def run_one(self, shard: Shard) -> str:
        """Make `shard` here and hand it to the host; return its outcome."""
        job = Job(shard)
        with self.lock:
            self.jobs[shard.output] = job
        sid = claims.shard_id(shard.output)
        root = self.s.root / "jobs" / sid
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        log = self.s.root / "logs" / f"{sid}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(f"{shard.label}\n")
        try:
            self.inputs(job, root)
            job.status = "running"
            self.say(f"{shard.label}: running")
            start = time.time()
            got = self._snakemake(job, root, log=log)
            if got.returncode:
                raise RuntimeError(f"its job failed; see {log}")
            files = written(root, shard.run, job.linked)
            missing = [o for o in shard.outputs if o not in files]
            if missing:
                raise RuntimeError(f"its job made no {missing[0]}")
            record = provenance(self.s.device, self.s.threads, self.s.precision)
            record.update(
                {
                    "rule": shard.rule,
                    "started": start,
                    "seconds": time.time() - start,
                }
            )
            if (root / shard.log).is_file():
                with (root / shard.log).open("a") as fh:
                    fh.write(f"\n[score-here] made on {json.dumps(record)}\n")
            if self.stop.is_set() or job.status == "lost":
                raise StoppedError
            stage = (
                f"{self.s.host_root}/{claims.FOLDER}/stage/{self.token}/{sid}"
            )
            self.link.push(root, files, stage)
            spec = {
                "rel": shard.output,
                "outputs": list(shard.outputs),
                "files": files,
                "logs": [shard.log] if shard.log in files else [],
                "provenance": record,
            }
            answer = self.link.helper(
                "commit",
                self.s.host_root,
                self.link.host.checkout,
                self.token,
                json.dumps(spec),
            )
            job.status = answer["status"]
            if job.status == "committed":
                self.committed.append(shard.output)
                self.say(f"{shard.label}: handed back")
            else:
                self.say(f"{shard.label}: not handed back ({job.status})")
            return job.status
        except StoppedError:
            job.status = "stopped"
            return "stopped"
        except Exception as err:
            job.status = "failed"
            self.failed.append(shard.output)
            kept = keep_rule_log(root, shard, log)
            where = f" (its rule's log: {kept})" if kept else ""
            self.say(f"{shard.label}: failed: {err}{where}")
            with contextlib.suppress(Exception):
                self.link.helper(
                    "release", self.s.host_root, self.token, shard.output
                )
            return "failed"
        finally:
            shutil.rmtree(root, ignore_errors=True)
            with self.lock:
                self.jobs.pop(shard.output, None)

    def shutdown(self) -> None:
        """End every job here and drop this run's claims on the host."""
        self.stop.set()
        with self.lock:
            jobs = list(self.jobs.values())
        for job in jobs:
            self._kill(job)
        self.release()
        shutil.rmtree(self.s.root / "jobs", ignore_errors=True)


def run(
    session: Session,
    planner: Callable[[], Plan],
    jobs: int,
    mem_mb: int,
    until: datetime | None = None,
    beat: float = BEAT,
    replan: float = REPLAN,
) -> int:
    """Run the host's left shards here; return 0 if none failed.

    At most `jobs` at once, within `mem_mb` (`JOB_MB` each). Stops when
    nothing is left (with `until`, it looks again every `replan` seconds
    until then), at `until`, or when `session.stop` is set (a signal).
    However it stops, every job here ends and every claim is dropped. A
    shard that fails is not tried again in this run.
    """
    threads: dict[str, tuple[threading.Thread, Shard]] = {}
    tried: set[str] = set()
    queue: list[Shard] = []
    last_beat, last_plan = time.time(), 0.0

    def fresh() -> list[Shard]:
        nonlocal last_plan
        last_plan = time.time()
        try:
            left = planner().left()
        except Exception as err:
            session.say(f"cannot plan ({err}); trying again")
            return []
        return [s for s in left if s.output not in tried]

    try:
        while not session.stop.is_set():
            now = time.time()
            if until is not None and datetime.now() >= until:
                session.say(f"it is {until:%H:%M}: stopping")
                break
            for key in [k for k, (t, _) in threads.items() if not t.is_alive()]:
                threads.pop(key)
            if now - last_beat >= beat:
                with contextlib.suppress(Exception):
                    session.beat()
                last_beat = now
            if not queue and (not threads or now - last_plan >= replan):
                if not threads and last_plan and until is None and not tried:
                    break
                queue = fresh()
                if not queue and not threads:
                    if until is None:
                        break
                    left = (until - datetime.now()).total_seconds()
                    session.stop.wait(max(1.0, min(replan, left)))
                    continue
            used = sum(JOB_MB[s.kind] for _, s in threads.values())
            while queue and len(threads) < jobs and not session.stop.is_set():
                shard = queue[0]
                if threads and used + JOB_MB[shard.kind] > mem_mb:
                    break
                queue.pop(0)
                if shard.output in threads or shard.output in tried:
                    continue
                if not session.claim(shard):
                    continue
                tried.add(shard.output)
                t = threading.Thread(
                    target=session.run_one, args=(shard,), daemon=True
                )
                threads[shard.output] = (t, shard)
                used += JOB_MB[shard.kind]
                t.start()
            session.stop.wait(1.0)
    finally:
        session.shutdown()
        for t, _ in threads.values():
            t.join(60)
    return 1 if session.failed else 0


def until_time(text: str, now: datetime | None = None) -> datetime:
    """Return the next time of day `HH:MM` from `now`."""
    now = now or datetime.now()
    hour, _, minute = text.partition(":")
    at = now.replace(
        hour=int(hour), minute=int(minute or 0), second=0, microsecond=0
    )
    return at if at > now else at + timedelta(days=1)


def room(cfg: Mapping[str, str], threads: int) -> tuple[int, int]:
    """Return the most shards at once here and the memory (MB) they share.

    As many as this machine's cores (`flowlib.machine.budget`) hold at
    `threads` each; its memory less `KEEP_MB`.
    """
    budget = machine.budget(cfg)
    jobs = max(1, budget["cores"] // max(1, threads))
    return jobs, max(JOB_MB["validation"], budget["mem_mb"] - KEEP_MB)


def state_file(root: Path) -> Path:
    """Return the record of the run helping from `root` (pid, token)."""
    return root / "session.json"


def stop_session(root: Path, link: Link | None, host_root: str) -> str:
    """Stop the helping run recorded in `root`; return what was done.

    Signals its process (which ends its jobs and drops its claims);
    if it is gone, drops its claims on the host itself.
    """
    path = state_file(root)
    if not path.is_file():
        return "no helping run is recorded here"
    rec = json.loads(path.read_text())
    pid = int(rec.get("pid", 0))
    alive = False
    if pid:
        try:
            os.kill(pid, signal.SIGTERM)
            alive = True
        except ProcessLookupError:
            alive = False
    if alive:
        for _ in range(120):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(1)
    if link is not None and rec.get("token"):
        with contextlib.suppress(Exception):
            link.helper("release", host_root, rec["token"])
    shutil.rmtree(root / "jobs", ignore_errors=True)
    path.unlink(missing_ok=True)
    return "stopped the helping run" if alive else "dropped its claims"


def format_status(plan_: Plan, me: str) -> str:
    """Return the status table: each kind's shards by state, and holders."""
    lines = [f"{'what':<12}" + "".join(f"{s:>10}" for s in STATES)]
    for kind, row in plan_.table().items():
        lines.append(f"{kind:<12}" + "".join(f"{row[s]:>10}" for s in STATES))
    holders: dict[str, int] = {}
    for owner in plan_.holder.values():
        holders[owner] = holders.get(owner, 0) + 1
    for owner, n in sorted(holders.items()):
        lines.append(f"claimed by {owner}: {n}")
    here = sum(1 for s in plan_.shards if s.output in plan_.done_here)
    if here:
        lines.append(f"made by helpers and handed back: {here}")
    if me:
        lines.append(f"(this machine is {me})")
    return "\n".join(lines)


def caffeinate() -> subprocess.Popen[bytes] | None:
    """Keep this machine awake while this process runs (macOS), if it can."""
    if shutil.which("caffeinate") is None:
        return None
    return subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())])


def main(argv: Sequence[str] | None = None) -> int:
    """Run `score-here`, `status` or `stop` (workflow/scripts/score_here.py)."""
    import argparse

    p = argparse.ArgumentParser(prog="score_here")
    p.add_argument("command", choices=("run", "status", "stop"))
    p.add_argument("--host", required=True)
    p.add_argument("--run", default="finetuned")
    p.add_argument("--what", default=",".join(KINDS))
    p.add_argument("--checkpoints", default="")
    p.add_argument("--variant", default="")
    p.add_argument("--jobs", type=int, default=0)
    p.add_argument("--until", default="")
    p.add_argument("--overnight", action="store_true")
    p.add_argument("--awake", action="store_true")
    a = p.parse_args(argv)
    cfg = localconfig.read()
    host = host_of(a.host, cfg)
    base = Path(cfg.get("SCORE_HERE_ROOT") or f"{cfg['ROOT']}/score-here")
    root = base / host.name
    root.mkdir(parents=True, exist_ok=True)
    link = Link(host, sockets())
    kinds = [k.strip() for k in a.what.split(",") if k.strip()]
    if bad := [k for k in kinds if k not in KINDS]:
        raise SystemExit(f"WHAT takes {', '.join(KINDS)}, not {', '.join(bad)}")
    hv = link.values(
        "ROOT",
        "EVAL_SHARDS",
        "GERMANY_SHARDS",
        "VALIDATION_SHARDS",
        "PRECISION",
    )
    host_root = hv["ROOT"]
    if not host_root:
        raise SystemExit(
            f"{host.name}: no ROOT in {host.checkout}'s local config"
        )
    if a.command == "stop":
        print(stop_session(root, link, host_root))
        return 0
    config = workflow_config(a.variant)
    the_run = run_of(config, a.run)
    counts = counts_of(config, hv)
    me = cfg.get("HOST_NAME") or socket.gethostname().split(".")[0]
    checkpoints = [
        int(c.strip().lstrip("n"))
        for c in a.checkpoints.split(",")
        if c.strip()
    ]

    def planner() -> Plan:
        return plan(link, host_root, the_run, counts, kinds, checkpoints, me)

    if a.command == "status":
        print(format_status(planner(), me))
        return 0
    if problem := compute.rsync_problem():
        raise SystemExit(problem)
    if problem := same_code(link, kinds):
        raise SystemExit(f"refusing to score for {host.name}: {problem}")
    if not guarded(link):
        raise SystemExit(
            f"refusing to score for {host.name}: its checkout's shard rules "
            "take no claim (flowlib.claims.guard), so its own jobs could "
            "make the same shards; move its run to code that has it first "
            "(task workflow:update-run)"
        )
    old = state_file(root)
    if old.is_file():
        rec = json.loads(old.read_text())
        try:
            os.kill(int(rec.get("pid", 0)), 0)
            raise SystemExit(
                f"a helping run for {host.name} is running here "
                f"(pid {rec['pid']}); `task workflow:score-here-stop` ends it"
            )
        except (ProcessLookupError, ValueError):
            stop_session(root, link, host_root)
    threads = int(
        cfg.get("SCORE_HERE_THREADS")
        or cfg.get("FORECAST_THREADS")
        or config["forecast"]["threads"]
    )
    settings = Settings(
        root=root,
        host_root=host_root,
        counts=counts,
        variant=a.variant,
        device=cfg.get("SCORE_HERE_DEVICE") or "cpu",
        precision=host_precision(hv),
        threads=threads,
        nice=int(cfg.get("SCORE_HERE_NICE") or 10),
    )
    most, mem_mb = room(cfg, threads)
    jobs = a.jobs or int(cfg.get("SCORE_HERE_JOBS") or 0) or most
    until = None
    if a.until:
        until = until_time(a.until)
    elif a.overnight:
        until = until_time(cfg.get("SCORE_HERE_UNTIL") or "07:00")
    awake = caffeinate() if (a.awake or a.overnight) else None

    def say(text: str) -> None:
        print(f"{datetime.now():%H:%M:%S} {text}", flush=True)

    session = Session(link, settings, me, say)
    state_file(root).write_text(
        json.dumps(
            {"pid": os.getpid(), "token": session.token, "host": host.name}
        )
    )

    def on_signal(signum: int, _frame: object) -> None:
        say(f"{signal.Signals(signum).name}: stopping; claims are dropped")
        session.stop.set()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGHUP, on_signal)
    first = planner()
    say(format_status(first, me))
    say(
        f"{len(first.left())} shards left for {host.name}; {jobs} at once on "
        f"{settings.device} at {settings.precision} with {threads} threads "
        "each" + (f", until {until:%a %H:%M}" if until else "")
    )
    try:
        rc = run(session, planner, jobs, mem_mb, until)
    finally:
        state_file(root).unlink(missing_ok=True)
        if awake is not None:
            awake.terminate()
    say(
        f"handed back {len(session.committed)}, failed {len(session.failed)}; "
        "nothing of this run is left claimed"
    )
    return rc


if __name__ == "__main__":
    sys.exit(main())
