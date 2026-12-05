"""Claims on scoring shards, so a host and a helper never run one twice.

A helping machine (`task workflow:score-here`, flowlib.scorehere) runs
some of a host's scoring shards and puts their outputs into the host's
ROOT. Everything it does on the host goes through this file, run there
as `python3 - COMMAND ...` with the file on its stdin, so the host needs
no new code to be helped. The host's own shard jobs call it too
(`guard`), so a shard a helper holds is never run by both.

Under `<ROOT>/.score-here/`:

- `claims/<id>.json`: who holds a shard (its first output, relative to
  ROOT; `shard_id`). A helper's claim is live while its heartbeat is
  newer than `STALE` seconds; a host job's while its shell runs.
- `stage/<token>/`: a helper's finished files, pushed before `commit`.
- `done/<id>/`: hard links of a committed shard's outputs and log, and
  `record.json`, which says which machine made them.
- `provenance.jsonl`: one line per committed shard.
- `lock`: every change takes it (`flock`).

`commit` moves a shard's staged files into place one rename each, its
side files first and its declared outputs last, so Snakemake sees the
shard done only once every file is whole. A helper that lost its claim
(stopped too long, the host took the shard) commits nothing.

Commands (each prints JSON):

    state ROOT CHECKOUT SPEC     what exists, the claims, Snakemake's marks
    claim ROOT CHECKOUT REL OWNER TOKEN
    beat ROOT TOKEN              refresh a helper's claims; those it holds
    release ROOT TOKEN [REL ...] drop a helper's claims (all by default)
    commit ROOT CHECKOUT TOKEN SPEC   move a staged shard into place
    take ROOT OUTPUT             a host job's guard (exit 0 run, 10 done)
    untake ROOT OUTPUT           drop the host job's claim

Standard library only: it runs with the host's own `python3`.
"""

from __future__ import annotations

import base64
import contextlib
import fcntl
import hashlib
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

FOLDER = ".score-here"
"""The claims' folder under ROOT."""

STALE = 900.0
"""Seconds after a helper's last heartbeat that its claim lapses."""

POLL = 30.0
"""Seconds between a host job's looks at a helper's claim it waits on."""

ADOPTED = 10
"""`take`'s exit code when a helper's result stands for the job."""


def shard_id(rel: str) -> str:
    """Return the claim id of a shard: its first output relative to ROOT."""
    return hashlib.sha256(rel.encode()).hexdigest()[:20]


def _folder(root: str | Path) -> Path:
    return Path(root) / FOLDER


@contextlib.contextmanager
def _locked(root: str | Path):
    """Hold `<ROOT>/.score-here/lock` for the block."""
    folder = _folder(root)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock").open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield folder
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _write(path: Path, data: dict) -> None:
    """Write `data` as JSON at `path`, whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, sort_keys=True))
    tmp.replace(path)


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _machine() -> str:
    return socket.gethostname().split(".")[0]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def live(record: dict | None, now: float, stale: float = STALE) -> bool:
    """Return whether a claim still holds.

    A host job's (made on this machine, `pid` set) while its process
    runs; a helper's while its heartbeat is newer than `stale` seconds.
    """
    if not record:
        return False
    if record.get("owner") == "host":
        if record.get("machine") != _machine():
            return now - float(record.get("beat", 0)) < stale
        return _alive(int(record.get("pid", 0)))
    return now - float(record.get("beat", 0)) < stale


def checkouts(checkout: str) -> list[str]:
    """Return `checkout` and the other worktrees of its repository."""
    found = [checkout]
    try:
        got = subprocess.run(
            ["git", "-C", checkout, "worktree", "list", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return found
    for line in got.stdout.splitlines():
        if line.startswith("worktree "):
            path = line.removeprefix("worktree ")
            if path not in found:
                found.append(path)
    return found


def marked(checkout: str) -> set[str]:
    """Return the paths Snakemake marks incomplete in any checkout.

    Every worktree of the repository: the outputs of jobs running now,
    or of jobs stopped hard (as flowlib.updaterun.marked reads one).
    """
    out = set()
    for where in checkouts(checkout):
        folder = Path(where) / ".snakemake" / "incomplete"
        if not folder.is_dir():
            continue
        for f in folder.rglob("*"):
            if not f.is_file():
                continue
            parts = f.relative_to(folder).parts
            b64 = "".join(p[1:] if p.startswith("@") else p for p in parts)
            try:
                path = base64.urlsafe_b64decode(b64).decode()
            except (ValueError, UnicodeDecodeError):
                continue
            if not Path(path).is_absolute():
                path = str(Path(where) / path)
            out.add(os.path.normpath(path))
    return out


def _rel_marked(root: str, checkout: str) -> set[str]:
    base = os.path.normpath(os.path.realpath(root))
    plain = os.path.normpath(root)
    out = set()
    for path in marked(checkout):
        for b in (plain, base):
            if path.startswith(b + os.sep):
                out.add(path[len(b) + 1 :])
    return out


def claims(root: str, now: float, stale: float = STALE) -> dict[str, dict]:
    """Return every claim by id, each with `live` set."""
    out = {}
    for path in sorted((_folder(root) / "claims").glob("*.json")):
        rec = _read(path)
        if rec is None:
            continue
        rec["live"] = live(rec, now, stale)
        out[path.stem] = rec
    return out


def state(root: str, checkout: str, spec: dict) -> dict:
    """Return what the host holds for a helper's plan.

    `spec` names `globs` (matched under ROOT) and `paths` (checked); the
    answer adds the claims, the committed shards and Snakemake's marks.
    """
    now = time.time()
    stale = float(spec.get("stale", STALE))
    base = Path(root)
    globs = {
        g: sorted(str(p.relative_to(base)) for p in base.glob(g))
        for g in spec.get("globs", [])
    }
    exists = [p for p in spec.get("paths", []) if (base / p).exists()]
    done = {}
    for path in sorted((_folder(root) / "done").glob("*/record.json")):
        rec = _read(path)
        if rec is not None:
            done[path.parent.name] = rec
    return {
        "machine": _machine(),
        "time": now,
        "globs": globs,
        "exists": exists,
        "claims": claims(root, now, stale),
        "done": done,
        "incomplete": sorted(_rel_marked(root, checkout)),
    }


def claim(
    root: str, checkout: str, rel: str, owner: str, token: str,
    stale: float = STALE,
) -> str:  # fmt: skip
    """Claim shard `rel` for helper `owner`; return what happened.

    `ok`, or why not: `exists` (its output is there), `running` (a
    Snakemake job marks it) or `taken` (another live claim).
    """
    now = time.time()
    with _locked(root) as folder:
        if (Path(root) / rel).exists():
            return "exists"
        if rel in _rel_marked(root, checkout):
            return "running"
        path = folder / "claims" / f"{shard_id(rel)}.json"
        rec = _read(path)
        if live(rec, now, stale) and rec and rec.get("token") != token:
            return "taken"
        _write(
            path,
            {
                "rel": rel,
                "owner": owner,
                "machine": owner,
                "token": token,
                "since": now,
                "beat": now,
            },
        )
    return "ok"


def beat(root: str, token: str) -> list[str]:
    """Refresh a helper's claims; return the shards it still holds."""
    now = time.time()
    held = []
    with _locked(root) as folder:
        for path in sorted((folder / "claims").glob("*.json")):
            rec = _read(path)
            if rec and rec.get("token") == token:
                rec["beat"] = now
                _write(path, rec)
                held.append(rec["rel"])
    return held


def release(root: str, token: str, rels: list[str] | None = None) -> list[str]:
    """Drop a helper's claims (those of `rels`, else all) and staging."""
    dropped = []
    with _locked(root) as folder:
        for path in sorted((folder / "claims").glob("*.json")):
            rec = _read(path)
            if not rec or rec.get("token") != token:
                continue
            if rels and rec.get("rel") not in rels:
                continue
            path.unlink(missing_ok=True)
            dropped.append(rec["rel"])
        stage = folder / "stage" / token
        if not rels:
            shutil.rmtree(stage, ignore_errors=True)
        else:
            for rel in rels:
                shutil.rmtree(stage / shard_id(rel), ignore_errors=True)
    return dropped


def _place(src: Path, dst: Path, now: float) -> None:
    """Move `src` to `dst` in one rename, dated now.

    Across file systems it is copied beside `dst` first, then renamed.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.utime(src, (now, now))
    try:
        src.replace(dst)
    except OSError:
        tmp = dst.with_name(f".{dst.name}.score-here.tmp")
        shutil.copy2(src, tmp)
        os.utime(tmp, (now, now))
        tmp.replace(dst)
        src.unlink(missing_ok=True)


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def commit(root: str, checkout: str, token: str, spec: dict) -> dict:
    """Move a helper's staged shard into place; return what happened.

    `spec`: `rel` (the shard's first output), `outputs` (its declared
    outputs), `files` (every staged file, relative to ROOT, staged under
    `stage/<token>/<id>/`), `logs` and `provenance`. Refused (`lost`)
    unless the helper still holds the claim, and (`exists`, `running`)
    if the host made or is making the shard. Side files the host already
    has are kept; the declared outputs go in last.
    """
    rel = spec["rel"]
    sid = shard_id(rel)
    base = Path(root)
    now = time.time()
    with _locked(root) as folder:
        stage = folder / "stage" / token / sid
        rec = _read(folder / "claims" / f"{sid}.json")
        outputs = list(spec["outputs"])
        why = None
        if not rec or rec.get("token") != token:
            why = "lost"
        elif any((base / o).exists() for o in outputs):
            why = "exists"
        elif set(outputs) & _rel_marked(root, checkout):
            why = "running"
        missing = [f for f in spec["files"] if not (stage / f).is_file()]
        if why is None and missing:
            why = "incomplete stage: " + ", ".join(missing[:3])
        if why is not None:
            shutil.rmtree(stage, ignore_errors=True)
            if rec and rec.get("token") == token:
                (folder / "claims" / f"{sid}.json").unlink(missing_ok=True)
            return {"status": why, "rel": rel}
        side = [f for f in spec["files"] if f not in outputs]
        kept = []
        for f in side:
            if (base / f).exists() and f not in spec.get("logs", []):
                kept.append(f)
                continue
            _place(stage / f, base / f, now)
        for f in outputs:
            _place(stage / f, base / f, now)
        done = folder / "done" / sid
        shutil.rmtree(done, ignore_errors=True)
        for f in [*outputs, *spec.get("logs", [])]:
            if (base / f).is_file():
                _link(base / f, done / "files" / f)
        record = {
            "rel": rel,
            "outputs": outputs,
            "logs": list(spec.get("logs", [])),
            "committed": now,
            "kept": kept,
            "provenance": spec.get("provenance", {}),
        }
        _write(done / "record.json", record)
        with (folder / "provenance.jsonl").open("a") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
        (folder / "claims" / f"{sid}.json").unlink(missing_ok=True)
        shutil.rmtree(stage, ignore_errors=True)
    return {"status": "committed", "rel": rel, "kept": kept}


def _snakemake_start(pid: int) -> float | None:
    """Return when the Snakemake process above `pid` started, if found.

    Read from /proc (Linux): the first ancestor whose command names
    snakemake. Its DAG was built then.
    """
    for _ in range(12):
        proc = Path(f"/proc/{pid}")
        try:
            cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ")
            stat = (proc / "stat").read_text()
        except OSError:
            return None
        if b"snakemake" in cmd:
            return _started(proc)
        fields = stat.rsplit(")", 1)[1].split()
        pid = int(fields[1])
        if pid <= 1:
            return None
    return None


def _started(proc: Path) -> float | None:
    """Return a process's start time (seconds since the epoch)."""
    try:
        ticks = int((proc / "stat").read_text().rsplit(")", 1)[1].split()[19])
        hz = os.sysconf("SC_CLK_TCK")
        uptime = float(Path("/proc/uptime").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None
    return time.time() - uptime + ticks / hz


def _restore(root: str, sid: str, rec: dict) -> bool:
    """Put a committed shard's outputs and logs back from `done/`."""
    base = Path(root)
    files = _folder(root) / "done" / sid / "files"
    names = [*rec.get("outputs", []), *rec.get("logs", [])]
    if not all((files / f).is_file() for f in rec.get("outputs", [])):
        return False
    for f in names:
        if (files / f).is_file() and not (base / f).exists():
            _link(files / f, base / f)
    return True


def take(
    root: str,
    output: str,
    stale: float = STALE,
    poll: float = POLL,
    started: float | None = None,
) -> int:
    """Guard a host job before it runs shard `output`; return its exit code.

    0: the job runs, holding the shard (its shell's pid). `ADOPTED`: a
    helper's result stands for it, so it does not run: the helper held
    the shard and committed it while the job waited, or committed it
    after this Snakemake planned the job (Snakemake removes a job's
    outputs before it starts, so they are put back from `done/`).
    """
    base = os.path.normpath(root)
    path = os.path.normpath(output)
    rel = path[len(base) + 1 :] if path.startswith(base + os.sep) else path
    sid = shard_id(rel)
    if started is None:
        started = _snakemake_start(os.getppid())
    waited = False
    while True:
        now = time.time()
        with _locked(root) as folder:
            done = _read(folder / "done" / sid / "record.json")
            fresh = done is not None and (
                waited or (started is not None and done["committed"] > started)
            )
            if fresh and (Path(root) / rel).exists():
                return ADOPTED
            if fresh and done is not None and _restore(root, sid, done):
                print(f"{rel}: made by {done.get('provenance', {})}")
                return ADOPTED
            cpath = folder / "claims" / f"{sid}.json"
            rec = _read(cpath)
            if not (live(rec, now, stale) and rec and rec["owner"] != "host"):
                _write(
                    cpath,
                    {
                        "rel": rel,
                        "owner": "host",
                        "machine": _machine(),
                        "pid": os.getppid(),
                        "since": now,
                        "beat": now,
                    },
                )
                if done is not None:
                    shutil.rmtree(folder / "done" / sid, ignore_errors=True)
                return 0
        if not waited:
            print(f"{rel}: waiting for {rec.get('owner')}, which holds it")
            waited = True
        time.sleep(poll)


def untake(root: str, output: str) -> None:
    """Drop the host job's claim on `output` once it ends."""
    base = os.path.normpath(root)
    path = os.path.normpath(output)
    rel = path[len(base) + 1 :] if path.startswith(base + os.sep) else path
    with _locked(root) as folder:
        cpath = folder / "claims" / f"{shard_id(rel)}.json"
        rec = _read(cpath)
        if rec and rec.get("owner") == "host":
            cpath.unlink(missing_ok=True)


def guard(root: str, command: str, output: str = "{output}") -> str:
    """Return a shard rule's shell `command` behind the claim guard.

    The job runs `command` only when `take` gives it the shard; a
    helper's committed result stands for it otherwise. Either way it
    drops its claim when it ends. `output` is the rule's one output, or
    the named one that stands for the shard where it has several.
    """
    me = "python3 workflow/flowlib/claims.py"
    r = shlex.quote(root)
    return (
        f"rc=0; {me} take {r} {output} || rc=$?; "
        f'if [ "$rc" -eq 0 ]; then {command}; '
        f'elif [ "$rc" -ne {ADOPTED} ]; then exit "$rc"; fi; '
        f"{me} untake {r} {output}"
    )


def main(argv: list[str]) -> int:
    """Run one command; print its JSON answer; return the exit code."""
    cmd, args = argv[0], argv[1:]
    out: object
    if cmd == "state":
        out = state(args[0], args[1], json.loads(args[2]))
    elif cmd == "claim":
        stale = float(args[5]) if len(args) > 5 else STALE
        root, co, rel, owner, token = args[:5]
        out = {"status": claim(root, co, rel, owner, token, stale=stale)}
    elif cmd == "beat":
        out = {"held": beat(args[0], args[1])}
    elif cmd == "release":
        out = {"released": release(args[0], args[1], args[2:] or None)}
    elif cmd == "commit":
        out = commit(args[0], args[1], args[2], json.loads(args[3]))
    elif cmd == "take":
        return take(args[0], args[1])
    elif cmd == "untake":
        untake(args[0], args[1])
        return 0
    else:
        print(f"unknown command {cmd}", file=sys.stderr)
        return 2
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
