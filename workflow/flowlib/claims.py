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
- `kept/<key>/`: hard links of a grouped GPU job's finished shard, put
  back when a retry of its job in the same run comes to it (`kept`).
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
    reuse ROOT TEMPLATE INPUT... -- OUTPUT...  put back a kept shard (10)
    keep ROOT TEMPLATE INPUT... -- OUTPUT...   keep a finished shard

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


def _strict(command: str) -> str:
    """Return shell that runs `command` and sets `rc` to its exit code.

    In a subshell of its own with `set -e`, so it stops at its first
    failing command, and outside any `||`, where `set -e` would not
    hold. `rc` is then the code of whatever failed, even within a `&&`
    list, which `set -e` lets pass, or a signal's 128 + its number.
    """
    return f"set +e; ( set -e; {command} ); rc=$?; set -e"


def guard(root: str, command: str, output: str = "{output}") -> str:
    """Return a shard rule's shell `command` behind the claim guard.

    The job runs `command` only when `take` gives it the shard; a
    helper's committed result stands for it otherwise. Either way it
    drops its claim when it ends, then fails with `command`'s exit code
    where `command` failed anywhere, even within a `&&` list, which
    `set -e` lets pass. `output` is the rule's one output, or the named
    one that stands for the shard where it has several.
    """
    me = "python3 workflow/flowlib/claims.py"
    r = shlex.quote(root)
    return (
        f"rc=0; {me} take {r} {output} || rc=$?; "
        f'if [ "$rc" -eq 0 ]; then {_strict(command)}; '
        f'elif [ "$rc" -ne {ADOPTED} ]; then exit "$rc"; else rc=0; fi; '
        f"{me} untake {r} {output}; "
        'if [ "$rc" -ne 0 ]; then exit "$rc"; fi'
    )


# A group job's finished shards, kept for its retry. Snakemake removes
# the outputs of every job in a failed group job, the finished shards'
# too; their hard links here let the retry put them back rather than run
# them again (flowlib.compute.turn_shell).

RUN = "BDBV_RUN_ID"
"""The environment variable naming the run: set by the Snakemake that
plans the jobs and passed to each of them (rules/common.smk)."""

KEEP_S = 7 * 86400.0
"""Seconds a kept shard stays before a later keep removes it."""


def _stat(path: str) -> list[int] | None:
    try:
        st = Path(path).stat()
    except OSError:
        return None
    return [st.st_size, st.st_mtime_ns]


def _digest(path: Path) -> list[int | str] | None:
    """Return a kept file's size and SHA-256, or None if it is gone.

    Not its modification time: Snakemake touches a job's outputs after
    it ends, and a hard link shares them.
    """
    h = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        size = path.stat().st_size
    except OSError:
        return None
    return [size, h.hexdigest()]


def kept_key(
    run: str, template: str, inputs: list[str], outputs: list[str]
) -> str | None:
    """Return the key a shard is kept under, or None with no run.

    It holds the run, the shard's command before Snakemake fills it in
    (`template`), its inputs as they are now and its outputs, so a kept
    shard stands only for the same command on the same inputs in the
    same run: a retry of its group job.
    """
    if not run:
        return None
    ident = [
        run,
        template,
        [[str(Path(f).absolute()), _stat(f)] for f in inputs],
        [str(Path(f).absolute()) for f in outputs],
    ]
    return hashlib.sha256(json.dumps(ident).encode()).hexdigest()[:32]


def _files(path: Path) -> list[str]:
    """Return the files of an output: itself, or those under a folder."""
    if path.is_dir():
        return sorted(
            str(f.relative_to(path)) for f in path.rglob("*") if f.is_file()
        )
    return [""]


def _prune(folder: Path, now: float) -> None:
    for entry in folder.iterdir() if folder.is_dir() else []:
        rec = _read(entry / "record.json")
        when = rec.get("kept", 0.0) if rec else entry.stat().st_mtime
        if now - float(when) > KEEP_S:
            shutil.rmtree(entry, ignore_errors=True)


def keep(root: str, key: str | None, outputs: list[str]) -> bool:
    """Keep a finished shard's outputs under `key`; return whether kept.

    Called only once the shard's command has ended well. The links go
    into a temporary folder renamed into place with its record last, so
    a keep stopped part way leaves nothing `reuse` takes.
    """
    if key is None:
        return False
    folder = _folder(root) / "kept"
    final = folder / key
    if (final / "record.json").is_file():
        return True
    now = time.time()
    folder.mkdir(parents=True, exist_ok=True)
    _prune(folder, now)
    tmp = folder / f".{key}.{os.getpid()}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    entries = []
    for i, out in enumerate(outputs):
        path = Path(out)
        if not path.exists():
            shutil.rmtree(tmp, ignore_errors=True)
            return False
        files = {}
        for name in _files(path):
            src = path / name if name else path
            dst = tmp / str(i) / name if name else tmp / str(i)
            _link(src, dst)
            files[name] = _digest(dst)
        entries.append({"path": str(Path(out).absolute()), "files": files})
    _write(tmp / "record.json", {"kept": now, "outputs": entries})
    try:
        tmp.rename(final)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
    return (final / "record.json").is_file()


def reuse(root: str, key: str | None, outputs: list[str]) -> bool:
    """Put a kept shard's outputs back; return whether it was kept whole.

    A kept file that changed since it was kept (its size or contents)
    makes the whole shard run again.
    """
    if key is None:
        return False
    kept = _folder(root) / "kept" / key
    rec = _read(kept / "record.json")
    paths = [str(Path(f).absolute()) for f in outputs]
    if not rec or [e["path"] for e in rec["outputs"]] != paths:
        return False
    for i, entry in enumerate(rec["outputs"]):
        for name, stat in entry["files"].items():
            stored = kept / str(i) / name if name else kept / str(i)
            if stat is None or _digest(stored) != stat:
                shutil.rmtree(kept, ignore_errors=True)
                return False
    for i, entry in enumerate(rec["outputs"]):
        for name in entry["files"]:
            stored = kept / str(i) / name if name else kept / str(i)
            dst = Path(entry["path"]) / name if name else Path(entry["path"])
            if not dst.exists():
                _link(stored, dst)
    print(f"{outputs[0]}: put back as kept for this retry", file=sys.stderr)
    return True


def kept(root: str, command: str) -> str:
    """Return a shard rule's shell `command` behind the keep store.

    The job puts the shard's outputs back if it was kept in this run
    (`reuse`), and else runs `command` and, once it has ended well,
    keeps them (`keep`). A command that fails anywhere, even within a
    `&&` list, which `set -e` lets pass, fails the shell with its exit
    code and keeps nothing.
    """
    me = "python3 workflow/flowlib/claims.py"
    template = hashlib.sha256(command.encode()).hexdigest()[:16]
    args = f"{shlex.quote(root)} {template} {{input}} -- {{output}}"
    return (
        f"rc=0; {me} reuse {args} || rc=$?; "
        f'if [ "$rc" -eq 0 ]; then {_strict(command)}; '
        f'if [ "$rc" -ne 0 ]; then exit "$rc"; fi; {me} keep {args}; '
        f'elif [ "$rc" -ne {ADOPTED} ]; then exit "$rc"; fi'
    )


def _kept_args(args: list[str]) -> tuple[str, str | None, list[str]]:
    """Split `ROOT TEMPLATE INPUT... -- OUTPUT...`; return the key's parts."""
    root, template, rest = args[0], args[1], args[2:]
    cut = rest.index("--")
    inputs, outputs = rest[:cut], rest[cut + 1 :]
    key = kept_key(os.environ.get(RUN, ""), template, inputs, outputs)
    return root, key, outputs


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
    elif cmd == "reuse":
        return ADOPTED if reuse(*_kept_args(args)) else 0
    elif cmd == "keep":
        try:
            keep(*_kept_args(args))
        except OSError as err:
            print(f"not kept for a retry: {err}", file=sys.stderr)
        return 0
    else:
        print(f"unknown command {cmd}", file=sys.stderr)
        return 2
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
