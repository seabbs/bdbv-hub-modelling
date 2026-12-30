"""Go from training to the development paper (`task workflow:all`).

    python3 workflow/scripts/run_all.py [--runs "A B"] [--variant V]
        [--ref R] [--root DIR] [--share S] [--parallel-runs N] [--restart]

It looks at how the run stands where it lives (`flowlib.controllerstate`)
and does what is left:

- not started: starts it, as `hpc.py train` does;
- queued or running: serves the dashboard and waits, asking the host
  once every five minutes over one ssh connection. With
  `DASHBOARD_EVERY` set it also publishes the dashboard (`Public`);
- finished: brings the results home (`hpc.py results`) and builds the
  development paper (`task workflow:paper`);
- failed or stopped: says so, and where to look. `--restart` starts it
  again;
- trained, but its paper stage (`flowlib.paperstage`) did not finish:
  says so, and how to run that stage alone.

Interrupted, it leaves a run on a cluster going, and the next call picks
up from there. With CLUSTER empty the run trains here, in this process.

It never reads the held-out data or submits to the hub, and uploads only
the dashboard's public copy, where `DASHBOARD_EVERY` asks for it: the
paper is always the development one, the test round stays on the host and
AUTO_RELEASE is off for what it starts.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import hpc
from flowlib import controllerstate, localconfig, paperstage

EVERY = 300
"""Seconds between looks at a live run."""

SOON = 60
"""Seconds before a second look, where a run has just gone: a shared
disk may show its record late."""

LOOKS = 10
"""The second looks after a dropped connection cut a submit short, as the
host may still be readying its checkout."""

TRIES = 12
"""The times the results are copied, `EVERY` seconds apart, where the
connection drops."""

SSH = (
    "-o", "ConnectTimeout=30",
    "-o", "ServerAliveInterval=15",
    "-o", "ServerAliveCountMax=4",
)  # fmt: skip
"""An ssh connection a sleeping laptop dropped ends, not hangs."""

DROPPED = 255
"""ssh's exit code where the connection failed."""

TARGET = "finetune"
"""What trains the runs, and all that runs where they train here. On a
host it is `train`'s own default, with the paper stage."""


class UnseenError(RuntimeError):
    """How the run stands could not be read; the message says why."""


def look(cfg: Mapping[str, str]) -> dict[str, Any]:
    """Return how the run stands, from the machine it lives on.

    One ssh connection where that is another host.

    Raises
    ------
    UnseenError
        If the host or its Slurm does not answer, which says nothing of
        the run.
    """
    shell = hpc.state_shell()
    if there := hpc.where(cfg):
        ssh, *rest = hpc.on_cluster(*there, shell)
        command = [ssh, *SSH, *rest]
    else:
        command = ["bash", "-c", shell]
    try:
        got = subprocess.run(
            command,
            cwd=hpc.CHECKOUT, capture_output=True, text=True, timeout=180,
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        raise UnseenError("no answer in 3 minutes") from None
    found = controllerstate.parse(got.stdout or "")
    if got.returncode or found is None:
        why = (got.stderr or "").strip().splitlines()
        raise UnseenError(why[-1] if why else f"exit {got.returncode}")
    return found


class Dashboard:
    """The dashboard served beside the wait (`hpc.py dashboard`)."""

    def __init__(self, cfg: Mapping[str, str]) -> None:
        self.address = cfg.get("DASHBOARD_HOST") or "127.0.0.1"
        self.port = int(cfg.get("DASHBOARD_PORT") or 8765)
        self.process: subprocess.Popen[bytes] | None = None
        self.said = False

    def taken(self) -> bool:
        """Return whether something serves on its port already."""
        try:
            socket.create_connection((self.address, self.port), 2).close()
        except OSError:
            return False
        return True

    def keep(self) -> None:
        """Start it unless it, or another one, is serving."""
        if self.process is not None and self.process.poll() is None:
            return
        if self.taken():
            if not self.said:
                print(f"http://{self.address}:{self.port}/ is served already.")
            self.said = True
            return
        self.process = subprocess.Popen(
            [sys.executable, "workflow/scripts/hpc.py", "dashboard"],
            cwd=hpc.CHECKOUT,
            stdin=subprocess.DEVNULL,
            env={**os.environ, "RSYNC_RSH": " ".join(["ssh", *SSH])},
        )

    def stop(self) -> None:
        """End it; it ends its own server (`hpc.main`)."""
        if self.process is None or self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(10)
        except subprocess.TimeoutExpired:
            self.process.kill()


class Public:
    """The dashboard's public copy, published beside the wait.

    Off unless `DASHBOARD_EVERY` in config/local.env gives the minutes
    between copies. Each is made by `hpc.py publish` in a process of its
    own, so it never holds up the wait, and one that fails is made again
    at its next turn.
    """

    def __init__(self, cfg: Mapping[str, str]) -> None:
        given = (cfg.get("DASHBOARD_EVERY") or "").strip()
        try:
            self.every = 60 * float(given or 0)
        except ValueError:
            raise SystemExit(
                f"DASHBOARD_EVERY: {given!r} is not a number of minutes"
            ) from None
        self.process: subprocess.Popen[bytes] | None = None
        self.last = float("-inf")

    def busy(self) -> bool:
        """Return whether a copy is being made."""
        return self.process is not None and self.process.poll() is None

    def keep(self) -> None:
        """Start a copy if one is due and none is being made."""
        now = time.monotonic()
        if self.every <= 0 or self.busy() or now - self.last < self.every:
            return
        self.last = now
        self.process = subprocess.Popen(
            [sys.executable, "workflow/scripts/hpc.py", "publish"],
            cwd=hpc.CHECKOUT,
            stdin=subprocess.DEVNULL,
        )

    def finish(self) -> None:
        """Make one last copy, of the finished run, and wait for it."""
        if self.every <= 0:
            return
        if self.busy() and self.process is not None:
            self.process.wait()
        self.last = float("-inf")
        self.keep()
        if self.process is not None and self.process.wait():
            print("The dashboard's last copy was not published.")

    def stop(self) -> None:
        """End a copy being made."""
        if self.busy() and self.process is not None:
            self.process.terminate()


def explain(stage: str, found: Mapping[str, Any]) -> str:
    """Return why a run at `stage` is not carried on, and where to look."""
    record = found.get("record") or {}
    given = os.environ.get(hpc.HOST_ROOT, "")
    root = f" ROOT={given}" if given else ""
    if stage == "coordinator":
        return (
            "A coordinator (task workflow:run) runs where the run lives. It "
            "goes on until it is stopped, so its end cannot be waited for. "
            f"Once task workflow:status{root} shows the runs done, end it "
            f"with task workflow:stop{root} and call this again."
        )
    what = {
        "failed": "The run failed",
        "stopped": "The run stopped before it finished",
        "unrecorded": "An earlier run here left no record of how it ended",
    }[stage]
    lines = [
        what
        + (f" ({record['at']})" if record.get("at") else "")
        + (f"; Slurm says {found['slurm']}" if found.get("slurm") else "")
        + ". It is not started again.",
        f"Look with: task workflow:logs{root}, task workflow:status{root}",
    ]
    if found.get("log"):
        lines.append(f"Its controller's log: {found['log']}")
    lines.append(f"Start it again with: task workflow:all{root} RESTART=1")
    return "\n".join(lines)


def unpapered(
    o: argparse.Namespace, cfg: Mapping[str, str], found: Mapping[str, Any]
) -> str:
    """Return why a trained run's paper is not built here, or nothing.

    Its paper stage did not finish on the host, so building it here would
    make all of that stage's results on this machine. Some runs, a
    variant's and a run here have no such stage (`hpc.train`).
    """
    record = found.get("record") or {}
    if hpc.where(cfg) is None or o.runs or o.variant:
        return ""
    if paperstage.PAPER in (record.get("done") or ()):
        return ""
    state = record.get("state")
    if not state or record.get("stage") != paperstage.PAPER:
        how = "has not run"
    else:
        how = "failed" if state == "failed" else "stopped"
    # A checkout of a REF is named by its commit. Another commit's would
    # not have the files the stage has made.
    commit = str(record.get("commit") or "")
    at_ref = commit and str(record.get("checkout") or "").endswith(
        f"-{commit[:12]}"
    )
    ref = commit if at_ref else o.ref
    given = os.environ.get(hpc.HOST_ROOT, "")
    root = f" ROOT={given}" if given else ""
    again = (f" REF={ref}" if ref else "") + root
    lines = [
        f"Training finished, but the paper stage {how}. Nothing is copied "
        "or built here.",
        f"Look with: task workflow:logs{root}, task workflow:status{root}",
    ]
    if found.get("log"):
        lines.append(f"Its controller's log: {found['log']}")
    lines.append(
        "Run that stage alone with: task workflow:train "
        f"TARGET={paperstage.PAPER}{again}\nThen call this again."
    )
    return "\n".join(lines)


def start(o: argparse.Namespace, cfg: Mapping[str, str]) -> int:
    """Start the run where it lives; here, run it to its end."""
    if hpc.where(cfg) is not None:
        o.once, o.target = True, ""  # `train` picks its default.
        return int(hpc.train(o))
    for key, value in (
        ("RUNS", o.runs),
        ("VARIANT", o.variant),
        ("PARALLEL_RUNS", o.parallel_runs),
    ):
        if value:
            os.environ[key] = value
    return int(hpc.recorded(TARGET))


def follow(o: argparse.Namespace, cfg: Mapping[str, str]) -> dict[str, Any]:
    """Start the run if it is not, wait for its end and return its state.

    Raises
    ------
    SystemExit
        If it cannot be carried on to its end (`explain`).
    """
    here = hpc.where(cfg) is None
    runs, every = o.runs.split(), hpc.config_train_runs()
    dashboard = Dashboard(cfg)
    public = Public(cfg)
    seen = False  # Its state was read, or it was started, by this call.
    started = False
    said = ""
    again = 0  # The second looks left before a run that has gone is over.
    old = None  # The record before a restart, until the run is seen.
    try:
        while True:
            try:
                found = look(cfg)
            except UnseenError as e:
                if not seen:
                    raise SystemExit(
                        f"How the run stands could not be read: {e}\n"
                        "Nothing was started. If its checkout is not there "
                        "yet: task workflow:setup"
                    ) from None
                print(f"{time.strftime('%H:%M')} not read, trying again: {e}")
                time.sleep(EVERY)
                continue
            seen = True
            stage = controllerstate.stage(found, runs, o.variant, every)
            if stage in controllerstate.LIVE:
                if stage != said:
                    print(
                        f"{time.strftime('%H:%M')} the run is {stage}. It "
                        "goes on without this command, which picks up from "
                        "there when called again.",
                        flush=True,
                    )
                said, again, old = stage, 1, None
                dashboard.keep()
                public.keep()
                time.sleep(EVERY)
                continue
            asked = o.restart and stage != "coordinator" and not started
            unmade = stage == "finished" and unpapered(o, cfg, found)
            unseen = old is not None and found.get("record") == old
            if stage == "finished" and not (unmade or asked or unseen):
                if said:  # It ended while this waited.
                    public.finish()
                return found
            if again:
                again -= 1
                time.sleep(SOON)
                continue
            # Here, a run ends with its terminal, so calling again is
            # how it is carried on.
            resumes = here and stage in ("stopped", "unrecorded")
            if started and (unseen or stage in ("new", "other")):
                raise SystemExit(
                    "The run did not start. Look with: "
                    "task workflow:status, then call this again."
                )
            if started or not (stage in ("new", "other") or resumes or asked):
                raise SystemExit(unmade or explain(stage, found))
            if stage == "other":
                print("The run that finished here had other options.")
            started = True
            if here:
                dashboard.keep()
            code = start(o, cfg)
            if here:
                continue  # Its record says how it ended.
            old = found.get("record") or None
            again = 2  # A controller outside Slurm takes a moment.
            if code == DROPPED:
                print("The connection dropped as it was submitted; looking.")
                again = LOOKS
            elif code:
                raise SystemExit(code)
    finally:
        dashboard.stop()
        public.stop()


def bring_home(found: Mapping[str, Any]) -> int:
    """Copy the results here (`hpc.results`), again if the line drops."""
    checkout = (found.get("record") or {}).get("checkout") or ""
    os.environ["RSYNC_RSH"] = " ".join(["ssh", *SSH])
    code = 1
    for left in reversed(range(TRIES)):
        try:
            code = int(hpc.results(checkout=checkout))
        except subprocess.CalledProcessError as e:
            code = e.returncode
        # 1 is a run here with other checkpoints, which it has named.
        if code in (0, 1) or not left:
            break
        print(f"The results are not all here (exit {code}); trying again.")
        time.sleep(EVERY)
    return code


def paper_config(base: Path) -> Path:
    """Write the paper's settings for results under `base`; return the file.

    What the paper makes from the runs goes there, so neither reads nor
    replaces what it made of this machine's own.
    """
    overlay = {
        "results": f"{base}/paper/results",
        "germany": {"results": f"{base}/results/germany"},
        "synthetic": {
            "forecasts": {
                "development": f"{base}/output/paper/synthetic-dev.csv.gz"
            }
        },
    }
    path = base / "paper.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(overlay, indent=1) + "\n")
    return path


def paper(o: argparse.Namespace, cfg: Mapping[str, str]) -> int:
    """Build the development paper, training nothing more for it."""
    env = {k: v for k, v in os.environ.items() if k != "RUNS"}
    if o.variant:
        env["VARIANT"] = o.variant
    if own := hpc.home_env(cfg):
        env |= own
        env["PAPER_CONFIG"] = str(paper_config(hpc.home_of(cfg)[1]))
    if hpc.where(cfg) is not None or o.runs:
        # It reads the runs that trained, and asks for no other
        # checkpoint (workflow/README.md, "Run on a Slurm cluster").
        kept = [t for t in cfg["TARGETS"].split() if t != TARGET]
        env["TARGETS"] = " ".join(kept) or "score"
    # On the command line, so a MODE in the environment is not read.
    command = ["task", "workflow:paper", "MODE=development"]
    return subprocess.run(command, cwd=hpc.CHECKOUT, env=env).returncode


def options(argv: Sequence[str]) -> argparse.Namespace:
    """Return the options: `hpc.py train`'s, and `--restart`."""
    p = argparse.ArgumentParser(prog="run_all.py")
    p.add_argument("--restart", action="store_true")
    mine, rest = p.parse_known_args(argv)
    o = hpc._options(rest)
    o.restart = mine.restart
    o.runs = o.runs or o.run
    return o


def refusal(o: argparse.Namespace, cfg: Mapping[str, str]) -> str:
    """Return why it cannot go from training to the paper, or nothing."""
    if bad := hpc.unknown_runs(o.runs):
        return (
            f"No run {', '.join(bad)} in workflow/config.yaml; its runs: "
            f"{', '.join(hpc.config_runs())}"
        )
    if o.fresh:
        return (
            "FRESH moves training aside, once: give it to task "
            "workflow:train, then call this to wait for that run."
        )
    if hpc.where(cfg) is not None:
        return ""
    if hpc.slurm(cfg):
        return (
            "This is the cluster: the paper is not built on its login node. "
            "Call this from the machine whose CLUSTER names it, or start "
            "the run alone with task workflow:train."
        )
    if o.ref:
        return "REF names a commit for the host CLUSTER names; none is set."
    if TARGET not in cfg["TARGETS"].split():
        return (
            "TARGETS leaves out finetune, so this machine does not train. "
            "Set CLUSTER to where the run lives, or build the paper alone "
            "with task paper."
        )
    return ""


def main(argv: list[str] | None = None) -> int:
    """Go from training to the paper; return the exit code."""
    o = options(sys.argv[1:] if argv is None else argv)
    cfg = localconfig.read()
    if why := refusal(o, cfg):
        print(why, file=sys.stderr)
        return 2
    if o.root:
        # Each command after it, the dashboard's too, acts on that ROOT.
        hpc.use_root(o.root)
        cfg = localconfig.read()
    # Nothing here uploads, whatever this machine opts in to.
    os.environ["AUTO_RELEASE"] = "off"
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        found = follow(o, cfg)
        commit = str((found.get("record") or {}).get("commit") or "")[:12]
        print(
            f"The run finished{f' at commit {commit}' if commit else ''}. "
            "To train again: RESTART=1.",
            flush=True,
        )
        if hpc.where(cfg) is not None and (code := bring_home(found)):
            print("The results are not home; call this again.", file=sys.stderr)
            return code
        return paper(o, cfg)
    except KeyboardInterrupt:
        print("\nInterrupted. Call this again to pick up from there.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
