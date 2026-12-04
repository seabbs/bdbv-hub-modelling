"""Alerts on a training run that has stalled, read as the dashboard runs.

A run's trainer is checked from its stream status and process
(`logs.trainer_state`), and each machine's tick from its status
(`flowlib.runstatus`). Each alert is posted once as a notification line
(`flowlib.notify`, where `NOTIFY` and `MAILBOX` are set), and again only
after it has cleared.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from flowlib import notify
from flowlib.dashboard import logs

STALL_S = 30 * 60
"""Seconds of waiting, or of a trainer with no status, before an alert."""

SKIPPED_ALERT = 0.01
"""Share of skipped fp16 steps past which a run is flagged."""


def _read(path: Path) -> dict:
    try:
        got = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def run_alerts(folder: Path | str, now: float | None = None) -> list[str]:
    """Return the alerts on run `folder`'s trainer."""
    now = time.time() if now is None else now
    name = Path(folder).name
    path = Path(folder) / "train" / "stream-status.json"
    status = _read(path)
    out = []
    text, alive = logs.trainer_state(folder)
    if alive is False:
        out.append(f"{name}: trainer {text}, last at {status.get('stage')}")
    since = status.get("waiting_since")
    if alive and isinstance(since, (int, float)) and now - since > STALL_S:
        out.append(
            f"{name}: {status.get('stage')} for {(now - since) / 60:.0f} min"
        )
    try:
        age = now - path.stat().st_mtime
    except OSError:
        age = None
    if alive and age is not None and age > STALL_S and not since:
        out.append(f"{name}: no trainer status for {age / 60:.0f} min ({text})")
    # A segment saved and the next not started: its batches are missing,
    # or it waits for memory (the Snakemake log and the trainer's log say).
    stage = str(status.get("stage", ""))
    if (
        stage.startswith("stopped at ")
        and alive is None
        and age is not None
        and age > STALL_S
    ):
        out.append(
            f"{name}: GPU idle for {age / 60:.0f} min since"
            f" {stage.removeprefix('stopped at ')}: the next segment has not"
            " started (its batches, or its memory)"
        )
    share = status.get("skipped_share")
    if isinstance(share, (int, float)) and share > SKIPPED_ALERT:
        out.append(
            f"{name}: {status.get('skipped_steps')} fp16 steps skipped, "
            f"{share:.1%} of steps"
        )
    return out


def host_alerts(root: Path | str) -> list[str]:
    """Return the alerts on each machine's tick: skipped or stopped."""
    out = []
    for path in sorted(Path(root, "status").glob("*.json")):
        step = str(_read(path).get("step", ""))
        if step.startswith(("skipped:", "stopped:")):
            out.append(f"{path.stem}: tick {step}")
    return out


def post_new(
    alerts: Sequence[str], cfg: Mapping[str, str], seen: Path
) -> list[str]:
    """Post the alerts not posted while they last held; return them.

    `seen` keeps the alerts that hold now, so one that clears and comes
    back is posted again.
    """
    try:
        before = set(seen.read_text().splitlines())
    except OSError:
        before = set()
    new = [a for a in alerts if a not in before]
    for alert in new:
        notify.post(f"alert: {alert}", cfg)
    seen.parent.mkdir(parents=True, exist_ok=True)
    tmp = seen.with_name(f".{seen.name}.tmp")
    tmp.write_text("".join(f"{a}\n" for a in alerts))
    tmp.replace(seen)
    return new
