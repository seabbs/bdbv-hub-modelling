# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""The HPC's base forecast of a hub round, kept in the round's release.

    python -m bdbvhub.store.round_forecast --store DIR --pin ORIGIN=RELEASE

CI cannot run Chronos-3 base, so the round's fine-tuned forecast is made
on a GPU host (`task workflow:hub-forecast`) and uploaded as an asset
(`asset_name`) of the round's own checkpoint release,
`foundation-hub-submission-<date>` (`task workflow:hub-forecast-upload`).
The submission runs this after each fetch of the fit store, which puts the
forecast in the fetched copy, where `store.round_size` and `fit-store
unpack` read it. The store artifact itself is left as it is, so no prune
drops the forecast.

Only the forecast at the base key of this code, data and release
(`base_key`), made without error, is taken (`problem`). Anything else is
ignored with a warning, and the round submits the small checkpoint's
forecast.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final

from bdbvhub.store import store
from nowcastbdbv.data.tidy import load_daily, load_delays, load_target
from nowcastbdbv.data.zones import load_zone_data
from nowcasteval.backtest import load_config
from nowcastfoundation.backends import chronos3 as backend3
from nowcastfoundation.forecaster import FINETUNED_ENV, HUB_RELEASE_PREFIX
from nowcastutils import endpoints
from nowcastutils.base import ForecastTask

__all__ = [
    "add",
    "asset_name",
    "base_key",
    "current_key",
    "load_tasks",
    "problem",
    "split_pin",
]

REPO: Final = "seabbs/bdbv-hub-modelling"
"""Repository of the round releases, unless GITHUB_REPOSITORY is set."""

MODEL: Final = store.ROUND_MODELS[0]
"""The model whose forecast a round's release holds."""

ASSET_PREFIX: Final = f"{MODEL}-forecast-"
"""The start of a forecast asset's name."""

WAITS: Final = (5, 15)
"""Seconds before each further try of a GitHub request."""


def split_pin(pin: str) -> tuple[str, str]:
    """Return the origin and release of an `<origin>=<release>` pin."""
    origin, _, release = pin.partition("=")
    if not re.fullmatch(r"\d{4}-\d\d-\d\d", origin) or not release.startswith(
        HUB_RELEASE_PREFIX
    ):
        raise ValueError(
            f"{pin!r} is not <origin>={HUB_RELEASE_PREFIX}<reference date>."
        )
    return origin, release


def asset_name(origin: str, key: str) -> str:
    """Return the release asset holding the forecast at `origin` and `key`."""
    return f"{ASSET_PREFIX}{origin}-{key}.json.gz"


@contextmanager
def _environ(values: Mapping[str, str]) -> Iterator[None]:
    """Set environment variables inside the block."""
    old = dict(os.environ)
    os.environ.update(values)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(old)


def base_key(
    tasks: Mapping[str, ForecastTask],
    pin: str,
    sampler: Mapping[str, Any],
    code: str,
) -> str:
    """Return the key of the base forecast of a pin's release at its origin.

    The key `store.round_size` looks up, whatever size and checkpoint the
    environment sets.

    Parameters
    ----------
    tasks : mapping
        `store.origin_tasks`.
    pin : str
        `<origin>=<release>` (`store.ROUND_ENV`).
    sampler : mapping
        `store.samplers`.
    code : str
        `store.code_digest` of the model.

    Returns
    -------
    str
    """
    origin, release = split_pin(pin)
    env = {
        backend3.SIZE_ENV: backend3.SIZE,
        store.ROUND_ENV: pin,
        FINETUNED_ENV: release,
    }
    with _environ(env):
        keys = store.current_keys(
            {origin: tasks[origin]}, [MODEL], sampler, code
        )
    return keys[(MODEL, origin)]


def load_tasks(data: Path | str) -> dict[str, ForecastTask]:
    """Return the store's task at each origin from the tidy data `data`."""
    return store.origin_tasks(
        load_target(data),
        load_delays(data),
        load_config(),
        load_daily(data),
        load_zone_data(data),
    )


def current_key(pin: str, tasks: Mapping[str, ForecastTask]) -> str:
    """Return `base_key` for the checkout in the working directory."""
    return base_key(tasks, pin, store.samplers(), store.code_digest(MODEL))


def problem(path: Path | str, pin: str, key: str) -> str:
    """Return why a forecast file is not a pin's at `key`, "" if it is.

    It must be the model's stored fit at the pin's origin and `key`, made
    without error by the pin's release.
    """
    origin, release = split_pin(pin)
    try:
        stored = store.read_fit(path)
        meta = stored.meta
        got = {k: meta[k] for k in ("model", "origin", "key", "status")}
        text = stored.files.get(store.CHECKPOINT_FILE)
        tag = json.loads(base64.b64decode(text))["tag"] if text else None
    except (OSError, EOFError, ValueError, KeyError, TypeError) as err:
        return f"it cannot be read as a stored fit ({err!r})"
    if got["status"] != "ok":
        return f"its forecast {got['status']} ({meta.get('error')})"
    for name, want in (("model", MODEL), ("origin", origin), ("key", key)):
        if got[name] != want:
            return f"its {name} is {got[name]}, not {want}"
    if tag != release:
        return f"it was made by the checkpoint {tag}, not {release}"
    return ""


def _warn(message: str) -> bool:
    print(f"::warning::{message}")
    return False


def _tried(call: Callable[[], Any], sleep: Callable[[float], object]) -> Any:
    """Return `call()`, tried again after each of `WAITS` if `gh` fails."""
    for wait in WAITS:
        try:
            return call()
        except RuntimeError:
            sleep(wait)
    return call()


def add(
    where: Path | str,
    pin: str,
    key: str,
    *,
    repo: str | None = None,
    run: endpoints.Run = subprocess.run,
    sleep: Callable[[float], object] = time.sleep,
) -> bool:
    """Put the pin's base forecast from its release in the store `where`.

    Prints what it did. A release with no forecast at `key`, a file that
    is not that forecast (`problem`) and a GitHub that cannot be reached
    leave the store as it is, with a warning.

    Parameters
    ----------
    where : pathlib.Path or str
        The fetched store.
    pin : str
        `<origin>=<release>`.
    key : str
        `base_key`.
    repo : str, optional
        The repository of the release.
    run : callable
        Runs `gh`, as `subprocess.run`.
    sleep : callable
        Waits between tries.

    Returns
    -------
    bool
        Whether the store now holds it.
    """
    origin, release = split_pin(pin)
    repo = repo or os.environ.get("GITHUB_REPOSITORY") or REPO
    name = asset_name(origin, key)
    try:
        have = _tried(lambda: endpoints.gh_assets(run, repo, release), sleep)
        if name not in have:
            others = sorted(n for n in have if n.startswith(ASSET_PREFIX))
            other = (
                f"; it holds {', '.join(others)}, of other code, data or "
                "checkpoint, which are ignored"
                if others
                else ""
            )
            return _warn(f"{release} holds no base forecast {name}{other}.")
        with tempfile.TemporaryDirectory() as tmp:
            got = _tried(
                lambda: endpoints.gh_download(
                    run, repo, release, name, Path(tmp)
                ),
                sleep,
            )
            why = problem(got, pin, key)
            if why:
                return _warn(f"{name} of {release} is ignored: {why}.")
            path = store.store_path(where, MODEL, origin, key)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(got, path)
    except (FileNotFoundError, RuntimeError) as err:
        return _warn(f"No base forecast read from {release}: {err}.")
    print(f"Base forecast {name} of {release} added to {where}.")
    return True


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return the exit code, 0 whatever was found."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", required=True, help="the fetched store")
    parser.add_argument("--pin", required=True, help="<origin>=<release>")
    parser.add_argument(
        "--data", default=os.environ.get("BDBV_DATA_DIR", "data")
    )
    args = parser.parse_args(argv)
    origin, _ = split_pin(args.pin)
    tasks = load_tasks(args.data)
    if origin not in tasks:
        _warn(f"{origin} is not among the store's origins, {list(tasks)}.")
        return 0
    add(args.store, args.pin, current_key(args.pin, tasks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
