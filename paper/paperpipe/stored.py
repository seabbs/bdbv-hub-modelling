"""The paper's host-made outputs, staged locally, released on purpose.

The workflow's hosts make what the Site build cannot: the synthetic
study's forecasts, the fine-tuning runs' progress tables and checkpoint
scores, and the simulation summaries. Each set of them is staged under
the local root (`nowcastutils.endpoints`) as
`<root>/paper-<set>/paper-inputs.tar.gz` (`stage`, rules
`stage_paper_<set>`, target `paper_inputs`); nothing is uploaded. Only
development outputs are staged: `stage` refuses a held-out synthetic
seed, a held-out German date or an Ebola row. `release` uploads a staged
set to its one release, `paper-<set>`, and replaces it only when forced
(`task workflow:release-paper-inputs`).

The paper reads each set with `fetch`, as the output source says: the
staged set first, then the release `paper-<set>`, then the release the
set's old pointer `paper-<set>-main` names (`nowcastutils.pointers`).
It writes a config overlay that points the paper workflow at their files,
so they are inputs there, never jobs. A set found nowhere is left out
with a warning, and what reads it stays pending; a pointer that names no
release fails.

    python -m paperpipe.stored stage SET --heldout JSON --file NAME=PATH...
        --record OUT
    python -m paperpipe.stored release SET... [--force] [--dry-run]
    python -m paperpipe.stored fetch OUT_DIR --overlay OVERLAY [--set SET...]

Site results fetches the `germany` set alone (`--set germany`): our
German development forecasts from the fine-tuning workflow's units
(`germany-units.csv.gz`, `nowcastgermany units`), so the site and the
paper show the same ones.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from nowcastutils import endpoints, pointers

from paperpipe.config import seed_of

PREFIX = "paper-"
"""Every set's release is `paper-<set>`; older ones `paper-<set>-<hash>`."""

SETS = ("synthetic", "finetune", "simulations", "germany")
"""Every set, in the order `fetch` reads them."""

ASSET = "paper-inputs.tar.gz"
"""Each release's one asset."""

REPO = "seabbs/bdbv-hub-modelling"
"""The repository the releases are read from, unless GITHUB_REPOSITORY."""

# Each stored file and the config entry it stands in for.
STORED = {
    "sim-diseases.csv": ("stored", "sim_diseases"),
    "sim-summaries.csv": ("stored", "sim_summaries"),
    "sim-realism.csv": ("stored", "sim_realism"),
    "germany-forecasts.csv.gz": ("stored", "germany_forecasts"),
    "comparison.csv": ("evidence", "checkpoint_scores"),
    "compare-daily.csv": ("evidence", "compare_daily"),
    "block-combinations.csv": ("evidence", "block_combinations"),
}

PROGRESS_TABLES = {
    "loss": "progress/loss.csv",
    "seven_day": "progress/seven-day.csv",
    "horizons": "horizon-scores.csv",
}
"""Each run's progress tables in the `finetune` set, by the progress
step's option, from the run's reports folder (workflow rules run_progress
and horizon_table). Stored as `progress/<run>/<file name>`; the BDBV check
is left out, as it holds Ebola rows."""

# The dates a German row is held out by, as the table guard reads them
# (`paperpipe.config.check_no_heldout`), and `origin` of
# `nowcastgermany`'s own tables: a development origin's targets may run
# past the split.
DATE_COLUMNS = ("origin_date", "nowcast_date", "origin")


def sets(config: Mapping[str, Any], results: str) -> dict[str, dict[str, str]]:
    """Return each set's files: its name in the bundle and where it is made.

    Paths are as the config gives them (`$ROOT` unexpanded in the raw
    config). The examples are the picked simulations' seeds of their
    training round (`synthetic.examples.round` under `rounds_dir`).
    """
    synthetic = config["synthetic"]
    evidence = config.get("evidence") or {}
    picked = synthetic["examples"]
    seeds = sorted(
        {
            str(sim).split("-")[0]
            for sim in [picked["main"], *(s for s, _ in picked["picks"])]
        }
    )
    rounds = config.get("rounds_dir")
    folder = f"{rounds}/r{picked['round']}/sims" if rounds else None
    examples = {}
    for seed in seeds if folder else []:
        examples[f"examples/counts-{seed}.csv.gz"] = (
            f"{folder}/counts-{seed}.csv.gz"
        )
        examples[f"examples/settings-{seed}.csv"] = (
            f"{folder}/settings-{seed}.csv"
        )
    runs_dir = config.get("runs_dir")
    runs = [
        config.get("live_run"),
        *(config.get("comparisons") or {}).values(),
    ]
    # Each paper run's progress tables (workflow rules run_progress and
    # horizon_table).
    progress = {
        f"progress/{run}/{Path(table).name}": (
            f"{runs_dir}/{run}/reports/{table}"
        )
        for run in dict.fromkeys(r for r in runs if r)
        for table in PROGRESS_TABLES.values()
        if runs_dir
    }

    # The checkpoint the `_ft` models loaded: its record and settings, so
    # a build with no run keeps their rows and names it (`overlay`).
    checkpoint = {}
    if record := config.get("finetuned_record"):
        # A checkpoint not staged (a development build's newest saved
        # one) has its settings alone.
        segment = Path(record).parent
        names = dict.fromkeys((Path(record).name, "settings.json"))
        checkpoint = {
            f"checkpoint/{segment.name}/{name}": str(segment / name)
            for name in names
        }

    def file_of(name: str) -> str | None:
        entry = evidence.get(name) or {}
        return entry.get("file")

    found = {
        "synthetic": {
            "synthetic-dev.csv.gz": (
                synthetic["forecasts"]["development"]
                if synthetic["simulations"]["development"]
                else None
            ),
        },
        "finetune": {
            **progress,
            **checkpoint,
            "comparison.csv": file_of("checkpoint_scores"),
            "compare-daily.csv": file_of("compare_daily"),
            "block-combinations.csv": file_of("block_combinations"),
        },
        "germany": {
            # The German benchmark's development table, every model.
            "germany-forecasts.csv.gz": (
                f"{config['germany']['results']}/paper-forecasts.csv.gz"
            ),
            # Our models' rows of it as the fine-tuning workflow's units
            # made them, and the checkpoint they load, which Site results
            # reads (`nowcastgermany units`).
            "germany-units.csv.gz": (
                f"{config['germany']['results']}/forecasts.csv.gz"
            ),
            "germany-units.json": (
                f"{config['germany']['results']}/units.json"
            ),
        },
        "simulations": {
            "sim-diseases.csv": f"{rounds}/report/sim-diseases.csv"
            if rounds
            else None,
            "sim-summaries.csv": f"{results}/evidence/sim-summaries.csv",
            "sim-realism.csv": f"{results}/evidence/sim-realism.csv",
            **examples,
        },
    }
    return {
        name: {k: v for k, v in files.items() if v}
        for name, files in found.items()
    }


def staged_sets(
    config: Mapping[str, Any],
    results: Path | str,
    *,
    synthetic: Any,
    simulations: Any,
    germany: Any,
) -> dict[str, dict[str, str]]:
    """Return the sets a run stages (`sets`), each where it has inputs.

    `synthetic`, `simulations` and `germany` gate their sets, as the
    workflow's development simulations, rounds folder and German results.
    The finetune set is staged with a final run, or with a checkpoint the
    `_ft` models load without one (a pin), so Pages keeps their rows.
    """
    gates = {
        "synthetic": synthetic,
        "finetune": config.get("final_run") or config.get("finetuned_record"),
        "simulations": simulations,
        "germany": germany,
    }
    return {
        name: files
        for name, files in sets(config, results).items()
        if gates[name]
    }


def content_hash(files: Mapping[str, Path | str]) -> str:
    """Return the hash of the files' names and contents."""
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode())
        digest.update(hashlib.sha256(Path(files[name]).read_bytes()).digest())
    return digest.hexdigest()


def tag(set_name: str, files: Mapping[str, Path | str]) -> str:
    """Return the set's release tag for these contents."""
    return f"{PREFIX}{set_name}-{content_hash(files)[:12]}"


def check_development(
    files: Mapping[str, Path | str],
    config: Mapping[str, Any],
    *,
    german: bool = False,
) -> None:
    """Fail if a table holds a held-out row.

    A held-out synthetic seed (in `seed` or a synthetic `location`), a
    German row on or after the held-out date, or an Ebola row. With
    `german` every row is German, as in the German set's tables.
    """
    heldout = config["heldout"]
    seeds = {int(s) for s in heldout["synthetic_seeds"]}
    since = pd.Timestamp(heldout["germany_from"])
    for name, path in files.items():
        if not str(name).endswith((".csv", ".csv.gz")):
            continue
        frame = pd.read_csv(path)
        problems = []
        study = frame.get("study")
        if study is not None and (study == "ebola").any():
            problems.append("Ebola rows")
        if "seed" in frame and frame["seed"].isin(seeds).any():
            problems.append("held-out seeds")
        if "location" in frame:
            synthetic = frame["location"].astype(str).str.match(r"^\d+-\d+$")
            found = frame.loc[synthetic, "location"].map(seed_of)
            if found.isin(seeds).any():
                problems.append("held-out seeds")
        german_rows = pd.Series(german, index=frame.index)
        if study is not None:
            german_rows = german_rows | (study == "germany")
        for column in DATE_COLUMNS:
            if column in frame:
                late = pd.to_datetime(frame[column], errors="coerce") >= since
                if (late & german_rows).any():
                    problems.append(f"German {column} held out")
        if problems:
            raise ValueError(
                f"{name} holds rows that are held out: {', '.join(problems)}."
            )


def bundle(set_name: str, files: Mapping[str, Path | str], out: Path) -> Path:
    """Pack the files with a manifest into `out`/paper-inputs.tar.gz."""
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "set": set_name,
        "tag": tag(set_name, files),
        "files": sorted(files),
    }
    path = out / ASSET
    with tempfile.TemporaryDirectory() as tmp:
        record = Path(tmp) / "manifest.json"
        record.write_text(json.dumps(manifest, indent=2))
        with tarfile.open(path, "w:gz") as tar:
            tar.add(record, arcname="manifest.json")
            for name in sorted(files):
                tar.add(files[name], arcname=name)
    return path


def unpack(bundle_path: Path, folder: Path) -> Path:
    """Unpack a bundle into `folder` (replacing it); return the folder."""
    if folder.exists():
        for item in sorted(folder.rglob("*"), reverse=True):
            item.unlink() if item.is_file() else item.rmdir()
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path) as tar:
        tar.extractall(folder, filter="data")
    return folder


def overlay(folders: Mapping[str, Path]) -> dict[str, Any]:
    """Return the config overlay pointing the paper at each unpacked set."""
    config: dict[str, Any] = {"stored": {}, "evidence": {}}
    for folder in folders.values():
        forecasts = folder / "synthetic-dev.csv.gz"
        if forecasts.is_file():
            config["synthetic"] = {"forecasts": {"development": str(forecasts)}}
        if (folder / "examples").is_dir():
            config["stored"]["examples"] = str(folder / "examples")
        if (folder / "progress").is_dir():
            config["stored"]["progress"] = str(folder / "progress")
        # The checkpoint the stored `_ft` forecasts loaded, as a pin.
        for record in sorted(folder.glob("checkpoint/n*/settings.json")):
            config["finetuned_pin"] = str(record.parent)
        for name, (block, key) in STORED.items():
            path = folder / name
            if not path.is_file():
                continue
            if block == "evidence":
                config["evidence"][key] = {"file": str(path)}
            else:
                config["stored"][key] = str(path)
    return {k: v for k, v in config.items() if v}


def stage(
    set_name: str,
    files: Mapping[str, Path | str],
    root: Path | str | None = None,
) -> dict[str, Any]:
    """Bundle a set under the local root; return its record.

    The bundle is `<root>/paper-<set>/paper-inputs.tar.gz`, replaced in
    place. Nothing is uploaded.
    """
    endpoint = f"{PREFIX}{set_name}"
    where = endpoints.local_dir(endpoint, root)
    with tempfile.TemporaryDirectory() as tmp:
        endpoints.stage(endpoint, [bundle(set_name, files, Path(tmp))], root)
    return {
        "set": set_name,
        "tag": endpoint,
        "hash": content_hash(files),
        "version": tag(set_name, files),
        "local": str(where / ASSET),
    }


def release(
    set_name: str,
    *,
    force: bool = False,
    dry_run: bool = False,
    root: Path | str | None = None,
    run: Any = subprocess.run,
) -> str:
    """Upload a staged set to its one release, `paper-<set>`; return it.

    An existing bundle is replaced only with `force`; with `dry_run`
    nothing is uploaded (`nowcastutils.endpoints.release`).

    Raises
    ------
    FileNotFoundError
        If the set was never staged.
    """
    endpoint = f"{PREFIX}{set_name}"
    path = endpoints.local_dir(endpoint, root) / ASSET
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: stage the {set_name} set first "
            "(`task workflow:paper-inputs`)."
        )
    endpoints.release(
        endpoint,
        [path],
        repo=_repo(),
        title=f"Paper {set_name} outputs",
        notes=(
            f"The paper's host-made {set_name} outputs (development only), "
            f"as {ASSET}. The paper reads it when no local copy is staged "
            "(`paperpipe.stored fetch`). Replaced in place when released "
            "again.\n\nThis was opened by a bot. Please ping @seabbs for "
            "any questions."
        ),
        prerelease=True,
        force=force,
        dry_run=dry_run,
        run=run,
    )
    return endpoint


def fetch(
    out: Path,
    pointer: Callable[[str], Mapping[str, Any]],
    download: Callable[[str, Path], Path],
    names: Sequence[str] = SETS,
) -> dict[str, Any]:
    """Unpack each set's current bundle under `out`; return the overlay.

    As the output source says (`nowcastutils.endpoints.resolve`): the
    staged bundle first, then the set's release `paper-<set>`, then the
    release its old pointer names. `download` raises `FileNotFoundError`
    for a release without the bundle; `pointer` returns the record of an
    endpoint's current version (`nowcastutils.pointers.read`), and raises
    `LookupError` for a set never promoted. A set found nowhere is left
    out with a warning.
    """
    folders = {}
    for name in names:
        endpoint = f"{PREFIX}{name}"
        found = [endpoint]

        def from_release(
            tag_: str, _asset: str, dest: Path, found: list[str] = found
        ) -> Path:
            try:
                return download(tag_, dest)
            except FileNotFoundError:
                found[0] = str(pointer(tag_)["tag"])
                return download(found[0], dest)

        with tempfile.TemporaryDirectory() as tmp:
            try:
                path = endpoints.resolve(
                    endpoint, ASSET, from_release, dest=Path(tmp)
                )
            except (LookupError, FileNotFoundError) as err:
                print(f"::warning::{name}: {err} Its results stay pending.")
                continue
            folders[name] = unpack(path, out / name)
        where = "local" if path.parent == endpoints.local_dir(endpoint) else ""
        print(f"{name}: {where or found[0]}")
    return overlay(folders)


# GitHub -------------------------------------------------------------------


def _repo() -> str:
    return os.environ.get("GITHUB_REPOSITORY") or REPO


def gh_download(release: str, dest: Path) -> Path:
    """Download a release's bundle into `dest`.

    Raises
    ------
    FileNotFoundError
        If the release or its bundle is missing.
    """
    return endpoints.gh_download(subprocess.run, _repo(), release, ASSET, dest)


def parser() -> argparse.ArgumentParser:
    """Return the command line's parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    put = sub.add_parser("stage")
    put.add_argument("set")
    put.add_argument("--heldout", required=True)
    put.add_argument("--file", action="append", default=[], required=True)
    put.add_argument("--record", type=Path, required=True)
    up = sub.add_parser("release")
    up.add_argument(
        "sets",
        nargs="*",
        choices=SETS,
        help="Release these sets; every staged set by default.",
    )
    up.add_argument("--force", action="store_true")
    up.add_argument("--dry-run", action="store_true")
    get = sub.add_parser("fetch")
    get.add_argument("out", type=Path)
    get.add_argument("--overlay", type=Path, required=True)
    get.add_argument(
        "--set",
        action="append",
        choices=SETS,
        default=None,
        help="Fetch this set only (repeat for more); every set by default.",
    )
    return parser


def main(argv: Sequence[str]) -> int:
    """Stage or release sets, or fetch them; return the exit code."""
    args = parser().parse_args(argv)
    if args.command == "stage":
        config = {"heldout": json.loads(args.heldout)}
        files = dict(entry.split("=", 1) for entry in args.file)
        files = {name: Path(path) for name, path in files.items()}
        check_development(files, config, german=args.set == "germany")
        record = stage(args.set, files)
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(json.dumps(record) + "\n")
        return 0
    if args.command == "release":
        # A set asked for by name must be staged; with none named, each
        # staged set is released and at least one must be.
        code, done = 0, 0
        for name in args.sets or SETS:
            try:
                release(name, force=args.force, dry_run=args.dry_run)
                done += 1
            except FileNotFoundError as err:
                print(f"{name}: {err} Not released.", file=sys.stderr)
                code = 1 if args.sets else code
            except endpoints.ReleaseExistsError:
                code = 1
        return code if done or args.sets else 1
    pointer = functools.partial(pointers.read, repo=_repo())
    config = fetch(args.out, pointer, gh_download, args.set or SETS)
    args.overlay.parent.mkdir(parents=True, exist_ok=True)
    args.overlay.write_text(yaml.safe_dump(config, sort_keys=True))
    print(f"Overlay: {args.overlay}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
