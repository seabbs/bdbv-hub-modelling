"""Deposit a record on Zenodo (`task workflow:publish-zenodo WHAT=...`).

    python workflow/scripts/publish_zenodo.py WHAT [--publish] [--dry-run]
        [--test-round] [--real-data]

WHAT is one of three records (workflow/README.md, "Zenodo records"):

- `sims`: the current grid's training and validation rounds
  (`grid_rounds`), one uncompressed archive per round, `sims-r<N>.tar`,
  of its batches, their manifest rows and the round's manifest. The test
  round is left out, and not read, unless `--test-round` (TEST_ROUND=1).
  An incomplete round (`round_members`), or one of a retired grid's rounds
  (`flowlib.grids`), is refused. Its version is the grid file's hash,
  with `-test` when it holds the test round, so a new grid, or the test
  round joining, is a new version.
- `checkpoints`: every saved checkpoint of each run in `train_runs`,
  one archive per run, `checkpoints-<run>.tar`, each checkpoint with its
  adapter, settings, training data record and validation losses, and the
  run's selection record. A run trained on real data is left out unless
  `--real-data` (REAL_DATA=1). A run with no reported checkpoint is refused.
  Its version is the hash of each checkpoint's settings hash.
- `outputs`: each staged paper set (`paperpipe.stored`), as
  `paper-<set>.tar.gz`. A set not staged is refused. Its version is the
  hash of the sets.

Each record also holds a README and `sha256sums.txt`. The files are
written to `<ROOT>/zenodo/<WHAT>/`. The record is made new, or as a new
version of the record named in workflow/zenodo.yaml when its version
differs, and left a draft unless `--publish` (PUBLISH=1). `--dry-run`
(DRY_RUN=1) writes the files and uploads nothing. The token is
ZENODO_TOKEN and ZENODO_SANDBOX=1 targets sandbox.zenodo.org, both from
config/local.env or the environment (`flowlib.zenodo`). No workflow
step calls this.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "workflow"))

from flowlib import grids, localconfig, runs, segments, zenodo  # noqa: E402

from nowcastfoundation import selection, sidecar  # noqa: E402
from nowcastfoundation.finetune import stream as fs  # noqa: E402
from nowcastfoundation.finetune.realdata import is_real  # noqa: E402
from nowcastutils import endpoints  # noqa: E402

PAPER_SETS = ("synthetic", "finetune", "simulations", "germany", "ebola")
"""The staged paper sets (`paperpipe.stored.SETS`)."""

PAPER_ASSET = "paper-inputs.tar.gz"
"""Each staged set's bundle (`paperpipe.stored.ASSET`)."""


@dataclass(frozen=True)
class Record:
    """A record's files (the README and sums last) and its version."""

    what: str
    title: str
    description: str
    version: str
    files: list[Path]


def _short(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _finish(
    what: str,
    title: str,
    description: str,
    version: str,
    files: list[Path],
    readme: str,
    out: Path,
) -> Record:
    """Add the README and the sums of every other file."""
    path = out / "README.md"
    path.write_text(readme)
    sums = zenodo.write_sums(out / zenodo.SUMS_FILE, [*files, path])
    return Record(what, title, description, version, [*files, path, sums])


def _links() -> str:
    """Return the README's lines on the code and the other records."""
    z = zenodo.settings()
    lines = [
        f"- Code: {z['repository']}, archived as DOI {z['code_doi']}.",
    ]
    for what in zenodo.RECORDS:
        doi = (z["records"][what] or {}).get("doi") or "not yet published"
        lines.append(f"- The `{what}` record: DOI {doi}.")
    return "\n".join(lines)


def _verify(what: str) -> str:
    """Return the README's lines on record `what`'s sums and licence."""
    return (
        "Check the files with `sha256sum -c sha256sums.txt`. Licence: "
        f"{zenodo.LICENCE_NAMES[zenodo.licence(what)]}."
    )


# Simulations ---------------------------------------------------------------


RECORDED = "recorded"
"""The check of a round whose manifest holds its batches' SHA-256."""


def round_members(
    rounds: Path, round_: int, seeds: list[int]
) -> tuple[dict[str, Path], str]:
    """Return a complete round's files by archive name, and its check.

    A round with a manifest needs each batch's record, and its counts and
    settings must have the SHA-256 the manifest holds (`RECORDED`). A
    round with neither manifest nor records needs every batch, holding
    exactly the outbreaks of the round that a run trained on
    (`trained_by`); its check is then the run's name.

    Raises SystemExit naming each batch missing or changed.
    """
    here = rounds / f"r{round_}"
    if not (here / "manifest.csv").exists() and not (here / "records").exists():
        return _unrecorded(rounds, round_, seeds)
    members: dict[str, Path] = {}
    missing = []
    for seed in seeds:
        batch = {
            f"r{round_}/sims/counts-{seed}.csv.gz": (
                here / "sims" / f"counts-{seed}.csv.gz"
            ),
            f"r{round_}/sims/settings-{seed}.csv": (
                here / "sims" / f"settings-{seed}.csv"
            ),
            f"r{round_}/records/record-{seed}.csv": (
                here / "records" / f"record-{seed}.csv"
            ),
        }
        if all(p.is_file() for p in batch.values()):
            members |= batch
        else:
            missing.append(seed)
    if missing or not (here / "manifest.csv").is_file():
        what = (
            f"batches {', '.join(map(str, missing))} are not recorded"
            if missing
            else "it has no manifest.csv"
        )
        raise SystemExit(
            f"{here} is not complete: {what}, so nothing is deposited."
        )
    with (here / "manifest.csv").open(newline="") as file:
        held = {int(row["seed"]): row for row in csv.DictReader(file)}
    changed = [
        seed
        for seed in seeds
        if any(
            zenodo.sha256(members[f"r{round_}/sims/{name}"])
            != held.get(seed, {}).get(column)
            for name, column in (
                (f"counts-{seed}.csv.gz", "counts_sha256"),
                (f"settings-{seed}.csv", "settings_sha256"),
            )
        )
    ]
    if changed:
        raise SystemExit(
            f"{here}: batches {', '.join(map(str, changed))} do not have "
            "the SHA-256 in its manifest.csv, so nothing is deposited."
        )
    members[f"r{round_}/manifest.csv"] = here / "manifest.csv"
    return members, RECORDED


def trained_by(runs_dir: Path, seeds: list[int], ids: set[str]) -> str | None:
    """Return a run that trained on exactly `ids` of the batches `seeds`.

    From what each saved checkpoint of each run records it trained on
    (`<run>/train/n<N>/outbreaks.txt`).
    """
    batches = {str(s) for s in seeds}
    for path in sorted(runs_dir.glob("*/train/n*/outbreaks.txt")):
        trained = path.read_text().split()
        if {i for i in trained if i.split("-")[0] in batches} == ids:
            return path.parents[2].name
    return None


def _unrecorded(
    rounds: Path, round_: int, seeds: list[int]
) -> tuple[dict[str, Path], str]:
    """Return `round_members` of a round with no manifest or records."""
    sims = rounds / f"r{round_}" / "sims"
    names = {s: (f"counts-{s}.csv.gz", f"settings-{s}.csv") for s in seeds}
    missing = [
        s for s in seeds if not all((sims / n).is_file() for n in names[s])
    ]
    if missing:
        raise SystemExit(
            f"{sims.parent} is not complete: it has no manifest and no "
            f"batches {', '.join(map(str, missing))}, so nothing is "
            "deposited."
        )
    ids: set[str] = set()
    # A vector setting can be longer than the default limit.
    limit = csv.field_size_limit(10**9)
    try:
        for seed in seeds:
            with (sims / f"settings-{seed}.csv").open(newline="") as file:
                ids |= {row["outbreak"] for row in csv.DictReader(file)}
    finally:
        csv.field_size_limit(limit)
    run_ = trained_by(rounds.parent / "runs", seeds, ids)
    if run_ is None:
        raise SystemExit(
            f"{sims.parent} has no manifest, and no run under "
            f"{rounds.parent / 'runs'} trained on exactly its outbreaks, so "
            "it cannot be checked and nothing is deposited."
        )
    return {
        f"r{round_}/sims/{n}": sims / n for s in seeds for n in names[s]
    }, run_


def _listed(rounds: list[int]) -> str:
    """Return rounds as text: `Round 1`, `Rounds 1, 2 and 3`."""
    if len(rounds) == 1:
        return f"Round {rounds[0]}"
    head = ", ".join(map(str, rounds[:-1]))
    return f"Rounds {head} and {rounds[-1]}"


def checked(checks: Mapping[int, str]) -> str:
    """Return the lines on how each round was checked (`round_members`)."""
    lines = []
    for check in dict.fromkeys(checks.values()):
        which = [r for r, c in checks.items() if c == check]
        its = "its" if len(which) == 1 else "their"
        lines.append(
            f"- {_listed(which)}: "
            + (
                "the SHA-256 of each batch's counts and settings is the one "
                "recorded when it was simulated."
                if check == RECORDED
                else f"{its} outbreaks are those the run `{check}` trained "
                "on. No record of the SHA-256 was kept."
            )
        )
    return "\n".join(lines)


def round_seeds(config: Mapping[str, Any], every: list[int]) -> dict:
    """Return the batch seeds of each round of `every`.

    Raises SystemExit if a round is a retired grid's.
    """
    try:
        grids.check_release(
            every, config["grid_rounds"], config.get("retired_rounds")
        )
    except ValueError as err:
        raise SystemExit(str(err)) from err
    sim = config["simulate"]
    return {
        r: segments.round_seeds(r, sim["seed_base"], sim["batches"])
        for r in every
    }


def sims_record(
    config: Mapping[str, Any],
    rounds: Path,
    out: Path,
    *,
    test_round: bool = False,
) -> Record:
    """Return the simulations record: the grid's rounds.

    Without `test_round`, the test round is left out and never read.
    """
    role = grids.roles(config["grid_rounds"])
    if not test_round:
        role = {r: name for r, name in role.items() if name != "test"}
    every = list(role)
    sim = config["simulate"]
    seeds = round_seeds(config, every)
    found = {r: round_members(rounds, r, seeds[r]) for r in every}
    members = {r: files for r, (files, _) in found.items()}
    out.mkdir(parents=True, exist_ok=True)
    files = [zenodo.archive(out / f"sims-r{r}.tar", members[r]) for r in every]
    grid = Path(sim["grid_file"])
    grid_path = grid if grid.is_absolute() else ROOT / grid
    grid_hash = zenodo.sha256(grid_path)
    held = (
        "The grid's test round is included."
        if test_round
        else "The grid's test round is held back."
    )
    rows = "\n".join(
        f"| {r} | {role[r]} | {seeds[r][0]} to {seeds[r][-1]} | "
        f"`sims-r{r}.tar` |"
        for r in every
    )
    readme = f"""# Simulated outbreaks for fine-tuning Chronos-3

The rounds of one simulation grid, the outbreaks the fine-tuned models
trained on and validated on.
{held}

- Grid: `{sim["grid_file"]}`, SHA-256 `{grid_hash}`.
- Each round is {sim["batches"]} batches of {sim["batch"]} outbreaks, each
  with {sim["draws"]} observation draw, drawn independently from the grid.
- Batch seeds of round r start at {sim["seed_base"]} + 100 r.

| Round | Role | Batch seeds | Archive |
|---|---|---|---|
{rows}

## Layout

Each `sims-r<N>.tar` holds `r<N>/`:

- `sims/counts-<seed>.csv.gz`: each outbreak's reported counts.
- `sims/settings-<seed>.csv`: each outbreak's drawn settings.
- `records/record-<seed>.csv`: the batch's manifest row (each file's
  SHA-256, the commit, the host and the time), where kept.
- `manifest.csv`: the round's manifest, in seed order, where kept.

Before they were archived, the rounds were checked:

{checked({r: check for r, (_, check) in found.items()})}

## Links

{_links()}

{_verify("sims")}
"""
    return _finish(
        "sims",
        "Simulated outbreaks for fine-tuning Chronos-3 to nowcast "
        "Bundibugyo virus disease",
        "The training and validation rounds of the simulation grid with "
        f"SHA-256 {grid_hash}, one archive per round. {held}",
        f"grid-{grid_hash[:12]}{'-test' if test_round else ''}",
        files,
        readme,
        out,
    )


# Checkpoints ---------------------------------------------------------------


def run_members(train: Path, name: str) -> tuple[dict, list[str], str]:
    """Return a run's files by archive name, its checkpoints and choice.

    Raises SystemExit if the run has no reported checkpoint or a saved
    checkpoint lacks a file.
    """
    try:
        chosen = selection.selected_dir(train).name
    except FileNotFoundError as err:
        raise SystemExit(
            f"run {name} has no reported checkpoint, so nothing is "
            f"deposited: {err}"
        ) from err
    members = {
        f"{name}/{selection.SELECTION_FILE}": (train / selection.SELECTION_FILE)
    }
    found = sorted(
        (p.parent for p in train.glob("n*/settings.json")),
        key=lambda p: int(p.name.removeprefix("n")),
    )
    hashes = []
    for ck in found:
        need = [ck / f for f in fs.CHECKPOINT_FILES]
        if not all(p.is_file() for p in need):
            raise SystemExit(f"{ck} lacks one of {fs.CHECKPOINT_FILES}")
        extra = [*fs.RECORD_FILES, sidecar.SIDECAR]
        for p in [*need, *(ck / f for f in extra if (ck / f).is_file())]:
            members[f"{name}/{p.relative_to(train)}"] = p
        settings = json.loads((ck / "settings.json").read_text())
        hashes.append(f"{name} {ck.name} {settings.get('hash')}")
    return members, hashes, chosen


def _refuse_real(members: Mapping[str, Path], name: str) -> None:
    """Raise SystemExit if a run has a checkpoint trained on real data."""
    for path in members.values():
        if path.name == "settings.json" and is_real(
            json.loads(path.read_text())
        ):
            raise SystemExit(
                f"{path} of run {name} was trained on real data, so nothing "
                "is deposited."
            )


def checkpoints_record(
    config: Mapping[str, Any],
    root: Path,
    out: Path,
    *,
    real_data: bool = False,
) -> Record:
    """Return the checkpoints record: every checkpoint of each run.

    Without `real_data`, a run trained on real data (`data: real` in
    `runs`) is left out, as the terms of the real line lists do not
    clearly allow it to be published.
    """
    names = list(config.get("train_runs") or config.get("runs") or [])
    if not real_data:
        runs_ = config.get("runs") or {}
        names = [n for n in names if (runs_.get(n) or {}).get("data") != "real"]
    found = {n: run_members(root / "runs" / n / "train", n) for n in names}
    if not real_data:
        for n in names:
            _refuse_real(found[n][0], n)
    held = (
        ""
        if real_data
        else "\nCheckpoints trained on real data are not in this record.\n"
    )
    out.mkdir(parents=True, exist_ok=True)
    files = [
        zenodo.archive(out / f"checkpoints-{n}.tar", found[n][0]) for n in names
    ]
    live = config.get("live_run")
    rows = "\n".join(
        f"| {n} | {', '.join(h.split()[1] for h in found[n][1])} | "
        f"`{n}/{found[n][2]}`{' (the fine-tuned models)' if n == live else ''}"
        " |"
        for n in names
    )
    hashes = [h for n in names for h in found[n][1]]
    readme = f"""# Fine-tuned Chronos-3 checkpoints

Every checkpoint of each fine-tuning run: the main run (`{live}`) and its
ablations.

| Run | Checkpoints (simulations trained on) | Reported checkpoint |
|---|---|---|
{rows}
{held}
Each run reports the checkpoint with the lowest validation loss
(`selected.json`). The fine-tuned models of the paper and the hub
submissions load the main run's reported checkpoint; the ablations
compare against theirs.

## Layout

Each `checkpoints-<run>.tar` holds `<run>/`:

- `selected.json`: the run's reported checkpoint.
- `n<N>/finetuned-ckpt/`: the LoRA adapter after N simulations.
- `n<N>/settings.json`: the training settings and their hash.
- `n<N>/outbreaks.txt`, `n<N>/blocks.txt`: what it trained on.
- `n<N>/held-out.json`: its validation losses.

## Links

{_links()}

{_verify("checkpoints")}
"""
    return _finish(
        "checkpoints",
        "Fine-tuned Chronos-3 checkpoints for nowcasting Bundibugyo virus "
        "disease",
        f"Every checkpoint of the fine-tuning runs {', '.join(names)}, one "
        "archive per run.",
        f"runs-{_short(chr(10).join(hashes))}",
        files,
        readme,
        out,
    )


# Paper outputs -------------------------------------------------------------


def outputs_record(local_root: Path, out: Path) -> Record:
    """Return the paper outputs record: each staged paper set."""
    staged = {s: local_root / f"paper-{s}" / PAPER_ASSET for s in PAPER_SETS}
    missing = [s for s, p in staged.items() if not p.is_file()]
    if missing:
        raise SystemExit(
            f"paper sets {', '.join(missing)} are not staged under "
            f"{local_root} (`task workflow:paper-inputs`), so nothing is "
            "deposited."
        )
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for s, p in staged.items():
        dest = out / f"paper-{s}.tar.gz"
        dest.write_bytes(p.read_bytes())
        files.append(dest)
    sums = "\n".join(f"{p.name} {zenodo.sha256(p)}" for p in files)
    readme = f"""# The paper's stored outputs

The outputs the paper reads that the workflow's hosts make: each staged
set of paper inputs, as the release `paper-<set>` holds it.

- `paper-synthetic.tar.gz`: the synthetic study's forecasts.
- `paper-finetune.tar.gz`: the fine-tuning runs' progress tables and
  checkpoint scores.
- `paper-simulations.tar.gz`: the simulation summaries.
- `paper-germany.tar.gz`: the German development forecasts.
- `paper-ebola.tar.gz`: the Ebola release backtest's samples.

Only development outputs are staged: no held-out synthetic seed or German
date.

## Links

{_links()}

{_verify("outputs")}
"""
    return _finish(
        "outputs",
        "Stored outputs of the Bundibugyo virus disease nowcasting paper",
        "The paper's staged inputs made on the workflow's hosts.",
        f"outputs-{_short(sums)}",
        files,
        readme,
        out,
    )


# Depositing ----------------------------------------------------------------


def client_for(local: Mapping[str, str]) -> zenodo.Client:
    """Return a client of Zenodo, or its sandbox, with the local token."""
    sandbox = (local.get("ZENODO_SANDBOX") or "") == "1"
    return zenodo.Client(
        zenodo.base_url(sandbox), local.get(zenodo.TOKEN_ENV) or ""
    )


def _config() -> dict:
    return runs.with_paper_config(runs.load_config())


def run(
    what: str,
    *,
    dry_run: bool,
    publish: bool,
    test_round: bool = False,
    real_data: bool = False,
    config: Mapping[str, Any] | None = None,
    local: Mapping[str, str] | None = None,
    zsettings: Mapping[str, Any] | None = None,
    client: zenodo.Client | None = None,
) -> dict[str, Any]:
    """Gather record `what`'s files and deposit them; return the result."""
    config = config if config is not None else _config()
    local = local if local is not None else localconfig.read()
    zsettings = zsettings if zsettings is not None else zenodo.settings()
    client = client or client_for(local)
    if not dry_run and not client.token:
        raise SystemExit(
            f"set {zenodo.TOKEN_ENV} in config/local.env to a Zenodo token "
            "with deposit rights; nothing was sent"
        )
    root = Path(local["ROOT"])
    out = root / "zenodo" / what
    if what == "sims":
        record = sims_record(
            config, root / "rounds", out, test_round=test_round
        )
    elif what == "checkpoints":
        record = checkpoints_record(config, root, out, real_data=real_data)
    else:
        record = outputs_record(endpoints.local_root(), out)
    held = (zsettings["records"].get(what) or {}).get("record")
    try:
        got = zenodo.deposit(
            client,
            record=held,
            version=record.version,
            files=record.files,
            metadata=zenodo.metadata(
                zsettings, what, record.title, record.description
            ),
            publish=publish,
            dry_run=dry_run,
        )
    except zenodo.RefusedError as err:
        raise SystemExit(str(err)) from err
    if got["published"]:
        print(
            f"Set records.{what} in workflow/zenodo.yaml to "
            f"{{record: {got['record']}, doi: {got['concept_doi']}}}."
        )
    return got


def main(argv: list[str]) -> int:
    """Deposit one record; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=zenodo.RECORDS)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--test-round",
        action="store_true",
        help="Include the grid's test round in `sims`, left out by default",
    )
    parser.add_argument(
        "--real-data",
        action="store_true",
        help="Include runs trained on real data in `checkpoints`, left out "
        "by default",
    )
    args = parser.parse_args(argv)
    if args.test_round and args.what != "sims":
        parser.error("--test-round is for sims only")
    if args.real_data and args.what != "checkpoints":
        parser.error("--real-data is for checkpoints only")
    run(
        args.what,
        dry_run=args.dry_run,
        publish=args.publish,
        test_round=args.test_round,
        real_data=args.real_data,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
