"""Release an endpoint the workflow staged locally (`task workflow:release-*`).

    python workflow/scripts/release_endpoint.py checkpoint RUN [--force]
        [--dry-run] [--checkpoint DIR]
    python workflow/scripts/release_endpoint.py sims ROUND... [--force]
        [--dry-run]
    python workflow/scripts/release_endpoint.py auto RUN --mode MODE
        --out FILE
    python workflow/scripts/release_endpoint.py hf RUN [--dry-run]

`checkpoint` uploads run RUN's reported checkpoint (`reported_checkpoint`:
its lowest validation loss, the workflow's `select_checkpoint`; staged
by `task workflow:publish` or a run that publishes) to the run's one
release, `checkpoint-<run>` (`nowcastfoundation.finetune.stream.release_run`).
With `--checkpoint DIR` it uploads the staged checkpoint copy DIR instead,
before any selection, to the run's development release
`checkpoint-<run>-dev`, never `checkpoint-<run>`. `sims` uploads each
complete round's simulated batches with their manifest rows to its
release `sims-r<N>`, so another machine can train on them (`sims_from:
release`); a retired grid's round is refused (`flowlib.grids`). An asset a
release already holds is replaced only with `--force` (FORCE=1);
`--dry-run` (DRY_RUN=1) prints what would be done and uploads nothing
(`nowcastutils.endpoints`).
`auto` is rule auto_release's, where a machine opts in with AUTO_RELEASE:
it uploads RUN's reported checkpoint to `checkpoint-<run>-dev` (MODE
`dev`) or `checkpoint-<run>` (`release`), replacing what the release
holds, only when the release does not already hold the checkpoint's
settings hash, and records what it did in FILE; MODE empty or `off`
uploads and writes nothing (`auto_release`). No other workflow step
calls this.
`hf` builds RUN's reported checkpoint's Hugging Face Hub repository,
`<checkpoint>/huggingface/` (`release_hf`): the adapter, its settings,
`sha256sums.txt` and the model card. Unless `--dry-run`, it uploads it to
`[huggingface] repo` in packages/nowcastfoundation/config/finetune.toml
as the revision tagged with the checkpoint's spec, with the token in
`HF_TOKEN`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "workflow"))

import pandas as pd  # noqa: E402
from flowlib import grids, localconfig, runs, segments, zenodo  # noqa: E402

from nowcastfoundation import hubpublish, selection  # noqa: E402
from nowcastfoundation.finetune import realdata  # noqa: E402
from nowcastfoundation.finetune import stream as fs  # noqa: E402
from nowcastfoundation.forecaster import checkpoint_spec  # noqa: E402
from nowcastfoundation.modelcard import citation_bibtex  # noqa: E402
from nowcastutils import endpoints  # noqa: E402

FINETUNE_CONFIG = (
    ROOT / "packages" / "nowcastfoundation" / "config" / "finetune.toml"
)
"""Where the Hub repository is set (`[huggingface] repo`)."""


def _config() -> dict:
    """Return the workflow's config with the paper's, as Snakemake reads it."""
    return runs.with_paper_config(runs.load_config())


def _runs() -> dict[str, Path]:
    """Return each run's folder."""
    found = runs.resolve(_config(), localconfig.read())
    return {name: Path(run.dir) for name, run in found.items()}


def reported_checkpoint(run_dir: Path) -> Path:
    """Return the folder of the checkpoint a run reports, once staged.

    The run's selection (`nowcastfoundation.selection.selected_dir`): its
    checkpoint with the lowest validation loss, as the workflow's
    `select_checkpoint` recorded it, the one choice every reader takes.
    """
    try:
        where = selection.selected_dir(run_dir / "train")
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
    if not (where / "published.json").is_file():
        raise SystemExit(
            f"{where} is not staged: train it and run `task workflow:publish` "
            "first."
        )
    return where


def named_checkpoint(where: Path) -> Path:
    """Return a checkpoint folder named by hand, once staged.

    A development release's (`--checkpoint`): a staged copy of a run's
    checkpoint, outside a live trainer's folders, as its release writes
    the sums file there.
    """
    if not (where / "published.json").is_file():
        raise SystemExit(
            f"{where} is not staged: run workflow/scripts/"
            "publish_checkpoint.py on it first."
        )
    return where


def held_hash(tag: str, repo: str, run: Any = subprocess.run) -> str | None:
    """Return the settings hash release `tag` holds, None if it holds none."""
    try:
        if "settings.json" not in endpoints.gh_assets(run, repo, tag):
            return None
        with tempfile.TemporaryDirectory() as tmp:
            got = endpoints.gh_download(
                run, repo, tag, "settings.json", Path(tmp)
            )
            return json.loads(got.read_text()).get("hash")
    except FileNotFoundError:
        return None


def auto_release(
    where: Path,
    run_name: str,
    mode: str,
    *,
    repo: str = fs.REPO,
    run: Any = subprocess.run,
    upload: Callable[..., str] = fs.release_run,
) -> dict[str, Any] | None:
    """Upload staged checkpoint `where` as AUTO_RELEASE `mode` asks.

    None for `off` (or empty), uploading nothing. Else its release, the
    run's development one for `dev` and its pinned one for `release`,
    takes it (`stream.release_run`, replacing what the release holds)
    unless the release already holds its settings hash. Returns the tag,
    the checkpoint's hash, the hash the release held and whether it
    uploaded.
    """
    if mode in ("", "off"):
        return None
    dev = mode == "dev"
    tag = fs.run_release(run_name) + (fs.DEV_SUFFIX if dev else "")
    want = json.loads((where / "settings.json").read_text())["hash"]
    held = held_hash(tag, repo, run)
    uploaded = held != want
    if uploaded:
        upload(
            where,
            run_name,
            repo=repo,
            force=True,
            dev=dev,
            reported=dev,
            run=run,
        )
    return {"tag": tag, "hash": want, "held": held, "uploaded": uploaded}


def release_hf(
    where: Path,
    *,
    repo: str,
    dry_run: bool,
    scores: Path | None = None,
    checkpoints_doi: str = "",
) -> dict[str, Any]:
    """Build staged checkpoint `where`'s Hub repository and upload it.

    The folder `<where>/huggingface` holds the adapter (its series biases
    are in its weights), `settings.json`, `sha256sums.txt` and the model
    card (`nowcastfoundation.hubpublish.build_folder`). Unless a dry run,
    it is uploaded to `repo` as the revision tagged with the checkpoint's
    spec (`hubpublish.upload`), with the token from `hubpublish.
    HF_TOKEN_ENV`, which is never written out. A real-data checkpoint is
    refused, as the card describes one trained on simulations.

    Returns
    -------
    dict
        The folder, the tag, the settings hash and whether it was a dry
        run; for an upload also the repository and the commit.
    """
    settings = json.loads((where / "settings.json").read_text())
    if realdata.is_real(settings):
        raise SystemExit(
            f"{where} was trained on real data alone; the Hub card describes "
            "a checkpoint trained on simulations, so it is not released there."
        )
    token = ""
    if not dry_run:
        if not repo:
            raise SystemExit(
                "No Hub repository: set [huggingface] repo in "
                f"{FINETUNE_CONFIG.relative_to(ROOT)}, or pass DRY_RUN=1."
            )
        token = os.environ.get(hubpublish.HF_TOKEN_ENV, "")
        if not token:
            raise SystemExit(
                f"Set {hubpublish.HF_TOKEN_ENV} to a Hub token with write "
                "access to upload, or pass DRY_RUN=1."
            )
    citation = ROOT / "CITATION.cff"
    folder = hubpublish.build_folder(
        where,
        where / "huggingface",
        pd.read_csv(scores) if scores else None,
        citation_bibtex(citation) if citation.is_file() else "",
        checkpoints_doi,
    )
    tag = checkpoint_spec(settings)
    record: dict[str, Any] = {
        "folder": str(folder),
        "tag": tag,
        "hash": settings["hash"],
        "dry_run": dry_run,
    }
    if not dry_run:
        record |= {
            "repo": repo,
            "revision": hubpublish.upload(folder, repo, tag, token),
        }
    return record


def _hf_repo() -> str:
    """Return the Hub repository, `[huggingface] repo` in finetune.toml."""
    conf = tomllib.loads(FINETUNE_CONFIG.read_text())
    return str(conf.get("huggingface", {}).get("repo", ""))


def _release_hf(args: argparse.Namespace) -> int:
    """Run the `hf` endpoint on a run's reported checkpoint; exit code."""
    known = _runs()
    run = args.names[0] if len(args.names) == 1 else ""
    if run not in known:
        raise SystemExit(f"RUN must be one of {', '.join(known)}, not {run!r}")
    where = reported_checkpoint(known[run])
    hf = _config().get("huggingface", {})
    scores = hf.get("scores") or None
    record = release_hf(
        where,
        repo=_hf_repo(),
        dry_run=args.dry_run,
        scores=Path(scores) if scores else None,
        checkpoints_doi=zenodo.concept_doi("checkpoints"),
    )
    print(json.dumps(record))
    if args.dry_run:
        print(f"dry run: {record['folder']} built, nothing uploaded")
    else:
        print(f"{record['tag']} uploaded to {record['repo']}")
    return 0


def _rounds_dir() -> Path:
    """Return this machine's rounds folder, `<ROOT>/rounds`."""
    return Path(localconfig.read()["ROOT"]) / "rounds"


def sims_files(rounds: Path, round_: int, seeds: list[int]) -> list[Path]:
    """Return the files of each batch of a round with its manifest row.

    Only a complete round is released: a batch missing any of its files
    (still simulating, or never begun) stops the release.
    """
    files = []
    missing = []
    for seed in seeds:
        batch = [
            rounds / f"r{round_}" / "sims" / f"counts-{seed}.csv.gz",
            rounds / f"r{round_}" / "sims" / f"settings-{seed}.csv",
            rounds / f"r{round_}" / "records" / f"record-{seed}.csv",
        ]
        if all(f.is_file() for f in batch):
            files += batch
        else:
            missing.append(seed)
    if not files:
        raise SystemExit(f"{rounds}/r{round_} has no recorded batch to release")
    if missing:
        raise SystemExit(
            f"{rounds}/r{round_} is not complete: batches "
            f"{', '.join(map(str, missing))} are not recorded, so nothing "
            "is released."
        )
    return files


def release_sims(rounds: list[int], *, force: bool, dry_run: bool) -> None:
    """Release each round's recorded batches to `sims-r<N>`."""
    config = _config()
    grids.check_release(
        rounds, config["grid_rounds"], config.get("retired_rounds")
    )
    sim = config["simulate"]
    for r in rounds:
        seeds = segments.round_seeds(r, sim["seed_base"], sim["batches"])
        endpoints.release(
            f"sims-r{r}",
            sims_files(_rounds_dir(), r, seeds),
            repo=sim["repo"],
            title=f"Simulations, round {r}",
            notes=(
                f"Fine-tuning simulations of round {r}, one batch per "
                "asset, with their manifest rows."
            ),
            prerelease=True,
            force=force,
            dry_run=dry_run,
        )


def main(argv: list[str]) -> int:
    """Release one endpoint; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "endpoint", choices=["checkpoint", "sims", "auto", "hf"]
    )
    parser.add_argument("names", nargs="*", help="RUN, or the ROUNDs")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="A staged checkpoint folder (n<N> with published.json) to "
        "release to the run's development release checkpoint-<run>-dev "
        "instead of its reported one",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    # `auto`: the AUTO_RELEASE mode, and the record it writes.
    parser.add_argument("--mode", default="off")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.endpoint == "auto":
        return _auto(args)
    if args.endpoint == "hf":
        return _release_hf(args)
    try:
        if args.endpoint == "checkpoint":
            known = _runs()
            run = args.names[0] if len(args.names) == 1 else ""
            if run not in known:
                raise SystemExit(
                    f"RUN must be one of {', '.join(known)}, not {run!r}"
                )
            if args.checkpoint:
                where = named_checkpoint(args.checkpoint)
                tag = fs.release_run(
                    where,
                    run,
                    force=args.force,
                    dry_run=args.dry_run,
                    dev=True,
                )
            else:
                where = reported_checkpoint(known[run])
                tag = fs.release_run(
                    where, run, force=args.force, dry_run=args.dry_run
                )
        else:
            if not args.names:
                raise SystemExit("give the ROUNDS to release")
            rounds = [int(r) for r in args.names]
            release_sims(rounds, force=args.force, dry_run=args.dry_run)
            tag = ", ".join(f"sims-r{r}" for r in rounds)
    except endpoints.ReleaseExistsError:
        return 1
    print(f"{'dry run: ' if args.dry_run else ''}{tag} released")
    return 0


def _auto(args: argparse.Namespace) -> int:
    """Run the `auto` endpoint: rule auto_release's upload; exit code."""
    if args.mode in ("", "off"):
        return 0
    known = _runs()
    run = args.names[0] if len(args.names) == 1 else ""
    if run not in known:
        raise SystemExit(f"RUN must be one of {', '.join(known)}, not {run!r}")
    where = reported_checkpoint(known[run])
    got = auto_release(where, run, args.mode)
    if got is None:
        return 0
    if args.out is not None:
        args.out.write_text(json.dumps({**got, "checkpoint": where.name}))
    state = "uploaded to" if got["uploaded"] else "already held by"
    print(f"{where.name} ({got['hash']}) {state} {got['tag']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
