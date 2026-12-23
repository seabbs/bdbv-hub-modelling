"""Publish the simulations as a Hugging Face Hub dataset.

    python workflow/scripts/release_hf_data.py [--dry-run] [--card-only]

`task workflow:release-hf-data` writes the dataset's folder,
`<ROOT>/huggingface/simulations/`, from the current grid's rounds
(`grid_rounds`) and uploads it to `huggingface.dataset` in
workflow/config.yaml as the revision tagged with the grid file's hash,
`grid-<hash>` (`nowcastfoundation.hubpublish.upload`), with the token in
`HF_TOKEN` or the one `hf auth login` stored, which is never written out.
`--dry-run` (DRY_RUN=1) writes the folder only. `--card-only`
(CARD_ONLY=1) uploads only the card, to the published revision's
repository. No workflow step calls this.

The dataset has three configs, joined on `outbreak`:

- `counts`: each outbreak's reporting triangle, as increments.
- `latent`: its infections, reference events and reproduction numbers.
- `settings`: its drawn design and parameters, one row an outbreak.

Each has one Parquet file a round, `<config>/<split>/r<N>.parquet`. The
training (and top-up) rounds are the `train` split and the validation
round `validation` (`splits`). The test round is held back: it is never
read. An incomplete round, or a retired grid's round, is refused as for
Zenodo (`publish_zenodo.round_members`). The folder also holds the
dataset card, the grid file and `sha256sums.txt`.

The simulator names the counts' outbreaks `<seed>-<index>-<draw>`, the
draw numbering the observation draws of one simulated epidemic, and the
other files' `<seed>-<index>` (`nowcastfoundation.simulator.batch`). Here
`outbreak` is `<seed>-<index>` throughout, and `draw` a column of the
counts.

One batch is in memory at a time: each is written to a file of its own,
and a round's files are then streamed into one.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import tomllib
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "workflow"))
sys.path.insert(0, str(ROOT / "workflow" / "scripts"))

import polars as pl  # noqa: E402
import publish_zenodo  # noqa: E402
import yaml  # noqa: E402
from flowlib import grids, localconfig, runs, zenodo  # noqa: E402

from nowcastfoundation import checkpoints, hubpublish  # noqa: E402
from nowcastfoundation.forecaster import FINETUNED_CONFIG  # noqa: E402
from nowcastfoundation.modelcard import (  # noqa: E402
    CARD_FILE,
    PAPER,
    PROBLEM,
    SUPPORT,
    citations,
    demo_links,
)

CONFIGS = ("counts", "latent", "settings")
"""The dataset's configs, the first the viewer's default."""

SPLITS = {"training": "train", "top-up": "train", "validation": "validation"}
"""Each round's split, by its role in the grid (`grids.roles`)."""

COUNTS = {
    "outbreak": pl.String,
    "location": pl.String,
    "reference_date": pl.Date,
    "report_date": pl.Date,
    "count": pl.Int32,
}
"""The columns read of a batch's counts. `timestep` is always `day`."""

LATENT = {
    "outbreak": pl.String,
    "location": pl.String,
    "day": pl.Int32,
    "date": pl.Date,
    "infections": pl.Float64,
    "onsets": pl.Float64,
    "r": pl.Float64,
    "reff": pl.Float64,
}
"""The columns of a batch's latent paths."""

DROPPED = ("host",)
"""Settings columns left out: the machine that ran the batch."""

ROW_GROUP = 500_000
"""Rows of a Parquet row group, about a batch's counts, so a reader
filtering on `outbreak` skips the others."""


def splits(table: Mapping[str, Any]) -> dict[int, str]:
    """Return the split of each of the grid's rounds but its test round.

    Raises SystemExit if the test round is also another of the grid's
    rounds, as it would then be published.
    """
    test = table.get("test_round")
    others = [
        *table["rounds"],
        table["validation_round"],
        table.get("topup_round"),
    ]
    if test is not None and test in others:
        raise SystemExit(
            f"round {test} is the grid's test round and one of its other "
            "rounds, so nothing is published."
        )
    return {
        r: SPLITS[role]
        for r, role in grids.roles(table).items()
        if role != "test"
    }


def check_rounds(
    config: Mapping[str, Any], rounds: Path, every: Mapping[int, str]
) -> tuple[dict[int, list[int]], dict[int, str]]:
    """Return each round's batch seeds and its check, once all complete.

    Raises SystemExit naming a retired grid's round, or the batches
    missing or changed (`publish_zenodo.round_members`) or without latent
    paths.
    """
    seeds = publish_zenodo.round_seeds(config, list(every))
    checks = {}
    for r in every:
        _, checks[r] = publish_zenodo.round_members(rounds, r, seeds[r])
        missing = [
            s for s in seeds[r] if not _file(rounds, r, "latent", s).is_file()
        ]
        if missing:
            raise SystemExit(
                f"{rounds / f'r{r}'} has no latent paths of batches "
                f"{', '.join(map(str, missing))}, so nothing is published."
            )
    return seeds, checks


def _file(rounds: Path, round_: int, config: str, seed: int) -> Path:
    """Return a batch's file of one config."""
    ext = "csv" if config == "settings" else "csv.gz"
    return rounds / f"r{round_}" / "sims" / f"{config}-{seed}.{ext}"


# Reading a batch -----------------------------------------------------------


def read_counts(path: Path) -> pl.DataFrame:
    """Return a batch's counts, the simulator's outbreak id split in two."""
    table = pl.read_csv(path, columns=list(COUNTS), schema_overrides=COUNTS)
    parts = pl.col("outbreak").str.extract_groups(r"^(\d+-\d+)-(\d+)$")
    return table.select(
        parts.struct.field("1").alias("outbreak"),
        parts.struct.field("2").cast(pl.Int16).alias("draw"),
        *list(COUNTS)[1:],
    )


def read_latent(path: Path) -> pl.DataFrame:
    """Return a batch's latent paths."""
    return pl.read_csv(
        path, columns=list(LATENT), schema_overrides=LATENT
    ).select(list(LATENT))


def _kind(values: pl.Series) -> str:
    """Return the narrowest type a column of settings reads as.

    `null` (nothing drawn), `boolean` (the simulator's TRUE and FALSE),
    `integer`, `number` or `text` (a vector's `;`-separated values
    included).
    """
    values = values.drop_nulls()
    if values.is_empty():
        return "null"
    if values.is_in(["TRUE", "FALSE"]).all():
        return "boolean"
    if values.cast(pl.Int64, strict=False).null_count() == 0:
        return "integer"
    if values.cast(pl.Float64, strict=False).null_count() == 0:
        return "number"
    return "text"


def _joined(a: str, b: str) -> str:
    """Return the narrowest type holding both `a` and `b`."""
    if a == b or b == "null":
        return a
    if a == "null":
        return b
    return "number" if {a, b} == {"integer", "number"} else "text"


TYPES = {
    "null": pl.String,
    "boolean": pl.Boolean,
    "integer": pl.Int64,
    "number": pl.Float64,
    "text": pl.String,
}
"""Each kind of settings column's type."""


def _read_text(path: Path) -> pl.DataFrame:
    """Return a batch's settings as text, less `DROPPED`."""
    table = pl.read_csv(path, infer_schema=False)
    return table.drop(DROPPED, strict=False)


def settings_kinds(paths: Iterator[Path]) -> dict[str, str]:
    """Return the kind of every setting over all batches.

    A setting is one value in some outbreaks and a vector in others, and
    is left out of a batch none of whose outbreaks draw it, so its type
    is known only once every batch is read.
    """
    out: dict[str, str] = {}
    for path in paths:
        for column in _read_text(path).iter_columns():
            name = column.name
            out[name] = _joined(out.get(name, "null"), _kind(column))
    return out


def read_settings(
    path: Path, round_: int, kinds: Mapping[str, str]
) -> pl.DataFrame:
    """Return a batch's settings in the columns and types of `kinds`."""
    table = _read_text(path)
    columns = []
    for name, kind in kinds.items():
        if name not in table.columns:
            column = pl.lit(None, dtype=TYPES[kind])
        elif kind == "boolean":
            column = pl.col(name) == "TRUE"
        else:
            column = pl.col(name).cast(TYPES[kind])
        columns.append(column.alias(name))
    return table.select(columns).select(
        "outbreak",
        pl.lit(round_, dtype=pl.Int64).alias("round"),
        pl.exclude("outbreak"),
    )


# Writing the folder --------------------------------------------------------


def write_round(
    rounds: Path,
    round_: int,
    seeds: list[int],
    kinds: Mapping[str, str],
    out: Path,
    split: str,
) -> dict[str, int]:
    """Write a round's file of each config; return each one's rows.

    Raises SystemExit if a batch's files hold different outbreaks.
    """
    rows = dict.fromkeys(CONFIGS, 0)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        for i, seed in enumerate(seeds):
            tables = {
                "counts": read_counts(_file(rounds, round_, "counts", seed)),
                "latent": read_latent(_file(rounds, round_, "latent", seed)),
                "settings": read_settings(
                    _file(rounds, round_, "settings", seed), round_, kinds
                ),
            }
            ids = {name: set(t["outbreak"]) for name, t in tables.items()}
            if not ids["counts"] == ids["latent"] == ids["settings"]:
                raise SystemExit(
                    f"batch {seed} of round {round_} has files of different "
                    "outbreaks, so nothing is published."
                )
            for name, table in tables.items():
                rows[name] += table.height
                table.write_parquet(Path(tmp) / f"{name}-{i:04d}.parquet")
        for name in CONFIGS:
            dest = out / name / split / f"r{round_}.parquet"
            dest.parent.mkdir(parents=True, exist_ok=True)
            pl.scan_parquet(
                sorted(Path(tmp).glob(f"{name}-*.parquet"))
            ).sink_parquet(dest, row_group_size=ROW_GROUP)
    return rows


def _sums(folder: Path) -> None:
    """Write the SHA-256 of every file of `folder` but the card.

    The card can change on its own (`hubpublish.refresh_card`).
    """
    files = sorted(
        p for p in folder.rglob("*") if p.is_file() and p.name != CARD_FILE
    )
    (folder / zenodo.SUMS_FILE).write_text(
        "".join(
            f"{zenodo.sha256(p)}  {p.relative_to(folder).as_posix()}\n"
            for p in files
        )
    )


def build(config: Mapping[str, Any], rounds: Path, folder: Path) -> Path:
    """Write the dataset's folder from the grid's rounds; return it.

    It is made beside `folder` and moved there once complete, replacing
    what is there. Raises SystemExit if a round cannot be published
    (`check_rounds`, `write_round`).
    """
    every = splits(config["grid_rounds"])
    seeds, checks = check_rounds(config, rounds, every)
    print(publish_zenodo.checked(checks))
    kinds = settings_kinds(
        _file(rounds, r, "settings", s) for r in every for s in seeds[r]
    )
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        made = Path(tmp) / folder.name
        made.mkdir()
        rows = {}
        for r, split in every.items():
            rows[r] = write_round(rounds, r, seeds[r], kinds, made, split)
            print(f"round {r} ({split}): {rows[r]['counts']:,} counts rows")
        shutil.copyfile(grid_path(config), made / "grid.yaml")
        (made / CARD_FILE).write_text(card(config, every, seeds, rows, checks))
        _sums(made)
        if folder.exists():
            shutil.rmtree(folder)
        made.rename(folder)
    return folder


def grid_path(config: Mapping[str, Any]) -> Path:
    """Return the grid file."""
    path = Path(config["simulate"]["grid_file"])
    return path if path.is_absolute() else ROOT / path


# The card ------------------------------------------------------------------

SIZES = (
    (10**6, "100K<n<1M"),
    (10**7, "1M<n<10M"),
    (10**8, "10M<n<100M"),
    (10**9, "100M<n<1B"),
)
"""The Hub's size categories by the rows each is under."""

COLUMNS = {
    "counts": {
        "outbreak": "the outbreak, `<seed>-<index>`, the key of every config",
        "draw": "the observation draw: one epidemic can be observed more "
        "than once, each time with its own reporting. Every outbreak here "
        "has {draws}",
        "location": "the stratum: a place (`P01`), an age group (`A1`) or "
        "both (`P01-A1`)",
        "reference_date": "the day of the event counted, such as symptom onset",
        "report_date": "the day the change was reported",
        "count": "the change in the count of `reference_date` reported on "
        "`report_date`. It is negative where a revision lowers the count. "
        "Days with no change have no row",
    },
    "latent": {
        "outbreak": "the outbreak",
        "location": "`all` for the whole outbreak, or the stratum where the "
        "strata are epidemics of their own (`strata_link` is "
        "`independent`)",
        "day": "the day, from 0",
        "date": "the date of `day`",
        "infections": "new infections",
        "onsets": "the expected events of the kind counted, such as symptom "
        "onsets, among the infections that are ascertained",
        "r": "the reproduction number before depletion of susceptibles. "
        "Empty over the starting infections",
        "reff": "the effective reproduction number. Empty as `r` is",
    },
    "settings": {
        "outbreak": "the outbreak",
        "round": "the simulation round",
        "weeks": "the length of the series",
        "n_places, n_ages": "the places and age groups",
        "place_region": "the region of each place, from 1",
        "max_delay": "the longest reporting delay, in days",
        "strata_link": "whether the strata share one epidemic (`linked`) or "
        "are `independent`",
        "cases": "the cases reported in the end",
    },
}
"""What the card says of the columns (of the settings, the main ones)."""

SITE = (
    "https://samabbott.co.uk/bdbv-hub-modelling/foundation/"
    "#use-the-models-and-data"
)
"""The site's section on using the models and the data."""

CUT = """import gzip
from pathlib import Path

import polars as pl
from nowcastfoundation.finetune import stream

data = "hf://datasets/{repo}"
ids = {ids}
sims = Path("sims")
sims.mkdir(exist_ok=True)

chosen = pl.col("outbreak").is_in(ids)
settings = (
    pl.scan_parquet(f"{{data}}/settings/train/*.parquet")
    .filter(chosen)
    .collect()
)
counts = (
    pl.scan_parquet(f"{{data}}/counts/train/*.parquet")
    .filter(chosen)
    .with_columns(outbreak=pl.format("{{}}-{{}}", "outbreak", "draw"))
    .collect()
)
# The simulator's files, one pair a batch seed.
for seed in sorted({{i.split("-")[0] for i in ids}}):
    batch = pl.col("outbreak").str.starts_with(f"{{seed}}-")
    settings.filter(batch).write_csv(sims / f"settings-{{seed}}.csv")
    with gzip.open(sims / f"counts-{{seed}}.csv.gz", "wb") as file:
        counts.filter(batch).write_csv(file)

blocks = stream.cut(sims, ids, seed=0, per_simulation=16)"""
"""The card's code cutting training blocks (`stream.cut`), run by its
test."""


def _table(columns: Mapping[str, str]) -> str:
    """Return the card's table of a config's columns."""
    rows = []
    for names, text in columns.items():
        ticked = ", ".join(f"`{n}`" for n in names.split(", "))
        rows.append(f"| {ticked} | {text}. |")
    return "\n".join(["| Column | Meaning |", "|---|---|", *rows])


def _front_matter(licence: str, rows: int) -> str:
    """Return the Hub's metadata: the licence and the viewer's configs."""
    configs: list[dict[str, Any]] = [
        {
            "config_name": name,
            "data_files": [
                {"split": split, "path": f"{name}/{split}/*.parquet"}
                for split in ("train", "validation")
            ],
        }
        for name in CONFIGS
    ]
    configs[0]["default"] = True
    size = next((s for n, s in SIZES if rows < n), "1B<n<10B")
    meta = {
        "pretty_name": "Simulated outbreak reporting",
        "license": licence,
        "task_categories": ["time-series-forecasting"],
        "size_categories": [size],
        "tags": [
            "epidemiology",
            "infectious-disease",
            "nowcasting",
            "forecasting",
            "reporting-delays",
            "simulation",
            "synthetic",
        ],
        "configs": configs,
    }
    return "---\n" + yaml.safe_dump(meta, sort_keys=False) + "---\n"


def _models() -> str:
    """Return the card's lines on the models, the published ones linked."""
    sizes = tomllib.loads(Path(FINETUNED_CONFIG).read_text())["huggingface"]
    lines = [
        f"- [{pin.repo}](https://huggingface.co/{pin.repo})"
        for pin in checkpoints.PUBLISHED.values()
    ]
    rest = [s for s in sizes if s not in checkpoints.PUBLISHED]
    if len(rest) == 1:
        lines += ["", f"A {rest[0]}-size model is in training."]
    elif rest:
        named = f"{', '.join(rest[:-1])} and {rest[-1]}"
        lines += ["", f"Models of size {named} are in training."]
    return "\n".join(lines)


def card(
    config: Mapping[str, Any],
    every: Mapping[int, str],
    seeds: Mapping[int, list[int]],
    rows: Mapping[int, Mapping[str, int]],
    checks: Mapping[int, str],
) -> str:
    """Return the dataset card, the Hub's metadata first.

    Parameters
    ----------
    config : mapping
        The workflow's config.
    every : mapping
        Each round's split (`splits`).
    seeds : mapping
        Each round's batch seeds.
    rows : mapping
        Each round's rows by config.
    checks : mapping
        How each round was checked (`publish_zenodo.round_members`).
    """
    sim = config["simulate"]
    repo = config["huggingface"]["dataset"]
    z = zenodo.settings()
    licence = zenodo.licence("sims")
    draws = f"{sim['draws']} draw{'' if sim['draws'] == 1 else 's'}"
    columns = {
        name: {k: v.replace("{draws}", draws) for k, v in entry.items()}
        for name, entry in COLUMNS.items()
    }
    table = "\n".join(
        f"| {r} | {split} | {rows[r]['settings']:,} | {rows[r]['counts']:,} | "
        f"{seeds[r][0]} to {seeds[r][-1]} |"
        for r, split in every.items()
    )
    first = next(r for r, split in every.items() if split == "train")
    ids = json.dumps([f"{seeds[first][0]}-{i:04d}" for i in (1, 2)])
    doi = zenodo.concept_doi("sims")
    archive = (
        f"\nThe simulator's own files are archived at https://doi.org/{doi}.\n"
        if doi
        else ""
    )
    outbreaks = sum(n["settings"] for n in rows.values())
    total = sum(sum(n.values()) for n in rows.values())
    opening = "\n".join(
        (
            *PROBLEM,
            f"We simulated {outbreaks:,} outbreaks using established "
            "epidemiological models, so that forecasting models can learn "
            "how surveillance data behave.",
            "Each outbreak has its counts by event date and report date, for "
            "training and checking models that estimate what recent counts "
            "will become (a nowcast) and where they are heading (a "
            "forecast).",
        )
    )
    demo = "\n".join(demo_links())
    grid_file = sim["grid_file"]
    simulator = "packages/nowcastfoundation/src/nowcastfoundation/simulator"
    support = "\n".join(SUPPORT)
    body = f"""
# Simulated outbreak reporting

**Surveillance expertise, built into simulated outbreaks**

{opening}

{demo}

Each outbreak is drawn from a joint renewal and reporting model, with its
own transmission, places, age groups, reporting delays and reporting
problems.
No real case data are included.

These models are Chronos-3 fine-tuned on the `train` split:

{_models()}

The [project's site]({SITE}) shows how to nowcast your own data with them.

## Load

```python
from datasets import load_dataset

counts = load_dataset("{repo}", "counts", split="train", streaming=True)
settings = load_dataset("{repo}", "settings", split="train")
```

The three configs join on `outbreak`.

## Splits

| Round | Split | Outbreaks | Counts rows | Batch seeds |
|---|---|---|---|---|
{table}

A round is {sim["batches"]} batches of {sim["batch"]} outbreaks.
Every outbreak is drawn independently from the same grid of settings,
`grid.yaml`.
The `validation` round chose the reported checkpoint of each model.
The grid's test round is held back and is not in this dataset.

## Columns

### `counts`

{_table(columns["counts"])}

The count of a reference date as known on a day is the sum of its rows
reported by then.
Its final count is the sum of all of them.

### `latent`

{_table(columns["latent"])}

### `settings`

One row an outbreak, with every setting and parameter drawn.
The main columns are:

{_table(columns["settings"])}

`grid.yaml` describes the settings and what each is drawn from.
A vector, such as a value for each place, is text separated by `;`.
An empty value was not drawn for that outbreak or is an empty vector.
`mixed` marks a setting that differs between independent strata, whose own
values are in `stratum_<setting>`.

## Simulate more

The simulator is in our repository, so you can make more outbreaks or
change how they are drawn.
Clone {z["repository"]}, then simulate 50 outbreaks with seed 1 into
`my-simulations`:

```sh
uv run python -m nowcastfoundation.simulator {grid_file} 50 1 my-simulations
```

Edit a copy of [`grid.yaml`]({z["repository"]}/blob/main/{grid_file})
to change the transmission, places, age groups, reporting delays or
reporting problems, and give the copy's path instead.
The [simulator's code]({z["repository"]}/tree/main/{simulator})
and the [draft paper]({PAPER}) describe the model.

## Cut training blocks

The code that fine-tuned the models cuts each outbreak at several dates
and lays each cut out as a block of target and lag series.
Run this in the environment of its repository, {z["repository"]}
(`uv sync --group chronos`):

```python
{CUT.format(repo=repo, ids=ids)}
```

Each block is a pair of its outbreak and its series.

## Files

Each config has one Parquet file a round, `<config>/<split>/r<N>.parquet`.
Check them with `sha256sum -c {zenodo.SUMS_FILE}`.
Before they were published, the simulator's own files were checked:

{publish_zenodo.checked(checks)}

The grid has SHA-256 `{zenodo.sha256(grid_path(config))}`.
{archive}
## Licence

{zenodo.LICENCE_NAMES[licence]}.
The code that simulated the outbreaks ({z["repository"]}) is under the MIT
licence.

## Citation

```bibtex
{citations(ROOT)}
```

{support}
"""
    return _front_matter(licence, total) + body


# Publishing ----------------------------------------------------------------


def run(
    *,
    dry_run: bool,
    card_only: bool = False,
    config: Mapping[str, Any] | None = None,
    local: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build the dataset's folder and, unless a dry run, upload it.

    With `card_only` the card alone is uploaded, to a dataset that holds
    the grid's revision (`hubpublish.refresh_card`). Returns the folder,
    the tag, the dataset and whether it was a dry run; for an upload also
    the commit (`revision`, or `card_revision` for the card alone).
    """
    config = (
        config
        if config is not None
        else runs.with_paper_config(runs.load_config())
    )
    root = Path((local if local is not None else localconfig.read())["ROOT"])
    token = "" if dry_run else hubpublish.hub_token()
    if not dry_run and not token:
        raise SystemExit(f"{hubpublish.NO_TOKEN}, or pass DRY_RUN=1.")
    folder = build(config, root / "rounds", root / "huggingface/simulations")
    repo = str(config["huggingface"]["dataset"])
    tag = f"grid-{zenodo.sha256(grid_path(config))[:12]}"
    record: dict[str, Any] = {
        "folder": str(folder),
        "tag": tag,
        "repo": repo,
        "dry_run": dry_run,
    }
    if not dry_run and card_only:
        record["card_revision"] = hubpublish.refresh_card(
            folder, repo, tag, token, repo_type="dataset"
        )
    elif not dry_run:
        record["revision"] = hubpublish.upload(
            folder, repo, tag, token, repo_type="dataset"
        )
    return record


def main(argv: list[str]) -> int:
    """Publish the dataset; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--card-only", action="store_true")
    args = parser.parse_args(argv)
    record = run(dry_run=args.dry_run, card_only=args.card_only)
    print(json.dumps(record))
    if args.dry_run:
        print(
            f"dry run: {record['folder']} built for {record['repo']}, "
            "nothing uploaded"
        )
    else:
        what = "the card of " if args.card_only else ""
        print(f"{what}{record['tag']} uploaded to {record['repo']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
