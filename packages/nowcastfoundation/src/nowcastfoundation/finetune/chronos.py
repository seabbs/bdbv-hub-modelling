# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Blocks and batches for fine-tuning Chronos-3.

Cuts outbreaks from the simulator (nowcastfoundation.simulator) into
training blocks
(`outbreak_blocks`) and packs them into batches (`plan_batches`),
without torch.
`nowcastfoundation.finetune.stream` trains on them and
stages each checkpoint as `checkpoint-<spec>`, and the fine-tuned
models load the main run's released one
(`nowcastfoundation.forecaster.resolve_checkpoint`).
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from nowcastfoundation import forecaster as foundation
from nowcastfoundation.finetune import (
    BINNED,
    draw_named,
    release_days,
    training_block,
    truth_delay_days,
    truth_delay_defined,
)
from nowcastfoundation.forecaster import (
    LOW_MEMORY,
    LagPattern,
    low_memory_pattern,
)
from nowcastutils.base import NATIONAL

CONTEXT = 364
"""Steps of context in a block, left-padded with missing values."""


TRUTH_RULE: Final = (
    "each step's count as reported T days after it ends, T the "
    "simulation's 98% reporting delay, as the held-out scoring takes it "
    "(nowcastfoundation.finetune.rolling_counts, truth_delay_days)"
)
"""How a block's targets past its context are set (`training_block`)."""


LAG_RULE: Final = (
    "one lag count a block: the largest of its places' truncation-aware "
    "98% delays from the steps complete at the cut-off, at most the "
    "history before it (nowcastfoundation.forecaster.lag_count, as "
    "forecasts use); lags past T repeat each step's count T days on "
    "(nowcastfoundation.forecaster.stop_lags)"
)
"""How a block's release lags are set (`training_block`)."""


DAYS_PER_STEP = {
    "weekly": 7,
    "daily": 1,
    "3day": 3,
}
"""Days in a step of each source."""


NATIVE_CADENCE = {1: "daily", 3: "3day", 7: "weekly"}
"""The regular release cadence of each step width, in days."""


BLOCK_DESIGN: dict[str, Any] = {
    "source_shares": {
        "daily": 0.25,
        "weekly": 0.25,
        "3day": 0.15,
    },
    "cadences": {
        "daily": {
            "daily": 0.6,
            "weekly": 0.2,
            "daily_gaps": 0.1,
            "weekdays": 0.1,
        },
        "3day": {"3day": 0.8, "3day_gaps": 0.2},
        "weekly": {"weekly": 0.8, "weekly_gaps": 0.2},
    },
    "whole_system": True,
}
"""The block design: each layout's share of blocks (`source_shares`), the
release cadences of each step width with their shares (`cadences`,
`finetune.release_days`), and whole-system blocks (`whole_system`).

Releases follow the layout's steps, daily, every 3 days or weekly.
Daily layouts also get weekly releases (the BDBV hub's daily data), daily
releases on weekdays only, and missed releases (`_gaps`); 3-day and weekly
layouts get missed releases. The shares are of the sources a run takes
(`SOURCES`), scaled to sum to one. Each block is a whole simulated
system (`whole_system`), its
country alone or, for places by ages, its margins (`MARGINS_SHARE`).
"""

ROOT = Path(__file__).resolve().parents[5]
"""The repository root, which the hashed paths are relative to: this
module is `packages/nowcastfoundation/src/nowcastfoundation/finetune/`
under it in the workspace's editable install."""

GRID_FILE = (
    ROOT
    / "packages"
    / "nowcastfoundation"
    / "config"
    / "finetune"
    / "grid.yaml"
)
"""The grid file the simulations are drawn from (`use_grid`)."""

SOURCE_SHARES = dict(BLOCK_DESIGN["source_shares"])
"""Share of blocks of each layout (`BLOCK_DESIGN`)."""

CADENCES = {k: dict(v) for k, v in BLOCK_DESIGN["cadences"].items()}
"""Release cadences of each step width and their shares (`BLOCK_DESIGN`)."""

WHOLE_SYSTEM = bool(BLOCK_DESIGN["whole_system"])
"""Whether each block is a whole simulated system (`whole_system`), rather
than a drawn share of its places (`choose_places`)."""

SOURCES = tuple(SOURCE_SHARES)
"""Sources blocks are cut from, drawn at `SOURCE_SHARES`."""


def use_grid(grid_file: Path | str = GRID_FILE) -> None:
    """Set the parents from the grid file (`grid_parents`).

    Raises
    ------
    FileNotFoundError
        If the grid file is missing, so a wrong path is not silently
        trained with the even parent mix.
    """
    global PARENTS
    path = Path(grid_file)
    if not path.is_file():
        raise FileNotFoundError(f"no grid file at {path}")
    PARENTS = grid_parents(path)


def native_cadence(source: str) -> str:
    """Return the regular cadence of a source's steps (`NATIVE_CADENCE`)."""
    return NATIVE_CADENCE[DAYS_PER_STEP[source]]


def draw_cadence(source: str, rng: np.random.Generator) -> str:
    """Draw a block's release cadence at its source's shares.

    The shares are the block design's (`CADENCES`), or the release
    layer's where it sets them (`RELEASE_LAYER`).
    """
    width = native_cadence(source)
    mix = (RELEASE_LAYER or {}).get("cadences", {}).get(width, CADENCES[width])
    return str(rng.choice(list(mix), p=list(mix.values())))


RELEASE_LAYER: dict[str, Any] | None = None
"""The release layer (`finetune.release_layer`, `check_release_layer`),
drawn per block at fine-tune time from the simulations already made: a
late start to a share of blocks' releases (`release_start`), a share of
blocks with no lag series (`complete_block`), a share whose lag count is
the rule's times a factor drawn from Normal(1, `sd`) (`lag_jitter`), a
share of blocks with fewer lag series (`lag_patterns`), and
the release cadences of each step width (`draw_cadence`). None leaves each
block's releases as the block design draws them."""

NAMED_PARAMETERS: Final = {
    "uniform": ("lower", "upper"),
    "beta": ("a", "b"),
    "lognormal": ("median", "sdlog"),
}
"""The parameters each named distribution needs (`finetune.draw_named`)."""


def read_release_layer(path: Path | str) -> dict[str, Any]:
    """Return the release layer in a YAML file, checked."""
    import yaml

    layer = yaml.safe_load(Path(path).read_text()) or {}
    check_release_layer(layer)
    return layer


def _check_share_drawn(spec: dict[str, Any], part: str) -> None:
    """Raise unless `spec` is a named distribution within 0 to 1."""
    needs = NAMED_PARAMETERS.get(spec.get("dist", ""))
    if needs is None or any(k not in spec for k in needs):
        raise ValueError(f"release layer: {part} {spec!r}")
    # A lognormal has no upper limit, so it is no share.
    lower, upper = spec.get("lower", 0), spec.get("upper", 1)
    if spec["dist"] == "lognormal" or not 0 <= lower <= upper <= 1:
        raise ValueError(f"release layer: {part} {spec!r}")


def check_release_layer(layer: dict[str, Any]) -> None:
    """Raise unless every part of the release layer can be drawn.

    `start` needs a `share` from 0 to 1 and a named `age_share`
    distribution within 0 to 1; `no_lags` a `share` from 0 to 1;
    `lag_jitter` a `share` from 0 to 1 and a positive `sd`;
    `lag_patterns` a `share` and an `oversize_share` from 0 to 1, a named
    `tail_share` distribution within 0 to 1 and a `mix` of `LOW_MEMORY`
    options summing to one. Each step width of `cadences`
    (`NATIVE_CADENCE`) needs shares of that width's
    cadences (`CADENCES`) summing to one.

    Raises
    ------
    ValueError
        Naming the part that cannot be drawn.
    """
    extra = set(layer) - {
        "start",
        "cadences",
        "no_lags",
        "lag_jitter",
        "lag_patterns",
    }
    if extra:
        raise ValueError(f"release layer: no part {sorted(extra)}")
    if "start" in layer:
        start = layer["start"]
        share = start.get("share")
        if not isinstance(share, (int, float)) or not 0 <= share <= 1:
            raise ValueError(f"release layer: start share {share!r}")
        _check_share_drawn(start.get("age_share", {}), "start age_share")
    if "no_lags" in layer:
        share = layer["no_lags"].get("share")
        if not isinstance(share, (int, float)) or not 0 <= share <= 1:
            raise ValueError(f"release layer: no_lags share {share!r}")
    if "lag_jitter" in layer:
        jitter = layer["lag_jitter"]
        share, sd = jitter.get("share"), jitter.get("sd")
        if not isinstance(share, (int, float)) or not 0 <= share <= 1:
            raise ValueError(f"release layer: lag_jitter share {share!r}")
        if not isinstance(sd, (int, float)) or sd <= 0:
            raise ValueError(f"release layer: lag_jitter sd {sd!r}")
    if "lag_patterns" in layer:
        spec = layer["lag_patterns"]
        if set(spec) != {"share", "oversize_share", "tail_share", "mix"}:
            raise ValueError(f"release layer: lag_patterns {sorted(spec)}")
        for key in ("share", "oversize_share"):
            share = spec[key]
            if not isinstance(share, (int, float)) or not 0 <= share <= 1:
                raise ValueError(f"release layer: lag_patterns {key} {share!r}")
        _check_share_drawn(spec["tail_share"], "lag_patterns tail_share")
        mix = spec["mix"] or {}
        shares = list(mix.values())
        if (
            not mix
            or set(mix) - set(LOW_MEMORY)
            or min(shares) < 0
            or abs(sum(shares) - 1) > 1e-9
        ):
            raise ValueError(f"release layer: lag_patterns mix {mix}")
    for width, mix in layer.get("cadences", {}).items():
        if width not in CADENCES:
            raise ValueError(f"release layer: no step width {width!r}")
        unknown = set(mix) - set(CADENCES[width])
        if unknown:
            raise ValueError(
                f"release layer: {width} has no cadence {sorted(unknown)}"
            )
        shares = list(mix.values())
        if min(shares) < 0 or abs(sum(shares) - 1) > 1e-9:
            raise ValueError(f"release layer: {width} shares {mix}")


def draw_lag_pattern(
    spec: dict[str, Any],
    lags: int,
    rng: np.random.Generator,
    most: int | None = None,
) -> tuple[str, LagPattern | None]:
    """Return a low memory option drawn for a block, and its groups of lags.

    The option is drawn from `spec["mix"]` and groups the block's `lags`
    lags as a forecast's (`forecaster.low_memory_pattern`). The share of
    lags `tail` keeps is drawn from `spec["tail_share"]`, and the option
    returned names it. With `most`, only options of at most that many
    series a place are drawn, at their relative shares. A block of one
    lag, or that no option fits, keeps every lag (`all`).
    """
    if lags < 2:
        return "all", None
    share = draw_named(spec["tail_share"], rng)
    drawn = {}
    for option, weight in spec["mix"].items():
        name = f"tail:{share:.2f}" if option == "tail" else option
        pattern = low_memory_pattern(name, lags)
        if weight and (most is None or len(pattern.starts) <= most):
            drawn[name] = (pattern, weight)
    if not drawn:
        return "all", None
    weights = np.array([weight for _, weight in drawn.values()])
    name = str(rng.choice(list(drawn), p=weights / weights.sum()))
    return name, drawn[name][0]


def release_start(
    days: list[str],
    first: str,
    spec: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[list[str], int]:
    """Return a block's releases from a drawn start day, and its delay.

    With chance `spec["share"]`, the delay is a share of the block's age,
    the days from `first` to its cut-off, drawn from `spec["age_share"]`
    (`finetune.draw_named`) and rounded down to whole days. Every release
    before `first` plus the delay is dropped. The cut's is always kept, so
    no block is left without a release: one that starts after every other
    release has the cut's alone. The first kept release then holds every
    onset reported before it, as the BDBV hub's first release held onsets
    from months before. Otherwise the releases are as given and the delay
    is 0.
    """
    if rng.random() >= spec["share"]:
        return list(days), 0
    begin = dt.date.fromisoformat(first[:10])
    age = (dt.date.fromisoformat(days[-1][:10]) - begin).days
    delay = int(age * draw_named(spec["age_share"], rng))
    start = begin + dt.timedelta(days=delay)
    kept = [d for d in days[:-1] if dt.date.fromisoformat(d) >= start]
    return kept + list(days[-1:]), delay


def check_sources(sources: tuple[str, ...]) -> None:
    """Raise unless every source has its own triangle or is binned.

    A source neither in `foundation.SOURCES` nor in `BINNED` would be cut
    as daily without notice.
    """
    bad = [
        s
        for s in sources
        if (s not in foundation.SOURCES and s not in BINNED)
        or s not in DAYS_PER_STEP
    ]
    if bad:
        raise ValueError(f"sources {bad} are neither native nor binned")


def check_package(root: Path) -> None:
    """Raise unless `nowcastfoundation` is imported from `root`'s packages.

    A venv linked from another worktree imports that worktree's package,
    whose blocks may differ from this one's.
    """
    import nowcastfoundation

    where = Path(nowcastfoundation.__file__).resolve()
    if not where.is_relative_to((Path(root) / "packages").resolve()):
        raise RuntimeError(
            f"nowcastfoundation is imported from {where}, not this worktree "
            f"({Path(root).resolve()})"
        )


MAX_SERIES = 10000
"""Most series in a block of sampled places, whose series count is drawn
log-uniformly up to it, and in a batch of several blocks. It reaches the
grid's largest systems, about 200 places and totals; a block over the
block limit is cut into views."""

CUTS = 48
"""Snapshots (cut-off slots) of each observation draw, spread over its
course: up to 48 blocks a source from one draw, fewer from a draw with
fewer candidate days (`cut_days`). The trainer's `--cuts` sets it."""


def workflow_finetune(key: str) -> Any:
    """Return the workflow's fine-tuning setting `key`.

    `finetune.<key>` in workflow/config.yaml: the trainer's default.
    """
    import yaml

    config = yaml.safe_load((ROOT / "workflow" / "config.yaml").read_text())
    return config["finetune"][key]


PREFIXES = (1000, 2000, 4000, 8000, 16000, 32000, 64000)
"""Outbreaks seen at each saved checkpoint. The last is every training
outbreak."""

EVAL_BLOCKS = 100
"""Validation blocks whose loss is logged during training."""

EVAL_EVERY = 100
"""Steps between logged validation losses."""

OUTPUT_PATCH = 16
"""The model's output patch length."""

LOSS_HORIZON_DAYS: int | None = None
"""Days after the cut-off that a training block's horizon, and so its
loss, runs to; None for the whole horizon, to `AHEAD_WEEKS` past the
cut-off's week."""

SIM_DELAY_WEEKS = 8
"""The simulations' longest delay in weeks, after which a count is
complete, unless an outbreak's settings give `max_delay` in days."""


def _sha256(path: Path) -> str:
    """Return a file's SHA-256."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


QUIET_WINDOW_DAYS = 28
"""Days up to a cut-off over which a block's reported cases are counted
for the quiet rule (`quiet`)."""

QUIET_MIN_CASES: int | None = None
"""Cases a block needs reported across its places in the
`QUIET_WINDOW_DAYS` up to its cut-off to be trained on (`quiet`); None
keeps every block."""


def reported_cases(
    block: dict[str, Any], days_per_step: int, days: int
) -> float:
    """Return a block's cases reported in `days` up to its cut-off.

    Only what is known at the cut-off counts, never the counts after it.
    Each step counts once, at its latest report: before `start`, the
    targets' counts; from `start` to the cut-off, each lag series'
    value at the step's lag from the cut-off (lag series hold a step's
    count as reported at that lag, so summing them would count a case
    once per lag). A block with its country counts the country's cases.
    Otherwise the places are summed within each level (intermediate,
    leaf) and the busiest level counts, so a total does not count its
    places' cases again. `block` is
    `finetune.training_block`'s, before padding.
    """
    x, places = block["context"], block["places"]
    t, n = block["n_targets"], len(places)
    lags, extra = divmod(block["n_covariates"], n)
    if extra:
        raise ValueError(
            f"{block['n_covariates']} lag series over {n} places: not the "
            "same number a place"
        )
    if block["nowcast"] > lags:
        raise ValueError(
            f"nowcast of {block['nowcast']} steps past {lags} lags: it would "
            "read the next place's rows"
        )
    start = block["start"]
    cut = start + block["nowcast"]
    lo = max(cut - -(-days // days_per_step), 0)
    count = np.nansum(x[:n, lo:start], axis=1)
    rows = np.arange(n)
    for step in range(max(lo, start), cut):
        count += np.nan_to_num(x[t + rows * lags + (cut - 1 - step), step])
    levels = np.array(target_levels(places))
    if "national" in levels:
        return float(count[levels == "national"].sum())
    return float(max(count[levels == lv].sum() for lv in set(levels)))


def quiet(block: dict[str, Any], days_per_step: int, min_cases: int) -> bool:
    """Return whether a block has fewer than `min_cases` reported cases.

    The cases are those reported across its places in the
    `QUIET_WINDOW_DAYS` up to its cut-off (`reported_cases`), so the
    rule depends only on what is known at the cut-off.
    """
    return reported_cases(block, days_per_step, QUIET_WINDOW_DAYS) < min_cases


LAYOUT = "ragged"
"""The layout of the training blocks (`nowcastfoundation.forecaster.LAYOUTS`):
`ragged`, the counts to the last complete step and each place's lag
series; or `complete`, the same blocks without their lag series
(`complete_block`), so the context ends at the last complete step."""


def complete_block(block: dict[str, Any]) -> dict[str, Any]:
    """Return a block without its lag series: the complete layout.

    The targets keep their counts to the last complete step (`start`) and
    the truth after it; the nowcast and forecast steps are as before.
    `block` is `finetune.training_block`'s, before padding.
    """
    targets = block["context"][: block["n_targets"]]
    return block | {
        "context": targets,
        "future_covariates": targets[:, block["start"] :].copy(),
        "n_covariates": 0,
        "n_future_covariates": 0,
    }


def pattern_block(
    block: dict[str, Any], pattern: LagPattern | None
) -> dict[str, Any]:
    """Return a block with the lag series of `pattern`, as forecasts give.

    The targets, the last complete step and the nowcast steps are as
    before. `block` is `finetune.training_block`'s, with every lag.
    """
    if pattern is None:
        return block
    x, t, n = block["context"], block["n_targets"], len(block["places"])
    lags = x[t:].reshape(n, block["n_covariates"] // n, x.shape[1])
    kept = pattern.series(lags.transpose(0, 2, 1)).transpose(0, 2, 1)
    context = np.concatenate([x[:t], kept.reshape(-1, x.shape[1])])
    return block | {
        "context": context,
        "future_covariates": context[:, block["start"] :].copy(),
        "n_covariates": len(context) - t,
        "n_future_covariates": len(context) - t,
    }


def _pad(
    block: dict[str, Any],
    context: int,
    loss_days: int | None = None,
    days_per_step: int = 1,
) -> dict[str, Any]:
    """Pad a block to `context` steps and its horizon in whole patches.

    The model predicts in patches of `OUTPUT_PATCH` steps, so a block's
    prediction length is its horizon, its nowcast and forecast steps,
    rounded up to whole patches; the steps past the horizon are missing.
    With `loss_days`, the horizon stops at the nowcast steps and the
    steps covering `loss_days` days after them, of `days_per_step` days
    each. Long context is cropped. The arrays are numpy, so blocks are
    cut without torch; the trainer makes them tensors
    (`finetune.stream.tensors`).
    """
    start, h = block["start"], block["horizon"]
    if loss_days is not None:
        h = min(h, block["nowcast"] + -(-loss_days // days_per_step))
    length = -(-h // OUTPUT_PATCH) * OUTPUT_PATCH
    x = block["context"]
    keep = min(start, context)
    out = np.full((x.shape[0], context + length), np.nan, dtype=np.float32)
    out[:, context - keep : context + h] = x[:, start - keep : start + h]
    return {
        "context": out,
        "future_covariates": out[:, context:],
        "n_targets": block["n_targets"],
        "n_covariates": block["n_covariates"],
        "n_future_covariates": block["n_future_covariates"],
        "prediction_length": length,
        "nowcast": block["nowcast"],
    }


def strata(settings: pd.Series) -> list[str]:
    """Return an outbreak's strata, with or without cases."""
    places = [f"P{i:02d}" for i in range(1, int(settings["n_places"]) + 1)]
    n_ages = settings.get("n_ages", 1)
    n_ages = 1 if pd.isna(n_ages) else int(n_ages)
    ages = [f"A{i}" for i in range(1, n_ages + 1)]
    if len(places) > 1 and len(ages) > 1:
        return [f"{p}-{a}" for p in places for a in ages]
    return ages if len(ages) > 1 else places


LEVEL_MIX = (
    "all_levels",
    "leaves_national",
    "leaves",
    "national",
    "single",
    "margins",
    "age_grouped",
)
"""A block's levels: the country, intermediate totals and leaves (as the
deployed block: national, provinces, zones), leaves and the country,
leaves only, the country only, one leaf only, or the margins. The
country only and one leaf only are univariate series from the same
outbreaks. All levels need nested strata (regions of places, or places
by ages). The margins are the country with each place's and each age
group's total and no place-by-age leaves (`MARGINS_SHARE`). Grouped by
age is the country, each age group's total and the place-by-age leaves,
with no place totals (`AGE_GROUPED_SHARE`)."""

MARGINS_SHARE = 0.2
"""Share of the multivariate blocks of places by ages that hold their
margins: the country, each place's total and each age group's total,
without the place-by-age leaves. They are two breakdowns that each sum to
the country, as Germany's states and national age groups are."""

AGE = re.compile(r"A\d+")
"""An age group's name, a stratum of places by ages or a total across
places."""

PARENT_MIX = ("exact", "unallocated")
"""How the country of a block with places relates to them, drawn evenly:
their sum, or more than their sum (cases with no place)
(`finetune.country_counts`). No data we use report a country later than
its places. A block of some of the
places is also not their sum. Parent means belongs to, not sums to."""

PARENTS: dict[str, Any] | None = None
"""The grid's parents, from its file's `aggregation` (`grid_parents`), or
None before `use_grid` or for a grid with no `aggregation`, whose parents
are `PARENT_MIX` drawn evenly with `finetune.PARENT_DRAWS`."""


def grid_parents(path: Path) -> dict[str, Any] | None:
    """Return the grid file's parents, or None if it sets none.

    The share of blocks with places whose country is their exact sum or
    has unallocated cases (`aggregation.parents`, weights), and the named
    distribution of the unallocated share (`finetune.country_counts`).
    """
    import yaml

    config = yaml.safe_load(Path(path).read_text())
    aggregation = config.get("aggregation")
    if aggregation is None:
        return None
    weights = aggregation["parents"]
    total = sum(weights.values())
    dists = config["distributions"]
    return {
        "shares": {k: w / total for k, w in weights.items()},
        "unallocated_share": dists[aggregation["unallocated_share"]],
    }


UNIVARIATE_SHARE = 0.2
"""Share of blocks that are one series, the country or one leaf; the rest
are multivariate, shared evenly among their mixes."""


def simulation_regions(settings: pd.Series) -> dict[str, str] | None:
    """Return each place's id in its simulation's regions, or None.

    The simulator puts four or more flat places in regions
    (`simulator.draws`, the grid's `regions`) and its settings list each
    place's region, from 1 (`place_region`). Every block of the
    simulation totals its places in them, so they are one set of regions
    a simulation. Places by ages, and fewer than four places, have none.

    Raises
    ------
    ValueError
        If four or more flat places have no region each in the settings.
    """
    n_ages = settings.get("n_ages", 1)
    if not pd.isna(n_ages) and int(n_ages) > 1:
        return None
    places = strata(settings)
    if len(places) < 4:
        return None
    raw = settings.get("place_region")
    given = (
        []
        if raw is None or pd.isna(raw)
        else [int(float(x)) for x in str(raw).split(";")]
    )
    if len(given) != len(places):
        raise ValueError(
            f"{len(places)} places but {len(given)} regions in the settings: "
            "simulate them again"
        )
    return {p: f"R{r}-{p}" for p, r in zip(places, given, strict=True)}


def target_levels(places: tuple[str, ...]) -> tuple[str, ...]:
    """Return the level of each place of a block.

    The levels are national, intermediate (a total of strata) or leaf.
    """
    # Margins (place totals and age totals, no leaves) are totals too.
    margins = any(AGE.fullmatch(p) for p in places) and any(
        p != NATIONAL and not AGE.fullmatch(p) for p in places
    )
    nested = margins or any("-" in p for p in places)
    return tuple(
        "national"
        if p == NATIONAL
        else "leaf"
        if "-" in p or not nested
        else "intermediate"
        for p in places
    )


def whole_system(
    provinces: list[str],
    rng: np.random.Generator,
    age_rng: np.random.Generator | None = None,
) -> tuple[tuple[str, ...], str]:
    """Return a block of a whole simulated system and its level mix.

    Every stratum with every total it is part of: the country, each
    group's total (a place's over its ages, or a region's over its
    places), each age group's total across places, and the leaves; flat
    places are the country and its places. At `UNIVARIATE_SHARE`, and for
    a system of one stratum, the country alone. Places by ages hold their
    margins instead at `MARGINS_SHARE`: the country, the place totals and
    the age totals. Of the rest, at `AGE_GROUPED_SHARE` drawn from
    `age_rng`, they are laid out by age: the country, the age totals and
    the leaves, with no place totals. Strata are never cut out of the
    system they were simulated with.
    """
    if len(provinces) < 2 or rng.random() < UNIVARIATE_SHARE:
        return (NATIONAL,), "national"
    if not any("-" in p for p in provinces):
        return (NATIONAL, *sorted(provinces)), "leaves_national"
    groups = sorted({p.split("-")[0] for p in provinces})
    ages = sorted(
        {
            parts[1]
            for parts in (p.split("-") for p in provinces)
            if len(parts) > 1 and re.fullmatch(r"A\d+", parts[1])
        }
    )
    if not ages:
        return (NATIONAL, *groups, *sorted(provinces)), "all_levels"
    by_age = age_rng is not None and age_rng.random() < AGE_GROUPED_SHARE
    if rng.random() < MARGINS_SHARE:
        return (NATIONAL, *groups, *ages), "margins"
    if by_age:
        return (NATIONAL, *ages, *sorted(provinces)), "age_grouped"
    return (NATIONAL, *groups, *ages, *sorted(provinces)), "all_levels"


BLOCK_LIMIT: int | None = None
"""Most series in a block (`finetune.block_limit`, `resolve_block_limit`),
the training GPU's block capacity, or None for no limit. A whole system
over it is cut into views (`system_views`)."""

LIMIT_STEP: Final = 50
"""The block limit is a whole number of these series."""


def auto_block_limit(
    total: int,
    tokens: int | None = None,
    size: str = "base",
) -> int:
    """Return the most series a GPU with `total` bytes trains in a block.

    The most series a training step of `size` with every encoder block
    recomputed fits (`memory.training_capacity`, at `tokens` tokens, by
    default `memory.TRAIN_TOKENS`), rounded down to `LIMIT_STEP` and at
    least `LIMIT_STEP`. Memory alone sets it, never speed, so a system
    trains whole wherever it fits at all.
    """
    from nowcastfoundation import memory

    tokens = memory.TRAIN_TOKENS if tokens is None else tokens
    fits = memory.training_capacity(total, tokens, size=size)
    fits = fits // LIMIT_STEP * LIMIT_STEP
    return int(max(LIMIT_STEP, fits))


def resolve_block_limit(
    value: int | str | None,
    device: str,
    no_gpu: int | None = None,
    size: str = "base",
) -> int | None:
    """Return the block limit `value` gives on `device`.

    A number is kept and None is no limit. `auto` is `auto_block_limit`
    of the GPU's memory (`gpu_memory`) for `size`, so the real-data
    blocks cut beside the trainer get its limit. Without a GPU to measure
    it is `no_gpu`, by default the workflow's
    `finetune.block_limit_no_gpu`.
    """
    if value is None:
        return None
    if value != "auto":
        return int(value)
    total = gpu_memory(device)
    if total is None:
        if no_gpu is None:
            return int(workflow_finetune("block_limit_no_gpu"))
        return no_gpu
    return auto_block_limit(total, size=size)


REFERENCE_BATCH: Final = 256
"""The batch the base learning rates are set for (`scaled_rate`), and
`auto`'s without CUDA (`batchtune`)."""


def batch_size_arg(text: str) -> int | str:
    """Read a `--batch-size`: a number of series or `auto`."""
    return "auto" if text == "auto" else int(text)


def scaled_rate(base: float, batch: int) -> float:
    """Return the peak learning rate of a batch of `batch` series.

    `base` is the rate at `REFERENCE_BATCH`, kept exactly there; it grows
    with the square root of the batch, the rule for adaptive optimisers
    such as AdamW (Malladi et al., 2022), so a batch four times the
    reference trains at twice the rate.
    """
    if batch == REFERENCE_BATCH:
        return base
    return float(base * (batch / REFERENCE_BATCH) ** 0.5)


def gpu_name(device: str) -> str | None:
    """Return the name of the CUDA GPU `device` names, None without one.

    Read as `gpu_memory` reads its memory.
    """
    import subprocess

    text = str(device)
    if not text.startswith("cuda"):
        return None
    index = text.split(":", 1)[1] if text.startswith("cuda:") else "0"
    query = ["nvidia-smi", "-i", index, "--query-gpu=name"]
    try:
        out = subprocess.run(
            [*query, "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.strip()
        if out:
            return out.splitlines()[0]
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return str(torch.cuda.get_device_name(int(index)))


def gpu_memory(device: str) -> int | None:
    """Return the bytes of memory of the CUDA GPU `device` names.

    `cuda:N` is GPU N and any other device the first GPU. Read with
    `nvidia-smi`, so a process without torch, as the real-data block cut
    may be, reads what the trainer reads; else from torch. None without
    a GPU.
    """
    import subprocess

    text = str(device)
    index = text.split(":", 1)[1] if text.startswith("cuda:") else "0"
    query = [
        "nvidia-smi",
        "-i",
        index,
        "--query-gpu=memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.run(
            query, capture_output=True, text=True, check=True, timeout=30
        ).stdout
        return int(out.split()[0]) * 2**20
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(f"cuda:{index}")
    return int(props.total_memory)


def block_limit_arg(text: str) -> int | str:
    """Read a `--block-limit`: a number of series or `auto`."""
    return "auto" if text == "auto" else int(text)


VIEW_RULE: Final = (
    "a whole system over the block limit becomes views that each fit: its "
    "top levels aggregated up (strata into their places or regions, then "
    "those into the country) and each region or place with its leaves and "
    "its own total, as many leaves a block as fit"
)
"""The rule `system_views` follows, recorded in the settings."""


View = tuple[str, tuple[str, ...], list[str]]
"""A view of a system: its kind, its places and the levels collapsed."""


def held_views(views: list[View], places: tuple[str, ...]) -> list[View]:
    """Return `views` with only the places the system holds.

    A system laid out by age (`whole_system`) has no place totals, so a
    view asking for one keeps the rest of its places: a subtree its
    leaves, and the top view the country, its places then collapsed too.
    """
    held = set(places)
    out: list[View] = []
    for kind, view, collapsed in views:
        kept = tuple(p for p in view if p in held)
        if not kept:
            continue
        if kind == "top" and kept != view and "places" not in collapsed:
            collapsed = [*collapsed, "places"]
        out.append((kind, kept, collapsed))
    return out


def system_views(
    places: tuple[str, ...], cap: int, by_age: bool = False
) -> list[tuple[str, tuple[str, ...], list[str]]]:
    """Return the views of a whole system that hold at most `cap` places.

    Each view is its kind, its places and the levels collapsed in it. A
    system within `cap` is one view, `whole`. Over it, `top` is the
    country with its places or regions, the strata summed into them, or
    the country alone if those do not fit; and each `subtree` is a place
    or region with its leaves and its own total (the country, for flat
    places), as many leaves as fit with it, so every leaf is in one.
    With `by_age`, a system of places by ages is cut by age instead:
    `top` is the country with the age totals, and each `subtree` an age
    total with its place leaves. Totals are sums of what the system
    simulated, never estimates. A view keeps only the places the system
    holds (`held_views`).
    """
    places = tuple(places)
    if len(places) <= cap:
        return [("whole", places, [])]
    nested = any("-" in p for p in places)
    leaves = [p for p in places if "-" in p]
    ages = sorted(
        {
            p.split("-")[1]
            for p in leaves
            if len(p.split("-")) > 1 and AGE.fullmatch(p.split("-")[1])
        }
    )
    if by_age and ages:
        top: tuple[str, ...] = (NATIONAL, *ages)
        collapsed = ["strata"]
        if len(top) > cap:
            top, collapsed = (NATIONAL,), ["strata", "ages"]
        trees = [(a, [p for p in leaves if p.split("-")[1] == a]) for a in ages]
    elif nested:
        groups = sorted({p.split("-")[0] for p in leaves})
        top = (NATIONAL, *groups)
        collapsed = ["strata"]
        if len(top) > cap:
            top, collapsed = (NATIONAL,), ["strata", "places"]
        trees = [
            (g, [p for p in leaves if p.split("-")[0] == g]) for g in groups
        ]
    else:
        top, collapsed = (NATIONAL,), ["places"]
        trees = [(NATIONAL, [p for p in places if p != NATIONAL])]
    out = [("top", top, collapsed)]
    for total, members in trees:
        if cap < 2:
            out += [("subtree", (m,), []) for m in members]
            continue
        step = cap - 1
        out += [
            ("subtree", (total, *members[i : i + step]), [])
            for i in range(0, len(members), step)
        ]
    return held_views(out, places)


ACTIVE_VIEW_SHARE: float = 0.0
"""Share of whole systems over the block limit cut as forecasts cut a
system with active zones (`active_views`) rather than by `system_views`
(`finetune.active_view_share`)."""


ACTIVE_VIEW_SHARE_FIT: float = 0.0
"""Share of whole blocks of multi-tier systems within the block limit laid
out as the Ebola forecast lays them out (`active_split`), rather than
whole (`finetune.active_view_share_fit`)."""


AGE_GROUPED_SHARE: float = 0.0
"""Share of whole blocks of places by ages laid out by age: the country,
the age totals and the leaves, with no place totals (`whole_system`,
`finetune.age_grouped_share`)."""


AGE_VIEW_SHARE: float = 0.0
"""Share of systems of places by ages over the block limit cut by age:
the country with the age totals, and each age total with its place
leaves (`system_views`, `finetune.age_view_share`)."""


def active_rule() -> tuple[int | None, int, int]:
    """Return the forecasts' active-zone rule (`forecaster.active_zone_rule`).

    The cases, weeks and recent weeks of the fine-tuned models' config.
    """
    return foundation.active_zone_rule(ROOT / foundation.FINETUNED_CONFIG)


def multi_tier(places: tuple[str, ...]) -> bool:
    """Return whether a system has places between the country and leaves."""
    return any("-" in p for p in places)


def active_leaves(
    counts: pd.DataFrame, cut_date: str, leaves: list[str]
) -> list[str]:
    """Return the leaves the forecasts' active-zone rule takes as active.

    As `forecaster.active_places`, uncapped: at least the rule's cases in
    its weeks to the cut-off and one in its recent weeks, as reported by
    the cut-off (`active_rule`). Without a case threshold every leaf.
    """
    cases, weeks, recent = active_rule()
    if cases is None:
        return list(leaves)
    window = recent_cases(counts, cut_date, 7 * weeks)
    lately = recent_cases(counts, cut_date, 7 * recent) if recent else None
    return [
        p
        for p in leaves
        if window.get(p, 0.0) >= cases
        and (lately is None or lately.get(p, 0.0) >= 1)
    ]


def active_split(
    places: tuple[str, ...], active: list[str]
) -> list[tuple[str, tuple[str, ...], list[str]]]:
    """Return a multi-tier system laid out as the Ebola forecast lays it out.

    One joint view of the country, every top-level place and the `active`
    leaves, then each top-level place with all its leaves, each keeping
    only the places the system holds (`held_views`).
    """
    leaves = [p for p in places if "-" in p]
    groups = sorted({p.split("-")[0] for p in leaves})
    joint = (NATIONAL, *groups, *(p for p in leaves if p in active))
    out: list[tuple[str, tuple[str, ...], list[str]]] = [("active", joint, [])]
    for g in groups:
        members = tuple(p for p in leaves if p.split("-")[0] == g)
        out.append(("subtree", (g, *members), []))
    return held_views(out, places)


def recent_cases(
    counts: pd.DataFrame, cut_date: str, days: int = QUIET_WINDOW_DAYS
) -> dict[str, float]:
    """Return each place's cases in the `days` to a cut-off.

    Onsets in the window up to `cut_date`, as reported by it, so what is
    known at the cut-off.
    """
    cut = pd.Timestamp(cut_date)
    since = cut - pd.Timedelta(days=days)
    ref = pd.to_datetime(counts["reference_date"])
    rep = pd.to_datetime(counts["report_date"])
    known = counts[(rep <= cut) & (ref > since) & (ref <= cut)]
    totals = known.groupby("location")["count"].sum()
    return {str(k): float(v) for k, v in totals.items()}


def active_views(
    places: tuple[str, ...], cap: int, recent: Mapping[str, float]
) -> list[tuple[str, tuple[str, ...], list[str]]]:
    """Return the views of a whole system cut as forecasts cut it.

    As the forecaster's active-zone split (`forecaster.active_views`):
    one joint view of the country, every top-level place and as many of
    the leaves with the most `recent` cases as fit `cap`, then each
    top-level place with its leaves, as many as fit, so every leaf is in
    a view of its own place. Flat places, or more top-level places than
    fit with the country, are cut by `system_views`. Each view keeps only
    the places the system holds (`held_views`).
    """
    places = tuple(places)
    leaves = [p for p in places if "-" in p]
    groups = sorted({p.split("-")[0] for p in leaves})
    if not leaves or len(places) <= cap or 1 + len(groups) > cap:
        return system_views(places, cap)
    room = cap - 1 - len(groups)
    busiest = sorted(leaves, key=lambda p: (-recent.get(p, 0.0), p))[:room]
    joint = (NATIONAL, *groups, *(p for p in leaves if p in busiest))
    out: list[tuple[str, tuple[str, ...], list[str]]] = [("active", joint, [])]
    step = max(1, cap - 1)
    for g in groups:
        members = [p for p in leaves if p.split("-")[0] == g]
        out += [
            ("subtree", (g, *members[i : i + step]), [])
            for i in range(0, len(members), step)
        ]
    return held_views(out, places)


def choose_places(
    provinces: list[str], budget: int, rng: np.random.Generator
) -> tuple[tuple[str, ...], str]:
    """Return a block's places and its level mix (`LEVEL_MIX`).

    At most `budget` places are below the country. All levels are the
    country, the totals of the chosen leaves' groups (and, for places by
    ages, the age groups' totals) and the leaves. The margins, of places
    by ages at `MARGINS_SHARE`, are the country, every age group's total
    and as many place totals as fit, when a place fits with them.
    """
    nested = any("-" in p for p in provinces)
    ages = sorted(
        {
            parts[1]
            for parts in (p.split("-") for p in provinces)
            if len(parts) > 1 and AGE.fullmatch(parts[1])
        }
    )
    if rng.random() < UNIVARIATE_SHARE:
        mix = str(rng.choice(LEVEL_MIX[3:5]))
    elif ages and len(ages) < budget and rng.random() < MARGINS_SHARE:
        mix = "margins"
    else:
        mix = str(rng.choice(LEVEL_MIX[:3] if nested else LEVEL_MIX[1:3]))
    # A block's size gives way to its level mix: leaves need at least one
    # place below the country, all levels a group's total and a leaf.
    budget = max(budget, 2 if mix == "all_levels" else 1)
    if mix == "national":
        return (NATIONAL,), mix
    if mix == "margins":
        places = sorted({p.split("-")[0] for p in provinces})
        k = min(len(places), budget - len(ages))
        totals = sorted(str(g) for g in rng.choice(places, k, False))
        return (NATIONAL, *totals, *ages), mix
    if mix == "single":
        return (str(rng.choice(provinces)),), mix
    if mix in ("leaves_national", "leaves"):
        k = min(budget, len(provinces))
        picked = tuple(str(p) for p in sorted(rng.choice(provinces, k, False)))
        return ((NATIONAL,) if mix == "leaves_national" else ()) + picked, mix
    groups: dict[str, list[str]] = {}
    for p in provinces:
        groups.setdefault(p.split("-")[0], []).append(p)
    chosen: list[str] = []
    leaves: list[str] = []
    for parent in rng.permutation(sorted(groups)):
        room = budget - len(chosen) - len(leaves) - 1
        if room < 1:
            break
        chosen.append(str(parent))
        leaves.extend(sorted(groups[parent])[:room])
        if room < len(groups[parent]):
            break
    if not chosen:
        # Too small a budget for a group: one group's total and a leaf.
        parent = sorted(groups)[0]
        chosen, leaves = [parent], [sorted(groups[parent])[0]]
    totals = sorted(chosen)
    if ages and rng.random() < 0.5:
        room = budget - len(chosen) - len(leaves)
        totals += ages[: max(room, 0)]
    return (NATIONAL, *totals, *sorted(leaves)), mix


def cut_days(
    first: str, last: str, width: int, cuts: int, rng: np.random.Generator
) -> list[str]:
    """Return a source's cut-offs, one day in each of `cuts` equal stretches.

    The candidates are every day from `3 * width` days after `first`, so
    a block has two steps of context before one lag, to `last`. They are
    split into `cuts` stretches of as equal a length as whole days allow,
    and one day is drawn uniformly in each, so the cut-offs are distinct
    and fall in the outbreak's rising, peak and falling phases. With fewer
    candidates than `cuts`, each is a stretch: every candidate is a
    cut-off, none repeated.

    Parameters
    ----------
    first, last : str
        The first report and the last day a cut-off may fall on, ISO.
    width : int
        Days in a step of the source.
    cuts : int
        The most cut-offs.
    rng : numpy.random.Generator
        Draws the day in each stretch.

    Returns
    -------
    list of str
        The cut-offs in order, ISO format; at most `cuts`, none if no day
        leaves enough history.
    """
    start = dt.date.fromisoformat(first[:10]) + dt.timedelta(days=3 * width)
    n = (dt.date.fromisoformat(last[:10]) - start).days + 1
    k = min(cuts, max(n, 0))
    if k == 0:
        return []
    bounds = (np.arange(k + 1) * n) // k
    picked = rng.integers(bounds[:-1], bounds[1:])
    return [(start + dt.timedelta(days=int(i))).isoformat() for i in picked]


def outbreak_blocks(
    counts: pd.DataFrame,
    provinces: list[str],
    rng: np.random.Generator,
    delay_weeks: int = SIM_DELAY_WEEKS,
    cuts: int | None = None,
    picks: set[tuple[str, int]] | None = None,
    empty: list[str] | None = None,
    place_regions: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Return the training blocks of one outbreak.

    Each source is cut at `cuts` (`CUTS`) forecast origins spread over the
    outbreak's course (`cut_days`): distinct days, one in each of `cuts`
    equal stretches of the days from enough history for one lag to
    `delay_weeks` + 5 weeks before the last report, so they fall in its
    rising, peak and falling phases. An outbreak with fewer such days
    than `cuts` is cut once on each, so it gives fewer blocks. Slot $j$
    is the $j$th cut-off in date order. With `picks`, only those
    (source, slot) blocks are cut. A block's series
    count is drawn log-uniformly from 1 to `MAX_SERIES`,
    and its places (`choose_places`) are about that many series at its
    lag, with the country first. Its release lags follow `LAG_RULE`, the
    rule forecasts use. A block whose places have no release
    rows by its cut (strata with no cases) is skipped and, with `empty`,
    described there. Each block's releases run up to its cut at a cadence
    drawn for its source (`draw_cadence`), recorded as its `cadence`.
    Every block's targets past its context follow `TRUTH_RULE`, with the
    outbreak's one truth delay $T$, recorded as its `truth_delay`. An
    outbreak with no truth delay (`truth_delay_defined`) gives no blocks
    and, with `empty`, is described there. Flat places nest in
    `place_regions`, each place's id in its simulation's region
    (`simulation_regions`), when given.
    """
    cuts = CUTS if cuts is None else cuts
    if not truth_delay_defined(counts):
        # No case is seen at every delay (`truth_delay_days`), as in a
        # simulation of a few days with one case: no target has a truth.
        if empty is not None:
            empty.append("truth delay undefined: no case seen at every delay")
        return []
    truth_delay = truth_delay_days(counts)
    first = str(counts["report_date"].min())
    end = pd.Timestamp(counts["report_date"].max()).date()
    last = end - dt.timedelta(weeks=delay_weeks + 5)
    # Each source's cut-offs, from a child generator, so a slot's cut-off
    # is the same whichever slots are picked.
    cut_rng = rng.spawn(1)[0]
    # Whether a system over the block limit is cut as forecasts cut it,
    # from its own child generator, so the other draws are as without it.
    view_rng = rng.spawn(1)[0]
    # Whether a multi-tier system within the limit is laid out as the
    # Ebola forecast lays it out, from a child generator of its own.
    fit_rng = rng.spawn(1)[0]
    # Whether a system of places by ages is laid out, or cut over the
    # limit, by age: children of `fit_rng`, so every other generator's
    # draws are as without them.
    age_rng, age_view_rng = fit_rng.spawn(2)
    cutoffs = {
        source: cut_days(
            first, last.isoformat(), DAYS_PER_STEP[source], cuts, cut_rng
        )
        for source in SOURCES
    }
    # Flat places nest in their simulation's regions, each a total of its
    # places. Only places nest in regions; age groups total across places.
    flat = all("-" not in p and p.startswith("P") for p in provinces)
    if flat and place_regions is not None:
        nest = dict(place_regions)
        counts = counts.assign(location=counts["location"].map(nest))
        provinces = sorted(nest.values())
    out = []
    for source in SOURCES:
        for j in range(cuts):
            if picks is not None and (source, j) not in picks:
                continue
            if j >= len(cutoffs[source]):
                continue
            width = DAYS_PER_STEP[source]
            cut_date = cutoffs[source][j]
            # The most lags the history before the cut-off allows, with
            # two steps of context: the block's lags are at most this.
            history = (
                dt.date.fromisoformat(cut_date)
                - dt.date.fromisoformat(first[:10])
            ).days // width
            places: tuple[str, ...] = (NATIONAL,)
            mix = "national"
            # A place's rows at most: its counts and its lags.
            rows = history - 2 + 1
            if WHOLE_SYSTEM:
                # The whole system, however many series: a block is never
                # skipped for its size.
                places, mix = whole_system(provinces, rng, age_rng)
            elif len(provinces) > 1:
                size = np.exp(rng.uniform(0, np.log(MAX_SERIES)))
                fits = MAX_SERIES // rows - 1
                budget = min(round(size / rows) - 1, fits)
                places, mix = choose_places(provinces, budget, rng)
            # How the country relates to its places, drawn from a child
            # generator, so the other draws are as without it.
            parent_rng, option_rng = rng.spawn(2)
            parent = "exact"
            parents = PARENTS
            if len(places) > 1 and places[0] == NATIONAL:
                if parents is None:
                    parent = str(parent_rng.choice(PARENT_MIX))
                else:
                    kinds = list(parents["shares"])
                    shares = list(parents["shares"].values())
                    parent = str(parent_rng.choice(kinds, p=shares))
            # A draw the cadence and release days follow in the stream.
            option_rng.integers(3)
            # The releases follow the source's cadence (`CADENCES`), up to
            # the slot's cut.
            cadence = draw_cadence(source, option_rng)
            days = release_days(first, cut_date, cadence, option_rng)
            # A late start to the releases (`RELEASE_LAYER`), from a child
            # generator, so the other draws are as without it.
            start_days, no_lags, lag_scale = 0, False, 1.0
            grouping: dict[str, Any] | None = None
            lag_kind = "all"
            pattern: LagPattern | None = None
            if RELEASE_LAYER is not None:
                layer_rng = option_rng.spawn(1)[0]
                if "start" in RELEASE_LAYER:
                    days, start_days = release_start(
                        days, first, RELEASE_LAYER["start"], layer_rng
                    )
                # Counts alone, as when only the latest data are at hand.
                if "no_lags" in RELEASE_LAYER:
                    share = RELEASE_LAYER["no_lags"]["share"]
                    no_lags = bool(layer_rng.random() < share)
                # The rule's lag count scaled by a drawn factor.
                if "lag_jitter" in RELEASE_LAYER:
                    jitter = RELEASE_LAYER["lag_jitter"]
                    if layer_rng.random() < jitter["share"]:
                        lag_scale = float(layer_rng.normal(1.0, jitter["sd"]))
                # Fewer lag series, drawn once the lags are counted.
                if "lag_patterns" in RELEASE_LAYER:
                    spec = RELEASE_LAYER["lag_patterns"]
                    if layer_rng.random() < spec["share"]:
                        grouping = spec
            totals = any("-" in p for p in provinces)
            # A view with the country draws its cases as the whole did.
            country_rng = copy.deepcopy(parent_rng)
            # The system's releases, lags, triangle and truth, read once
            # for the block and all its views.
            shared: dict[Any, Any] = {}
            block = training_block(
                counts,
                source,
                places,
                days,
                totals=totals,
                parent=parent,
                rng=parent_rng,
                parent_draws=parents,
                lag_scale=lag_scale,
                truth_delay=truth_delay,
                shared=shared,
            )
            if block is None:
                if empty is not None:
                    empty.append(f"{source} cut {j}: {', '.join(places)}")
                continue
            if block["start"] < 2:
                continue
            if QUIET_MIN_CASES is not None and quiet(
                block, DAYS_PER_STEP[source], QUIET_MIN_CASES
            ):
                continue
            # After `quiet`, which reads each step at its own lag, and
            # before the block limit, which counts the series given.
            if grouping and not no_lags and LAYOUT != "complete":
                lag_kind, pattern = draw_lag_pattern(
                    grouping, block["n_covariates"] // len(places), layer_rng
                )
            block = pattern_block(block, pattern)
            # A share of the systems over the limit are kept whole with
            # fewer lag series, where that fits, in place of views.
            layer = (RELEASE_LAYER or {}).get("lag_patterns")
            if (
                layer is not None
                and pattern is None
                and BLOCK_LIMIT is not None
                and block["context"].shape[0] > BLOCK_LIMIT
                and not no_lags
                and LAYOUT != "complete"
                and layer_rng.random() < layer["oversize_share"]
            ):
                n = len(places)
                lag_kind, pattern = draw_lag_pattern(
                    layer,
                    block["n_covariates"] // n,
                    layer_rng,
                    (BLOCK_LIMIT - block["n_targets"]) // n,
                )
                block = pattern_block(block, pattern)
            whole: dict[str, Any] = {"kind": "whole"}
            views: list[
                tuple[dict[str, Any], tuple[str, ...], str, str, dict[str, Any]]
            ] = [(block, places, mix, parent, whole)]
            series = int(block["context"].shape[0])
            over = BLOCK_LIMIT is not None and series > BLOCK_LIMIT
            fit_split = None
            if (
                not over
                and multi_tier(places)
                and fit_rng.random() < ACTIVE_VIEW_SHARE_FIT
            ):
                leaves = [p for p in places if "-" in p]
                fit_split = active_split(
                    places, active_leaves(counts, cut_date, leaves)
                )
            if over or fit_split is not None:
                views = []
                cap = max(
                    1, int((BLOCK_LIMIT or series) * len(places) // series)
                )
                recent = (
                    recent_cases(counts, cut_date)
                    if over and view_rng.random() < ACTIVE_VIEW_SHARE
                    else None
                )
                by_age = over and age_view_rng.random() < AGE_VIEW_SHARE
                while True:
                    views = []
                    split = (
                        fit_split
                        if fit_split is not None
                        else system_views(places, cap, by_age)
                        if recent is None
                        else active_views(places, cap, recent)
                    )
                    for kind, view, collapsed in split:
                        has_country = len(view) > 1 and view[0] == NATIONAL
                        how = parent if has_country else "exact"
                        part = training_block(
                            counts,
                            source,
                            view,
                            days,
                            totals=totals,
                            parent=how,
                            rng=copy.deepcopy(country_rng),
                            parent_draws=parents,
                            lag_scale=lag_scale,
                            truth_delay=truth_delay,
                            system=places,
                            shared=shared,
                        )
                        if part is None or part["start"] < 2:
                            if empty is not None:
                                empty.append(
                                    f"{source} cut {j} {kind}: "
                                    f"{', '.join(view)}"
                                )
                            continue
                        part = pattern_block(part, pattern)
                        n = int(part["context"].shape[0])
                        record: dict[str, Any] = {
                            "kind": kind,
                            "collapsed": collapsed,
                            "places_before": len(places),
                            "places_after": len(view),
                            "series_before": series,
                            "series_after": n,
                        }
                        view_mix = (
                            "national"
                            if view == (NATIONAL,)
                            else "leaves_national"
                            if kind == "top"
                            else "all_levels"
                            if kind == "active"
                            else "subtree"
                        )
                        views.append((part, view, view_mix, how, record))
                    # Views take the whole's lags, as a forecast's do; a view
                    # still over the limit takes fewer places.
                    fits = BLOCK_LIMIT is None or all(
                        v[0]["context"].shape[0] <= BLOCK_LIMIT for v in views
                    )
                    if fit_split is not None and not fits:
                        # A view of the split over the limit: the system
                        # is cut by `system_views` instead.
                        fit_split = None
                        continue
                    if fits or cap == 1:
                        break
                    cap -= 1
            for part, view, view_mix, how, record in views:
                if LAYOUT == "complete" or no_lags:
                    part = complete_block(part)
                padded = _pad(
                    part, CONTEXT, LOSS_HORIZON_DAYS, DAYS_PER_STEP[source]
                )
                levels = target_levels(view)
                padded["levels"] = tuple(
                    levels[i] for i in part["target_places"]
                )
                padded["places"] = tuple(view)
                padded["target_places"] = list(part["target_places"])
                padded["parent"] = how
                padded["mix"] = view_mix
                padded["source"] = source
                padded["cadence"] = cadence
                padded["release_start_days"] = start_days
                padded["no_lags"] = no_lags
                padded["lag_scale"] = lag_scale
                padded["lag_pattern"] = lag_kind
                padded["truth_delay"] = truth_delay
                padded["first_release"] = days[0]
                padded["releases"] = len(days)
                padded["cut_date"] = days[-1]
                padded["cut"] = j
                padded["view"] = record
                out.append(padded)
    return out


def size_class(n: int) -> int:
    """Return a block's size class, by powers of two of its series."""
    return int(np.floor(np.log2(n)))


def plan_batches(
    sizes: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
) -> list[list[int]]:
    """Return batches of block indices that use every block once.

    Blocks are shuffled and packed in that order into batches of one size
    class while together they hold at most `batch_size` series, so a
    block of `batch_size` series or more is a batch on its own. A step's
    group attention runs over all its series, so blocks packed together
    cost the work between them, which the mask discards: only small
    blocks share a step. The batches are then shuffled.
    """
    filling: dict[int, list[int]] = {}
    held: dict[int, int] = {}
    batches = []
    for i in rng.permutation(len(sizes)):
        c = size_class(int(sizes[i]))
        if filling.get(c) and held[c] + int(sizes[i]) > batch_size:
            batches.append(filling.pop(c))
            held[c] = 0
        filling.setdefault(c, []).append(int(i))
        held[c] = held.get(c, 0) + int(sizes[i])
        if held[c] >= batch_size:
            batches.append(filling.pop(c))
            held[c] = 0
    batches.extend(b for b in filling.values() if b)
    return [batches[j] for j in rng.permutation(len(batches))]


def plan_by_length(
    lengths: np.ndarray,
    sizes: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
) -> list[tuple[int, list[int]]]:
    """Return batches of blocks that share a prediction length.

    Blocks of each prediction length are batched by `plan_batches`, and
    the batches of every length are then shuffled together. Each batch is
    `(length, indices)`.
    """
    plan = []
    for length in sorted(set(lengths.tolist())):
        idx = np.flatnonzero(lengths == length)
        for batch in plan_batches(sizes[idx], batch_size, rng):
            plan.append((int(length), [int(idx[i]) for i in batch]))
    return [plan[j] for j in rng.permutation(len(plan))]


def _order(outbreak: str) -> tuple[int, int]:
    """Sort key of an outbreak id, `<seed>-<index>`."""
    seed, index = outbreak.split("-")
    return int(seed), int(index)
