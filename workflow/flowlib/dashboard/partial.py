"""Partial scores: what a checkpoint's finished shard jobs have written.

Each checkpoint's scores are made in shard jobs, then joined by one job
(workflow rules/score.smk, ebola.smk, evaluate.smk). The panels show the
joined result once it exists; until then, what the finished shards have
written, marked partial with the shards done (`Progress`). Only files
the shard jobs already write are read, and nothing is written among them.

- German nowcast dates: one file a date in the unit's folder as it goes
  (`nowcastgermany.checkpoint.germany_unit`); a shard's stamp in
  `scores/germany-days/shards/`, the unit's when every date is done.
- Ebola releases: one folder a release, moved into place whole
  (`bdbvhub.ftcheck.forecast`), turned into the unit's quantile rows
  here as the unit job does (`ebola_rows`).
- Validation loss: a shard's block entries, one pickle a shard
  (`workflow/scripts/evaluate_offloaded.py`); summed here as
  `nowcastfoundation.finetune.evaluate.gather_shards` sums them
  (`validation_loss`).
- Validation WIS: a shard's forecasts of every S-th validation outbreak,
  scored here against zero-shot's same shard (`validation`).
- Germany's relative scores: the finished units, scored here against the
  random walk nowcast's dates (`german`).

A partial score is over the shards done, not every date, release, block
or outbreak, so it is compared only on the same part: the nowcast
panels' means are over the dates every model shown has, a partial
validation loss is scaled by step 0's loss on the same blocks, and a
partial validation WIS is relative to zero-shot on the same outbreaks.
"""

from __future__ import annotations

import contextlib
import csv
import functools
import gzip
import hashlib
import importlib.util
import io
import logging
import os
import pickle
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flowlib import runs

from . import stamped

LOG = logging.getLogger(__name__)

SIDECAR = "held-out.json"
"""A checkpoint's joined validation losses (`nowcastfoundation.sidecar`)."""

FORECASTS = {"ebola-hub": "ebola-forecasts"}
"""A nowcast unit whose shards write forecasts, not its files: the
folder in a run's `scores/` they write (rules/ebola.smk)."""

RELEASES = "releases"
"""A forecast folder's release folders (`bdbvhub.ftcheck.RELEASES`)."""


@dataclass(frozen=True)
class Progress:
    """A checkpoint's shards: those done, how many in all, if joined."""

    done: tuple[int, ...]
    total: int
    gathered: bool = False

    @property
    def partial(self) -> bool:
        """Whether only the shards' part is there, not the joined result."""
        return not self.gathered

    def label(self) -> str:
        """Return the share done, `partial: 3/8 shards`, or `` if joined."""
        if self.gathered:
            return ""
        return f"partial: {len(self.done)}/{self.total} shards"


def shard_counts(
    config: Mapping[str, Any], local: Mapping[str, str]
) -> dict[str, int]:
    """Return each kind's shard count, as the workflow sets it.

    `germany-days`, `loss` and `validation` from `score` (the local
    `GERMANY_SHARDS`, `EVAL_SHARDS` and `VALIDATION_SHARDS` first, the
    validation shards at most one an outbreak), `ebola-hub` from
    `ebola_dev` (flowlib.scoring.Scoring, rules/common.smk).
    """
    sc = config.get("score") or {}
    val = sc.get("validation") or {}
    out: dict[str, int] = {}
    if sc.get("germany_shards"):
        out["germany-days"] = int(
            local.get("GERMANY_SHARDS") or sc["germany_shards"]
        )
    if sc.get("eval_shards"):
        out["loss"] = int(local.get("EVAL_SHARDS") or sc["eval_shards"])
    if val.get("shards"):
        n = int(local.get("VALIDATION_SHARDS") or val["shards"])
        out["validation"] = min(n, int(val.get("outbreaks") or n))
    ebola = (config.get("ebola_dev") or {}).get("shards")
    if ebola:
        out["ebola-hub"] = int(ebola)
    return out


def stamps(folder: Path, name: str, total: int, joined: Path) -> Progress:
    """Return the shards of `name` whose stamps `<name>-<k>.done` exist.

    `joined` is the joined result: once it exists, the shards are done.
    """
    done = tuple(
        k for k in range(total) if (folder / f"{name}-{k}.done").is_file()
    )
    return Progress(done, total, joined.exists())


def unit_progress(scores: Path, unit: str, name: str, total: int) -> Progress:
    """Return a run checkpoint's nowcast unit's shards.

    `scores` is the run's `scores/`; a shard's stamp is in the unit's
    `shards/` (its forecasts' for `FORECASTS`), the unit's `<name>.done`
    when joined.
    """
    stamp = scores / FORECASTS.get(unit, unit) / "shards"
    return stamps(stamp, name, total, scores / unit / f"{name}.done")


def checkpoint_folders(parent: Path) -> list[Path]:
    """Return the checkpoint folders (`n<N>`) in `parent`, by `N`.

    Files such as a joined unit's `n<N>.done` are not checkpoints.
    """
    folders = (
        p for p in parent.glob("n*") if p.is_dir() and p.name[1:].isdigit()
    )
    return sorted(folders, key=lambda p: int(p.name[1:]))


def release_folders(folder: Path) -> list[Path]:
    """Return a forecast folder's finished release folders, by date.

    Each is moved into place whole, so one there is finished; a hidden
    one is being written.
    """
    releases = folder / RELEASES
    if not releases.is_dir():
        return []
    return sorted(
        p
        for p in releases.iterdir()
        if p.is_dir() and not p.name.startswith(".")
    )


def ebola_rows(release: Path, truth: Path) -> Iterator[dict[str, str]]:
    """Return a release folder's rows as the Ebola unit writes them.

    The unit job's own steps (`bdbvhub.devunit.unit_rows`) on the
    release's draws, with the truth beside the unit's label folders
    (`TRUTH_FILE`), written to CSV and read back, so each row is as its
    file would hold it. No rows without the truth file.
    """
    import pandas as pd

    from bdbvhub.devunit import unit_rows
    from nowcasteval.nowcast import ReleaseForecasts

    if not truth.is_file():
        return iter(())
    t = pd.read_csv(truth, dtype={"target_end_date": str})
    samples = ReleaseForecasts.read([release]).samples
    rows = unit_rows(samples, t)
    text = rows.to_csv(index=False)
    return iter(csv.DictReader(io.StringIO(text)))


_PICKLES: dict[str, tuple[Any, dict[str, Any] | None]] = {}
"""Each shard file's entries, by its path (`stamped`)."""


def _shard(path: Path) -> dict[str, Any] | None:
    """Return a shard file's entries, read again only when it changes."""
    try:
        st = path.stat()
    except OSError:
        return None

    def read() -> dict[str, Any] | None:
        try:
            got = pickle.loads(path.read_bytes())
        except (OSError, pickle.UnpicklingError, EOFError, ValueError):
            got = None
        return got if isinstance(got, dict) else None

    return stamped.get(_PICKLES, str(path), (st.st_mtime_ns, st.st_size), read)


def _shards(folder: Path) -> dict[int, dict[str, Any]]:
    """Return a pass's shard files written so far, by shard index."""
    out = {}
    for path in sorted(folder.glob("*.pkl")):
        got = _shard(path)
        if got is not None and "shard" in got:
            out[int(got["shard"])] = got
    return out


PARTS = ("nowcast", "forecast")


def _losses(entries: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Return the loss and its parts over block entries.

    As `nowcastfoundation.finetune.evaluate._losses`: the rows' summed
    loss over their count.
    """
    rows = sum(int(e["n"]) for e in entries)
    out = {"loss": sum(float(e["loss"].sum()) for e in entries) / rows}
    for part in PARTS:
        out[part] = sum(float(e[part].sum()) for e in entries) / rows
    return out


def validation_loss(
    train: Path, name: str, total: int
) -> dict[str, Any] | None:
    """Return a checkpoint's validation loss over its finished shards.

    None once the checkpoint has its joined sidecar, or with no shard
    yet. The loss and its parts are over the blocks the finished shards
    scored; `start` is step 0's (base Chronos-3's) over the same blocks,
    from its own shards, where they have every one of them, else None.
    A pass's blocks are dealt to its shards by cost, so the blocks done
    are not a random part: a partial loss is shown against `start`.
    """
    where = train / name
    if (where / SIDECAR).exists():
        return None
    got = _shards(where / "held-out-shards")
    if not got:
        return None
    entries = {
        int(i): e for one in got.values() for i, e in one["entries"].items()
    }
    if not entries:
        return None
    total = int(next(iter(got.values())).get("shards") or total)
    base: dict[int, Any] = {}
    for one in _shards(train / "evals" / "step-0000000-shards").values():
        base.update({int(i): e for i, e in one["entries"].items()})
    same = all(i in base for i in entries)
    return {
        **{k: round(v, 6) for k, v in _losses(list(entries.values())).items()},
        "start": (
            {
                k: round(v, 6)
                for k, v in _losses([base[i] for i in entries]).items()
            }
            if same
            else None
        ),
        "blocks": len(entries),
        "progress": Progress(tuple(sorted(got)), total),
    }


VALIDATION_SCORES = "reports/validation-scores.csv"
"""A run's joined validation score table (rule validation_scores)."""

ZERO_SHOT_DIR = "validation-synthetic"
"""Zero-shot's validation forecasts, beside the runs' folder
(rules/common.smk `ZERO_SHOT_DIR`)."""


def _stem(path: Path) -> str:
    return str(path).removesuffix(".csv.gz")


def observations(forecasts: Path) -> Path:
    """Return the observations file beside a runner's forecasts file."""
    return Path(f"{_stem(forecasts)}-observations.csv")


_SAME: dict[tuple[str, str], tuple[Any, bool]] = {}
"""Whether two files hold the same bytes, by their paths (`stamped`)."""


def _same(a: Path, b: Path) -> bool:
    """Return whether two files hold the same bytes, kept while unchanged."""
    try:
        sa, sb = a.stat(), b.stat()
        stamp = (sa.st_mtime_ns, sa.st_size, sb.st_mtime_ns, sb.st_size)
        return stamped.get(
            _SAME,
            (str(a), str(b)),
            stamp,
            lambda: a.read_bytes() == b.read_bytes(),
        )
    except OSError:
        return False


def zero_shot_shard(
    run_folder: Path,
    shard: Path,
    key: str = "",
    prefix: str = "zero-shot",
) -> Path | None:
    """Return zero-shot's shard of the same outbreaks as `shard`, if any.

    Zero-shot's shard of the same index whose observations are the same
    file's (the same simulations, outbreaks and shard), in the folder of
    the run's own zero-shot, `zero-shot-<key>` (`flowlib.runs.
    zero_shot_key`): every size forecasts the same outbreaks, so only the
    key tells a run's size's zero-shot from another's. With no key, the
    one folder whose shard matches, and none if several do. `prefix` is
    the folder's, another reference's for its shard.
    """
    root = run_folder.parent.parent / ZERO_SHOT_DIR
    pattern = f"{prefix}-{key or '*'}/shards"
    found = [
        candidate
        for folder in sorted(root.glob(pattern))
        if (candidate := folder / shard.name).is_file()
        and _same(observations(candidate), observations(shard))
    ]
    return found[0] if len(found) == 1 else None


Scorer = Callable[[Path], Any]
"""Scores a runner's forecasts file (`score_shard`)."""

_SCORED: dict[str, tuple[Any, Any]] = {}
"""Each runner's forecasts file's scores, by its path (`stamped`)."""


def _paper() -> None:
    """Put the paper's packages on the path, as the scoring rules do."""
    paper = Path(__file__).parents[3] / "paper"
    if str(paper) not in sys.path:
        sys.path.insert(0, str(paper))


def score_shard(path: Path, on_disk: Path | None = None) -> Any:
    """Return the scores of a runner's forecasts file, as the table's.

    `paperpipe.validation.score_file` on every seed the file holds (the
    runner was given the run's scored validation seeds alone), read
    again only when the file changes.
    """
    st = path.stat()
    stamp = (st.st_mtime_ns, st.st_size)

    def score() -> Any:
        import pandas as pd

        _paper()
        from paperdata.synthetic import seed_of
        from paperpipe.validation import score_file

        locs = pd.read_csv(path, usecols=["location"])["location"]
        seeds = sorted({int(seed_of(x)) for x in locs.unique()})
        return score_file(path, seeds)

    kept = _kept_at(on_disk, VALIDATION_CODE, str(path), stamp)
    return stamped.get(_SCORED, str(path), stamp, lambda: _kept(kept, score))


def _table_checkpoints(run_folder: Path, column: str = "") -> set[str]:
    """Return the checkpoints in a run's table, with a `column` value."""
    path = run_folder / VALIDATION_SCORES
    try:
        with path.open() as f:
            return {
                r["checkpoint"]
                for r in csv.DictReader(f)
                if not column or r.get(column)
            }
    except (OSError, KeyError):
        return set()


def validation(
    run_folder: Path,
    run: str,
    total: int,
    score: Scorer = score_shard,
    key: str = "",
    column: str = "",
    nowcast_key: str = "",
) -> list[tuple[str, Progress, list[dict[str, Any]]]]:
    """Return the validation rows of checkpoints not in the joined table.

    For each checkpoint `n<N>` with finished shards
    (`train/n<N>/validation-synthetic-shards/<k>.csv.gz`) and no row in
    the run's table: its rows (`paperpipe.validation.validation_rows`'
    columns) over the shards that zero-shot has finished too, relative
    to zero-shot on the same outbreaks, with the shards they cover.
    `key` is the run's zero-shot's (`zero_shot_shard`), so it is of the
    run's own size. Where the random walk nowcast has finished the same
    shards, its rows and zero-shot's follow, as checkpoint `zero-shot`.
    With `column`, a checkpoint whose table rows have no value of it is
    scored from its shards too. Before the run's first checkpoint is
    scored, zero-shot's rows alone (`_untuned`). `nowcast_key` is the
    run's zero-shot on the baselinenowcast nowcast, whose rows are added
    to the random walk's where it has finished the shards.
    """
    in_table = _table_checkpoints(run_folder, column)
    out = []
    train = run_folder / "train"
    for where in checkpoint_folders(train):
        name = where.name
        if name in in_table:
            continue
        folder = where / "validation-synthetic-shards"
        pairs = []
        for k in range(total):
            mine = folder / f"{k}.csv.gz"
            if not mine.is_file():
                continue
            zs = zero_shot_shard(run_folder, mine, key)
            if zs is not None:
                pairs.append((k, mine, zs))
        if not pairs:
            continue
        rows = _validation_rows(
            [score(p) for _, p, _ in pairs],
            [score(z) for _, _, z in pairs],
            run,
            name,
            _references(
                run_folder, [p for _, p, _ in pairs], score, nowcast_key
            ),
        )
        done = tuple(k for k, _, _ in pairs)
        out.append((name, Progress(done, total, len(done) == total), rows))
    if not out and not in_table:
        return _untuned(run_folder, run, total, score, key, nowcast_key)
    return out


def _references(
    run_folder: Path, shards: Sequence[Path], score: Scorer, nowcast_key: str
) -> list[Any]:
    """Return the further reference models' scores on `shards`' outbreaks.

    The random walk nowcast's, then zero-shot's on the baselinenowcast
    nowcast (`nowcast_key`), where each has finished them all. None
    without the random walk's, which values are scaled to.
    """
    out: list[Any] = []
    for prefix, key in (
        (runs.BASELINE_PREFIX, ""),
        (runs.ZERO_SHOT_NOWCAST_PREFIX, nowcast_key),
    ):
        if out and not key:
            continue
        found = [zero_shot_shard(run_folder, p, key, prefix) for p in shards]
        if None in found:
            if not out:
                return []
            continue
        out += [score(p) for p in found if p is not None]
    return out


def _untuned(
    run_folder: Path,
    run: str,
    total: int,
    score: Scorer,
    key: str,
    nowcast_key: str = "",
) -> list[tuple[str, Progress, list[dict[str, Any]]]]:
    """Return a run's zero-shot's validation rows, with no checkpoint's.

    Over the shards that its zero-shot (`key`) and the random walk nowcast
    have both finished, with the random walk's rows. None without a key,
    as only that tells the run's size's zero-shot from another's.
    """
    if not key:
        return []
    folder = run_folder.parent.parent / ZERO_SHOT_DIR / f"zero-shot-{key}"
    pairs = []
    for k in range(total):
        zs = folder / "shards" / f"{k}.csv.gz"
        if not zs.is_file():
            continue
        walk = zero_shot_shard(run_folder, zs, prefix=runs.BASELINE_PREFIX)
        if walk is not None:
            pairs.append((k, zs, walk))
    if not pairs:
        return []
    rows = _validation_rows(
        [],
        [score(z) for _, z, _ in pairs],
        run,
        "n0",
        _references(run_folder, [z for _, z, _ in pairs], score, nowcast_key),
    )
    done = tuple(k for k, _, _ in pairs)
    return [("zero-shot", Progress(done, total, len(done) == total), rows)]


def _validation_rows(
    tuned: Sequence[Any],
    base: Sequence[Any],
    run: str,
    name: str,
    walk: Sequence[Any] = (),
) -> list[dict[str, Any]]:
    import pandas as pd

    _paper()
    from paperpipe.validation import validation_rows

    rows = validation_rows(
        pd.concat(list(tuned) or [base[0].iloc[:0]], ignore_index=True),
        pd.concat(list(base), ignore_index=True),
        run,
        name,
        int(name[1:]),
        [pd.concat(list(walk), ignore_index=True)] if walk else [],
    )
    if not walk:
        rows = rows.loc[rows["checkpoint"] == name]
    return [{str(k): v for k, v in r.items()} for r in rows.to_dict("records")]


GERMANY = "germany-days"
"""The German units' folder (`nowcastgermany.checkpoint.GERMANY_UNIT`)."""

_GERMAN: dict[str, tuple[Any, Any]] = {}
"""Each German unit's scores, by its folder (`stamped`)."""


GERMAN_CODE = (
    "nowcastgermany.checkpoint",
    "nowcastgermany.evaluation",
    "nowcasteval.scoring",
)
"""The modules that score a German unit."""

VALIDATION_CODE = (
    "paperpipe.validation",
    "paperpipe.studies",
    "paperfigs.scores",
    "paperfigs.truth",
    "nowcasteval.scoring",
)
"""The modules that score a validation shard."""


@functools.cache
def _digest(modules: tuple[str, ...]) -> str:
    """Return the digest of this code and `modules`', which are not run."""
    _paper()
    h = hashlib.sha1(Path(__file__).read_bytes())
    for name in modules:
        found = importlib.util.find_spec(name)
        assert found is not None, name
        assert found.origin is not None, name
        h.update(Path(found.origin).read_bytes())
    return h.hexdigest()


def _kept_at(
    on_disk: Path | None, modules: tuple[str, ...], *key: Any
) -> Path | None:
    """Return where scores are kept, named by their files and code."""
    if on_disk is None:
        return None
    name = repr((_digest(modules), *key)).encode()
    return on_disk / f"{hashlib.sha1(name).hexdigest()}.pkl"


def _kept(kept: Path | None, score: Callable[[], Any]) -> Any:
    """Return the table kept at `kept`, else `score`'s, then kept there.

    So a new process scores only the units new or changed since a build.
    A table that cannot be read is made again.
    """
    if kept is None:
        return score()
    import pandas as pd

    with contextlib.suppress(Exception):
        return pd.read_pickle(kept)
    got = score()
    if got is not None:
        tmp = kept.with_name(f"{kept.name}.{os.getpid()}.tmp")
        with contextlib.suppress(OSError):
            kept.parent.mkdir(parents=True, exist_ok=True)
            got.to_pickle(tmp)
            tmp.replace(kept)
    return got


GERMAN_TARGETS = ("7day", "daily")
"""The German views scored: the 7-day sums and the daily counts."""


def _german_scores(
    folder: Path, label: str, on_disk: Path | None, target: str = "7day"
) -> Any:
    """Return a German unit's scores, absolute and log, by cell.

    As `nowcastgermany.checkpoint.germany_rows` scores it: the view
    `target`, before the split date, here with their `horizon` in days.
    Kept under `on_disk`, named by the unit's files and this code (`_kept`).
    """
    files = sorted(folder.glob("20*.csv.gz"))
    stamp = tuple((p.name, p.stat().st_mtime_ns) for p in files)

    def score() -> Any:
        import numpy as np

        from nowcastgermany import checkpoint as ck
        from nowcastgermany import evaluation as de

        root = Path(__file__).parents[3]
        config = de.load_germany_config(root / ck.GERMANY_CONFIG)
        fc = ck.unit_cached(label, folder, target)
        if fc is None or fc.empty:
            return None
        fc = fc.loc[fc["origin"] < config.split_date]
        logged = fc.assign(
            value=np.log1p(fc["value"].clip(lower=0)),
            truth=np.log1p(fc["truth"]),
        )
        cell = ["model", *ck.GERMANY_CELL]
        log = de.score_germany(logged, config.truth_delay)
        own = [c for c in ("wis", *ck.WIS_PARTS) if c in log]
        log = log[[*cell, *own]].rename(columns={c: f"log_{c}" for c in own})
        got = de.score_germany(fc, config.truth_delay).merge(log, on=cell)
        got = ck.tag(got.rename(columns={"pool": "level"}), label)
        keys = ["level", *ck.GERMANY_CELL, "model", "checkpoint"]
        parts = [f"{x}{p}" for x in ("", "log_") for p in ck.WIS_PARTS]
        return got[
            [
                *keys,
                "horizon",
                "wis",
                "log_wis",
                *(p for p in parts if p in got),
            ]
        ]

    kept = _kept_at(on_disk, GERMAN_CODE, str(folder), label, stamp, target)
    key = f"{folder}:{target}"
    return stamped.get(_GERMAN, key, stamp, lambda: _kept(kept, score))


def german(
    run_folder: Path, cache: Path, size: str, on_disk: Path | None = None
) -> list[dict[str, Any]]:
    """Return a run's German rows from its finished units.

    For a run whose own table is not written: each checkpoint whose unit
    is done (`n<N>.done`), if any, and the reference models at the run's
    `size`, relative to the random walk nowcast on the cells they all have. A
    reference model still being forecast, on fewer dates than the random
    walk, is left out. None before the random walk's dates are there.
    Rows are by view, `target` (`GERMAN_TARGETS`), each on its own cells,
    and by part of the horizons, `horizons`: `all`, `nowcast` and
    `forecast` (`nowcastgermany.checkpoint.HORIZON_PARTS`).
    `on_disk` is the folder the units' scores are kept in.
    """
    units = Path(run_folder) / "scores" / GERMANY
    done = [
        d
        for d in checkpoint_folders(units)
        if (units / f"{d.name}.done").exists()
    ]
    from nowcastgermany import checkpoint as ck

    label = ck.reference_label(size or runs.SIZE)
    folders = [Path(cache) / GERMANY / label, *done]
    out = []
    for target in GERMAN_TARGETS:
        out += _german_target(folders, on_disk, target)
    return out


def _german_target(
    folders: Sequence[Path], on_disk: Path | None, target: str
) -> list[dict[str, Any]]:
    """Return `german`'s rows of one view: `folders` are the units'.

    The first is the reference models'.
    """
    import pandas as pd

    from nowcastgermany import checkpoint as ck

    first, *done = folders
    reference = _german_scores(first, first.name, on_disk, target)
    if reference is None:
        return []
    dates = reference.groupby("model")["origin"].nunique()
    if ck.BASELINE not in dates:
        return []
    full = dates.index[dates >= dates[ck.BASELINE]]
    parts = [reference.loc[reference["model"].isin(full)]]
    parts += [_german_scores(d, d.name, on_disk, target) for d in done]
    scores = pd.concat([p for p in parts if p is not None], ignore_index=True)
    out = []
    for part, keep in ck.HORIZON_PARTS.items():
        these = scores.loc[keep(scores["horizon"])]
        if (these["model"] == ck.BASELINE).any():
            out += _german_rows(these, part, target)
    return out


def _german_rows(scores: Any, part: str, target: str) -> list[dict[str, Any]]:
    """Return the rows of `scores`: one view's, on one part of the days."""
    from nowcastgermany import checkpoint as ck

    matched = ck.matched(scores, ck.GERMANY_CELL)
    if matched.empty:
        return []
    rows = ck.relative(
        matched, "germany", ("wis", "log_wis"), ck.BASELINE, target
    )
    names = ("wis", *ck.WIS_PARTS)
    means = [
        c for x in ("", "log_") for p in names if (c := f"{x}{p}") in scores
    ]
    by = ["level", "model", "checkpoint"]
    rows = rows.drop(columns=[c for c in means if c in rows]).merge(
        matched.groupby(by)[means].mean().reset_index(), on=by
    )
    rows["horizons"] = part
    tuned = rows["checkpoint"] != "zero-shot"
    rows["outbreaks"] = 0
    rows.loc[tuned, "outbreaks"] = (
        rows.loc[tuned, "checkpoint"].str.removeprefix("n").astype(int)
    )
    keep = ["study", "rule", "target", "level", "model", "checkpoint"]
    keep += ["horizons"]
    keep += ["outbreaks", "rel_wis", "rel_log_wis", "n", *means]
    return [
        {str(k): v for k, v in r.items()} for r in rows[keep].to_dict("records")
    ]


EBOLA_SKILL = "ebola-skill"
"""The Ebola skill tables' folder: the reference models' in the scoring
cache, each checkpoint's in its run's `scores/` (workflow rules/ebola.smk)."""

EBOLA_SCORES = "ebola-scores"
"""The folder of the reference models' Ebola scores, `reference.csv.gz` or
`reference-<size>.csv.gz`, in the scoring cache (rules/ebola.smk)."""

EBOLA_REFERENCE = "randomwalknowcast"
"""The model Ebola skill is scaled to (config `ebola_dev.reference`)."""

EBOLA_CODE = (
    "bdbvhub.devskill",
    "bdbvhub.devunit",
    "bdbvhub.ftcheck",
    "nowcasteval.nowcast",
    "nowcasteval.scoring",
)
"""The modules that score a checkpoint's Ebola forecasts."""

_EBOLA: dict[str, tuple[Any, Any]] = {}
"""Each checkpoint's Ebola skill, by its forecasts' folder (`stamped`)."""


def ebola_skill(
    run_folder: Path, cache: Path, size: str, on_disk: Path | None = None
) -> dict[str, list[dict[str, str]]]:
    """Return a run's checkpoints' Ebola skill rows, by checkpoint.

    A checkpoint's own table's; before it is written, scored here as rule
    `ebola_run_skill` does, once its forecasts are joined and the
    reference models at the run's `size` are scored. `on_disk` is the
    folder those scores are kept in. A table is over every horizon
    (`horizons`, `all`); the scores made here add the nowcasts and the
    forecasts (`_ebola_parts`).
    """
    scores = Path(run_folder) / "scores"
    out = {}
    for path in (scores / EBOLA_SKILL).glob("n*.csv"):
        with path.open() as f:
            out[path.stem] = [
                {**r, "horizons": "all"} for r in csv.DictReader(f)
            ]
    label = "reference"
    if size and size != runs.SIZE:
        label = f"{label}-{size}"
    stored = Path(cache) / EBOLA_SCORES / f"{label}.csv.gz"
    target = Path(cache).parent / "hub" / "data" / "target.csv"
    if stored.is_file() and target.is_file():
        folder = scores / FORECASTS["ebola-hub"]
        for where in checkpoint_folders(folder):
            joined = folder / f"{where.name}.done"
            if not joined.is_file():
                continue
            try:
                table = _ebola_scores(where, joined, stored, target, on_disk)
            except Exception:
                LOG.exception("the finished Ebola scores of %s", where)
                continue
            own = out.get(where.name)
            out[where.name] = (own or []) + [
                r for r in _text(table) if not own or r["horizons"] != "all"
            ]
    return dict(sorted(out.items(), key=lambda kv: int(kv[0][1:] or 0)))


def _text(table: Any) -> list[dict[str, str]]:
    """Return a table's rows as its CSV file would hold them."""
    return list(csv.DictReader(io.StringIO(table.to_csv(index=False))))


def ebola_reference(
    stored: Path, on_disk: Path | None = None
) -> list[dict[str, str]]:
    """Return the reference models' Ebola skill by part of the horizons.

    From the scores the workflow keeps (`stored`, a file in
    `EBOLA_SCORES`), on the forecasts they share; none if unreadable.
    """
    stamp = stored.stat().st_mtime_ns

    def score() -> Any:
        from bdbvhub import devskill

        return _ebola_parts(devskill.read_scores(stored))

    kept = _kept_at(on_disk, EBOLA_CODE, str(stored), stamp)
    try:
        table = stamped.get(
            _EBOLA, str(stored), stamp, lambda: _kept(kept, score)
        )
    except Exception:
        LOG.exception("the Ebola reference scores in %s", stored)
        return []
    return _text(table)


def _ebola_parts(scores: Any) -> Any:
    """Return the skill of `scores` over each part of the horizons.

    `horizons` is `all`, `nowcast`, the weeks ending by the release, or
    `forecast`, those ending after it.
    """
    import pandas as pd

    from bdbvhub import devunit

    ends = pd.to_datetime(scores["target_end_date"])
    ahead = ends > pd.to_datetime(scores["origin"])
    parts = {
        "all": scores,
        "nowcast": scores[~ahead],
        "forecast": scores[ahead],
    }
    return pd.concat(
        [
            devunit.skill_rows(part, EBOLA_REFERENCE).assign(horizons=name)
            for name, part in parts.items()
            if len(part)
        ],
        ignore_index=True,
    ).round(4)


@contextlib.contextmanager
def _data_dir(data: Path) -> Iterator[None]:
    """Read the hub data in `data` (`$BDBV_DATA_DIR`), as the rule does."""
    before = os.environ.get("BDBV_DATA_DIR")
    os.environ["BDBV_DATA_DIR"] = str(data)
    try:
        yield
    finally:
        if before is None:
            del os.environ["BDBV_DATA_DIR"]
        else:
            os.environ["BDBV_DATA_DIR"] = before


def _ebola_scores(
    where: Path, joined: Path, stored: Path, target: Path, on_disk: Path | None
) -> Any:
    """Return a checkpoint's skill table, scored again if a file changes."""
    stamp = tuple(p.stat().st_mtime_ns for p in (joined, stored, target))

    def score() -> Any:
        import pandas as pd

        from bdbvhub import devskill

        with _data_dir(target.parent):
            mine = devskill.complete_scores(
                [], {where.name: where}, target.parent
            )
        return _ebola_parts(
            pd.concat([devskill.read_scores(stored), mine], ignore_index=True)
        )

    kept = _kept_at(on_disk, EBOLA_CODE, str(where), stamp)
    return stamped.get(_EBOLA, str(where), stamp, lambda: _kept(kept, score))


def read_gz(path: Path) -> Iterator[dict[str, str]]:
    """Return a quantile file's rows."""
    with gzip.open(path, "rt") as f:
        yield from csv.DictReader(f)
