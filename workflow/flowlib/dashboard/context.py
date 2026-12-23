"""Assemble a dashboard from the workflow config, the machine and the CLI.

The runs are the workflow's (`runs` in workflow/config.yaml), each in
`<ROOT>/runs/<name>`; `--run NAME` picks some of them by name.
`workflow/config.yaml`'s `dashboard` section holds the rest (references,
each run's display name, the scoring rule, the mailbox filter, the
datasets); the paper's `live_run` (paper/workflow/config.yaml) is the
run shown as the fine-tuned model; `config/local.env`
holds this machine's `ROOT`, scoring cache (`SCORE_CACHE`) and mailbox;
`--ref` adds or replaces references.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from nowcasteval import labels

from .. import runs as flowruns
from . import logs, nowcasts, paperstyle, partial
from . import runs as spec
from .page import Context
from .sources import Sources

SNAKEMAKE_LOGS = Path(__file__).parents[3] / ".snakemake" / "log"
"""The checkout's Snakemake logs, its runs' (the Workflow panel)."""

RUN_MODEL = "foundation"
"""The model a run's checkpoints are, for their display name and colour."""


def references(
    entries: Sequence[Mapping[str, Any]], cli: Sequence[str] = ()
) -> list[spec.Reference]:
    """Return the configured references, then `--ref` ones.

    A reference with `paper_model` takes that model's name, colour and
    line style from the paper (`paperstyle`) unless it sets its own.
    """
    resolved = [
        {
            **e,
            "label": e.get("label") or paperstyle.model_label(e["paper_model"]),
            "colour": e.get("colour")
            or paperstyle.model_colour(e["paper_model"]),
            "dash": e.get("dash") or paperstyle.model_dash(e["paper_model"]),
        }
        if e.get("paper_model")
        else e
        for e in entries
    ]
    return spec.load_references(resolved, cli)


def workflow_runs(
    config: Mapping[str, Any], local: Mapping[str, str], names: Sequence[str]
) -> list[spec.Run]:
    """Return the runs `names` picks, else every run under ROOT.

    Each run is its folder, `<ROOT>/runs/<name>` (flowlib.runs). With no
    names, the workflow's runs (`runs`) that have trained here, newest
    activity first (`active_runs`), else all of them in the config's
    order. The first is live.

    Raises
    ------
    SystemExit
        If a name is not one of the workflow's runs, or there are none.
    """
    known = list(config.get("runs") or {})
    unknown = [n for n in names if n not in known]
    if unknown:
        raise SystemExit(
            f"no run {', '.join(unknown)}: the workflow's runs are "
            f"{', '.join(known)}"
        )
    root = Path(local.get("DASHBOARD_ROOT") or local.get("ROOT") or ".")
    root = root.expanduser()
    chosen = list(names) or active_runs(known, root) or known
    if not chosen or not local.get("ROOT"):
        raise SystemExit(
            "no runs to show: the dashboard shows the workflow's runs "
            "(runs in workflow/config.yaml) under ROOT in config/local.env"
        )
    return spec.load_runs([(n, root / "runs" / n) for n in chosen])


def _mtime(path: Path) -> float:
    """Return when `path` itself last changed, 0 if it has gone."""
    try:
        return path.lstat().st_mtime
    except OSError:
        return 0.0


def active_runs(known: Sequence[str], root: Path) -> list[str]:
    """Return the runs of `known` that have trained under `root`.

    The most recently active first, by the newest entry in its `train/`
    (a link by its own time, so one whose target is gone still counts).
    """

    def last(name: str) -> float:
        train = root / "runs" / name / "train"
        return max((_mtime(p) for p in train.iterdir()), default=0.0)

    found = [n for n in known if (root / "runs" / n / "train").is_dir()]
    return sorted(found, key=last, reverse=True)


def held_out_from(held: Mapping[str, Any]) -> dict[str, str]:
    """Return each dataset's first held-out nowcast date.

    The German half's, from its config's split date (`held_out.from`).
    No Ebola round is held out.
    """
    return {
        k: nowcasts.held_out_from(v)
        for k, v in (held.get("from") or {}).items()
    }


def build(
    config: Mapping[str, Any],
    local: Mapping[str, str],
    runs: Sequence[str] = (),
    refs: Sequence[str] = (),
    once: bool = False,
    public: bool = False,
) -> Context:
    """Return the dashboard's context.

    With `public`, the public copy's (`publish_settings`): written once,
    with each run's newest checkpoints and the nowcast dates it names.

    Raises
    ------
    SystemExit
        If `runs` names no run of the workflow's, or it has none.
    """
    ft = config["finetune"]
    dash = dict(config["dashboard"])
    # Hidden (`held_out`: BDBV, the German held-out half): never shown.
    held = dict(dash.get("held_out") or {})
    hidden = set(held.get("datasets") or ())
    datasets = [d for d in dash.get("datasets") or [] if d["key"] not in hidden]
    hidden_studies = set(held.get("studies") or ())
    studies = {
        k: v
        for k, v in (dash.get("studies") or {}).items()
        if k not in hidden_studies
    }
    run_list = sized_runs(
        named_runs(
            workflow_runs(config, local, runs),
            main=config.get("live_run"),
            names=dash.get("run_names") or {},
        ),
        config,
        local,
    )
    source = Sources(local, datasets)
    excluded = {str(h) for h in (dash.get("exclude") or {}).get("hashes") or ()}
    shown = publish_settings(config) if public else {}
    if public:
        excluded |= older_checkpoints(run_list, shown["checkpoints"])
    return Context(
        runs=run_list,
        references=references(dash.get("references") or [], refs),
        source=source,
        rule=dash["rule"],
        outbreaks=int(ft["outbreaks"]),
        prefixes=tuple(int(p) for p in ft["prefixes"]),
        learning_rate=float(ft["learning_rate"]),
        datasets=datasets,
        mailbox=source.mailbox,
        mail_filter=dash.get("mail_filter", ""),
        mail_hide=held.get("mail", ""),
        hidden_studies=hidden_studies,
        held_out_from=held_out_from(held),
        once=once or public,
        public=public,
        every=dict(shown.get("every") or {}),
        view={
            "studies": studies,
            "levels": dash.get("levels") or [],
            "defaults": dash.get("score_defaults") or {},
        },
        excluded=excluded,
        shards=partial.shard_counts(config, local),
        nowcast_cache=nowcast_cache(local),
        snakemake_logs=SNAKEMAKE_LOGS,
    )


def publish_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the public copy's settings (`dashboard.publish`).

    `checkpoints`: each run's newest checkpoints kept (0 keeps all);
    `every`: each dataset's nowcast dates, one in every that many days.
    """
    got = (config.get("dashboard") or {}).get("publish") or {}
    return {
        "checkpoints": int(got.get("checkpoints") or 0),
        "every": {k: int(v) for k, v in (got.get("every") or {}).items()},
    }


def older_checkpoints(run_list: Sequence[spec.Run], keep: int) -> set[str]:
    """Return the hashes of each run's checkpoints but its `keep` newest.

    By size, as the run saved them (`logs.checkpoints`); with `keep` 0,
    none.
    """
    if keep <= 0:
        return set()
    out: set[str] = set()
    for r in run_list:
        if r.folder is None:
            continue
        hashes = [
            str(s["hash"])
            for _, s, _ in logs.checkpoints(r.folder)
            if s.get("hash")
        ]
        out |= set(hashes[:-keep])
    return out


NOWCAST_CACHE = "dashboard/nowcasts"
"""Each forecast file's digest, kept across builds, under DASHBOARD_ROOT."""


def nowcast_cache(local: Mapping[str, str]) -> Path:
    """Return where the nowcasts' digests are kept (`NOWCAST_CACHE`).

    Under the ROOT whose runs the dashboard shows, beside the
    simulations' cache, so each build, a process of its own, reads only
    the forecast files that are new or changed.
    """
    root = Path(local.get("DASHBOARD_ROOT") or local.get("ROOT") or ".")
    return root.expanduser() / NOWCAST_CACHE


RUN_SHADES = labels.RUN_SHADES
"""Colours of earlier runs, from the shared map (`labels.RUN_SHADES`)."""


def _identifier(run: spec.Run) -> str:
    """Return an earlier run's suffix: its settings' grid, else its key."""
    if run.folder is not None:
        for _, s, _ in reversed(logs.checkpoints(run.folder)):
            if s.get("grid"):
                return f"{s['grid']} grid"
    return run.key


def run_label(entry: Mapping[str, Any]) -> str | None:
    """Return a run's configured display name (`dashboard.run_names`).

    Its paper model's name (`paper_model`, else the fine-tuned model),
    then `, <variant>` when it sets one.
    """
    if not entry:
        return None
    name = paperstyle.model_label(entry.get("paper_model") or RUN_MODEL)
    variant = entry.get("variant")
    return f"{name}, {variant}" if variant else name


def sized_runs(
    run_list: Sequence[spec.Run],
    config: Mapping[str, Any],
    local: Mapping[str, str],
) -> list[spec.Run]:
    """Give each run its Chronos-3 size and its zero-shot's key.

    As the workflow resolves them (`flowlib.runs.resolve`,
    `flowlib.runs.zero_shot_key`), so a run is compared with zero-shot of
    its own size. A run the config cannot resolve, or one on real data
    alone (no validation simulations), keeps what it knows.
    """
    try:
        resolved = flowruns.resolve(config, local)
    except (KeyError, TypeError, ValueError):
        return list(run_list)
    out = []
    for r in run_list:
        found = resolved.get(r.key)
        if found is not None:
            key = ""
            if not found.real:
                try:
                    key = flowruns.zero_shot_key(found, config)
                except (KeyError, TypeError, ValueError):
                    key = ""
            note = flowruns.TRAINED_ON if found.real else ""
            r = dataclasses.replace(
                r, size=found.size, zero_shot=key, note=note
            )
        out.append(r)
    return out


def named_runs(
    run_list: Sequence[spec.Run],
    main: str | None = None,
    names: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[spec.Run]:
    """Name and colour every run as the fine-tuned model.

    The main run, `main` (the paper's `live_run`), is the model's display
    name in its colour; with no `main`, the live run is. Other runs take
    their name in `names` (`run_label`), else `<name> - <identifier>`
    (their grid, else their key), in shades of the model's colour
    (`RUN_SHADES`). A run's own label or colour is not shown, so the
    toggles and every panel name runs alike. Each run but the main one
    carries what tells it apart (`Run.variant`): its configured variant,
    else its identifier (its grid, or its key if it has none or is named
    without a variant).
    """
    names = names or {}
    name = paperstyle.model_label(RUN_MODEL)
    colour = paperstyle.model_colour(RUN_MODEL)
    if main is None:
        # The live run, as `runs.load_runs` marks it, else the first.
        main = next((r.key for r in run_list if r.live), None)
        main = main or (run_list[0].key if run_list else None)
    ids = {
        r.key: _identifier(r)
        for r in run_list
        if r.key != main and not names.get(r.key)
    }
    # Two earlier runs of one grid are told apart by their keys.
    dup = {i for i in ids.values() if list(ids.values()).count(i) > 1}
    out = []
    shade = iter(RUN_SHADES * (1 + len(run_list) // len(RUN_SHADES)))
    for r in run_list:
        if r.key == main:
            r = dataclasses.replace(r, label=name, colour=colour, variant="")
        else:
            entry = names.get(r.key) or {}
            label = run_label(entry)
            variant = entry.get("variant") or r.key
            if label is None:
                variant = r.key if ids[r.key] in dup else ids[r.key]
                label = f"{name} - {variant}"
            r = dataclasses.replace(
                r, label=label, colour=next(shade), variant=variant
            )
        out.append(r)
    return out
