"""The fine-tuning runs of workflow/config.yaml.

A run is an entry of `runs`: its name and the `finetune` settings it
overrides. Every run takes the same rules (rules/finetune.smk,
rules/evaluate.smk, rules/publish.smk) through the `{run}` wildcard, and
keeps its files in `<ROOT>/runs/<name>/`. The rounds it trains on are
shared by every run (`<ROOT>/rounds/r<N>/`).
"""

from __future__ import annotations

import copy
import hashlib
import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from flowlib import grids, segments

CONFIG = Path(__file__).parents[1] / "config.yaml"
PAPER_CONFIG = Path(__file__).parents[2] / "paper" / "workflow" / "config.yaml"

FINETUNE_CONFIG = (
    Path(__file__).parents[2]
    / "packages/nowcastfoundation/config/finetune.toml"
)
"""The fine-tuning settings: `[realdata_germany]` names the German
nowcast dates the real-data run holds out."""

SIZES = ("tiny", "mini", "small", "base", "large")
"""The Chronos-3 sizes a run fine-tunes (`finetune.size`, `--size`)."""

SIZE = "base"
"""The size zero-shot forecasts at unless a run names another
(`nowcastfoundation.backends.chronos3.SIZE`)."""


TRAINED_ON = "trained on these dates"
"""What the German scores say of a run on real data alone, which trains on
the German development half."""


@dataclass(frozen=True)
class Run:
    """A run's settings and folders."""

    name: str
    ft: dict[str, Any]
    dir: str

    @property
    def train(self) -> str:
        """The trainer's folder: one `n<N>/` per checkpoint."""
        return f"{self.dir}/train"

    @property
    def mirror(self) -> str:
        """The rounds host's manifests and QC summaries, mirrored."""
        return f"{self.dir}/rounds"

    @property
    def elsewhere(self) -> bool:
        """Whether the run's batches come from another machine."""
        return self.ft["sims_from"] in ("release", "remote")

    @property
    def prev(self) -> dict[int, int | None]:
        """Each prefix's previous prefix, None for the first."""
        return {n: p for p, n in segments.segments(self.ft["prefixes"])}

    @property
    def real(self) -> bool:
        """Whether the run trains on real data alone (`data: real`).

        Its prefixes are steps, and it trains with `finetune-real`
        (rules/realdata.smk), not on the simulation rounds.
        """
        return self.ft.get("data", "simulations") == "real"

    @property
    def size(self) -> str:
        """The Chronos-3 size the run fine-tunes and is compared at."""
        return str(self.ft.get("size") or SIZE)

    @property
    def check(self) -> int:
        """The checkpoint checked against zero-shot."""
        return int(self.ft.get("check_at", 1000))


def load_config(path: Path = CONFIG) -> dict[str, Any]:
    """Return the committed workflow config."""
    return yaml.safe_load(path.read_text())


def resolve(
    config: Mapping[str, Any], local: Mapping[str, str]
) -> dict[str, Run]:
    """Return each run of `config["runs"]`, its `finetune` settings resolved.

    A run's settings are `finetune` with its entry's keys on top, and the
    grid's rounds, validation round and sources where unset
    (`grids.resolve`). Where batches come from is this machine's choice
    when it sets SIMS_FROM, and so is every run's size when it sets
    MODEL_SIZE (a small card trains a smaller model). A RUN folder in
    the local config is an error, so a machine with one never starts a
    new run beside it.
    """
    if local.get("RUN"):
        raise ValueError(
            f"RUN={local['RUN']} is set in the local config, but each run's "
            "folder is $ROOT/runs/<name> (`runs` in workflow/config.yaml): "
            "link that folder there and drop RUN"
        )
    size = local.get("MODEL_SIZE")
    if size and size not in SIZES:
        raise ValueError(
            f"MODEL_SIZE={size} in the local config is not one of {SIZES}"
        )
    out = {}
    for name, overrides in (config.get("runs") or {}).items():
        ft = copy.deepcopy(dict(config["finetune"]))
        ft.update(overrides or {})
        ft = grids.resolve(ft, config["grid_rounds"])
        if local.get("SIMS_FROM"):
            ft["sims_from"] = local["SIMS_FROM"]
        if size:
            ft["size"] = size
        if ft.get("bias_pairs") and not ft["series_bias"]:
            raise ValueError(
                f"run {name} sets bias_pairs without series_bias: the "
                "pairs are the bias's"
            )
        if ft.get("bias_shared_layers") and not ft["series_bias"]:
            raise ValueError(
                f"run {name} sets bias_shared_layers without series_bias: "
                "the layout is the bias's"
            )
        run = Run(name, ft, f"{local['ROOT']}/runs/{name}")
        if not run.real:
            # Chunks of outbreaks; a real run's prefixes are steps.
            segments.check_chunks(ft["prefixes"], ft["chunk"], ft["outbreaks"])
        segments.check_eval(ft["eval"])
        out[name] = run
    for name, run in out.items():
        source = run.ft.get("series_from")
        if source and source not in out:
            raise ValueError(
                f"run {name} takes its steps from {source}, not in `runs`"
            )
        _check_real(run, out)
    return out


UPDATE = ("lora_rank", "lora_alpha", "lora_feed_forward", "train_all")
"""What a run trains besides its biases (`update_option`)."""


def _check_real(run: Run, found: Mapping[str, Run]) -> None:
    """Raise if a run's `start_from` or `blocks_from` does not fit it.

    Both are a real run's. It starts from another run's adapter, of its
    size, biases and LoRA settings, and reads another real run's blocks,
    cut for its size and block limit.
    """
    start, blocks = run.ft.get("start_from"), run.ft.get("blocks_from")
    if (start or blocks) and not run.real:
        raise ValueError(
            f"run {run.name} sets start_from or blocks_from, which only a "
            "run on real data takes"
        )
    if start == run.name:
        raise ValueError(f"run {run.name} starts from itself")
    if start and start not in found:
        raise ValueError(f"run {run.name} starts from {start}, not in `runs`")
    if blocks and blocks not in found:
        raise ValueError(
            f"run {run.name} reads the blocks of {blocks}, not in `runs`"
        )
    if blocks and (
        not found[blocks].real or found[blocks].ft.get("blocks_from")
    ):
        raise ValueError(
            f"run {run.name} reads the blocks of {blocks}, which cuts none: "
            "blocks_from names a run on real data that cuts its own"
        )
    for other, keys in (
        (start, ("size", "series_bias", *UPDATE)),
        (blocks, ("size", "block_limit")),
    ):
        differ = [
            k for k in keys if other and found[other].ft.get(k) != run.ft.get(k)
        ]
        if differ:
            raise ValueError(
                f"run {run.name} and {other} differ in {', '.join(differ)}"
            )


ZERO_SHOT_MODEL = "foundation_zeroshot"
"""Zero-shot Chronos-3, every run's validation reference."""

ZERO_SHOT_NOWCAST_MODEL = "foundation_zeroshot_baselinenowcast"
"""Zero-shot Chronos-3 on the baselinenowcast nowcast."""

ZERO_SHOT_NOWCAST_PREFIX = "baselinenowcast-zero-shot"
"""Its validation forecasts' folder, `<prefix>-<key>` (`zero_shot_key`)."""

BASELINE_MODEL = "randomwalknowcast"
"""The random walk nowcast, which every relative score is scaled to."""

BASELINE_PREFIX = "randomwalk-nowcast"
"""Its validation forecasts' folder, `<prefix>-<key>` (`zero_shot_key`)."""


def scored_validation_seeds(run: Run, config: Mapping[str, Any]) -> list[int]:
    """Return the validation seeds whose batches hold the scored outbreaks.

    The run's validation round's seeds (`training.Training.held_seeds`),
    as many as hold `score.validation.outbreaks`.
    """
    sim = config["simulate"]
    seeds = segments.round_seeds(
        int(run.ft["validation_round"]), sim["seed_base"], sim["batches"]
    )
    outbreaks = config["score"]["validation"]["outbreaks"]
    return seeds[: -(-outbreaks // sim["batch"])]


def zero_shot_key(
    run: Run, config: Mapping[str, Any], model: str = ZERO_SHOT_MODEL
) -> str:
    """Return the key of a zero-shot model's forecasts of a run's validation.

    A hash of the scored seeds, outbreaks, draws and model, and the run's
    Chronos-3 size where it is not the default: the folder
    `validation-synthetic/zero-shot-<key>` (rules/common.smk), so each
    size has its own. The baseline has no size, so one for every run.
    """
    val = config["score"]["validation"]
    what: dict[str, Any] = {
        "seeds": scored_validation_seeds(run, config),
        "outbreaks": val["outbreaks"],
        "samples": val["samples"],
        "model": model,
    }
    if run.size != SIZE and model != BASELINE_MODEL:
        what["size"] = run.size
    text = json.dumps(what, sort_keys=True).encode()
    return hashlib.sha256(text).hexdigest()[:12]


def trained(config: Mapping[str, Any], found: Mapping[str, Run]) -> list[str]:
    """Return the runs `finetune` trains: `train_runs`, or every run."""
    names = config.get("train_runs")
    if names is None:
        return list(found)
    unknown = sorted(set(names) - set(found))
    if unknown:
        raise ValueError(f"train_runs names runs not in `runs`: {unknown}")
    return list(names)


def merge_config(base: Mapping[str, Any], extra: Mapping[str, Any]) -> dict:
    """Return `base` updated by `extra`, nested sections merged.

    As Snakemake merges two `configfile:` loads; `base` is not changed.
    """
    out = copy.deepcopy(dict(base))
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = merge_config(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def with_paper_config(
    config: Mapping[str, Any], paper: Path = PAPER_CONFIG
) -> dict:
    """Return the workflow config with the paper's merged in.

    As the workflow loads them (workflow/Snakefile), for scripts run
    outside Snakemake.
    """
    if not paper.exists():
        return dict(config)
    return merge_config(config, yaml.safe_load(paper.read_text()) or {})


def option(flag: str, value: object) -> str:
    """Return `flag value` for a command line, or nothing if `value` is None."""
    return "" if value is None else f"{flag} {value}"


def resume_options(run: Run, n: int) -> str:
    """Return the state segment n resumes from: the previous prefix's."""
    prev = run.prev[n]
    if prev is None:
        return ""
    return f"--prev {run.train}/n{prev}/state --prev-n {prev}"


def real_training_blocks(run: Run) -> str:
    """Return the run's real-data blocks (rule real_training_blocks)."""
    return f"{run.dir}/real-training.pkl"


def real_blocks(run: Run, found: Mapping[str, Run]) -> dict[str, str]:
    """Return a real run's block files (rules realdata_blocks_*).

    Those of the run `blocks_from` names, else its own.
    """
    name = run.ft.get("blocks_from")
    where = (found[name] if name else run).dir
    return {
        "germany": f"{where}/real/germany.pkl",
        "bdbv": f"{where}/real/bdbv.pkl",
        "sierra_leone": f"{where}/real/sierra-leone.pkl",
    }


def series_source(run: Run, found: Mapping[str, Run]) -> str | None:
    """Return the settings of the checkpoint a real run's series come from.

    The final checkpoint of the run `series_from` names, so the real run
    trains on as many series as it, whatever batch either trains at;
    None without `series_from`.
    """
    name = run.ft.get("series_from")
    if not name:
        return None
    there = found[name]
    return f"{there.train}/n{max(there.ft['prefixes'])}/settings.json"


def validation_split() -> int:
    """Return the real-data run's German validation dates.

    `[realdata_germany] validation_dates` of `FINETUNE_CONFIG`, as the
    blocks are cut (`nowcastgermany.finetune_blocks.realdata_window`).
    """
    raw = tomllib.loads(FINETUNE_CONFIG.read_text())["realdata_germany"]
    return int(raw["validation_dates"])


def precision_option(f: Mapping[str, Any]) -> str:
    """Return a recipe's `--precision`, only when it is not fp32.

    fp32 is both trainers' default, so an fp32 run's command is as it was.
    """
    precision = f.get("precision", "fp32")
    return option("--precision", None if precision == "fp32" else precision)


def real_trainer_options(
    run: Run, settings: str | None = None, start: str | None = None
) -> str:
    """Return a real run's `finetune-real` options from its recipe.

    Its checkpoints (`prefixes`, thousandths of the whole training), the
    model size, series bias and its rate, the scale where not place,
    the learning rate, batch size, the final checkpoint whose series its
    passes aim at (`settings`, `series_source`, read by the trainer) and
    their cap, the train folder of the run whose reported checkpoint it
    starts from (`start`, that run's selection record), the German
    validation dates (`validation_split`), a training precision other
    than fp32, and `--no-worst-block-check` where the run turns the
    trainer's check off.
    """
    f = run.ft
    dates = validation_split()
    bias = f"--series-bias --bias-lr {f['bias_lr']}" if f["series_bias"] else ""
    prefixes = " ".join(str(p) for p in f["prefixes"])
    return " ".join(
        a
        for a in (
            f"--prefixes {prefixes}",
            f"--size {f['size']}",
            bias,
            "" if f["scale"] == "place" else f"--scale {f['scale']}",
            f"--learning-rate {f['learning_rate']}",
            f"--batch-size {f['batch_size']}",
            option("--series-from", settings),
            option("--max-passes", f.get("max_passes")),
            option("--start-from", Path(start).parent if start else None),
            update_option(f),
            f"--validation-dates {dates}",
            precision_option(f),
            ""
            if f.get("worst_block_check", True)
            else "--no-worst-block-check",
        )
        if a
    )


def trainer_options(run: Run) -> str:
    """Return the run's optional trainer arguments, each only when set.

    The series bias, its rate, its kinds of pair where a run names only
    some (`bias_pairs`) and one value per head for every layer where a
    run asks (`bias_shared_layers`), the loss horizon, the quiet-block floor, a
    layout other than ragged, a scale other than place, the release
    layer, a training precision other than fp32, the real-data blocks,
    the model's size and settings (`model_option`), and
    `--no-worst-block-check` where a run turns the trainer's check off.
    """
    f = run.ft
    bias = ""
    if f["series_bias"]:
        pairs = f.get("bias_pairs")
        bias = " ".join(
            a
            for a in (
                f"--series-bias --bias-lr {f['bias_lr']}",
                option("--bias-pairs", " ".join(pairs) if pairs else None),
                "--bias-shared-layers" if f.get("bias_shared_layers") else "",
            )
            if a
        )
    return " ".join(
        a
        for a in (
            option("--loss-horizon-days", f.get("loss_horizon_days")),
            option("--quiet-min-cases", f.get("quiet_min_cases")),
            bias,
            "" if f["layout"] == "ragged" else f"--layout {f['layout']}",
            "" if f["scale"] == "place" else f"--scale {f['scale']}",
            option("--release-layer", f.get("release_layer")),
            precision_option(f),
            option(
                "--real-training",
                real_training_blocks(run) if f["real_training"] else None,
            ),
            model_option(f),
            update_option(f),
            ""
            if f.get("worst_block_check", True)
            else "--no-worst-block-check",
        )
        if a
    )


def update_option(f: Mapping[str, Any]) -> str:
    """Return what a run trains besides its biases, only where set.

    LoRA's rank and alpha (`lora_rank`, `lora_alpha`), LoRA on the
    feed-forward layers too (`lora_feed_forward`), or every weight and no
    LoRA (`train_all`).
    """
    return " ".join(
        a
        for a in (
            option("--lora-rank", f.get("lora_rank")),
            option("--lora-alpha", f.get("lora_alpha")),
            "--lora-feed-forward" if f.get("lora_feed_forward") else "",
            "--train-all" if f.get("train_all") else "",
        )
        if a
    )


def model_option(f: Mapping[str, Any]) -> str:
    """Return a run's `--size`, with its model settings where set.

    `--context-upsampling` where it forecasts through upstream's context
    upsampling (`context_upsampling`), and `--head-loss` where it trains
    its aggregation head (`head_loss`).
    """
    up = " --context-upsampling" if f.get("context_upsampling") else ""
    head = " --head-loss" if f.get("head_loss") else ""
    return f"--size {f['size']}{up}{head}"
