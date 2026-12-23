"""The paper workflow's paths and command line arguments.

The paper's rules (`paper/workflow/Snakefile`) take their inputs and
arguments from a `PaperFlow`, so the rules hold no logic of their own.
`PaperFlow.load` reads the workflow config once, when the workflow is
built. Its methods that take `w` are Snakemake input and params
functions: `w` holds the rule's wildcards, `mode` and `study`.
"""

from __future__ import annotations

import re
import shlex
import sys
import tomllib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

from nowcastfoundation.forecaster import FINETUNED_ENV, REALDATA_ENV
from nowcastfoundation.realdata_finetuned import (
    FINETUNED_REAL_ENV,
    FINETUNED_REAL_MODEL,
)
from nowcastfoundation.selection import SELECTION_FILE, read_selection
from nowcastgermany.checkpoint import GERMANY_UNIT, REFERENCE, reference_label

from paperfigs.checkpoints import ABLATIONS
from paperpipe.config import run_settings, run_studies
from paperpipe.outputs import (
    DEVELOPMENT_FILES,
    FAIR_STUDIES,
    JOINT_STUDIES,
    MAIN_TABLES,
    SI_TABLES,
    STUDY_SI_TABLES,
    figure_names,
)
from paperpipe.stored import PROGRESS_TABLES

__all__ = [
    "BDBV",
    "DESIGN_TABLES",
    "HELD_OUT_INCLUDES",
    "PYTHON",
    "PaperFlow",
    "Wildcards",
]

REAL_MODEL: Final = "foundation_real"
"""Chronos-3 fine-tuned on real data alone, from the real-data run."""

REAL_RUNS: Final = {
    "realdata": (REAL_MODEL, REALDATA_ENV),
    "realdata_finetuned": (FINETUNED_REAL_MODEL, FINETUNED_REAL_ENV),
}
"""Each real-data run's model and the setting that loads its checkpoint, by
its name in the config: `<name>_run` is its folder, and `load` adds its
reported checkpoint, `<name>_selected` and `<name>_record`."""

HELD_OUT_INCLUDES: Final = (
    ("main", "scores"),
    ("main", "joint"),
    ("si", "scores-by-horizon"),
    ("si", "scores-by-location"),
)
"""The tables main.qmd and si.qmd include for every case study."""

DESIGN_TABLES: Final = (
    "grid",
    "epinowcast-model",
    "heldout-set",
)
"""The SI tables of the synthetic design (`papertables.synthetic_grid`)."""


class Wildcards(Protocol):
    """The wildcards of a paper rule."""

    mode: str
    study: str


def _prefixes(config: Mapping[str, Any], key: str = "final_run") -> list[int]:
    """Return the checkpoint prefixes of the run folder `config[key]`.

    The run's own `prefixes` in the workflow's `runs`, else `finetune`'s,
    which they are with no such run.
    """
    name = Path(config[key]).name if config.get(key) else ""
    entry = (config.get("runs") or {}).get(name) or {}
    return [
        int(n) for n in entry.get("prefixes") or config["finetune"]["prefixes"]
    ]


def _selected(config: Mapping[str, Any], key: str = "final_run") -> int | None:
    """Return run `config[key]`'s reported checkpoint, None until chosen.

    Its lowest validation loss, as the workflow's `select_checkpoint`
    recorded it in the run's train folder (`nowcastfoundation.selection`).
    """
    if not config.get(key):
        return None
    record = read_selection(Path(config[key]) / "train")
    return int(record["n"]) if record else None


def _newest_saved(config: Mapping[str, Any]) -> int | None:
    """Return the final run's newest saved checkpoint, None with none.

    The highest prefix whose folder holds its `settings.json`, which the
    trainer writes once the checkpoint is saved, so one still being
    written is skipped. What a development build loads before the run's
    selection.
    """
    if not config.get("final_run"):
        return None
    train = Path(config["final_run"]) / "train"
    saved = [
        int(segment.name[1:])
        for segment in train.glob("n*")
        if re.fullmatch(r"n\d+", segment.name)
        and (segment / "settings.json").is_file()
    ]
    return max(saved, default=None)


def _record(segment: Path) -> str:
    """Return a checkpoint folder's record: its release record if staged.

    Else its `settings.json`, as a checkpoint the run has not staged.
    """
    staged = segment / "published.json"
    settings = segment / "settings.json"
    return str(
        settings if settings.is_file() and not staged.is_file() else staged
    )


def _pin(config: Mapping[str, Any], expand: Any) -> Path:
    """Return the staged checkpoint folder `finetuned_pin` names.

    A development override: a staged copy of a checkpoint (`n<N>`, with
    its `published.json`, `workflow/scripts/publish_checkpoint.py`) that
    the `_ft` models load before the final run's selection, as a local
    render or Pages build sets it. Never in a paper render.
    """
    if config.get("render") == "paper":
        raise ValueError(
            "`finetuned_pin` is for development renders only; the paper "
            "loads the final run's reported checkpoint."
        )
    pin = Path(expand(str(config["finetuned_pin"])))
    if not re.fullmatch(r"n\d+", pin.name):
        raise ValueError(
            f"`finetuned_pin` must be a checkpoint folder n<N>, not {pin}."
        )
    return pin


@dataclass(frozen=True)
class PaperFlow:
    """The paper workflow's settings, with its paths and arguments.

    Attributes
    ----------
    config : mapping
        The workflow config (`paper/workflow/config.yaml`), as `load`
        leaves it.
    evidence : mapping
        Each evidence entry that is set: a `ref` and `path` it is read
        at, or a `file` the workflow writes.
    realdata_after : str
        The last BDBV release the real-data models trained on.
    reads_only : bool
        Whether this machine reads what the fine-tuning workflow's
        machine scores, as one that does not train (`finetune` not in
        TARGETS) does: a German unit, a run's German tables or its
        validation scores not made there are pending, never made here.
    unit_inputs : callable, optional
        The files a German unit, by its key name (a reference label, or
        `<run>-n<N>` for a run's checkpoint), is made from that no unit
        makes: its code key's file and the German data. A done stamp
        older than any is made again.
    """

    config: Mapping[str, Any]
    evidence: Mapping[str, Mapping[str, str]]
    realdata_after: str
    reads_only: bool = False
    unit_inputs: Callable[[str], list[str]] | None = None

    @classmethod
    def load(
        cls,
        config: dict[str, Any],
        evidence: Mapping[str, Mapping[str, str]],
        root: Path,
        expand: Any,
        local: Mapping[str, str] | None = None,
        unit_inputs: Callable[[str], list[str]] | None = None,
    ) -> PaperFlow:
        """Check the config and settle what it leaves to the machine.

        The simulation folders are expanded in `config` itself (`expand`,
        `flowlib.localconfig.expand`), so each step that is passed the
        config reads the same folders, as are the final run's and the
        rounds' folders and evidence `file`s. `finetuned_record` is the
        release record (`published.json`, rule publish_checkpoint) of the
        final run's reported checkpoint (`finetuned_selected`, its lowest
        validation loss), which every rule running an `_ft` model takes as
        an input; None until the run's selection is recorded.

        Parameters
        ----------
        config : dict
            The workflow config.
        evidence : mapping
            Each evidence entry that is set, with its `ref` or `file`.
        root : pathlib.Path
            The repository root, holding
            `packages/nowcastfoundation/config/finetune.toml`.
        expand : callable
            Expands machine settings such as `$ROOT` in a folder.
        local : mapping, optional
            This machine's settings (`flowlib.localconfig.read`): with no
            `finetune` in its TARGETS it reads the workflow's scores only
            (`reads_only`). None: a machine that makes them.
        unit_inputs : callable, optional
            A German unit's inputs no unit makes, by its key name.

        Returns
        -------
        PaperFlow

        Raises
        ------
        ValueError
            If the German benchmark's config splits at another date than
            `heldout.germany_from`.
        """
        germany = config["germany"]
        with Path(germany["config"]).open("rb") as f:
            split = tomllib.load(f)["nowcast"]["split_date"]
        if str(split) != str(config["heldout"]["germany_from"]):
            heldout = config["heldout"]["germany_from"]
            raise ValueError(
                f"{germany['config']} splits at {split} but "
                f"`heldout.germany_from` is {heldout}."
            )
        synthetic = config["synthetic"]
        # A null folder leaves that run's simulations out.
        synthetic["simulations"] = {
            mode: expand(folder) if folder else None
            for mode, folder in synthetic["simulations"].items()
        }
        # Null leaves the run or rounds out, and what reads them pending.
        real = [f"{name}_run" for name in REAL_RUNS]
        for key in ("final_run", *real, "rounds_dir", "runs_dir"):
            if config.get(key):
                config[key] = expand(config[key])
        germany["units"] = expand(germany["units"])
        # The `_ft` models load the final run's reported checkpoint, its
        # lowest validation loss, a rule input, so each new one reruns
        # their forecasts. Until the run's selection is recorded they
        # are pending in a paper build. A development build loads the
        # run's newest saved checkpoint in the meantime.
        config["finetuned_selected"] = _selected(config)
        config["finetuned_record"] = (
            f"{config['final_run']}/train/n{config['finetuned_selected']}"
            "/published.json"
            if config["finetuned_selected"] is not None
            else None
        )
        newest = _newest_saved(config)
        if (
            config["finetuned_selected"] is None
            and config.get("render") != "paper"
            and newest is not None
        ):
            config["finetuned_selected"] = newest
            config["finetuned_record"] = _record(
                Path(config["final_run"]) / "train" / f"n{newest}"
            )
        # A development pin (`finetuned_pin`) replaces either.
        if config.get("finetuned_pin"):
            pin = _pin(config, expand)
            config["finetuned_selected"] = int(pin.name[1:])
            config["finetuned_record"] = _record(pin)
        # Each real-data model loads its own run's reported checkpoint.
        for name in REAL_RUNS:
            n = _selected(config, f"{name}_run")
            config[f"{name}_selected"] = n
            config[f"{name}_record"] = (
                f"{config[f'{name}_run']}/train/n{n}/published.json"
                if n is not None
                else None
            )
        with (
            root / "packages" / "nowcastfoundation" / "config" / "finetune.toml"
        ).open("rb") as f:
            after = tomllib.load(f)["realdata_bdbv"]["release"]
        evidence = {
            name: {**entry, "file": expand(entry["file"])}
            if "file" in entry
            else entry
            for name, entry in evidence.items()
        }
        local = local or {}
        reads_only = (
            bool(local)
            and "finetune" not in str(local.get("TARGETS", "")).split()
        )
        return cls(config, evidence, str(after), reads_only, unit_inputs)

    # Settings ------------------------------------------------------------

    @property
    def results(self) -> str:
        """The folder of every run's outputs."""
        return str(self.config["results"])

    @property
    def build(self) -> str:
        """The folder `publish_paper` copies a run's outputs to."""
        return str(self.config["build"])

    @property
    def germany(self) -> Mapping[str, Any]:
        """The German benchmark's block."""
        return dict(self.config["germany"])

    @property
    def ebola(self) -> Mapping[str, Any]:
        """The Ebola study's block."""
        return dict(self.config["ebola"])

    @property
    def synthetic(self) -> Mapping[str, Any]:
        """The synthetic study's block."""
        return dict(self.config["synthetic"])

    @property
    def triangle(self) -> str:
        """The German hub's reporting triangle."""
        return f"{self.germany['data']}/COVID-19_hospitalizations.csv"

    @property
    def ebola_draws(self) -> str:
        """The paper's own release backtest of `backtest_models`."""
        return f"{self.results}/ebola-backtest/forecasts.csv.gz"

    @property
    def ebola_real(self) -> bool:
        """Whether the Ebola study runs on its real data.

        Once a hub is set and, where the hosts' outputs are not made
        (`host_outputs`), their release backtest is stored. Until then the
        study is pending, on dummy data in a development run.
        """
        return bool(self.ebola["hub"]) and (
            self.host_outputs or "ebola_forecasts" in self.stored
        )

    def ebola_backtests(self) -> dict[str, str]:
        """Return the release backtests the Ebola study reads, by option.

        The hosts' stored one alone where their outputs are not made.
        Else the site's and, with `n_samples`, the paper's own draws.
        """
        if not self.host_outputs:
            return {"backtest": self.stored["ebola_forecasts"]}
        files = {"backtest": self.ebola["backtest"]}
        if self.ebola.get("n_samples"):
            files["draws"] = self.ebola_draws
        return files

    def studies(self, mode: str) -> list[str]:
        """Return a run's studies: development leaves out the held-out ones."""
        return list(run_studies(self.config["studies"], mode))

    def seeds(self, mode: str) -> str:
        """Return a run's synthetic seeds, as words."""
        seeds = run_settings(self.config, mode).synthetic_seeds
        return " ".join(str(s) for s in seeds)

    # Mantis 2 ------------------------------------------------------------

    def mantis_checkpoints(self) -> dict[str, Path]:
        """Return each size's reported checkpoint folder, once selected.

        Of the runs in `mantis_comparison.runs`, as an ablation's
        (`ablation_segments`): a run with no selection yet is pending.
        """
        runs_dir = self.config.get("runs_dir")
        runs = (self.config.get("mantis_comparison") or {}).get("runs") or {}
        if not runs_dir:
            return {}
        out = {}
        for size, run in runs.items():
            train = Path(runs_dir) / run / "train"
            if record := read_selection(train):
                out[size] = train / f"n{record['n']}"
        return out

    def mantis_inputs(self, mode: str, study: str, model: str) -> list[str]:
        """Return a comparison model's inputs: its data and checkpoint."""
        data = {
            "synthetic": lambda: self.synthetic_simulations(mode),
            "germany": lambda: [self.triangle],
            "ebola": lambda: [f"{self.ebola['data']}/target.csv"],
        }[study]()
        if model.startswith("finetuned_"):
            size = model.split("_")[1]
            data.append(_record(self.mantis_checkpoints()[size]))
        return data

    def mantis_args(self, mode: str, study: str, model: str) -> str:
        """Return a comparison model's options (`mantis_comparison.py`).

        The test data, the German test period and the prospective Ebola
        rounds, are a paper run's only.
        """
        conf = self.config["mantis_comparison"]
        args = {
            "synthetic": (
                f"--sims {self.synthetic['simulations'][mode]} "
                f"--seeds {self.seeds(mode)} "
                f"--outbreaks {conf['outbreaks']} --origins {conf['origins']}"
            ),
            "germany": (
                f"--germany-data {self.germany['data']} "
                f"--germany-config {self.germany['config']}"
                f"{' --held-out' if mode == 'paper' else ''}"
            ),
            "ebola": self.ebola_flag(mode),
        }[study]
        if model.startswith("finetuned_"):
            size = model.split("_")[1]
            args += f" --finetuned {size}={self.mantis_checkpoints()[size]}"
        return args

    def mantis_forecasts(self, mode: str) -> list[str]:
        """Return the scored forecasts of the Mantis 2 comparison of a run.

        Every model on each study with real data, a fine-tuned size once
        its run has a reported checkpoint. None where the hosts' outputs
        are not made (Pages), whose table says what it waits on.
        """
        conf = self.config.get("mantis_comparison")
        if not conf or not self.host_outputs:
            return []
        real = {
            "synthetic": bool(
                self.synthetic["simulations"][mode]
                and self.synthetic["forecasts"][mode]
            ),
            "germany": self.germany_real,
            "ebola": bool(self.ebola.get("hub")),
        }
        tuned = [f"finetuned_{s}_triangle" for s in self.mantis_checkpoints()]
        return [
            f"{self.results}/{mode}/mantis/{study}-{model}.csv.gz"
            for study in self.studies(mode)
            if real[study]
            for model in [*conf["models"], *tuned]
        ]

    # Evidence ------------------------------------------------------------

    def pinned(self) -> dict[str, Mapping[str, str]]:
        """Return the evidence entries read from a git commit."""
        return {n: e for n, e in self.evidence.items() if "file" not in e}

    def evidence_file(self, name: str) -> str:
        """Return an evidence file: the workflow's, or named by its commit."""
        entry = self.evidence[name]
        if "file" in entry:
            return entry["file"]
        suffix = "".join(Path(entry["path"]).suffixes)
        return f"{self.results}/evidence/{name}-{entry['ref'][:12]}{suffix}"

    @staticmethod
    def options(files: Mapping[str, str]) -> str:
        """Return `paperpipe evidence` options naming each file."""
        return " ".join(
            f"--{n.replace('_', '-')} {f}" for n, f in files.items()
        )

    def evidence_args(self, names: Mapping[str, object]) -> str:
        """Return the `paperpipe evidence` options of the entries in `names`."""
        return self.options(
            {n: self.evidence_file(n) for n in self.evidence if n in names}
        )

    @property
    def rounds_dir(self) -> str | None:
        """The simulation rounds' folder, or None to leave them out."""
        return self.config.get("rounds_dir")

    def workflow_evidence(self) -> dict[str, str]:
        """Return the evidence step's development inputs from workflow rules.

        The published-range table's rows (rule sim_diseases) and the realism
        step's outputs (rule sim_realism), or their stored copies. Each is
        left out, and its SI result pending, while the rounds folder is
        null and nothing is stored.
        """
        files = {}
        evidence = f"{self.results}/evidence"
        stored = self.stored
        if where := self.rounds_dir:
            files["sim_diseases"] = f"{where}/report/sim-diseases.csv"
            files["sim_summaries"] = f"{evidence}/sim-summaries.csv"
            files["sim_realism"] = f"{evidence}/sim-realism.csv"
        else:
            for name in ("sim_diseases", "sim_summaries", "sim_realism"):
                if stored.get(name):
                    files[name] = stored[name]
        return files

    def ebola_files(self, mode: str) -> dict[str, str]:
        """Return a run's Ebola analyses, by evidence name.

        randomwalknowcast's pairing scores, summarised, and its rolling
        rho_p on the Ebola release backtest (rule pairing_ebola), and
        Chronos-3's trajectories under each coupling (rule
        coupling_ebola), and the
        renewal variants compared on the rounds as submitted (rule
        renewal_variants), which needs the round releases' ledger
        (`submission_ledger`).
        """
        evidence = f"{self.results}/{mode}/evidence"
        files = {
            "si_copula": f"{evidence}/si-copula.csv",
            "copula_rho": f"{evidence}/pairing/pairing-bdbv-rho.csv.gz",
            "coupling": f"{evidence}/coupling.csv",
        }
        if self.submission_ledger():
            files["renewal_variants"] = f"{evidence}/renewal-variants.csv"
        return files

    def ebola_evidence(self, mode: str) -> dict[str, str]:
        """Return the Ebola inputs the evidence step reads.

        A development run has none on dummy Ebola data, none of the
        pairing sensitivity's where the hosts' outputs are not made
        (Pages), and not the renewal variants, which are scored as each
        round issued them.
        """
        if "ebola" not in self.studies(mode):
            return {}
        files = self.ebola_files(mode)
        if mode == "paper":
            return files
        if not self.ebola_real:
            return {}
        files.pop("renewal_variants", None)
        if not self.host_outputs:
            for name in ("si_copula", "copula_rho"):
                files.pop(name)
        return files

    def ebola_before(self, mode: str) -> str | None:
        """Return the first Ebola round a run's Ebola analyses leave out.

        A development run's is the first prospective round
        (`ebola.prospective_from`), as those stay the paper run's. None
        for a paper run, and while it is unset (every round).
        """
        split = run_settings(self.config, mode).ebola_split
        if mode == "paper" or split is None:
            return None
        return f"{split:%Y-%m-%d}"

    def ebola_flag(self, mode: str, flag: str = "--before") -> str:
        """Return `ebola_before` as the option `flag`, or nothing."""
        before = self.ebola_before(mode)
        return f"{flag} {before}" if before else ""

    @property
    def stored(self) -> Mapping[str, str]:
        """Host-made outputs read as files in place of their rules.

        The `stored` block, which the Site build sets from the paper-*
        releases (`paperpipe.stored`); empty on the workflow's hosts.
        """
        return dict(self.config.get("stored") or {})

    @property
    def host_outputs(self) -> bool:
        """Whether this run makes the hosts' outputs (`host_outputs`).

        Pages sets it false: the German development table is read from
        the stored copy, never made.
        """
        return bool(self.config.get("host_outputs", True))

    def round_sims(self) -> list[str]:
        """Return the training rounds' simulation folders.

        Their settings join the rounds' summaries (`paperpipe realism`).
        """
        return [
            f"{self.rounds_dir}/r{r}/sims"
            for r in self.config["grid_rounds"]["rounds"]
        ]

    def realism_inputs(self) -> dict[str, Any]:
        """Return the realism step's inputs.

        The grid's training rounds' summaries, each of their batches'
        settings (`round_seeds`; none without `simulate`) and the German
        development half's statistics (workflow rules round_summaries,
        simulate_batch and germany_dev_stats).
        """
        where = self.rounds_dir
        rounds = self.config["grid_rounds"]["rounds"]
        return {
            "germany": f"{where}/report/germany-dev.csv",
            "rounds": [f"{where}/r{r}/summaries/outbreaks.csv" for r in rounds],
            "settings": [
                f"{where}/r{r}/sims/settings-{s}.csv"
                for r in rounds
                for s in self.round_seeds(r)
            ],
        }

    def round_seeds(self, round_: int) -> range:
        """Return round `round_`'s batch seeds.

        `simulate`'s `seed_base` + 100 r on, `batches` of them; none
        without `simulate`.
        """
        sim = self.config.get("simulate")
        if not sim:
            return range(0)
        first = sim["seed_base"] + 100 * int(round_)
        return range(first, first + sim["batches"])

    def summary_files(self) -> dict[str, list[str]]:
        """Return the main simulation figure's inputs, by kind.

        The training rounds' summaries with their settings and the German
        development half's values (rule sim_realism, or their stored
        copies), and the main example's counts (`example_files`). A kind
        not available is empty, and the figure says what it waits on.
        """
        evidence = self.workflow_evidence()
        seed = str(self.synthetic["examples"]["main"]).split("-")[0]
        return {
            "sims": [evidence["sim_summaries"]]
            if "sim_summaries" in evidence
            else [],
            "reference": [evidence["sim_realism"]]
            if "sim_realism" in evidence
            else [],
            "counts": [
                f
                for f in self.example_files()["counts"]
                if f.endswith(f"counts-{seed}.csv.gz")
            ],
        }

    # Each run's progress ----------------------------------------------

    def progress_runs(self) -> list[str]:
        """Return the runs with a progress figure.

        The live run, each comparison's run and each run of `progress`.
        """
        runs = [
            self.config.get("live_run"),
            *(self.config.get("comparisons") or {}).values(),
            *(self.config.get("progress") or []),
        ]
        return list(dict.fromkeys(r for r in runs if r))

    def selections(self) -> dict[str, int]:
        """Return each progress run's reported checkpoint, once selected.

        Read from the run's selection record under `runs_dir`
        (`nowcastfoundation.selection`); none without `runs_dir`.
        """
        runs_dir = self.config.get("runs_dir")
        if not runs_dir:
            return {}
        out = {}
        for run in self.progress_runs():
            record = read_selection(Path(runs_dir) / run / "train")
            if record:
                out[run] = int(record["n"])
        return out

    def _saved(self, run: str, k: int) -> bool:
        """Return whether run `run`'s k-th checkpoint is saved.

        Under `runs_dir`, by its `prefixes` in the workflow's `runs`, else
        `finetune`'s.
        """
        runs_dir = self.config.get("runs_dir")
        if not runs_dir:
            return False
        entry = (self.config.get("runs") or {}).get(run) or {}
        prefixes = entry.get("prefixes") or self.config["finetune"]["prefixes"]
        n = int(prefixes[k])
        return (
            Path(runs_dir) / run / "train" / f"n{n}" / "settings.json"
        ).exists()

    def _unit_made(self, folder: str | Path, name: str, key: str = "") -> bool:
        """Return whether German unit `name` in `folder` is made.

        Its done stamp (rules score_germany, score_run_germany), no older
        than the inputs no unit makes (`unit_inputs`, by its key name
        `key`, else `name`), each there: else its rules would run again.
        """
        done = Path(folder) / f"{name}.done"
        if not done.is_file():
            return False
        made = done.stat().st_mtime
        inputs = self.unit_inputs(key or name) if self.unit_inputs else []
        return all(
            Path(f).is_file() and Path(f).stat().st_mtime <= made
            for f in inputs
        )

    def _unit_ready(self, folder: str | Path, name: str, key: str = "") -> bool:
        """Return whether a build here may read German unit `name`.

        Always where this machine makes what is missing; else once made
        (`reads_only`, `_unit_made`).
        """
        return not self.reads_only or self._unit_made(folder, name, key)

    def _saved_prefixes(self, run: str) -> list[int]:
        """Return run `run`'s saved checkpoints under `runs_dir`."""
        runs_dir = self.config.get("runs_dir")
        entry = (self.config.get("runs") or {}).get(run) or {}
        prefixes = entry.get("prefixes") or self.config["finetune"]["prefixes"]
        return [
            int(n)
            for n in prefixes
            if runs_dir
            and (
                Path(runs_dir) / run / "train" / f"n{n}" / "settings.json"
            ).exists()
        ]

    def _run_tables_ready(self, run: str) -> bool:
        """Return whether a build here may read run `run`'s German tables.

        The workflow's rules run_table, daily_table and horizon_table
        read its references at its size and each saved checkpoint's unit:
        where this machine reads the workflow's scores (`reads_only`),
        once each is made.
        """
        runs_dir = self.config.get("runs_dir")
        if not self.reads_only or not runs_dir:
            return True
        entry = (self.config.get("runs") or {}).get(run) or {}
        size = entry.get("size") or self.config["finetune"]["size"]
        at = reference_label(str(size)).removeprefix(REFERENCE)
        units = self.germany["units"]
        own = f"{runs_dir}/{run}/scores/{GERMANY_UNIT}"
        return all(
            self._unit_made(units, f"{label}{at}")
            for label in self.config["score"]["reference"]
        ) and all(
            self._unit_made(own, f"n{n}", f"{run}-n{n}")
            for n in self._saved_prefixes(run)
        )

    def _validation_ready(self, run: str) -> bool:
        """Return whether a build here may read run `run`'s validation scores.

        The workflow's rule validation_scores reads zero-shot's and each
        saved checkpoint's forecasts of the run's validation simulations,
        which take days: where this machine reads the workflow's scores
        (`reads_only`), once the table and each of those checkpoints'
        forecasts are made.
        """
        if not self.reads_only:
            return True
        where = Path(self.config["runs_dir"]) / run
        return (where / "reports" / "validation-scores.csv").is_file() and all(
            (
                where / "train" / f"n{n}" / "validation-synthetic.csv.gz"
            ).is_file()
            for n in self._saved_prefixes(run)
        )

    def _paper_runs(self) -> list[str]:
        """Return the runs the comparison tables read.

        The live run and each comparison's (the workflow's rules
        comparison and compare_daily).
        """
        runs = [
            self.config.get("live_run"),
            *(self.config.get("comparisons") or {}).values(),
        ]
        return list(dict.fromkeys(r for r in runs if r))

    def ready_evidence(self, names: Iterable[str]) -> list[str]:
        """Return the evidence entries of `names` that can be read now.

        An entry whose file is in a run's training folder under
        `runs_dir` (`<run>/train/`) is of its whole training: it waits on
        the run's final checkpoint, and its result is pending until then,
        so a build never trains the run for it. One in `runs_dir` itself
        is of the runs' German tables (`_paper_runs`): it waits on each
        of those (`_run_tables_ready`).
        """
        runs_dir = self.config.get("runs_dir")
        out = []
        for name in names:
            if name not in self.evidence:
                continue
            path = Path(self.evidence_file(name))
            if runs_dir and path.parent.name == "train":
                run = path.parent.parent
                if run.parent == Path(runs_dir) and not self._saved(
                    run.name, -1
                ):
                    continue
            if (
                runs_dir
                and path.parent == Path(runs_dir)
                and not all(
                    self._run_tables_ready(r) for r in self._paper_runs()
                )
            ):
                continue
            out.append(name)
        return out

    def selection_files(self) -> list[str]:
        """Return the selection records `selections` reads, as inputs."""
        runs_dir = self.config.get("runs_dir")
        return [
            f"{runs_dir}/{run}/train/{SELECTION_FILE}"
            for run in self.selections()
        ]

    def selected_arg(self) -> str:
        """Return the `paperpipe evidence` options naming each selection."""
        return " ".join(
            f"--selected {run}={n}" for run, n in self.selections().items()
        )

    def is_real(self, run: str) -> bool:
        """Return whether run `run` trains on real data alone."""
        entry = (self.config.get("runs") or {}).get(run) or {}
        return entry.get("data") == "real"

    def progress_files(self, run: str) -> dict[str, str]:
        """Return a run's progress tables: made, stored or none.

        With `runs_dir`, the run's own reports from the workflow's rules
        run_progress (losses, the 7-day check and the BDBV check) and
        horizon_table (German relative scores by horizon), of the
        checkpoints it has saved. Without it, the copies the hosts
        published (`paperpipe.stored`), those that exist, which leave out
        the BDBV check. With neither, none, and the figure's panels say so.
        With `runs_dir`, also the run's selection record once it exists,
        whose reported checkpoint the figure marks. A run on real data
        alone (`is_real`) has its losses and selection only: it trains on
        the German development half and BDBV.
        """
        if runs_dir := self.config.get("runs_dir"):
            where = f"{runs_dir}/{run}/reports"
            real = self.is_real(run)
            files = {"loss": f"{where}/progress/loss.csv"}
            if not real:
                files["seven_day"] = f"{where}/progress/seven-day.csv"
                files["bdbv"] = f"{where}/progress/bdbv.csv"
            # Its German scores by horizon, once its units can be read.
            if not real and self._run_tables_ready(run):
                files["horizons"] = f"{where}/horizon-scores.csv"
            # A simulated run's checkpoints on its validation simulations
            # (workflow rule validation_scores), once its first checkpoint
            # is saved: zero-shot there is keyed by its settings.
            if not real and self._saved(run, 0) and self._validation_ready(run):
                files["validation"] = f"{where}/validation-scores.csv"
            # Its selection once recorded: the reported checkpoint.
            chosen = Path(runs_dir) / run / "train" / SELECTION_FILE
            if chosen.exists():
                files["selection"] = str(chosen)
            return files
        stored = self.stored.get("progress")
        if not stored:
            return {}
        files = {
            key: f"{stored}/{run}/{Path(table).name}"
            for key, table in PROGRESS_TABLES.items()
        }
        return {k: f for k, f in files.items() if Path(f).is_file()}

    def progress_figure(self, mode: str, run: str) -> str:
        """Return a run's progress figure."""
        return f"{self.results}/{mode}/figures/si/progress-{run}.png"

    @staticmethod
    def progress_args(mode: str, files: Mapping[str, str]) -> str:
        """Return the progress step's table options.

        The BDBV check is a paper run's only, as it scores every hub
        release, the Ebola test rounds' included.
        """
        return " ".join(
            f"--{key.replace('_', '-')} {path}"
            for key, path in files.items()
            if key != "bdbv" or mode == "paper"
        )

    def live_arg(self) -> str:
        """Return the live run option, whose newest checkpoints are shown."""
        live = self.config.get("live_run")
        return f"--live-run {live}" if live else ""

    def comparisons_arg(self) -> str:
        """Return the comparisons' options: each name and its variant run."""
        pairs = self.config.get("comparisons") or {}
        return " ".join(f"--comparison {n}={r}" for n, r in pairs.items())

    # The ablations -------------------------------------------------------

    def ablation_runs(self) -> dict[str, str]:
        """Return each ablation's workflow run, by its `comparisons` name."""
        pairs = self.config.get("comparisons") or {}
        return {name: pairs[name] for name in ABLATIONS if name in pairs}

    def ablation_segments(self) -> dict[str, Path]:
        """Return each ablation's reported checkpoint folder, once selected.

        Its run's lowest validation loss, as `select_checkpoint` recorded
        it under `runs_dir` (`nowcastfoundation.selection`). An ablation
        whose run has no selection yet is pending in every build, so no
        build forecasts a checkpoint still training; none without
        `runs_dir`.
        """
        runs_dir = self.config.get("runs_dir")
        if not runs_dir:
            return {}
        out = {}
        for name, run in self.ablation_runs().items():
            record = read_selection(Path(runs_dir) / run / "train")
            if record:
                out[name] = Path(runs_dir) / run / "train" / f"n{record['n']}"
        return out

    def ablation_inputs(self, name: str) -> list[str]:
        """Return an ablation checkpoint's record, an input of its rules."""
        return [_record(self.ablation_segments()[name])]

    def ablation_env(self, name: str) -> str:
        """Return the `BDBV_CHRONOS_FT` setting of an ablation's checkpoint."""
        return f"{FINETUNED_ENV}={self.ablation_segments()[name]}"

    def ablation_base(self, name: str) -> str:
        """Return the model an ablation's checkpoint forecasts as, by layout."""
        run = self.ablation_runs()[name]
        entry = (self.config.get("runs") or {}).get(run) or {}
        layout = entry.get("layout", self.config["finetune"]["layout"])
        return "foundation_complete" if layout == "complete" else "foundation"

    def ablation_unit(self, name: str) -> str:
        """Return an ablation checkpoint's German unit (score_run_germany)."""
        folder, unit, _ = self._ablation_unit_parts(name)
        return f"{folder}/{unit}"

    def _ablation_unit_parts(self, name: str) -> tuple[str, str, str]:
        """Return an ablation checkpoint's German unit's parts.

        Its folder, its name and its key name (`unit_inputs`).
        """
        segment = self.ablation_segments()[name]
        run = segment.parent.parent
        return (
            f"{run}/scores/{GERMANY_UNIT}",
            segment.name,
            f"{run.name}-{segment.name}",
        )

    def ablation_files(self, mode: str, study: str) -> dict[str, list[str]]:
        """Return each selected ablation's forecasts a run reads, by name.

        A development run reads development data only; only a paper run
        asks for the test-data files, so a development build never plans
        their rules.
        """
        r, out = self.results, {}
        for name in self.ablation_segments():
            files = []
            if study == "germany" and self.germany_real:
                parts = self._ablation_unit_parts(name)
                if self.host_outputs and self._unit_ready(*parts):
                    files.append(
                        f"{self.germany['results']}/ablations/{name}/"
                        "paper-forecasts.csv.gz"
                    )
                if mode == "paper":
                    files.append(
                        f"{r}/paper/ablations/germany-{name}/held-out/"
                        "paper-forecasts.csv.gz"
                    )
            elif study == "ebola" and self.ebola_real:
                files.append(
                    f"{r}/paper/ablations/ebola-{name}/forecasts.csv.gz"
                    if mode == "paper"
                    else f"{r}/ablations/ebola-{name}-development/"
                    "forecasts.csv.gz"
                )
            elif (
                study == "synthetic"
                and mode == "paper"
                and self.synthetic["forecasts"]["paper"]
                and self.synthetic["simulations"]["paper"]
            ):
                files.append(f"{r}/paper/ablations/synthetic-{name}.csv.gz")
            if files:
                out[name] = files
        return out

    def ablation_args(self, mode: str, study: str) -> list[str]:
        """Return the `--ablation NAME:MODEL=FILE` options of `ablation_files`.

        MODEL is the model the ablation's checkpoint forecasts as
        (`ablation_base`), whose rows its files give.
        """
        return [
            f"--ablation {name}:{self.ablation_base(name)}={shlex.quote(f)}"
            for name, files in self.ablation_files(mode, study).items()
            for f in files
        ]

    # Further forecasts ---------------------------------------------------

    def provisional(self, study: str) -> str:
        """Return what is provisional in a study's further forecasts."""
        block = {"germany": self.germany, "ebola": self.ebola}.get(study, {})
        notes = [e.get("provisional") for e in block.get("extra") or []]
        return " ".join(dict.fromkeys(n for n in notes if n))

    def ebola_extra(self) -> list[str]:
        """Further Ebola samples, each kept to its models."""
        return [
            f"{self.results}/evidence/ebola-extra-{i}.csv.gz"
            for i in range(len(self.ebola.get("extra") or []))
        ]

    @staticmethod
    def extra_args(entry: Mapping[str, Any]) -> str:
        """Return the `germany-extra` options of a `germany.extra` entry."""
        args = []
        if entry.get("models"):
            args.append(f"--models {shlex.quote(entry['models'])}")
        if entry.get("suffix"):
            args.append(f"--suffix {shlex.quote(entry['suffix'])}")
        if entry.get("backtest"):
            args.append("--backtest")
        return " ".join(args)

    def germany_tables(self, mode: str) -> list[str]:
        """Return the German benchmark's paper tables a run reads."""
        if not self.germany_real:
            return []
        results = self.germany["results"]
        halves = [""] if mode == "development" else ["", "held-out/"]
        tables = [f"{results}/{h}paper-forecasts.csv.gz" for h in halves]
        # Pages reads the host's development table (`paperpipe.stored`).
        if not self.host_outputs and self.stored.get("germany_forecasts"):
            tables[0] = self.stored["germany_forecasts"]
        extra = [
            f"{self.results}/evidence/germany-extra-{i}.csv.gz"
            for i in range(len(self.germany.get("extra") or []))
        ]
        return tables + extra

    @property
    def germany_real(self) -> bool:
        """Whether the German study runs on its real data.

        `germany.real`, and where this machine reads the workflow's
        scores (`reads_only`), once the reference unit is made: its
        randomwalknowcast is the German baseline. Until then the study
        is pending, on dummy data in a development run.
        """
        return bool(self.germany["real"]) and self._unit_ready(
            self.germany["units"], REFERENCE
        )

    def germany_units(self) -> list[str]:
        """Return the German units our development table stacks.

        The reference unit (randomwalknowcast and zero-shot Chronos-3,
        rule score_germany) and the final run's reported checkpoint's
        unit (rule score_run_germany), the checkpoint the `_ft` models
        load; the reference alone until that checkpoint is selected.
        Where this machine reads the workflow's scores (`reads_only`),
        each once made. Their done stamps are the rule's inputs.
        """
        units = [(self.germany["units"], REFERENCE, REFERENCE)]
        n = self.config.get("finetuned_selected")
        if (run := self.config.get("final_run")) and n is not None:
            key = f"{Path(run).name}-n{n}"
            units.append((f"{run}/scores/{GERMANY_UNIT}", f"n{n}", key))
        return [
            f"{folder}/{name}"
            for folder, name, key in units
            if self._unit_ready(folder, name, key)
        ]

    def finetuned_inputs(self) -> list[str]:
        """Return the reported checkpoint's release record, once selected.

        Only the final run's own checkpoint, so no other run is an input.
        """
        record = self.config.get("finetuned_record")
        return [record] if record else []

    def finetuned_env(self) -> str:
        """Return the environment setting that loads the reported checkpoint.

        Its segment folder as `BDBV_CHRONOS_FT`, which every `_ft` model
        loads; empty while the fine-tuned models are pending.
        """
        record = self.config.get("finetuned_record")
        if not record:
            return ""
        return f"{FINETUNED_ENV}={Path(record).parent}"

    def realdata_inputs(self) -> list[str]:
        """Return the real-data runs' reported release records, once selected.

        Inputs of each rule that runs their models (`REAL_RUNS`).
        """
        records = [self.config.get(f"{name}_record") for name in REAL_RUNS]
        return [r for r in records if r]

    def realdata_env(self) -> str:
        """Return the environment settings that load the real-data checkpoints.

        Each segment folder as its model's setting (`REAL_RUNS`), which
        registers and loads the model; none for a run still pending, when
        `foundation_real` takes the pin in `finetune.toml` (`realdata`),
        if any.
        """
        return " ".join(
            f"{env}={Path(record).parent}"
            for name, (_, env) in REAL_RUNS.items()
            if (record := self.config.get(f"{name}_record"))
        )

    def germany_heldout_models(self) -> list[str]:
        """Return the models the German held-out run adds to its config's.

        `foundation_finetuned_real` once its run has reported a
        checkpoint; `foundation_real` is in the config's `held_out_models`.
        """
        if not self.config.get("realdata_finetuned_record"):
            return []
        return [FINETUNED_REAL_MODEL]

    def ebola_draws_models(self) -> list[str]:
        """Return the models the paper's own Ebola backtest runs.

        `backtest_models`, less the fine-tuned ones while the final run
        has no checkpoint, as for the synthetic runner, and less each
        real-data model while its run has none (`REAL_RUNS`). `foundation`
        is run there too (`ebola_draws_command`), not read from the fit
        store.
        """
        from nowcasteval.labels import FINETUNED

        models = list(self.ebola["backtest_models"])
        if not self.config.get("finetuned_record"):
            models = [m for m in models if m not in FINETUNED]
        pending = {
            model
            for name, (model, _) in REAL_RUNS.items()
            if not self.config.get(f"{name}_record")
        }
        return [m for m in models if m not in pending]

    def ebola_draws_command(self) -> str:
        """Return the command of the paper's own Ebola backtest.

        `bdbvhub backtest`'s options, run by `paper/scripts/ebola_backtest.py`
        (`bdbvhub.cli.paper_backtest`), which runs the stored fine-tuned
        model itself.
        """
        return f"{PYTHON} paper/scripts/ebola_backtest.py"

    def ebola_site_models(self) -> list[str]:
        """Return the models the site's release backtest file is made with.

        The walks only: the paper's own backtest (`ebola_draws_models`)
        replaces every model it runs, so the Chronos-3 ones, every
        `foundation` model, run there alone.
        """
        return [
            m
            for m in self.ebola["backtest_models"]
            if not m.startswith("foundation")
        ]

    def synthetic_models_arg(self) -> str:
        """Return the synthetic runner's models option."""
        if self.config.get("finetuned_record"):
            return ""
        from nowcasteval.labels import FINETUNED

        from paperdata.synthetic_runner import MODELS

        return "--models " + " ".join(m for m in MODELS if m not in FINETUNED)

    def synthetic_simulations(self, mode: str) -> list[str]:
        """Return a run's simulation files and its round's READY file.

        The simulate rules make whatever is missing, so a run asks for its
        round through the DAG rather than skipping it.
        """
        folder = self.synthetic["simulations"][mode]
        seeds = run_settings(self.config, mode).synthetic_seeds
        files = [
            f"{folder}/{kind}-{seed}.{ext}"
            for seed in seeds
            for kind, ext in (("counts", "csv.gz"), ("settings", "csv"))
        ]
        return [*files, f"{Path(folder).parent}/READY"]

    def example_round(self) -> int:
        """Return the examples' round, one of the grid's training rounds.

        Raises
        ------
        ValueError
            If `synthetic.examples.round` is not in `grid_rounds.rounds`,
            so the test and validation rounds are never read for them.
        """
        round_ = int(self.synthetic["examples"]["round"])
        rounds = [int(r) for r in self.config["grid_rounds"]["rounds"]]
        if round_ not in rounds:
            raise ValueError(
                f"`synthetic.examples.round` {round_} is not a training "
                f"round (`grid_rounds.rounds`: {rounds})."
            )
        return round_

    def example_sims(self) -> list[str]:
        """Return the example simulations: the main figure's and the picks.

        Raises
        ------
        ValueError
            If one is not of the example round's seeds (`simulate`'s
            `seed_base` + 100 r, `batches` of them).
        """
        examples = self.synthetic["examples"]
        sims = [str(examples["main"]), *(str(s) for s, _ in examples["picks"])]
        if self.config.get("simulate"):
            seeds = self.round_seeds(self.example_round())
            for name in sims:
                if int(name.split("-")[0]) not in seeds:
                    raise ValueError(
                        f"Example {name} is not of round "
                        f"{self.example_round()}'s seeds."
                    )
        return sims

    def example_files(self) -> dict[str, list[str]]:
        """Return the example simulations' files, by kind.

        The examples are of one of the grid's training rounds
        (`example_round` in `rounds_dir`), so the test and validation
        rounds are never read for them. Each names a simulation,
        `<seed>-<n>`, and the files are its seed's. With no rounds folder
        they are the stored examples, and with neither there are none,
        and the figures say what they wait on.
        """
        if self.rounds_dir is not None:
            folder = f"{self.rounds_dir}/r{self.example_round()}/sims"
        elif self.stored.get("examples"):
            folder = self.stored["examples"]
        else:
            return {"counts": [], "settings": []}
        seeds = sorted({s.split("-")[0] for s in self.example_sims()})
        return {
            "counts": [f"{folder}/counts-{s}.csv.gz" for s in seeds],
            "settings": [f"{folder}/settings-{s}.csv" for s in seeds],
        }

    # A study's data ------------------------------------------------------

    def sources(self, w: Wildcards) -> str:
        """Return a study's real data, as command line arguments."""
        args = " ".join(self.ablation_args(w.mode, w.study))
        return f"{self._sources(w)} {args}".strip()

    def _sources(self, w: Wildcards) -> str:
        """Return a study's real data but the ablations', as arguments."""
        if w.study == "synthetic":
            fc = self.synthetic["forecasts"][w.mode]
            return f"--synthetic-forecasts {shlex.quote(fc)}" if fc else ""
        if w.study == "germany" and self.germany_real:
            tables = " ".join(self.germany_tables(w.mode))
            return (
                f"--germany-forecasts {tables} "
                f"--germany-triangle {self.triangle}"
            )
        ebola = self.ebola
        if w.study == "ebola" and self.ebola_real:
            backtests = self.ebola_backtests()
            args = [
                f"--hub {shlex.quote(ebola['hub'])}",
                f"--ebola-data {shlex.quote(ebola['data'])}",
                f"--ebola-config {shlex.quote(ebola['config'])}",
                f"--ebola-backtest {shlex.quote(backtests['backtest'])}",
            ]
            if ebola.get("extra"):
                files = " ".join(self.ebola_extra())
                args.append(f"--ebola-extra {files}")
            if "draws" in backtests:
                models = " ".join(self.ebola_draws_models())
                args.append(f"--ebola-draws {backtests['draws']}")
                args.append(f"--ebola-draws-models {models}")
            releases = self.round_releases()
            if releases:
                args.append(f"--round-releases {releases}")
                args.append(f"--submission-ledger {self.submission_ledger()}")
            return " ".join(args)
        return ""

    def round_releases(self) -> str | None:
        """Return our unsubmitted models' forecasts from the round releases."""
        if not self.ebola.get("round_releases"):
            return None
        return f"{self.results}/evidence/round-releases.csv.gz"

    def submission_ledger(self) -> str | None:
        """Return the ledger's table the round releases were read with.

        Which model went out under each hub id each round, which rule
        round_releases keeps beside its samples.
        """
        if not self.round_releases():
            return None
        return f"{self.results}/evidence/submissions.csv"

    def source_files(self, w: Wildcards) -> list[str]:
        """Files a study's real data come from, built by other rules."""
        ablations = [
            f
            for files in self.ablation_files(w.mode, w.study).values()
            for f in files
        ]
        return [*self._source_files(w), *ablations]

    def _source_files(self, w: Wildcards) -> list[str]:
        """Files a study's real data but the ablations' come from."""
        if w.study == "germany":
            triangle = [self.triangle] if self.germany_real else []
            return [*self.germany_tables(w.mode), *triangle]
        ebola = self.ebola
        if w.study == "ebola" and self.ebola_real:
            hub = f"{ebola['hub']}/target-data/time-series.csv"
            target = f"{ebola['data']}/target.csv"
            releases = self.round_releases()
            released = (
                [releases, str(self.submission_ledger())] if releases else []
            )
            return [
                hub,
                target,
                *self.ebola_backtests().values(),
                *self.ebola_extra(),
                *released,
            ]
        if w.study == "synthetic":
            fc = self.synthetic["forecasts"][w.mode]
            return [fc] if fc else []
        return []

    def limits(self, w: Wildcards) -> str:
        """Return the data limits of a study's loader, as arguments."""
        s = run_settings(self.config, w.mode)
        if w.study == "synthetic":
            return "--seeds " + " ".join(str(x) for x in s.synthetic_seeds)
        if w.study == "germany" and s.germany_before is not None:
            return f"--before {s.germany_before:%Y-%m-%d}"
        return self.study_split(w.mode, w.study)

    def study_split(self, mode: str, study: str) -> str:
        """Return the date a study's scores are split at, as an argument."""
        s = run_settings(self.config, mode)
        if study == "germany" and s.germany_split is not None:
            return f"--split {s.germany_split:%Y-%m-%d}"
        if study == "ebola" and s.ebola_split is not None:
            return f"--split {s.ebola_split:%Y-%m-%d}"
        return ""

    def delay_arg(self, w: Wildcards) -> str:
        """Return the days after a target date its truth is taken."""
        delays = self.config.get("truth_delay", {})
        return f"--delay {delays[w.study]}" if w.study in delays else ""

    def note_arg(self, w: Wildcards) -> str:
        """Return what is provisional in a study's forecasts, as an argument."""
        note = self.provisional(w.study)
        return f"--note {shlex.quote(note)}" if note else ""

    def truth_rule_arg(self, w: Wildcards) -> str:
        """Return `--first-after` for a study whose truth is a later release."""
        first_after = self.config.get("truth_first_after", [])
        return "--first-after" if w.study in first_after else ""

    def study_files(self, study: str) -> dict[str, str]:
        """Return a study's files, with `{mode}` left open."""
        r = self.results
        files = {
            "forecasts": f"{r}/{{mode}}/forecasts/{study}.csv.gz",
            "observations": f"{r}/{{mode}}/data/{study}-observations.csv.gz",
            "locations": f"{r}/{{mode}}/data/{study}-locations.csv",
            "meta": f"{r}/{{mode}}/data/{study}-meta.json",
            "scores": f"{r}/{{mode}}/scores/{study}.csv.gz",
            "truth": f"{r}/{{mode}}/truth/{study}.csv.gz",
        }
        # Fair sample scores are the Ebola SI's only (`FAIR_STUDIES`).
        if study in FAIR_STUDIES:
            files["crps_scores"] = f"{r}/{{mode}}/scores-crps/{study}.csv.gz"
        return files

    def development_files(self, mode: str, study: str) -> dict[str, str]:
        """Return the development build's files a run's figures also read.

        The synthetic study has no date split: its validation simulations
        are the development build's, which a paper run's figures show
        beside the test ones. Empty for any other run or study.
        """
        if mode != "paper" or study != "synthetic":
            return {}
        files = self.study_files(study)
        return {
            f"development_{name}": files[name].format(mode="development")
            for name in DEVELOPMENT_FILES
        }

    def development_args(self, files: Mapping[str, str]) -> str:
        """Return the `paperpipe figures` options of `development_files`."""
        return self.options(
            {n: f for n, f in files.items() if n.startswith("development_")}
        )

    # A run's outputs -----------------------------------------------------

    def figures(self, mode: str, study: str) -> list[str]:
        """Return a study's main and SI figures."""
        return [
            f"{self.results}/{mode}/figures/{part}/{study}-{name}.png"
            for part in ("main", "si")
            for name in figure_names(study, part)
        ]

    def tables(self, mode: str, study: str) -> list[str]:
        """Return a study's main and SI score tables."""
        r = self.results
        main = [*MAIN_TABLES, *(["grid"] if study == "synthetic" else [])]
        si = (*SI_TABLES, *STUDY_SI_TABLES.get(study, ()))
        return [f"{r}/{mode}/tables/main/{study}-{n}.csv" for n in main] + [
            f"{r}/{mode}/tables/si/{study}-{n}.csv" for n in si
        ]

    def outputs(self, w: Wildcards) -> list[str]:
        """Every figure and table a run publishes."""
        r, mode, studies = self.results, w.mode, self.studies(w.mode)
        design = [
            f"{r}/{mode}/figures/main/sim-summary.png",
            f"{r}/{mode}/figures/si/sim-examples.png",
        ] + [f"{r}/{mode}/tables/si/{n}.md" for n in DESIGN_TABLES]
        joint = [
            f"{r}/{mode}/tables/main/{study}-joint.md"
            for study in studies
            if study in JOINT_STUDIES
        ]
        real = (
            [f"{r}/{mode}/tables/si/real-finetune.md"]
            if "germany" in studies
            else []
        )
        per_study = [
            path
            for study in studies
            for path in [*self.figures(mode, study), *self.tables(mode, study)]
        ]
        progress = [
            self.progress_figure(mode, run) for run in self.progress_runs()
        ]
        return [
            f"{r}/{mode}/evidence.yml",
            f"{r}/{mode}/tables/si/mantis-comparison.md",
            *design,
            *joint,
            *real,
            *progress,
            *per_study,
        ]

    def ebola_real_finetune(self, w: Wildcards) -> list[str]:
        """Return the Ebola real-data table of a run with the Ebola study."""
        return [
            f"{self.results}/{w.mode}/tables/si/ebola-real-finetune.csv"
            for s in self.studies(w.mode)
            if s == "ebola"
        ]

    def summary_meta(self, w: Wildcards) -> list[str]:
        """Each study's data notes of a run."""
        return [
            self.study_files(s)["meta"].format(mode=w.mode)
            for s in self.studies(w.mode)
        ]

    def summary_scores(self, w: Wildcards) -> list[str]:
        """Each study's main score table of a run."""
        return [
            f"{self.results}/{w.mode}/tables/main/{s}-scores.csv"
            for s in self.studies(w.mode)
        ]

    def _summary_selections(self) -> dict[str, str]:
        """Return the final and real-data runs' selection records that exist."""
        out = {}
        for name, key in (
            ("finetuned", "final_run"),
            *((name, f"{name}_run") for name in REAL_RUNS),
        ):
            if run := self.config.get(key):
                record = Path(run) / "train" / SELECTION_FILE
                if record.exists():
                    out[name] = str(record)
        return out

    def summary_selections(self) -> list[str]:
        """Return the selection records the summary quotes, as inputs."""
        return list(self._summary_selections().values())

    def summary_args(self) -> str:
        """Return the `paperpipe summary` options the config sets."""
        record = self.config.get("finetuned_record")
        ft = f"--finetuned-record {record}" if record else ""
        prefixes = " ".join(str(n) for n in _prefixes(self.config))
        validation = self.config["finetune"]["holdout"]
        chosen = "".join(
            f" --{name.replace('_', '-')}-selection {path}"
            for name, path in self._summary_selections().items()
        )
        outbreaks = self.config["synthetic"]["aggregation_outbreaks"]
        return (
            f"{ft} --realdata-after {self.realdata_after} "
            f"--aggregation-outbreaks {outbreaks} --validation {validation} "
            f"--prefixes {prefixes}{chosen}"
        )

    def held_out_placeholders(self, w: Wildcards) -> str:
        """Return the included tables of the studies a run leaves out."""
        return " ".join(
            f"{self.build}/tables/{part}/{study}-{name}.md"
            for study in self.config["studies"]
            if study not in self.studies(w.mode)
            for part, name in HELD_OUT_INCLUDES
        )

    def grid_config(self) -> dict[str, Any]:
        """Return the `synthetic` block with both runs' seeds."""
        paper = run_settings(self.config, "paper")
        development = run_settings(self.config, "development")
        return {
            **self.synthetic,
            "heldout_seeds": list(paper.synthetic_seeds),
            "development_seeds": list(development.synthetic_seeds),
        }


PYTHON: Final = f"PYTHONPATH=paper {shlex.quote(sys.executable)}"
"""Each step's Python: the one running the workflow, with paper/ on its path."""

BDBV: Final = shlex.quote(str(Path(sys.executable).parent / "bdbvhub"))
"""The project's command line, beside that Python."""

GERMANY_CLI: Final = shlex.quote(
    str(Path(sys.executable).parent / "nowcastgermany")
)
"""The German benchmark's command line (`nowcastgermany.cli`)."""
