# Paper

The manuscript and supporting information for the paper on fine-tuning Chronos-3 on simulated outbreaks for nowcasting.
One Snakemake workflow runs its evaluation, from each study's data to the figures, tables and numbers the paper quotes, and then renders the paper.

In this project the paper reports the fine-tuned Chronos-3 base model (`nowcastfoundation`), with Chronos-3 tiny and mini and the ablation without attention biases in the supporting information, against the baselines (`nowcastbaselines`) on held-out simulations, the German benchmark (`nowcastgermany`) and the BDBV outbreak (`nowcastbdbv`).
Its rules are a module of the [workflow](../workflow/README.md), and the Site workflow renders it into the docs site at `/paper/`.
Its code layout is the last section below.

## Preview the paper

1. Install [Quarto](https://quarto.org/docs/get-started/), [uv](https://docs.astral.sh/uv/) and [Task](https://taskfile.dev).
2. From the repository root run `task paper:preview` (or `task preview` from `paper/`).

This downloads the figures, tables and numbers the site's paper was rendered from (the `paper-build` release, replaced at each Site build from `main`) into `paper/build/` and opens a live preview of `main.qmd`.
They come from the Site build, so the synthetic study is on dummy data and the fine-tuning results say what they wait on.
After editing text only, the preview updates as you save, or run `quarto render main.qmd` (or `si.qmd`) from `paper/` once `build/` is there.
If Quarto reports a missing `build/` file, run `task paper:preview` first.
When a change needs new figures, tables or numbers, run the workflow instead with `task paper` (below).

## Reproducing the paper

From the repository root, with [uv](https://docs.astral.sh/uv/), [Task](https://taskfile.dev), [Quarto](https://quarto.org), git and a GitHub token (`GITHUB_TOKEN`, `GH_TOKEN` or a `gh` login):

```sh
task paper                 # the development run, without the held-out data
task paper TARGET=paper    # the paper run, with the held-out data
```

CI runs the same steps (`python3 workflow/scripts/paper_run.py --render development --pages`, [`paper_run.py`](../workflow/scripts/paper_run.py)), with [`workflow/pages.yaml`](workflow/pages.yaml) over the config.
That never runs the simulations, fine-tuning runs and their scores, which the workflow's hosts make.
The hosts stage their development outputs instead, each set (`synthetic`, `finetune`, `simulations`, `germany`) under the local root as `paper-<set>/paper-inputs.tar.gz` (`task workflow:paper-inputs`, [`paperpipe/stored.py`](paperpipe/stored.py)), and release a set to `paper-<set>` by hand (`task workflow:release-paper-inputs`, which replaces a release only with `FORCE=1`).
The paper reads a staged set first, then the release `paper-<set>`; CI reads releases only. A set found nowhere leaves its results saying what they wait on.
Staging refuses any held-out synthetic seed, held-out German date or Ebola row.
It runs the target's missing steps, renders the paper as HTML and PDF and copies it into `docs/paper/`.
`CORES=8 task paper`, or `CORES` in `config/local.env`, sets Snakemake's cores (4 by default).
From `paper/`, `task pipeline:dev`, `task pipeline:paper` and `task render` run the steps one at a time.

```mermaid
flowchart LR
  sim[Simulate] --> ft[Fine-tune] --> fc[Forecast] --> sc[Score] --> fig[Figures and tables] --> paper[Paper]
```

Simulation and fine-tuning run locally, not on CI, and stage each checkpoint locally; a run's final checkpoint is released by hand as `checkpoint-<run>`.
A round's simulations are made on a CPU host (`task workflow:simulate`) and trained on a GPU (`task workflow:finetune`) by the Snakemake workflow in [`workflow/`](../workflow/README.md).
After an HPC run, `task workflow:results` brings its checkpoints, scores and the rounds' simulations into the laptop's ROOT, and `task paper` then builds the development target from them without simulating, training or scoring again.
Everything from forecasting on runs in this workflow, locally or on CI.

<details>
<summary>The studies</summary>

- **Held-out synthetic outbreaks**: the simulations of each run's seeds ([`paperdata/synthetic.py`](paperdata/synthetic.py)) and the models' forecasts of them, which the synthetic runner writes.
  Sample forecasts are scored by CRPS relative to `randomwalknowcast`, with D each outbreak's 98% delay.
- **German nowcast hub**: the benchmark of Wolffram et al. (2023), run with `nowcastgermany backtest`, `nowcastgermany teams` and `nowcastgermany paper` ([`packages/nowcastgermany/config/germany.toml`](../packages/nowcastgermany/config/germany.toml), [German benchmark page](../docs/germany.md)).
  Quantiles are scored by WIS relative to `randomwalknowcast`, daily counts included, with D 40 days.
- **Ebola**: the release backtest's samples from every past release, with the stored fits' ([`paperdata/ebola.py`](paperdata/ebola.py)).
  The truth and D are the backtest's (`packages/nowcastbdbv/config/backtest.toml`).
  Samples are scored by CRPS relative to `randomwalknowcast`.
  Once the hub's baseline has a forecast with known truth, the hub teams' forecasts join from a clone of the BDBV Modeling Hub.

In a development run, a study without its real data runs on dummy data and says so on every figure and caption.
A paper run fails instead, naming the study and what is missing ([`paperpipe/studies.py`](paperpipe/studies.py)).
The long table every study writes is in [`schema.md`](schema.md).

</details>

<details>
<summary>The targets</summary>

- `development`: the development synthetic seeds, the German first half and every Ebola round.
  It never reads the held-out data.
- `paper`: the held-out synthetic seeds, both German halves, split at `heldout.germany_from`, and every Ebola round.
- Both split the Ebola rounds at `ebola.prospective_from`, the synthetic reporting model's first hub submission, into retrospective and prospective rounds.
- A development run's Ebola pairing sensitivity and couplings use the retrospective rounds only.
  A paper run's use every round.
- The renewal variants are scored as each round issued them, in a paper run only.
- `render`: renders `main.qmd` and `si.qmd` from the run set by `render` in [`workflow/config.yaml`](workflow/config.yaml), `development` by default, running it first if it has not been published.
  After a paper run, use `task render -- --config render=paper`.

Each run writes to `results/<mode>/` and copies its figures, tables and `results.yml` to `build/`, which the paper reads.
Settings, data paths and the held-out sets are in [`workflow/config.yaml`](workflow/config.yaml).

</details>

<details>
<summary>How the held-out data are protected</summary>

- BDBV (Ebola) data up to now are used in development: the workflow's BDBV check scores each released fine-tuned checkpoint on the BDBV releases (`ft_check_released`), and the real-data run trains on them (`realdata_blocks_bdbv`).
  We did not tune the training grid, recipe or settings on BDBV scores.
  No Ebola round is held out: the prospective rounds, from the synthetic reporting model's first hub submission (`ebola.prospective_from`), are real-time submissions, not blind.
  We knew the structure of the data and its challenges (weekly releases, reporting delays, downward revisions, sparse zones) from submitting other models to the hub, and this informed the simulation design.
- The held-out synthetic seeds and the first held-out German date are the `heldout` block of the config.
  A development run gets neither ([`paperpipe/config.py`](paperpipe/config.py)).
- The German held-out benchmark rule runs only for the `paper` target.
- The `table` rule fails if a development forecast table holds a held-out seed or a German held-out date.
- The paper hides a study's results when the run has none, which needs Quarto 1.4 or later (`when-meta`).
- The text quotes workflow numbers (`{{< meta ... >}}`) only for development and validation results: the synthetic study, the German development period, the checkpoint curves and the ablation.
  Held-out numbers outside the hidden sections stay `[X]` until the paper run.
  A quoted number a development run cannot fill yet reads `pending` (`paperpipe.summary.PENDING`) or `(not yet available)` (`paperpipe.evidence.NOT_YET`).
  A key no run writes renders as `?meta:<key>` with a Quarto warning; `tests/test_paper_outputs.py` checks every key the text shows is written.
- The evidence figures and numbers read no BDBV scores.
- Development German data stop at the split, with releases up to D days after it for the truth of the last dates.
- CI runs the development target.
  The `paper` target runs only when the Site workflow is dispatched with `paper_target: paper`.
  That build is never deployed to the site or attached to a release.
- No held-out data or results are committed.
  `results/` and `build/` are ignored.
  The SI note on the held-out set is generated with the grid tables ([`papertables/synthetic_grid.py`](papertables/synthetic_grid.py)).

</details>

<details>
<summary>CI</summary>

- The Site workflow (`.github/workflows/pages.yml`) runs the backtests for the site and then this workflow with `--rerun-triggers mtime`, so the paper reuses their forecasts rather than running them again.
  It renders the paper into the site at `/paper/`.
- It runs on changes to `paper/`, the package, `config/` and the data, and when the hub data change.
- The Tests workflow's Paper tests job runs the tests, a dry run of both targets and a development run on dummy data.

</details>

<details>
<summary>Hardware and timings</summary>

- Any machine with Python 3.12 and uv.
  `--cores N` runs independent steps in parallel.
- A development run on dummy data takes about a minute.
- The German benchmark's development half takes about an hour, and its held-out half as long again.
  CI runs each half in parallel blocks of dates, the held-out half only for a dispatched `paper` run and never cached.
- Cloning the Ebola hub takes about a minute.
- Fine-tuning uses CUDA, MPS or the CPU, whichever is available.

</details>

<details>
<summary>Code layout</summary>

- [`paperfigs/`](paperfigs): schema checks, scores (checked against scoringutils), rolling truth, scenario factors, periods, fine-tuning checkpoints, plots and dummy data.
- [`paperdata/`](paperdata): the German and Ebola loaders.
- [`paperpipe/`](paperpipe) and [`workflow/`](workflow): the steps and the Snakemake workflow.
- [`papertables/`](papertables): the grid tables and the SI notes on the simulator and the held-out set, read from the simulator's code by the `grid_tables` rule.
- [`figures/fig1_pipeline.py`](figures/fig1_pipeline.py): Figure 1.
- [`figures/fig2_design.py`](figures/fig2_design.py): Figure 2.
- [`figures/lora.py`](figures/lora.py): the SI's schematic of what fine-tuning trains.
- [`tests/`](tests): `task test`.

</details>

## Citation

Cite it with [CITATION.cff](CITATION.cff); the repository as a whole has [its own](../CITATION.cff).

```bibtex
@software{holt_paper,
  author = {Holt, Charlotte and Schmid, Nina and Abbott, Sam},
  title = {{The bdbv-hub-modelling paper: fine-tuned Chronos-3 and joint-model-informed renewal nowcasts for the BDBV Modeling Hub}},
  year = {2026},
  url = {https://github.com/seabbs/bdbv-hub-modelling/tree/main/paper}
}
```
