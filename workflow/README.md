# The workflow

One Snakemake workflow simulates outbreaks, fine-tunes Chronos-3 on them, scores the checkpoints and builds the paper.
This page is for anyone running those steps on their own machine.
Most people need one command: `task workflow:paper`, which runs the paper in development mode and renders it.

Every step writes local files only.
Uploading is a separate manual step (`task workflow:release-*`, see [Releasing by hand](#releasing-by-hand)).
Simulation and fine-tuning run on our own CPU and GPU machines, never on CI.

## Quick start

1. **Set up.**
   Install the workflow's dependencies and copy the machine settings.

   ```sh
   uv sync --group paper
   cp config/local.env.example config/local.env   # then edit; see Machine settings
   ```

2. **Run the development paper.**
   `task workflow:paper` runs the development target, renders the paper and copies it into `docs/paper/`.
   `task paper` is the same command.
   It needs Quarto and a GitHub token (`GITHUB_TOKEN`, `GH_TOKEN` or a `gh` login).

3. **View the dashboards.**
   `task workflow:monitor` serves the job monitor on `MONITOR_HOST:MONITOR_PORT` (default `127.0.0.1`, port 8795).
   It also serves the fine-tuning dashboard at `/finetune/`, the simulations at `/sims/` and the hub reports at `/hub/`.
   `task workflow:dashboard` serves those three on their own, on `127.0.0.1`, port 8765, by default.
   A trainer shows as running while its process is there, and as cutting while it cuts blocks; it is DEAD only when its process is gone.
   While it serves, the dashboard posts an alert line (`NOTIFY`) when a trainer has no process, waits or writes no status for 30 minutes, skips more than 1% of its fp16 steps, or a tick stops or is skipped (`flowlib.dashboard.alerts`).

4. **Release by hand.**
   Preview with `DRY_RUN=1`, then run the task without it.
   For example, `task workflow:release-checkpoint RUN=finetuned DRY_RUN=1`.

5. **Render the paper again.**
   `task workflow:render MODE=development` renders `paper/main.qmd` and `paper/si.qmd` from that mode's results, running only what is missing.
   It does not copy into `docs/`.
   `task paper:preview` renders from a local build, else from the Site workflow's build, with no workflow run.

## Tasks

Pass Snakemake options after `--`.
For example, `task workflow:score -- -n` is a dry run.

| Task | What it does |
|---|---|
| `task workflow:all` | Go from training to the development paper, wherever the run lives (see [From training to the paper](#from-training-to-the-paper)). |
| `task workflow:this-machine` | Run this machine's own `TARGETS`, by default simulate, fine-tune and score. No paper. |
| `task workflow:simulate ROUNDS="4 5"` | Simulate rounds, with QC and manifests. Without `ROUNDS`, every round of the grid (`grid_rounds`). |
| `task workflow:push ROUNDS="19 18"` | Simulate this machine's seeds and push them to the rounds host. Without `ROUNDS`, its seeds of every round of the grid. |
| `task workflow:finetune` | Train every checkpoint of each run in `train_runs`. |
| `task workflow:finetune-realdata` | Train, score and stage the real-data run. `RUNS=realdata-finetuned` does so for the one that starts from the synthetic reporting model (`foundation`). |
| `task workflow:publish` | Verify and stage each checkpoint locally. |
| `task workflow:score` | Score each released checkpoint. |
| `task workflow:paper-inputs` | Make and stage the paper's stored inputs. |
| `task workflow:paper MODE=development` | Run the paper in a mode and render it. |
| `task workflow:render MODE=development` | Render the paper from a mode's results. |
| `task workflow:release-checkpoint RUN=<run>` | Upload a run's selected checkpoint. |
| `task workflow:release-hf RUN=<run>` | Upload a run's selected checkpoint to the Hugging Face Hub. |
| `task workflow:release-hf-data` | Upload the simulations to the Hugging Face Hub as a dataset, without the test round. |
| `task workflow:release-hub-checkpoint ROUND=<date>` | Upload the checkpoint a hub round submits with. |
| `task workflow:hub-forecast ROUND=<date>` | Make a hub round's base forecast on a GPU, where the runs live. |
| `task workflow:hub-forecast-upload ROUND=<date>` | Add that forecast to the round's release. |
| `task workflow:release-paper-inputs` | Upload the staged paper inputs. |
| `task workflow:release-sims ROUNDS="34 35"` | Upload complete simulation rounds. |
| `task workflow:publish-zenodo WHAT=sims` | Deposit a Zenodo record: `sims`, `checkpoints` or `outputs`. |
| `task workflow:land` | Commit the score tables to `evidence/` and push. |
| `task workflow:publish-hf CK=n6400` | Write a checkpoint's Hugging Face folder. Uploads only with `UPLOAD=true`. |
| `task workflow:dashboard` | Serve the run's dashboards and this machine's hub reports (`/hub/`) here, kept current every 5 minutes, wherever the run lives. |
| `task workflow:dashboard-write` | Write both dashboards once as files, where the run lives. |
| `task workflow:dashboard-publish` | Write, check and upload the dashboard's public copy for the site. |
| `task workflow:doctor` | Check this machine before starting the workflow, with a fix for each problem. |
| `task workflow:fetch` | Fetch the data the jobs read, where there is internet. |
| `task workflow:<run>` | Start a run of `runs` by its name, such as `task workflow:tiny-finetuned`, where the run lives (see [Where the run lives](#where-the-run-lives)). Any other name is an error. |
| `task workflow:fetch-paper` | Fetch what the paper stage reads, where there is internet. |
| `task workflow:train` | Start every run of `train_runs` the same way, one after another in its order, then the paper stage (see [The paper stage](#the-paper-stage)). |
| `task workflow:paper-development` | Make the development paper's results and stored inputs from finished runs. |
| `task workflow:status`, `task workflow:logs`, `task workflow:stop`, `task workflow:results` | Watch, read the logs of, stop and bring home the run, where it lives. |
| `task workflow:setup` | Ready the checkout the run lives in. |
| `task workflow:copy-sims FROM=<old ROOT> ROOT=<new ROOT>` | Bring finished simulation rounds to a new ROOT, where the run lives. |
| `task workflow:clean` | Remove what can be remade under the run's ROOT, where it lives. |
| `task workflow:score-here HOST=<name>`, `task workflow:score-here-status`, `task workflow:score-here-stop` | Score a host's scoring shards on this machine and hand them back (`SCORE_HOSTS`). |
| `task workflow:monitor` | Serve the job monitor. |
| `task workflow:dag -- NAME=TARGET` | Build a target's graphs for the monitor's `/dag/` page. |
| `task workflow:tick` | Run this machine's scheduled targets once. |
| `task workflow:run` | Run ticks one after another until stopped. |
| `task workflow:progress` | List which outputs exist and which would run. |
| `task workflow:rulegraph` | Draw the rule graph. |
| `task workflow:report` | Write Snakemake's HTML report. |
| `task workflow:check` | Run the workflow tests and dry runs, as CI does. |

To build one file, ask Snakemake for it:

```sh
uv run --group paper snakemake <ROOT>/rounds/r34/sims/counts-33400.csv.gz  # one batch
uv run --group paper snakemake <ROOT>/runs/finetuned/train/n800/settings.json  # one checkpoint
uv run --group paper snakemake <SCORE_CACHE>/germany-days/slots-<hash>.done    # one checkpoint's German scores
```

## Where things live

| Path | Holds |
|---|---|
| `Snakefile` | The entry point. |
| `config.yaml` | Settings that are the same on every machine. |
| `schemas/config.schema.yaml` | The settings' schema. An unknown or misspelt setting fails before any job runs. |
| `rules/` | The rules: simulate, finetune, evaluate, realdata, publish, score, report, monitor and paper. |
| `flowlib/` | Their Python: settings, scheduling, scoring and the dashboard. |
| `scripts/` | Scripts the rules and tasks run. |
| `profiles/` | Snakemake profiles: `default`, `ssh`, `slurm` and `ci`. |
| `tests/` | The workflow's tests. |
| [`paper/workflow/`](../paper/workflow/) | The paper's rules, a module of this workflow, with their own `config.yaml`. |

Override any `config.yaml` setting with `--config` or `--configfile`.
A run in `runs` takes any `finetune` setting and no other.

## Machine settings

Each machine's paths and resources are in `config/local.env`, which git ignores.
[`config/local.env.example`](../config/local.env.example) lists each key with its default.
With no file, everything runs on this machine with the defaults.

- A variable set in the environment wins over the file.
- A value may use another setting, such as `$ROOT`.
- A git worktree without its own `config/local.env` reads the main checkout's.
- `LOCAL_CONFIG` names a file to use instead, for example one kept outside the checkout.

| Key | What it sets | Default |
|---|---|---|
| `ROOT` | Rounds, and runs in `ROOT/runs/` | `$HOME/bdbv-rounds` |
| `SCORE_CACHE` | Scoring cache | `$ROOT/scores` |
| `TARGETS` | What this machine does (`task workflow:this-machine`), for example `simulate score` on a CPU machine | `simulate finetune score` |
| `SIMS_FROM` | Where batches come from: `local`, `remote` or `release` | `finetune.sims_from` |
| `PUBLISH` | Any value stages each checkpoint as it is saved | empty |
| `DEVICE` | Training device: `auto` (CUDA, then MPS, then CPU), `cuda`, `mps` or `cpu` | `auto` |
| `BLOCK_LIMIT` | Most series in a training block: a number, or `auto`, what the training GPU's memory fits (`finetune.block_limit_no_gpu` where no GPU measures). Recorded in each checkpoint's settings, which its forecasts use | `finetune.block_limit` (`auto`) |
| `MODEL_SIZE` | The Chronos-3 size every run here fine-tunes: `tiny`, `mini`, `small`, `base` or `large`; an 8 GB card runs `mini`. Recorded in each checkpoint's settings | `finetune.size` (`base`) |
| `PRECISION` | Forecasting precision. `auto` is fp16 on CUDA before Ampere, bf16 on later CUDA and Apple GPUs, fp32 on CPU | `auto` |
| `HEADROOM_CORES`, `HEADROOM_GB` | Cores and memory kept free for people | `0` |
| `CORES`, `MEM_MB` | Set the budget outright instead | empty |
| `SIM_SLOTS` | Simulation batches at once | 2 |
| `SYNTH_SLOTS` | Synthetic validations (`validation_synthetic`, `validation_synthetic_base`) at once | 2 |
| `TRAINER_CORES` | Cores kept for each trainer | 4 |
| `MIN_FREE_GB`, `MIN_DISK_GB` | Memory and disk a tick needs free | 20, 16 |
| `SIM_SEEDS` | Seeds this machine simulates (seeds, `first-last` or `r<N>`) | all |
| `REMOTE`, `REMOTE_ROOT` | The rounds host and its rounds folder, on a helping machine | this machine, `ROOT` |
| `COMPUTE` | Where jobs run: `single`, `ssh` or `slurm` | `single` |
| `SCORE_HOSTS` | Hosts this machine may score for, as `name=host:CHECKOUT`; see [Score on a laptop](#score-on-a-laptop) | none |
| `SCHEDULE_TARGETS` | What each tick runs | none |
| `HOST_NAME` | This machine's name in manifests | `hostname -s` |
| `DASHBOARD_NAME` | This machine's public dashboard, at `dashboard/<name>/` on the site | empty, at `dashboard/` |
| `DASHBOARD_EVERY` | Minutes between the public copies `task workflow:all` publishes | empty, none |

`python3 workflow/flowlib/localconfig.py KEY` prints one value, as the Taskfile and scripts read it.
`python3 workflow/flowlib/machine.py device` prints the device.

Every target runs with the `workflow/profiles/default` profile and this machine's cores, memory and GPUs less the headroom.
`SNAKEMAKE_PROFILE` names a profile of your own, kept outside the repository, which replaces it.
With `COMPUTE=slurm` the site's settings still come from `config/local.env` with it: the account, the partitions file and the run's share.
Start from a copy of `workflow/profiles/default` or `workflow/profiles/slurm`.
All profiles rerun a step only when an input is newer, so editing a script does not reschedule finished work.

<details><summary>Optional notes file</summary>

Setting both `NOTIFY` and `MAILBOX` appends a one-line note to the file `MAILBOX` when a round is ready, a checkpoint is saved or staged, the checked checkpoint misses zero-shot, scores land or a run fails.
Both are empty by default.
A note that cannot be written is only a warning, and no rule depends on it.
The detached-job helpers in `tools/` use the same switch.

</details>

### Hardware

The main model, Chronos-3 base (`runs.finetuned`), fine-tunes on an A40 (48 GB) of the LSHTM cluster, as do `nobiases` and the SI's smaller sizes (`runs.tiny-finetuned`, `runs.mini-finetuned`).
Base does not fit an 8 GB card at the recipe's batch, so a machine with one, such as archie's RTX 2070, sets `MODEL_SIZE=mini` in `config/local.env` and every run there fine-tunes mini, for development and tests.
Each machine trains its share of `train_runs` with `RUNS`: the end of [`config/local.env.example`](../config/local.env.example) holds the recommended settings for each card.
The weekly hub forecast runs on either.

### Where jobs run (`COMPUTE`)

| `COMPUTE` | Jobs run | Profile |
|---|---|---|
| `single` | on this machine | `workflow/profiles/default` |
| `ssh` | on workers this machine coordinates | `workflow/profiles/ssh` |
| `slurm` | as Slurm jobs, see [Run on a Slurm cluster](#run-on-a-slurm-cluster) | `workflow/profiles/slurm` |
| any other name | with `workflow/profiles/<name>` only | your profile |

Rules declare only their needs (`threads`, `mem_mb`, `gpu`).
Placement lives only in the local config, so a new cluster or cloud profile needs no code.

<details><summary><code>COMPUTE=ssh</code>: workers over ssh</summary>

This machine becomes the coordinator.
It holds the one Snakemake run and places each job on a worker through the cluster-generic executor and `workflow/scripts/remote/`.

- The coordinator needs GNU rsync 3.1 or later first on `PATH`.
  macOS's `/usr/bin/rsync` (openrsync) does not work, so install rsync from Homebrew.
  Submit refuses a job when rsync is too old and names the binary.
- `WORKERS` lists workers as `name=host:ROOT:CHECKOUT`.
  The host is as ssh names it, or `local` for this machine, which may leave out ROOT and CHECKOUT.
- `WORKER_GROUPS` places rule groups on workers, for example `WORKER_GROUPS="train=workstation score=server"`.
  The groups are `simulate`, `train`, `evaluate`, `publish` and `score` (`flowlib.compute.RULE_GROUPS`).
  A group left out, or `any`, runs on the first worker with room.
  Local rules (listings, records, staging) always run on the coordinator.
- The pool is the sum of the workers' budgets, each read from the worker's own local config at launch.
  A worker that does not answer is left out, and its jobs fail at submit until it does.
  A GPU rule also takes that worker's own `gpu_<worker>` resource, so one worker's jobs never hold another's GPU.
- The `train` group's worker keeps `TRAINER_CORES` for each GPU slot.
  With `train` on `any`, no worker keeps them.
  The trainer's state stays on its worker, so `train` stays on one worker.
- For a job on another worker:
  - the worker must answer over ssh at submit, or the job fails at once;
  - its checkout must be at the coordinator's commit;
  - rsync pushes the inputs, and the worker's Snakemake (`WORKER_SNAKEMAKE`) runs the job with the coordinator's run settings and the worker's machine settings;
  - its log, and on success its outputs and `params.copy_back`, are pulled back before the job counts as done.
- A worker silent for 10 minutes fails the job, and the retry resumes from the saved state.
  A retry that finds the job still running (its pid in `.remote-jobs/` under the worker's ROOT) fails rather than start a second copy.

</details>

<details><summary>Cloud batch services (untested)</summary>

Add an executor plugin (`snakemake-executor-plugin-googlebatch` or `-kubernetes`) and a storage plugin (`snakemake-storage-plugin-gcs` or `-s3`).
In the profile, set `executor`, `default-storage-provider`, `default-storage-prefix` (the bucket), `shared-fs-usage: none` and the executor's project, region and machine settings.
Files then move through the bucket, not rsync, and ROOT must be a path the storage prefix maps.

</details>

Machines share simulation batches by `push` or `remote` over ssh, or through the `sims-r<N>` releases.
They share checkpoints through the `checkpoint-<run>` releases.

## Endpoint releases

An endpoint is a result another step or person reads, such as a checkpoint or a stored paper input.
Each step that makes one writes it under the local root, in `<local_root>/<release tag>/`.
Readers take the local copy first and fall back to the GitHub release.
So several people can run the analysis and render the paper with their own results without touching the shared releases.

| Setting | Config (`workflow/config.yaml`) | Environment | Default |
|---|---|---|---|
| Where readers look | `endpoints.source`: `local`, `release` or `local-then-release` | `BDBV_OUTPUT_SOURCE` | `local-then-release` |
| The local root | `endpoints.local_root` | `BDBV_LOCAL_ROOT` | `output/endpoints` |

- The environment wins over the config.
- The config applies outside Snakemake too, as `nowcastutils.endpoints` reads `workflow/config.yaml` from the working directory or a parent.
- `paper/scripts/fetch_build.py` (`task paper:preview`) reads `BDBV_OUTPUT_SOURCE` only.
- CI reads releases only (`BDBV_OUTPUT_SOURCE=release`).

<details><summary>Each endpoint, where it is staged and who reads it</summary>

| Endpoint | Staged by (target) | Local copy | Release | Read by |
|---|---|---|---|---|
| A checkpoint | `publish_checkpoint` (`publish`, `finetune` with `PUBLISH`, `finetune_realdata`) | `checkpoint-<spec>` (`checkpoint-slots-<hash>` or `checkpoint-<hash>`), linked to its `n<N>/` folder | only the checkpoint a run selects, as `checkpoint-<run>` | the fine-tuned models (`nowcastfoundation.forecaster.resolve_checkpoint`; `hash = "latest"` reads the main run's, `run` in `packages/nowcastfoundation/config/finetune.toml`), the German release units (`nowcastgermany.checkpoint.release_unit`) |
| A stored paper set | `stage_paper_<set>` (`paper_inputs`) | `paper-<set>/paper-inputs.tar.gz` | `paper-<set>` | the paper (`paperpipe.stored fetch`), Site results |
| A fit store made locally | `bdbvhub fit-store fit --store <local_root>/fit-store` | `fit-store/` | the `fit-store` Actions artifact (CI) | `task bdbvhub:fit-store` (`bdbvhub.store.fetch`) |
| The paper's built inputs | `publish_paper` | `paper/build/` | `paper-build` (Site workflow) | `task paper:preview` (`paper/scripts/fetch_build.py`) |

Intermediate checkpoints, trials and scoring caches stay local and are never released.

Readers take a checkpoint from its local copy, a release the spec names (`checkpoint-<run>` or `foundation-hub-submission-<date>`) or the main run's release when it holds the checkpoint, and a paper set from its local copy or `paper-<set>`.
They never derive a release name from a settings hash.
A pin may name a run's release, as `realdata = "checkpoint-realdata"` in `packages/nowcastfoundation/config/finetune.toml`.

</details>

### Releasing by hand

No workflow target uploads anything, apart from two opt-in rules that no default target asks for.
`workflow/tests/test_workflow_no_upload.py` checks this.

- `land` (`task workflow:land`) commits the score tables to `evidence/` on the evidence branch, never `main`, and pushes.
- `publish_hf` (`task workflow:publish-hf CK=<ck>`) writes a checkpoint's Hugging Face Hub folder and uploads it only with `UPLOAD=true`.

Everything else is released to GitHub with one task per endpoint, and archived on Zenodo with `task workflow:publish-zenodo` ([Zenodo records](#zenodo-records)):

| Task | Uploads to | Uploads |
|---|---|---|
| `task workflow:release-checkpoint RUN=<run>` | `checkpoint-<run>` | the run's selected checkpoint, with its settings, training data record, validation losses and `sha256sums.txt` |
| `task workflow:release-hf RUN=<run>` | the checkpoint's size's repository, `[huggingface.<size>] repo`, revision `slots-<hash>` | the run's selected checkpoint as a Hugging Face Hub repository: the Chronos-3 LoRA adapter (its series biases are in its weights), `settings.json`, `sha256sums.txt` and a model card naming the base model (`amazon/chronos-3-<size>`), the recipe, the settings hash, the training data and its Hub dataset, the licence and the citation. `DRY_RUN=1` builds `<checkpoint>/huggingface/` only. A published revision is never moved, and a real-data checkpoint is refused |
| `task workflow:release-hf-data` | the dataset `huggingface.dataset` (`workflow/config.yaml`), revision `grid-<hash>` | the grid's training and validation rounds as a Hugging Face Hub dataset ([below](#the-simulations-dataset)). `DRY_RUN=1` builds `<ROOT>/huggingface/simulations/` only |
| `task workflow:release-hub-checkpoint ROUND=<date> [RUN=<run>] [CK=n<N>]` | `foundation-hub-submission-<date>` | the checkpoint the round's foundation submission loads, by default the main run's newest saved one, with its settings, `manifest.json` and `sha256sums.txt`. A round's existing release is refused unless `REPLACE=1` |
| `task workflow:release-paper-inputs [SETS="germany finetune"]` | `paper-<set>` | each staged paper set |
| `task workflow:release-sims ROUNDS="34 35"` | `sims-r<N>` | every batch of each complete round. A round with an unrecorded batch, or from a retired grid, is refused |

| Variable | Effect |
|---|---|
| `DRY_RUN=1` | Print what would be added or replaced, and upload nothing. |
| `FORCE=1` | Replace an asset the release already holds. Without it, the task refuses. |
| `CARD_ONLY=1` | `release-hf` and `release-hf-data` only: replace the card of the published revision and nothing else. The tag does not move. |

The two Hugging Face tasks take the token in `HF_TOKEN` or, if it is not set, the one this machine is logged in with (`uv run --group chronos hf auth login`).
The token needs write access and is never written out.
Every card links the demo and plays its video, `DEMO` and `VIDEO` in `packages/nowcastfoundation/src/nowcastfoundation/modelcard.py`.
A model card's scores on real data are its checkpoint's rows of `workflow/huggingface-scores.csv`, by settings hash.
Run `uv run --group chronos python workflow/scripts/card_scores.py tiny-finetuned mini-finetuned` where the runs' stored forecasts are to write that file again. It forecasts nothing.

Only the value 1 counts: `FORCE=0` or `DRY_RUN=false` is the same as leaving it unset.
The shared code is `nowcastutils.endpoints`, run by `workflow/scripts/release_endpoint.py` and `paperpipe.stored release`.

The hub submission's round releases (`.github/workflows/submit.yml`) and the Site workflow's `paper-build` release are made on CI.

GitHub releases stay the source the fine-tuned models load from (`source = "github"` in `packages/nowcastfoundation/config/finetune.toml`).
To load from the Hugging Face Hub instead, run `task workflow:release-hf RUN=finetuned`, then pin `revision` and `hash` in `[huggingface.base]` to the uploaded checkpoint's spec and set `source = "huggingface"`.
Each Chronos-3 size has a repository, revision and hash of its own (`[huggingface.tiny]`, `[huggingface.mini]` and `[huggingface.base]`), and forecasts read those of the size they run at.
The loader reads each file at the pinned revision and refuses a revision whose settings hash is not the pinned one.
`nowcastfoundation.checkpoints.load` gives other users a size from its repository, at the commit and hash in its `PUBLISHED`.
After publishing a size, set them there, with `DEFAULT`, and refresh the dataset's card, which lists the sizes in `PUBLISHED`.

A machine can opt in to releasing each run's reported checkpoint as it is staged, with `AUTO_RELEASE` in `config/local.env`.
It is off by default, so a run uploads nothing.

| `AUTO_RELEASE` | Effect |
|---|---|
| empty or `off` | Nothing is uploaded. |
| `dev` | Rule `auto_release` uploads the run's reported checkpoint, once staged, to `checkpoint-<run>-dev`. |
| `release` | Rule `auto_release` uploads it to the pinned `checkpoint-<run>`. |

The rule takes the same path as `task workflow:release-checkpoint` (`release_endpoint.py auto`).
It uploads only when the release does not already hold the checkpoint's settings hash, and records what it did in `<run>/train/auto-release.json`.
It runs on the controller (the login node or laptop), where `gh` is signed in, never on a GPU node.
On a cluster whose login node has no `gh`, leave it off: `task workflow:release-checkpoint RUN=<run>` on the laptop brings the run home and releases it with the laptop's `gh`.

### Update the demo

The [demo](../demo/huggingface/README.md) reads the models in `nowcastfoundation.checkpoints.PUBLISHED`, not those of `finetune.toml`.
Do these in order when a new model is released.
Steps marked **upload** change what the public sees, so each needs a maintainer's go.

1. **Upload** the model with `task workflow:release-hf RUN=<run>`.
2. Set its revision and hash in `PUBLISHED`, commit and push. `task demo:check` then lists what in the demo is out of date.
3. Run `task demo:update COMMIT=<that commit's full hash>`. It sets the pins, remakes the first plot and checks that every model loads and forecasts.
4. Run `task demo:test-slow`, which drives the page in two browsers.
5. Run `task demo:record`, with `AUDIO=<track>` for music under it, whose credit is in `demo/huggingface/video/music.py` and `docs/demo.md`, and read each caption against the scores it prints. Copy the loop and the still into `assets/demo/`. The video is not committed.
6. Run `task demo:space MEDIA=<the recording's folder>` to write the Space's files.
7. **Upload** them to a private Space first and run each example there, with several visitors at once, as no test here uses a real ZeroGPU card.
8. **Upload** them with `task demo:space-upload UPLOAD=true`. The site copies the video at its next build, within six hours, or at once with `gh workflow run pages.yml --ref main`.
9. **Upload** the cards with `task workflow:release-hf RUN=<run> CARD_ONLY=1` for each size, and `task workflow:release-hf-data CARD_ONLY=1`.

A release that changes the adapter's layout, such as one attention bias per layer and head, also needs package code at `COMMIT` that reads it.
To add a size, add it to `PUBLISHED`, to `preload_from_hub` in the demo's README and to the page's choices.

### The simulations dataset

`task workflow:release-hf-data` (`workflow/scripts/release_hf_data.py`) writes the simulations as Parquet, with a dataset card, the grid file and `sha256sums.txt`.
Run it where the rounds' simulations are.

| Config | Holds |
|---|---|
| `counts` | each outbreak's reporting triangle, as the change in each reference date's count on each report date |
| `latent` | its infections, reference events and reproduction numbers |
| `settings` | its drawn design and parameters, one row an outbreak |

- Training and top-up rounds are the `train` split, and the validation round is `validation`.
- The test round is held back and never read. There is no option to include it.
- A round is checked against the SHA-256 in its `manifest.csv`. A round with neither manifest nor records is checked against the outbreaks a run under `<ROOT>/runs` trained on, which shows no outbreak is missing but not that the files are unchanged. The card says which check each round had.
- A round that fails its check or has no latent paths, and a retired grid's round, are refused.
- The configs join on `outbreak`, `<seed>-<index>`. The simulator's counts files name it `<seed>-<index>-<draw>`, where the draw numbers the observation draws of one simulated epidemic, so the dataset holds `draw` as a column of `counts`.
- The settings leave out the name of the machine that ran each batch.
- The card has code that cuts training blocks from the dataset with `nowcastfoundation.finetune.stream.cut`.

Upload the dataset before the checkpoints, as their model cards link it.

### Zenodo records

The GitHub releases are the working copy that machines and CI read.
Zenodo holds the archival copy, as four records, each with its own concept DOI.

| Record | Made by | Holds | New version when |
|---|---|---|---|
| Simulations | `task workflow:publish-zenodo WHAT=sims` | the current grid's training and validation rounds, one `sims-r<N>.tar` per round, about 72 MB each. The test round is left out, and not read, unless `TEST_ROUND=1` | the grid file changes, or the test round joins |
| Checkpoints | `task workflow:publish-zenodo WHAT=checkpoints` | every checkpoint of each run in `train_runs` trained on simulations (a run trained on real data is left out unless `REAL_DATA=1`, as the Sierra Leone line list's terms are unclear), one `checkpoints-<run>.tar` per run, with its settings, training data record, validation losses and the run's reported checkpoint | a run's checkpoints change |
| Paper outputs | `task workflow:publish-zenodo WHAT=outputs` | each staged paper set, as `paper-<set>.tar.gz` | a set changes |
| Code | Zenodo's GitHub integration | the repository at each tagged GitHub release | a release is tagged |

Each data record also holds a README, which names the grid, the rounds' roles and seeds, or the checkpoint each analysis uses, and `sha256sums.txt`.
Its metadata links the repository, the code's DOI and the other records' DOIs.
The Hugging Face model card links the checkpoints record.

- The records' creators, licences, links and ids are in `workflow/zenodo.yaml`. The simulations and paper outputs are CC-BY-4.0, and the checkpoints Apache-2.0, as Chronos-3 is.
- A record is new, or a new version of the record `workflow/zenodo.yaml` names when its version differs. A record that already holds the version is refused.
- `sims` checks each round as [the dataset](#the-simulations-dataset) does, and refuses one that fails and a retired grid's round, `checkpoints` a run with no reported checkpoint, and `outputs` a set not staged.
- The files are written to `<ROOT>/zenodo/<WHAT>/` first.
- The deposit stays a draft to check on Zenodo unless `PUBLISH=1`. `DRY_RUN=1` writes the files and uploads nothing.
- The token is `ZENODO_TOKEN` in `config/local.env`, never committed: a personal access token with the `deposit:write` and `deposit:actions` scopes. `ZENODO_SANDBOX=1` deposits on sandbox.zenodo.org instead, with a sandbox token.
- Once published, the task prints the record id and concept DOI to copy into `workflow/zenodo.yaml`, and the paper's data availability statement cites the DOI.

To publish the simulations once every round but the test round is complete on the rounds host:

```sh
task workflow:publish-zenodo WHAT=sims DRY_RUN=1   # check the rounds and the files
task workflow:publish-zenodo WHAT=sims             # upload as a draft, then check it on Zenodo
task workflow:publish-zenodo WHAT=sims PUBLISH=1   # publish
```

The code record needs the GitHub integration switched on once for the repository (zenodo.org, Account, GitHub).
Each GitHub release then archives the tagged commit, for example `gh release create v0.2.0 --generate-notes`.
Its concept DOI is `code_doi` in `workflow/zenodo.yaml` and in `CITATION.cff`.

## Steps

### 1. Simulate (`rules/simulate.smk`)

Round r is `batches` batches of `batch` outbreaks, with seeds from 30000 + 100 r.
Each outbreak draws its design and every discrete setting independently from the grid (`packages/nowcastfoundation/config/finetune/grid.yaml`) with numpy, and has one observation draw.
The simulator is `nowcastfoundation.simulator`, which runs each outbreak as one numpyro model built from PyRenew components (`nowcastrenewal.simulation.outbreak`), each sampling its continuous parameters from the grid's distributions as numpyro sites.
Rounds 81 to 92 are the simulator's version 3 (`SIMULATOR_VERSION`).
Outputs are in `<ROOT>/rounds/r<N>/`.

<details><summary>Rules</summary>

- `simulate_batch`: one batch. At most `sim_slots` batches run at once, each claiming 5.5 GB. A failed batch is retried once. The simulator must be the committed one, and runs JAX on one thread.
- `batch_record`: the batch's manifest row (sha256 of each file, memory, time, grid, commit, host).
- `round_manifest`: the round's `manifest.csv`, in seed order.
- `sim_qc`: each simulation's summaries in the round's `qc/` (`nowcastfoundation.finetune.qc`). It sets no thresholds and excludes nothing.
- `round_ready`: the seed list and `READY`, written last.
- `simulator_benchmark`: opt-in. Two passes of one batch, cold then warm, on a given JAX device, in the rounds' `bench/`.
- `simulate`: the rounds in `rounds`.
- `push_batch`, `push`: on a helping host, push its seeds (`SIM_SEEDS`) to the rounds host (`REMOTE`, `REMOTE_ROOT`), files first, then the manifest row.
- `await_batch`: on the rounds host, wait for a seed another host simulates until its manifest row arrives.

</details>

### 2. Fine-tune (`rules/finetune.smk`)

Runs are the entries of `runs` in `workflow/config.yaml`, each a name and the `finetune` settings it changes.
Each run keeps its files in `<ROOT>/runs/<run>/` and shares the rounds.
`finetune` trains the runs in `train_runs`, or every run when unset.
Every run scales a place's rows on one shared loc and scale (`finetune.scale: place`); `scale: row` scales each row on its own, for testing.

A run validates on round 81, trains on rounds 82 to 85 and 87 to 92 and tests on round 86 (`grid_rounds`).
Its budget is 8,000 simulations, with checkpoints after 100, 200, 400, 800, 1600, 3200, 4800, 6400 and 8000 (`finetune.prefixes`).
Its learning rate falls linearly to zero over the whole budget (`finetune.outbreaks`) from the first step.
Training is one continuous run of `finetune-stream`, cut into one segment per checkpoint.
Each segment resumes from the state saved with the one before, so the segments together match a run that never stopped.
If the trainer stopped after reaching a segment's prefix but before Snakemake recorded the checkpoint, the next attempt sets that state aside as `train/state.n<N>-unsaved` and retrains the segment from the prefix before (`flowlib.segments.resume_state`).
Every run trains to its full budget, then reports the checkpoint with the lowest validation loss (`select_checkpoint`).

Each trainer takes one GPU slot.
As many runs train at once as there are trainer GPUs, one GPU each (`compute.parallel_runs`).
With one GPU, one run trains at a time.
`PARALLEL_RUNS` in `config/local.env` (or `task workflow:finetune PARALLEL_RUNS=<n>`) caps that number; 1 trains the runs one after another.
When fewer runs train at once than `train_runs` names, they start in its order, and each waits for the last checkpoint of the run it follows (`Training.run_before`), on Slurm too, where a run's trainer parts are queued only then (`Training.turn_come`).
`train_runs` holds the simulation fine-tunes by speed, so the fallback checkpoint comes first, then the real-data runs, which take their turns as the others do; `task workflow:finetune-realdata` trains realdata alone.
How many runs train at once is scheduling only: no checkpoint's settings or hash change.

Outputs are in `<ROOT>/runs/<run>/train/n<N>/`.

<details><summary>Rules</summary>

- `seed_list`: the training seeds in order, from the rounds or a fixed `seed_file`.
  Rounds 9 to 32 belong to earlier grids (`retired_rounds`) and are never simulated again.
  When the grid changes, its rounds join `retired_rounds` and it takes new ones.
- `fetch_batch`: a batch into `<ROOT>/runs/<run>/sims/`, from the rounds host or a release, or a scored validation batch from this machine's rounds.
  A run on this machine's rounds trains on the rounds' files, with no job a batch, as each job takes a slot of the cluster profile's rate limit: its links are made as it plans, for a batch already in, and by each batch's `simulate_batch` job as it lands.
  It is a relative symbolic link to local rounds, so the runs share one copy, copied from the rounds host (`remote`) or downloaded from its release (`release`), as `SIMS_FROM` says.
  A copy or download lands whole, so the trainer never reads part of a batch.
- Batch listing: on a machine without the rounds, the available batches are listed each time a run plans (`listed_batches` in `rules/common.smk`, saved in `<ROOT>/runs/<run>/available-batches.txt`).
  A segment is planned only once its batches are listed, and nothing trains before the whole validation round is listed.
- `train_segment`: one segment on the GPU.
  On Slurm, `train_run` trains a run's checkpoints in one trainer process in one GPU job instead, and `await_segment` waits for each checkpoint (see [Run on a Slurm cluster](#run-on-a-slurm-cluster)).
  Its inputs are the batches holding its first N outbreaks, one spare, and the validation round.
  The trainer stops if a batch it waits for failed, is linked to round files that disagree, or has not come in six hours.
  A finished checkpoint is never retrained.
  Its cut blocks are kept in `<ROOT>/blocks/` (`--block-store`), compressed and keyed by everything the cut depends on.
  Runs that cut the same simulations with the same settings and code cut each validation set and chunk once.
  A run's validation blocks, `train/held-out-blocks.pkl`, link there.
- `evaluate_base`, `evaluate_checkpoint` (`rules/evaluate.smk`): validation losses on the validation round's blocks, with `finetune.eval: offload`.
  Their files are named `held-out*` but hold the validation round alone.
  The test round is never read.
  - The trainer only trains and saves an adapter snapshot at step 0.
  - `evaluate_base` scores step 0 (base Chronos-3) once, cached in `held-out-base/`.
  - `evaluate_checkpoint` scores each checkpoint into `n<N>/held-out.json`.
  - One forward pass gives every loss and the coverage (`finetune.evaluate.validation_pass`), at the inference precision (`PRECISION`, checked against fp32 on a sample).
  - Each pass runs as `score.eval_shards` jobs (`evaluate_base_shard`, `evaluate_checkpoint_shard`; `EVAL_SHARDS` overrides it), each scoring its share of the pass's batches on a forecasting job's threads (`forecast.threads`), then one cheap job joins them (`evaluate_base`, `evaluate_checkpoint`). Results match one pass up to float rounding.
  - Shards start on whatever cores free up, so the evaluation goes on beside the German and BDBV scoring.
  - The shards run on a whole GPU once a GPU has no run to train (`compute.scoring_forecast`).
    While every GPU trains, they share the trainer's card where it has room for both, else run on the CPU (`flowlib.gpushare`).
    A shared card's trainer plans its steps in the rest of the card (`TRAINER_GPU_MB`) and recomputes those that would not fit: the same gradients and checkpoint hashes, more slowly.
    A card is shared only when the trainer's measured steps (`memory.csv`) fit beside `GPU_SCORERS` scoring jobs (1) of `GPU_SCORER_MB` each (from the GPU memory model) and the estimated slowdown is at most `GPU_SHARE_SLOWDOWN` (5%); `GPU_SHARE=off` turns it off.
    Each shard records its device, and the pass's result lists them (`device`); step 0's cache key and the German units' row keys hold neither the device nor the precision, so a GPU's bf16 shares the CPU's fp32 keys.
  - They rerun only when the checkpoint, the validation set or the evaluator's stage value changes (`nowcastutils.stages`, which maps a change recorded as `[[equivalence]]` back to the code it replaced). The German reference and BDBV check are keyed on their code's files.
  - They are in the `evaluate` group, so `WORKER_GROUPS="evaluate=server"` runs them off the training machine.
- `seven_day_check`: each checkpoint's 7-day check on the validation blocks (`n<N>/seven-day.json`).
  It compares the aggregation head's median 7-day totals with the 7-day sums of the daily medians, and the roughness of the head's median totals with the truth's.
- `run_progress`: a run's progress tables from its saved checkpoints (`<run>/reports/progress/`), which the paper's `progress_<run>` rules plot.
- `select_checkpoint`: a run's reported checkpoint, `<run>/train/selected.json` (`nowcastfoundation.selection`).
  Once every checkpoint has a validation loss, it picks the lowest.
  A simulated run's validation loss is on its validation simulations, the real-data run's on its validation dates.
  The paper, the releases and the progress figures use this checkpoint.
  `uv run python -m nowcastfoundation.selection <run>/train --dir` prints its folder.
- `validation_synthetic`, `validation_synthetic_base`, `validation_scores`: each checkpoint's and zero-shot Chronos-3's WIS on the first `score.validation.outbreaks` validation simulations, in `<run>/reports/validation-scores.csv`. At most `synth_slots` (`SYNTH_SLOTS`) synthetic validations run at once.
  For reporting only. The test round is never read.
  - Zero-shot Chronos-3 is the same for every run scored on the same validation simulations, so it runs once for them all, in `<ROOT>/validation-synthetic/zero-shot-<key>/`, keyed by the scored seeds, outbreaks, draws and model, and by the run's Chronos-3 size when it is not base, at which it forecasts (`CHRONOS_SIZE`).
    It reads the simulations of the first trained run scored on them.
  - The random walk nowcast, which the dashboard's overview scales to, runs once for every size in `<ROOT>/validation-synthetic/randomwalk-nowcast-<key>/`, on the CPU (`validation_synthetic_baseline_shard`). `rel_wis_walk` is each model's WIS relative to it on the forecasts they share, `rel_log_wis_walk` the same on the log scale.
  - Zero-shot on the random walk nowcast is a further reference row, made the same way in its own folder, `<ROOT>/validation-synthetic/baselinenowcast-zero-shot-<key>/` (`validation_synthetic_reference_shard`, `validation_synthetic_reference`).
  - Each checkpoint's forecasts and zero-shot's run as `score.validation.shards` jobs (`validation_synthetic_shard`, `validation_synthetic_base_shard`; `VALIDATION_SHARDS` overrides it), each forecasting every `shards`-th outbreak on a forecasting job's threads (`forecast.threads`).
    One cheap job joins them (`validation_synthetic`, `validation_synthetic_base`, `paper/scripts/gather_synthetic.py`) into what one job would give, row for row.
  - A shard claims the memory its last run took (`benchmarks/validation_synthetic_shard/`, `<ROOT>/validation-synthetic/benchmarks/`), at least that of one Chronos-3 process.
- `block_combinations`: the share of each block layout and option over a run's training (`<run>/train/block-combinations.csv`, an SI table).
- `real_training_blocks`: German real-data blocks mixed into a run's simulations when `finetune.real_training` is set (`<run>/real-training.pkl`).
- `checkpoint_check`: whether checkpoint `check_at` (800) beats zero-shot on the validation simulations. It never stops training.
- `finetune`: every checkpoint and its scoring: German units (`score_run_germany`), reference units (`score_germany`), German reports (`german_report`), the Ebola hub rounds (`rules/ebola.smk`) and BDBV check pages (`ft_check_page`).

</details>

<details><summary>How the trainer's cores and memory are kept free</summary>

The trainer claims `finetune.cut_workers` plus one cores.
Every other job takes its threads from `side_cores`, the budget less `TRAINER_CORES` for each GPU slot.
Every other job also takes its memory from `side_mem_mb`, the budget less the most any segment under `ROOT` has used (`flowlib.memory.trainer_mb`).
That reserve is made at launch, so a segment never claims more than it (`flowlib.memory.within`).
One that needs more claims the reserve, its launcher waits for its whole need, and jobs beside it wait until it starts.
The Snakemake log says so, and a restart keeps the larger figure.
The dashboard alerts when the GPU has been idle for 30 minutes between segments.
On a shared machine the launcher (`flowlib.launch`) pins every job, simulation batches included, off the trainer's cores, and Snakemake and the dashboard run there too (`--side`).
Snakemake runs at nice 10 and every job it starts but the trainer at nice 19, so the trainer runs ahead of them.
So the next segment starts as soon as the one before is saved, never after other jobs.
The batches every segment still to train reads rank above every job but the trainer and its hand-offs (`flowlib.compute.NEXT_BATCH_PRIORITY`).
While one of them is still to simulate, the other side jobs also take their memory from `other_mem_mb`, the side memory less a batch's for each of `SIM_SLOTS`.
So a batch never waits for side jobs that hold memory for hours.

<details><summary>Training speed on a GPU</summary>

`task workflow:doctor -- --gpu` reports the GPU the trainer gets and what its `auto` settings take there: the precision, the block limit and the series above which a step recomputes its blocks.
On Slurm it asks a GPU node in a two-minute job; elsewhere it reads this machine.
The precision and the recomputation change only speed.
The block limit also changes what is trained on.
`auto` takes more series a block on a card with more memory, so the blocks and the settings hash differ between cards.
Set `BLOCK_LIMIT` in `config/local.env` to compare or resume a run trained on another card.
A trainer refuses to resume a state saved with another batch, learning rate, block limit or precision, and its message names the settings that fix the saved values.
To train such a run from step 0 instead, name it in `FRESH`: `task workflow:train FRESH=<run>[,<run>]`, or `task workflow:<run> FRESH=<run>`.
The submit moves each named run's training (its checkpoints `train/n<N>`, its `train/state`, the order, history, status, memory and views files, its evaluation snapshots, timings, benchmarks and trainer parts) to `train/state-old-<UTC stamp>`, with write permission back on the checkpoints' read-only files, deleting nothing.
Its blocks and batch cache stay.
It does so once, at the submit: the controller is not passed `FRESH`, so its passes and retries resume as usual.
A run whose trainer is queued or running is refused.
The move comes before the submit cleans up the marks a stopped run left on its checkpoints, so those marks are on files no longer there.

Each segment logs its device: the card, its memory, compute capability and bf16 support, the CPU cores it may run on, torch's CPU threads, and the torch and CUDA versions.
Before its first step, a trainer on CUDA runs its costliest steps by the memory model once (the simulation trainer's first chunk, the real-data trainer's passes), logs each peak against the card and the model (`[train] worst-block check: ...`), and stops at once if one does not fit even recomputed (`finetune.worst_block_check`, off with `false`; training is the same either way).
Two settings in `config/local.env` change only how fast the trainer steps, and neither enters the settings hash:

- `TRAIN_EMPTY_CACHE_EVERY`: the steps between returning the GPU memory PyTorch caches but does not use to the driver (0, never, unless set). A step that runs out of memory empties the cache before it runs again.
  Emptying it every step leaves the most room for scoring on the same card, but each step then takes its memory from the driver again.
  Where the trainer has the card to itself, a larger number keeps the memory for the next step.
- `TRAIN_PROFILE_STEPS`: profiles that many steps after the first five of each trainer process.
  It writes the operations that took the most time on the device and on the CPU to `train/profile/n<N>-step<S>-steps.txt`, and a trace that Perfetto opens to `train/profile/n<N>-step<S>-trace.json`, where `n<N>` is the segment and `S` the step the process started at.
  A segment that ends before the profile does writes the steps it recorded.
  The trace names the trainer's host work between steps `bdbv.build`, `bdbv.update`, `bdbv.free_memory`, `bdbv.records` and `bdbv.every_10_steps`.

To compare settings or cards, take a segment's `train_s` over its steps (`train/timings/n<N>.json`) at the same block limit.

</details>

### Real data alone (`rules/realdata.smk`)

A run with `data: real` trains on real data alone, with no simulations: the `realdata` run, whose reported checkpoint `foundation_real` loads (the SI's "Fine-tuning on real data").
It is not `finetune.real_training`, which mixes German blocks into a run's simulations (`real_training_blocks` above).
Its recipe is the synthetic reporting model's, and only the data differ.
Its blocks are each study's forecast tasks laid out as the synthetic reporting model forecasts them (`nowcastfoundation.finetune.realtasks`): the daily releases with each place's lag series, with lags 0 to the study's maximum delay (40 days for Germany, 42 for Ebola), scaled in 10% of blocks by Normal(1, 0.05).
It trains with the series bias in passes over every block, the learning rate falling to zero over them, 20 passes (`max_passes`), so it needs no other run's checkpoint.
With `series_from` a run makes only as many passes as give the series the run it names trained on, and trains after it.
Its prefixes are thousandths of the whole training (1/8, 1/4, 1/2 and all).
It trains to the whole budget and reports the checkpoint with the lowest loss on its validation dates, the last 7 German nowcast dates (`finetune.toml` `[realdata_germany]`, `select_checkpoint`).
Every earlier German date trains, with its target cells on the days the validation targets depend on masked out of the loss.

The real-data blocks are cut at the block limit of the card the trainer uses, for its size: the GPU where they are cut, else `GPU_CARD_MB` in `config/local.env` (set it on a cluster whose block jobs run on CPU nodes), else `finetune.block_limit_no_gpu`. The trainer stops at its start if a block holds more series than its own card fits.
- `realdata_blocks_germany`: the German triangle as available on the last day of the development half (2022-02-09), changes after 80 days left out. Each nowcast date whose truth is at least 40 days old by then (2021-04-20 to 2021-12-03) gives its two German tasks (Germany with its states, Germany with its age groups), as the benchmark builds them (`nowcastgermany.finetune_blocks --realdata`, `<run>/real/germany.pkl`). The window is `[realdata_germany]` in `packages/nowcastfoundation/config/finetune.toml`.
- `realdata_blocks_bdbv`: every public BDBV release up to `[realdata_bdbv]` `release` (2026-11-08), from the hub's tidy data (`hub_data`): each release's Ebola task as the forecasts build it, with the joint block of the country, its provinces and the active zones and a block per province of its zones, with the truth masked after `truth_until` (`bdbvhub.finetune_blocks`, `<run>/real/bdbv.pkl`).
- `realdata_blocks_sierra_leone`: the Sierra Leone Ebola line list of Fang et al. (2016), committed in `data/sierra-leone-ebola/` with its licence and checked against its SHA-256. Its strata are laid out as the simulation grid's systems (chiefdoms within districts, districts by age group, sexes) and cut as the simulated blocks are (`finetune.training_block`), at every day with daily releases and every seventh day with weekly releases, each block's layout drawn at the grid's shares. The last `validation_weeks` weeks of nowcast dates validate with the German validation dates; earlier blocks whose targets reach them are left out (`bdbvhub.sierra_leone_blocks`, `<run>/real/sierra-leone.pkl`). The source and cut are `[realdata_sierra_leone]` in `packages/nowcastfoundation/config/finetune.toml`.
- `train_real`: checkpoint `n<N>` on the GPU, resumed from the state kept with the one before (`finetune-real`, `nowcastfoundation.finetune.realdata`). The blocks of the validation dates, German and Sierra Leone, are not trained on and their loss is the checkpoint's validation loss.
- `finetune_realdata`: every checkpoint of each real run, the reported checkpoint (`select_checkpoint`) and, once selected, that checkpoint staged locally as `checkpoint-<hash>` (`verify_checkpoint`, `publish_checkpoint`); `task workflow:release-checkpoint RUN=realdata` releases it as `checkpoint-realdata`. It has no German development scores, as it trains on that period. Run it with `task workflow:finetune-realdata` on a machine with a GPU and the German and BDBV data (`germany_triangle` and `hub_data` fetch them); the Sierra Leone line list is in the repository.
The paper's German held-out and Ebola backtest rules take the reported checkpoint's staged record as an input and load it through `BDBV_CHRONOS_REAL` (`realdata_run` in `paper/workflow/config.yaml`).
Other users pin its hash, or `checkpoint-realdata`, as `realdata` in `packages/nowcastfoundation/config/finetune.toml`.

The `realdata-finetuned` run, whose reported checkpoint `foundation_finetuned_real` loads, is the same fine-tune from the synthetic reporting model in place of pretrained Chronos-3.
Its adapter starts as the reported checkpoint of the run `start_from` names (`finetuned`).
That run's selection record is an input of `train_real`, so training starts only once the checkpoint is chosen.
The start's settings hash and adapter SHA-256 are in each checkpoint's settings (`init_adapter`), so in its hash, and a run does not resume from another start.
It trains on the block files of the run `blocks_from` names (`realdata`), and every other setting is that run's.
The paper loads it through `BDBV_CHRONOS_FINETUNED_REAL` (`realdata_finetuned_run` in `paper/workflow/config.yaml`), and leaves the model out until its checkpoint is selected.
`task workflow:finetune-realdata RUNS=realdata-finetuned` trains it alone, after `finetuned`.

### 3. Publish (`rules/publish.smk`)

Publishing stages each checkpoint locally.
Nothing is uploaded.

<details><summary>Rules</summary>

- `verify_checkpoint`: the checkpoint's hash recomputes from its commit (`finetune-verify`).
- `publish_checkpoint`: stages the checkpoint under the local root as `checkpoint-slots-<hash>` or `checkpoint-<hash>`, with its `sha256sums.txt`. Its validation losses join it once scored.
- `ft_check_release`: a staged checkpoint's BDBV check page (`<ck>/ft-check.done`).
- `publish_hf`: opt-in. Writes a verified checkpoint's adapter, settings, `sha256sums.txt` and model card to `<ck>/huggingface/`, and uploads it to its size's repository (`[huggingface.<size>] repo` in `finetune.toml`) with the token `HF_TOKEN` or the machine's login. With `huggingface.dry_run` it only writes the folder. A real-data checkpoint is refused.
- `publish`: every saved checkpoint staged.

</details>

### 4. Score (`rules/score.smk`)

Scoring forecasts the German benchmark with each released checkpoint and the references, and writes the score tables.
Each unit caches one file per date and resumes from it.

<details><summary>Rules</summary>

- `release_list`: the repository's releases, over plain HTTPS with no login (`flowlib.releases`), the only rule that reads the network, and the checkpoints staged under the local root.
  `task workflow:score` and each tick run it first, in a run of its own.
  The checkpoints scored are those staged (`checkpoint-<spec>`) and the one the main run's release (`checkpoint-<run>`) holds, from `published_from`, or `score.labels`.
- `score_germany`, `score_release`: the `nowcastgermany.checkpoint` units for each checkpoint and the references, newest first.
- `score_run_germany`: a run's own saved checkpoint `n<N>`, with no release, cached in `<ROOT>/runs/<run>/scores/`.
- `run_scores`: every trained run's checkpoints and report. `score` includes it.
  On a machine that trains, asking for a run's table trains what is missing. On a machine that only scores, it uses the checkpoints already saved.
- `run_table`: a run's checkpoints as rows of German relative scores and validation losses (`<run>/reports/checkpoint-scores.csv`).
- `comparison`: the live and comparison runs' `run_table` in one table (`<ROOT>/runs/comparison.csv`).
- `daily_table`: a run's checkpoints on daily counts and 7-day sums (`<run>/reports/compare-daily.csv`).
- `compare_daily`: the live and comparison runs' `daily_table` in one table (`<ROOT>/runs/compare-daily.csv`).
- `horizon_table`: a run's checkpoints on every German horizon (`<run>/reports/horizon-scores.csv`).
- `coupling_germany`: coupling scores of a checkpoint's German forecasts (`nowcasteval.coupling`), in `<SCORE_CACHE>/coupling/`.
- `score_table`: every checkpoint's rows in `<SCORE_CACHE>/tables/`. Rows from other rules, such as BDBV, stay.
- `land`: opt-in. Commits the tables to `evidence/` and pushes, only from the evidence branch (`score.branch`).

</details>

<details><summary>Where scoring runs and how much it takes</summary>

- On CPUs a German unit's dates are forecast in `score.germany_shards` jobs (`score_germany_shard`, `score_run_germany_shard`; `GERMANY_SHARDS` overrides it), each filling the unit's per-date cache, then the unit itself checks every date is done and stamps itself (`score_germany`, `score_run_germany`).
  On a GPU of its own (`SLURM_SCORING=gpu`, or one machine) every scoring unit runs whole, in one job (`flowlib.compute.whole_units`), and a stopped unit resumes from its per-date cache.
  A German unit there splits its dates over 8 worker processes, a core each, which each prepare their dates on the CPU and ask one model server for their passes, so the card is fed while the others prepare (`GPU_UNIT_WORKERS`, `CUDA_SCORE_WORKERS`).
  The server is one process that holds the model on the card once and runs the workers' passes one call at a time, each call in the passes one process runs, so the forecasts are one process's (`nowcastfoundation.backends.served`).
  The unit asks about 9 GB for the server (one process's measured peak with a margin) and a CPU worker's memory for each worker (`GPU_SERVER_MB`, `WORKER_MB`).
  It samples its card while it runs and writes a row a chunk to `gpu.csv` beside its dates: the card's mean and most utilisation, its most memory in use, and the server's torch memory (`nowcastutils.gpulog`).
  Each row also gives the card's SM and memory clocks, power draw against its enforced limit, top temperature, the share of samples with a clocks-throttle reason set and the reasons seen, its PCIe link generation and width, its PCI bus id and the host, so a slow node shows why.
  A field the card does not give stays empty.
  A synthetic validation shard there splits its outbreaks over 4 worker processes, each a shard of its own, then gathers them into what one process writes (`GPU_SYNTHETIC_WORKERS`, `run_synthetic.py --workers`): one process keeps the card about 10% busy.
  Its workers also ask one model server for their passes.
  Every GPU scoring job also runs under `nowcastutils.gpulog wrap`, which samples its card and adds a row a job to `scores/gpu-jobs.csv`: its wildcards, seconds, and the card's mean and most utilisation and most memory in use, then the same clocks, power, throttling, link, card and host.
  New columns go at the end, and a log written before them gains them, empty, on its next row.
  GPU jobs grow their card memory in segments (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). Each shard splits its dates over worker processes of one thread each (`score.workers`, or `SCORE_WORKERS`). Results are the same however many shards and workers run, up to float rounding.
- Before any German shard forecasts, `germany_nowcasts_shard` fits its dates' nowcasts for the baselinenowcast models (randomwalknowcast's daily and 7-day nowcasts, and the daily port for zones) on the CPU into the score cache's `baselinenowcast` folder, over `score.nowcast_workers` worker processes (`NOWCAST_WORKERS` overrides it). The nowcasts do not depend on a checkpoint, so every unit only reads them. A unit that has to fit one logs a warning.
  The shards rerun when the code the nowcasts' cache keys hash moves (`flowlib.scoring.nowcast_code_key`), not on an edit elsewhere in the forecaster, which would find every nowcast cached.
  A reference's randomwalknowcast needs no GPU either: `score_germany_cpu_shard` forecasts it on the CPU in as many shards (`SCORE_MODELS=cpu`, `nowcastgermany.checkpoint.cpu_models`), and the reference's GPU shard finds its rows done and forecasts Chronos-3 alone.
  The synthetic baselinenowcast reference's nowcasts are fitted the same way, in `score.validation.shards` CPU jobs (`validation_synthetic_nowcasts_shard`, `paper/scripts/prime_synthetic.py`), before its GPU shard forecasts.
  A nowcast that cannot be made is kept as such (`<key>.unavailable`), so no later job fits it again.
- The baselinenowcast models' nowcast to the cut-off does not depend on the checkpoint, so every scoring job keeps it in `<SCORE_CACHE>/baselinenowcast/` (`BASELINENOWCAST_CACHE`, `nowcastfoundation.forecaster.cached_nowcast`), keyed by a digest of its inputs, the code and the numpy and JAX versions, and each task and stream is nowcast once across checkpoints. Deleting the folder only makes them nowcast again.
- Chronos-3's quantiles of each group are kept in `<SCORE_CACHE>/chronos-quantiles/` (`CHRONOS_QUANTILE_CACHE`, `nowcastfoundation.forecaster.cached_quantiles`), one file a group under the quantile code key (`nowcastutils.stages` `chronos-quantiles`, the torch and Chronos versions, the device and its precision) and the weights. A block Chronos-3 sees again, at the same release, horizon and weights, is read instead of predicted: within a forecast's copula fit, across releases, shards, runs and reruns. The forecasts are bit for bit those of predicting it each time. Each code key and checkpoint has its own folder, so an old one can be deleted whole; deleting any of it only makes them predict again.
- German units run on `score.device` (the CPU), leaving GPUs to training and validation-loss evaluation. With `score.device: null` they follow the validation-loss evaluation.
- Other forecasting jobs run on `forecast` in the config (`FORECAST_DEVICE`, `FORECAST_THREADS`). With `forecast.device: cuda` each takes a whole GPU. Only checkpoint scoring shares a trainer's card (`flowlib.gpushare`).
- The `gpu` resource has a slot per CUDA GPU (`GPUS`, else those `nvidia-smi` lists). `workflow/flowlib/gpus.py` gives each job its own GPU.
- Each job asks for the memory its last benchmark used, with a margin (`flowlib.memory`). A job that runs out reruns with twice as much.
- On a shared machine, `workflow/flowlib/launch.py` starts the trainer and forecasting jobs once memory is free, pinned to cores no other job holds. Under Slurm it is left out.

</details>

### 5. Report (`rules/report.smk`)

Reports turn other steps' outputs into pages and tables for people.
Hub reports are not part of `all`.

<details><summary>Rules</summary>

- `round_summaries`: one row per outbreak of a round (`r<N>/summaries/outbreaks.csv`).
- `grid_figures`: each summary's ECDF and the shares of patterns and phases, for the rounds in `rounds`.
- `sim_report`, `sim_report_run`, `sim_reports`: a round's HTML report, one report of every round in `rounds`, and all of them.
- `sim_diseases`: the training rounds' ranges against published values by disease (`report/sim-diseases.csv`, an SI table).
- `delay_reference`: the reporting delays in the German development half, the BDBV hub's releases and the Sierra Leone Ebola line list, onset to sample test by district (`rounds/report/delay-reference.json`). The sim reports and the simulations dashboard compare with it.
- `german_report`: a run's checkpoints against zero-shot and randomwalknowcast on the German development half (`<ROOT>/runs/<run>/reports/german/`).
  Zero-shot is at the run's Chronos-3 size: the reference unit `reference` at base, `reference-<size>` at another size, which its runs' reports and tables read. `reference-<size>` runs randomwalknowcast and the zero-shot models, as `reference` does, so its files hold every model its runs are compared with.
- `hub_rounds`: our submissions and stored models against every hub team, over every hub round (`<ROOT>/hub/hub-rounds.html`, built by `hub_rounds_report`).
  Weeks ahead and past weeks are scored apart, by scale, and never pooled.
  Relative scores are pairwise relative skill, scaled so `seabbs-rwnowcast` is 1.
  Means and coverage are over each model's own cells, and the page says they do not compare models.
  Our last `hub_rounds.rounds` submitted rounds are a view of their own.
  A model has a relative score only where it shares enough cells with `seabbs-rwnowcast` (`MIN_CELLS` in `hub_rounds_report.py`).
  `hub_data` tidies the hub's data, `hub_submissions_table` reads which model went out from the ledger branch, and `hub_comparison` scores the submitted files beside `hub_rounds.models`.
  Those models are the fit store's fits of the current code for each round, marked `(current code)`, with the synthetic reporting model at the size the store holds for past rounds.
  They rerun when `workflow/scripts/hub_watch.sh` sees the hub's data commit move.
- `hub_head`: the hub's data commit (`<ROOT>/hub/head.txt`), read over git with no login or GitHub API read (`flowlib.hubdata`).
- `ft_check`: the BDBV check of `ft_check.checkpoint`, copied to `REVIEW_DIR` as `bdbv-ft-check.html`.
  `ft_check_page` builds one checkpoint's page, and `ft_check_forecast` forecasts every hub release with one model, keyed by code (`flowlib.scoring.ft_check_key`).
  `ft_check_scores` scores each model's forecasts once, in `<ROOT>/hub/ft-check/scores/`, keyed by the scoring code (`flowlib.scoring.ft_check_score_key`), and every checkpoint's page reads them.
  The page gives each model's relative CRPS and log CRPS against `ft_check.reference`, with the forecasts.
- `rt_check`: the Rt check of a stored renewal fit before its `wk R_t` is submitted (`bdbvhub rt-check`).
- `this_round`: this week's candidates' forecasts against the data, the gate's pick and the renewal fits' convergence (`<ROOT>/hub/this-round.html`, built by `this_round_report`).
  `this_round_inputs` downloads the latest Submit run's artefacts and the fit store.
  `foundation` is the forecast the submission picks: the base forecast in the round's checkpoint release, else the small checkpoint's.
  The page names its size and checkpoint, and is rebuilt when a forecast is added to the release.
  Reported counts are hollow points for weeks still filling in, those under `complete_after_weeks` (`packages/nowcastbdbv/config/backtest.toml`) before the release.
  Until the base forecast is there it says so, and labels the small checkpoint's as the fallback.
- `benchmarks`: opt-in. Seconds and peak memory of every forecast and score job, in `<SCORE_CACHE>/` (`flowlib.benchmarks`).

Both hub pages draw the reported counts of the country, provinces and health zones, at the round's release or the latest one.
Hub reports are copied to `REVIEW_DIR` when it is set.
`task workflow:dashboard` serves `hub-rounds.html` and `this-round.html` at `/hub/` (see [Dashboard](#6-dashboard-workflowflowlibdashboard)).
Each page also holds its own data, gzipped, so it draws when opened from disk.
`task workflow:hub-reports` builds both hub reports now, and `task workflow:hub-watch` keeps them current, rebuilding when their inputs move.

### Ebola hub rounds (`rules/ebola.smk`)

`finetune` scores every Ebola hub round as it scores the German development half (`bdbvhub.devunit`).
No round is held out: the paper's prospective rounds, from `ebola.prospective_from` in paper/workflow/config.yaml, are forecast, scored and shown too.

- `ebola_reference`: the reference models (`ebola_dev.models`: randomwalknowcast and zero-shot Chronos-3 on the reporting triangle, complete counts and the baselinenowcast nowcast; the BDBV check's too), forecast once by `ft_check_forecast`, as the dashboard's quantile files in `<SCORE_CACHE>/ebola-hub/reference/`.
  Each release's forecasts are on the hub's weeks -4 to +3 from its round, each week against its first release at least 42 days after it ends.
- `ebola_reference_skill`: their pairwise relative CRPS and log CRPS, scaled to `ebola_dev.reference`, overall and by level (`<SCORE_CACHE>/ebola-skill/reference.csv`).
  Their complete-week scores are kept beside it (`<SCORE_CACHE>/ebola-scores/reference.csv.gz`, `bdbvhub.devskill`), so the references are scored once a size.
- A trained run of another Chronos-3 size gets references of its own at that size, `reference-<size>` (`<SCORE_CACHE>/ebola-hub/reference-<size>/`, `<SCORE_CACHE>/ebola-skill/reference-<size>.csv`, `<SCORE_CACHE>/ebola-scores/reference-<size>.csv.gz`), its zero-shot models' forecasts in `<model>-<size>@<code key>`; randomwalknowcast's are shared.
  Its checkpoints' skill and BDBV check pages are against them.
- `ebola_run_forecast`: a run's saved checkpoint n<N> on every development release, from its own segment folder in the layout it trained on, on the CPU (`<run>/scores/ebola-forecasts/n<N>/`).
  It keeps only the hub's places and weeks (`--hub-only`), all its unit and skill read.
- Each forecast, the references' and each checkpoint's, runs as `ebola_dev.shards` jobs by release (`ft_check_forecast_shard`, `ebola_run_forecast_shard`), each forecasting its share of the releases into the folder's `releases/`; the forecast itself then reuses them and writes `blocks.csv`.
  The release folders are the folder's only copy of its forecasts (`bdbvhub.ftcheck.read` stacks them).
- `ebola_run_unit`: its quantile files for the dashboard (`<run>/scores/ebola-hub/n<N>/`).
- `ebola_run_skill`: its pairwise relative skill with the reference models on the forecasts they share (`<run>/scores/ebola-skill/n<N>.csv`), shown in the dashboard's tables.
  It scores only the checkpoint's forecasts and stacks their scores with the references' kept scores at its run's size, which gives the table scoring them all together gives.

</details>

### 6. Dashboard (`workflow/flowlib/dashboard/`)

The dashboard shows a fine-tuning run's losses, scores and nowcasts, and the simulations.
It is not a Snakemake job, so it never holds the workflow's lock.

- **With a run.** `dashboard.serve: true` (the default) writes both dashboards as files when a run starts on a machine whose `TARGETS` include `finetune`, `simulate` or `push`, on every backend alike. It writes `<DASHBOARD_ROOT>/reports/dashboard-snapshot/` every 5 minutes at the lowest priority, swapping each in whole, and stops when the coordinator stops.
- **Served.** `task workflow:dashboard` serves that folder on `DASHBOARD_HOST:DASHBOARD_PORT`. Where `CLUSTER` names another host, it copies the folder from there to `output/dashboard-snapshot/` every 5 minutes. `ROOT=<folder>` shows the run in that folder on the host, copied to a folder of its own, and until that run has written a dashboard the page says so. Where the run is on this machine, it serves the folder under `DASHBOARD_ROOT`, and writes it every 5 minutes while no run does. `RUN=<run>` writes that run's own snapshot, `dashboard-snapshot-<run>/`, and serves it.
- **Updates.** An open page asks every minute for what a newer snapshot changed and updates in place, keeping selections and open sections. Runs that start later join the selector.
- **Hub reports.** `task workflow:dashboard` also serves this machine's two hub reports, `this-round.html` and `hub-rounds.html` in `<ROOT>/hub/`, at `/hub/` (`flowlib.dashboard.site`). It serves those pages and their data folders and nothing else there. It needs no fine-tuning run, and a refresh shows the newest build.
- **Once.** `task workflow:dashboard-write` writes the snapshot once where the run lives (`RUN=` for one run).
- **One file.** The rule `dashboard` renders the fine-tuning page as one file, `<ROOT>/reports/dashboard.html`, for a finished run or the record.

```sh
task workflow:dashboard RUN=finetuned
```

It shows the runs under `DASHBOARD_ROOT` (default `ROOT`), most recently active first.
Every run whose trainer runs shows its current status, checkpoint table, attention bias and LoRA update.
Its status block also shows how far it is into the chunk it trains, as the trainer's status counts a chunk only once it is trained: the blocks consumed.txt lists of those the log plans for the chunk, else its steps of those planned, else its steps against the last finished chunk's, marked an estimate.
The next checkpoint's ETA counts that share of the chunk.
With several training at once, the top bar has a tab for each and one for all.
The loss panels draw every training run alike, each with its checkpoint marks and zoom: "all runs" overlays them, and a run's tab shows that run.
`--run NAME` shows only the named runs, and `--ref` adds references.
A single simulation's detail on the simulations page needs the live server (`workflow/scripts/dashboard.py` with no `--snapshot`).
Each build of a run's snapshot runs in a process of its own, logged in `<ROOT>/dashboard/serve.log` and ended after 2 hours (`--timeout`).
A failed build keeps the last snapshot and marks it stale in its `build.json`.

`task workflow:dashboard-publish` puts a public copy on the site, under [dashboard/](https://samabbott.co.uk/bdbv-hub-modelling/dashboard/).
It writes the copy where the run lives (`LOCAL=1`: here) with `dashboard.py --public`, copies it to `output/dashboard-public/`, checks it and uploads it to the `dashboard` release.
The copy has no workflow or activity sections, its status leaves out log text and the trainer's details, and one simulation's detail stays on the live dashboard.
To stay light it has each run's four newest scored checkpoints, every second German nowcast date and the rounds' simulations (`dashboard.publish` in `config.yaml`).
The check (`flowlib.dashboard.publish`) fails on a machine's path, an email address, a token, a workflow log, a scheduler command or job ID, this machine's or the HPC's user and host names, a live-only section, a German nowcast date in the held-out half or the grid's test round.
The Site workflow checks each copy again and leaves out one that fails.
`DASHBOARD_NAME=<name>` in the `config/local.env` you publish from gives your copy its own page, `dashboard/<name>/`, so people training on different clusters each have one.
Publishing needs `gh` signed in to an account that can write to the repository.
The upload starts the Dashboards workflow, which puts it on the site in a few minutes.
`EVERY=60` publishes a new copy every 60 minutes until the run ends, then one last time.
Leave it going in a terminal or tmux on a machine that stays awake; nothing on the cluster depends on it.
`task workflow:all` does the same while it waits, with `DASHBOARD_EVERY=60` in `config/local.env`.
With only named copies, `dashboard/` is a page that links them.
`DRY_RUN=1` checks and packs the copy without uploading it.

<details><summary>What the pages show and where their settings live</summary>

The fine-tuning page has sections for status, workflow, overview, loss, attention bias, LoRA update, performance on real data, nowcasts, recent activity and tables.
The overview (`flowlib.dashboard.overview`) is one bar chart of each model's skill relative to a baseline, which is 1, on a log axis.
The baseline is the random walk nowcast or zero-shot on the baselinenowcast nowcast.
A switch shows each level's mean scores instead, the WIS split into its parts, and another scores the nowcasts, the forecasts or both.
Its runs and references are those on in the selector at the top of the page, and it can show each run's latest, last few or every checkpoint.
Its top row has the synthetic validation set and the means, each the geometric mean of the relative scores with equal weights: Germany, Ebola, and overall those two with the synthetic validation set.
Its bottom row has Germany national, by age and by state, each on the daily counts and on the 7-day sums, and Ebola national and by province.
The Germany mean, and so the overall mean, is over the 7-day sums alone.
Its scores are on the log scale or absolute, by a switch above the chart.
Germany's values are the relative WIS from each run's table (`<run>/reports/checkpoint-scores.csv`) and the scoring cache's (`<SCORE_CACHE>/tables/checkpoint-scores.csv`).
Ebola's are the pairwise relative CRPS from the skill tables (`<SCORE_CACHE>/ebola-skill/reference*.csv`, `<run>/scores/ebola-skill/n<N>.csv`).
The synthetic validation set's are the relative WIS over every horizon and level from each run's validation table (`<run>/reports/validation-scores.csv`), or from the shards finished so far.
Those tables hold the 7-day sums.
The daily counts, and the 7-day sums until a run's own table is written, are scored from the units finished so far (`flowlib.dashboard.partial.german`).
Ebola's health zones are not scored.
"Show runs" has a button for each set of runs in `dashboard.run_presets`; every run and reference has its own in the fold beside them, closed until opened.
The runs follow the page's selector, each at the checkpoints picked with the buttons above the chart, its latest scored one by default.
The references and the runs' variant models have their own buttons there.
The attention bias and LoRA update panels draw each layer of every selected run at once, each run in its own line style; a tab above each section hides one run's layers, leaving its mean as one muted line.
The LoRA update panels cover time attention, group attention, the output layer and, for a run with `lora_feed_forward`, the feed-forward layers.
The Workflow section shows the newest Snakemake run of the checkout, from its log in `.snakemake/log/` (`flowlib.dashboard.progress`).
One line gives its steps done of the total, its jobs running, queued and failed, and when the log was last written.
Below it are the rules with jobs failed or running.
Each rule's jobs done, running, queued and failed against the jobs it planned are in a fold, closed at first.
The fold keeps its state across reloads and updates (`page/keep.js`).
It reads the same log on one machine, an ssh pool and Slurm, and it is in the snapshot every run writes.
Every chart has an info marker (`page/explain.json`).
The loss section also shows each checkpoint's and base Chronos-3's forecasts of a fixed sample of validation blocks (rules `validation_forecasts` and `validation_forecasts_base`, `flowlib.dashboard.validation`).

A checkpoint's scores are made in shard jobs, then joined.
Until the join, the page shows what the finished shards have written, marked partial with the shards done (`flowlib.dashboard.partial`).
The German and Ebola nowcast panels read each date or release as it is written, and their means are over the dates every model shown has.
Each file's digest is kept in `<DASHBOARD_ROOT>/dashboard/nowcasts/`, so a build reads only new or changed files, and a build holds one file and one location at a time (`flowlib.dashboard.nowcasts.Spill`).
A partial validation loss is over the finished shards' blocks, relative to step 0 on the same blocks.
A partial validation WIS is over the finished shards' outbreaks, relative to zero-shot of the run's own Chronos-3 size on the same outbreaks.
Every size forecasts the same outbreaks, so the run's zero-shot is found by its key (`flowlib.runs.zero_shot_key`, as the workflow names its folder).
A zero-shot reference of another size (`reference-<size>` in the nowcast caches) is a series of its own.
Zero-shot always names its Chronos-3 size (`tiny`, `mini`, `base`), in the nowcast panels, the selector, the validation card and the validation WIS table, as in `Zero-shot tiny (complete data)` and `vs zero-shot (tiny)`.
The score panels and the validation WIS table show scores as absolute by default, or relative to own zero-shot: each model's scores divided by zero-shot of its own size on the same rows.
The Ebola skill table lists a checkpoint still forecasting with its shards and releases done, its skill blank until it is scored.

The simulations page (`/sims/`, `flowlib.dashboard.sims`) reads each round's `rounds/r<N>/sims/` and each run's `runs/<run>/sims/`.
It summarises each simulation from its first observation draw, with its grid settings, size, delays and weekly counts.
A batch is summarised once and cached in `<DASHBOARD_ROOT>/dashboard/sims/`.
The index refreshes every `dashboard.refresh_every` seconds.
Its delay section compares the simulations with the German, BDBV and Sierra Leone delays from `delay_reference`.
Clicking a level, bin or row filters the page, and a deep dive shows one simulation in detail.

Settings:

- `workflow/config.yaml` `dashboard`: references, score studies, level order, datasets, what is held out and the notes filter.
- `workflow/config.yaml` `runs`: the runs shown. The first is live.
- `config/local.env`: `ROOT`, `SCORE_CACHE`, `MAILBOX`, `DASHBOARD_HOST`, `DASHBOARD_PORT` and `DASHBOARD_ROOT`.

</details>

### 7. Paper (`rules/paper.smk`, `paper/workflow/Snakefile`)

The paper's rules are a module of this workflow (`use rule * from paper_workflow`), run from the repository root.
Outputs are in `paper/results/<mode>/`.

| Mode | Runs |
|---|---|
| `development` | the development seeds and the German first half |
| `paper` | the held-out seeds and both German halves |
| `render` | renders `paper/main.qmd` and `paper/si.qmd` from the run `publish_paper` last copied to `paper/build/` |

<details><summary>Rules</summary>

- Data: `germany_fetch`, `germany_triangle`, `germany_dev_stats`, `ebola_hub`, `ebola_data`, `data`, `synthetic_forecasts_development` and `synthetic_forecasts_paper`.
- German development table: `germany_development` stacks the reference unit and the final run's reported checkpoint unit, so the German development half is forecast once.
- Benchmarks: `germany_heldout` (paper mode only), `ebola_backtest` and `ebola_backtest_draws`.
- Ablations: each ablation run's reported checkpoint, once selected, forecast as the synthetic reporting model and scored relative to it (`<study>-ablations` SI tables).
  Development data: `germany_ablation_development` stacks its German unit, and `ebola_ablation_development` backtests the Ebola rounds before `ebola.prospective_from`.
  Test data, paper mode only: `synthetic_ablation` (the test round), `germany_ablation` (the German test period) and `ebola_ablation` (every Ebola round).
- Round releases: `round_releases` reads the models each round did not submit from that round's release (`round-<reference date>`).
- Forecasts and scores: `forecasts`, `table`, `truth`, `scores`, `crps_scores` (fair CRPS of samples, Ebola only), `joint_scores` and `real_finetune`.
- Evidence read from git: `evidence_checkpoint_scores`, gathered by `evidence`.
- Outputs: `figures_synthetic`, `figures_germany`, `figures_ebola`, `score_tables_synthetic`, `score_tables_germany`, `score_tables_ebola`, `sim_examples`, `sim_summary`, `sim_realism`, `grid_tables`, `summary` and `publish_paper`.
- Paper-mode outputs: `pairing_ebola` (pairing on the Ebola backtest), `coupling_ebola` (Chronos-3's Ebola trajectories under each coupling) and `renewal_variants` (the renewal variants on the Ebola rounds).
- Comparison with Mantis 2: `mantis_weights` fetches its weights and Chronos-2's, `mantis_forecasts` scores each model on each study, a job each (a GPU job with `FORECAST_DEVICE=cuda`), and `mantis_comparison` writes the SI table.
  A development run reads development data only, a paper run the test data.
- Progress figures: `progress_finetuned`, `progress_nobiases`, `progress_realdata` and `progress_realdata-finetuned`, one per paper run.
- Stored inputs: `stage_paper_synthetic`, `stage_paper_finetune`, `stage_paper_simulations`, `stage_paper_germany` and `stage_paper_ebola`, gathered by the opt-in target `paper_inputs`. `task workflow:release-paper-inputs` uploads them.

</details>

## A fine-tuning run

A fine-tuning run is one coordinator run of the `finetune` target on a machine with a GPU.
Each tick simulates the batches the next segment needs, trains it, stages the checkpoint and updates its German scores, references, German report and BDBV check page.

Every run on a machine shares one `ROOT`.
Each output's code and settings keys decide what reruns, so a new run or a new version of the code reuses the simulations and scores whose keys are unchanged.
To keep an older run's outputs, move them out of `ROOT` by hand.

Write a local config outside the checkout:

```sh
ROOT=$HOME/bdbv-rounds
SCHEDULE_TARGETS=finetune
PUBLISH=1
SIMS_FROM=local
DEVICE=cuda
FORECAST_DEVICE=cpu
HEADROOM_CORES=<cores kept free>
HEADROOM_GB=<GB kept free>
SIM_SLOTS=<batches at once>
```

Check the plan, then start the coordinator from a checkout at the commit to run:

```sh
LOCAL_CONFIG=<config folder>/local.env python3 workflow/scripts/tick.py --dry-run
LOCAL_CONFIG=<config folder>/local.env nohup task workflow:run > <config folder>/coordinator.log 2>&1 &
```

Stop it with `touch output/coordinator.stop`, which ends it after the running tick.
The monitor shows the run's dashboard at `/finetune/`.

### Moving a live run to newer code

`task workflow:update-run`, run from the run's worktree with its `LOCAL_CONFIG`, checks a newer head against the live run:

```sh
LOCAL_CONFIG=<run folder>/local.env task workflow:update-run
LOCAL_CONFIG=<run folder>/local.env nohup task workflow:update-run -- --switch > <run folder>/update-run.log 2>&1 &
```

- The candidate head is `UPDATE_BASE` (`origin/main`) with the local-only `UPDATE_COMMITS` cherry-picked on top, in the worktree `<worktree>-update`.
- Both heads are dry-run (`tick.py --dry-run`) against the run's `ROOT`. The counts by rule and the jobs only one head plans are printed, and the logs go to `output/update-run/`.
- It refuses if the candidate plans a finished `train_segment` or `train_real` again, or plans an outward job.
- It also refuses if the segment part way through would not resume from the trainer's own state (the candidate's `prepare_segment.py --check`), or if the code a saved checkpoint hashes (`code_sha256`) differs.
- Changes to the trainer's locked packages (torch, peft, transformers) are printed but not refused.
- Scoring, evaluation and reference reruns are allowed. They are listed in the difference.

With `-- --switch` it then moves the run:

1. It touches `output/coordinator.stop` and sends Snakemake SIGTERM, so Snakemake starts no new job and lets the running ones finish.
2. It waits until no trainer runs and no saved checkpoint keeps an incomplete marker, so Snakemake has recorded every checkpoint done.
   If Snakemake and the coordinator have both exited before that, it checks once more and then exits 1 with the reason.
3. It waits for the coordinator to exit. With `--interrupt-side-jobs` it sends SIGINT to Snakemake instead of waiting for the jobs still running beside training. Use that only where they resume or are cheap to rerun.
4. It keeps the old head as the branch `update-run-before-<time>`, resets the worktree to the candidate and runs `UPDATE_START`. By default that is `task workflow:run` under nohup.

A running trainer is never stopped, and nothing is deleted.
Each step is appended to `UPDATE_NOTES` if set.

### Testing a branch or variant

Every target, `task workflow:tick` and `task workflow:run` take the same options (`flowlib.variants`):

- `VARIANT=<name>` applies `workflow/variants/<name>.yaml`, a committed overlay of `workflow/config.yaml` holding only the keys it changes. Its runs are named `<name>-<run>` (`<ROOT>/runs/<name>-<run>/`), and each records its variant, commit and overlay in `variant.json`. Everything else under `ROOT` (rounds, blocks, scores) is shared, and the code keys decide what reruns.
- `RUNS="<run> ..."` trains only those runs of `train_runs`, named as `workflow/config.yaml` names them.
- `TARGET="<target> ..."` (for `tick` and `run`) runs those scheduled targets in place of `SCHEDULE_TARGETS`: `simulate`, `push`, `finetune`, `score`, `land`, `publish` (`flowlib.schedule.TARGETS`). The other tasks are each a target already: `task workflow:simulate`, `finetune`, `finetune-realdata`, `score`, `paper` and the rest in [Tasks](#tasks); a single output file or rule after `--` builds only that part, for example `task workflow:finetune -- <ROOT>/runs/finetuned/train/n100/settings.json`.

For example, a half learning rate on one run, against the repository's:

```sh
task workflow:finetune VARIANT=half-lr RUNS=finetuned
```

A run can also change what the fine-tune trains, with these `finetune` settings:

- `lora_rank` and `lora_alpha` set the size of the LoRA adapter (8 and 16).
- `lora_feed_forward` puts LoRA on the encoder's feed-forward layers too (`true`).
- `train_all: true` trains every weight the loss reaches, with no LoRA. Give it a lower `learning_rate`, `lora_feed_forward: false`, and leave the rank and alpha as they are.

`VARIANT=update-size` compares them on Chronos-3 tiny.

`delay_lr` adds the delay layer, which tells the model each lag row's delay, and is its learning rate (`null`: no layer).
`VARIANT=delay-layer` trains it in base on simulations.

On a cluster, the same options go to `task workflow:<run>` and `task workflow:train`, with `REF=<branch or commit>` to run a pushed ref and `ROOT=<folder there>` to run in another folder ([a run in a new folder](https://samabbott.co.uk/bdbv-hub-modelling/foundation/slurm/#a-run-in-a-new-folder)):

```sh
task workflow:finetuned REF=my-branch VARIANT=half-lr
task workflow:status            # the jobs running, each run's newest checkpoint, step and speed, and the scores in
task workflow:stop VARIANT=half-lr
```

A `REF` runs in a worktree of its own beside the cluster's checkout (`<checkout>-<commit>`), so refs do not move each other's code.
One controller runs per `ROOT` at a time: two Snakemake runs from different checkouts each lock only their own, so on one `ROOT` they could write the same shared file at once. A submit queues `CONTROLLERS` of them (2), and each carries the run on once the one before it ends with work left. A second submit is refused while the first's controller is queued or running, and changes nothing; give a ref its own `ROOT` to run it alongside.

## Scheduled runs

Each machine runs its targets in one long-lived coordinator run (`task workflow:run`), one tick after another.
Before its steps, each tick checks Snakemake's incomplete markers on files that exist (`flowlib.markers`).
A simulation batch whose files read in full and agree, and a checkpoint saved with its `state/state.json`, have their metadata cleaned up.
Any other marked file stops the coordinator and posts a notification line (`NOTIFY`).
Snakemake reruns only what changed.

| Machine | `SCHEDULE_TARGETS` | Each tick |
|---|---|---|
| scoring (CPU) | `score land` | scores new checkpoint releases and pushes the table to the evidence branch if it changed |
| training (GPU) | `finetune publish` | trains the next segment once its batches are there and stages each new checkpoint |
| simulating | `simulate` | simulates the configured rounds |

A tick may run `simulate`, `push`, `finetune`, `score`, `land` and `publish`.

<details><summary>How a tick runs</summary>

- A tick (`task workflow:tick`, `workflow/scripts/tick.py`) runs the pool targets (`simulate`, `push`, `finetune`, `score`) as one Snakemake run at nice 19 on the machine's budget.
- Before it, the release and batch lists are refreshed in a run of their own. A failed refresh keeps the last lists.
- The outward targets (`land`, `publish`) follow in their configured order. A failed pool run skips `land`.
- Priorities, highest first (`workflow/flowlib/compute.py`): the trainer, quick hand-offs, checkpoint scoring and evaluation (newest first), the references (zero-shot comparisons), then simulation batches.
  Under `SLURM_TRAINER=run` a run's checkpoints and scoring are asked for in its turn, as its trainer is, and a Chronos-3 size's zero-shots (validation, German, Ebola and BDBV check) in the turn of its first run (`Training.turn_runs`, `held_sizes`).
  A run's German report waits for its references' sizes too: a smaller size's reads base's randomwalknowcast rows.
- Work that appears during a run waits for the next tick.
- Snakemake locks the worktree it runs in, so each machine has one driver worktree.
- A tick is skipped while another runs (a lock in `output/`) or when less than `MIN_FREE_GB` of memory or `MIN_DISK_GB` of disk is free. Its log is `output/workflow-tick.log`.
- The coordinator (`workflow/scripts/coordinate.py`) waits `COORDINATE_PAUSE` seconds (60) between ticks, or `COORDINATE_BACKOFF` (600) after a failed one.
- Start it once, under nohup or a service manager. Stop it with `touch output/coordinator.stop` or by its pid.

</details>

On CI, the Site workflow (`.github/workflows/pages.yml`) rebuilds the site and paper every 6 hours and whenever `evidence/` changes on main.

## Where the run lives

The tasks that start and watch a run act where it lives, on any backend.
`CLUSTER=<ssh host>:<checkout>` in `config/local.env` names another host, a Slurm cluster's login node or any machine running the workflow.
Empty, the run is on this machine.
Each task reads that checkout's own `config/local.env`, so its `ROOT` and `COMPUTE` decide what it does.

| Task | With `COMPUTE=slurm` there | With `single` or `ssh` there |
|---|---|---|
| `task workflow:setup` | On another host, its checkout to this pushed commit first. Then `uv sync`, the data and Chronos-3, the doctor. | The same. |
| `task workflow:train`, `task workflow:<run>` | On another host, its checkout to this pushed commit, then the controller of `TARGET` submitted as a Slurm job. On the login node, the submit. | On another host, its checkout to this pushed commit, then its coordinator (`task workflow:run TARGET=`) started detached. Here, `TARGET`'s task. |
| `task workflow:status` | The controllers and jobs by what they do, each run's checkpoint, step and speed, the steps done, waiting and failed, and which scores are in. | Each run's checkpoint, step and speed, and which scores are in. |
| `task workflow:logs` | The newest controller log and the run's newest trainer log. | The same: the coordinator's log is its controller log. |
| `task workflow:stop` | The controller and its scoring jobs; sims and trainers finish. | The coordinator, after its running tick. |
| `task workflow:results`, `task workflow:release-checkpoint` | From another host, the run brought home first. | The same. |
| `task workflow:dashboard`, `task workflow:dashboard-write` | The snapshot, copied from another host or served here. | The same. |
| `task workflow:clean` | What can be remade under its `ROOT`. | The same. |

`LOCAL=1` acts on this machine's run whatever `CLUSTER` says.

## From training to the paper

`task workflow:all` does every step from training to the development paper.
It looks at how the run stands where it lives, and does what is left.

| The run | What it does |
|---|---|
| not started | Starts it, as `task workflow:train` does. |
| queued or running | Serves the dashboard and waits. It asks the host how the run stands every 5 minutes, over one ssh connection. |
| finished | Brings the results home (`task workflow:results`) and builds the development paper (`task workflow:paper`). |
| failed or stopped | Says so and where to look, and starts nothing. `RESTART=1` starts it again. |
| trained, but its paper stage failed, stopped or has not run | Says so, and gives the command that runs that stage alone. It copies and builds nothing here. |

- One call goes through all of them.
  Interrupt it, close the laptop or lose the connection, and the run on the host goes on.
  Call it again to pick up from there.
- On a host it starts [the paper stage](#the-paper-stage) after training, and waits for it too.
  With `RUNS` or `VARIANT`, or where the run trains here, there is no such stage, and this machine makes the paper's results.
- It never submits beside a live run of the same `ROOT`, even when two calls are made at once.
- `RUNS`, `REF`, `ROOT`, `VARIANT`, `SHARE` and `PARALLEL_RUNS` are as for `train`.
  A finished run of other `RUNS` or another `VARIANT` counts as not started.
  A finished run at another commit counts as finished: it names the commit, and `RESTART=1` trains what the new code asks for.
- `ROOT=<folder>` is the run's folder where it lives.
  From a host its results come home to a folder of their own, beside this machine's `ROOT` (`<ROOT>-<folder's name>-<key>`), and the paper is built from it.
  So a run never meets one of the same name kept here, and what the paper made from that one stays too.
  Only the rendered paper is shared: `paper/build/`, `paper/main.*`, `paper/si.*` and `docs/paper/` hold the last paper built.
  `task paper` then builds this machine's own again.
  Give it again on each call: without it the command looks at the `ROOT` that host's `config/local.env` sets.
- `FRESH` moves training aside, so give it to `task workflow:train` first.
- It reads no held-out data.
- It uploads nothing unless `DASHBOARD_EVERY=<minutes>` is set in `config/local.env`.
  Then it [publishes the dashboard](#6-dashboard-workflowflowlibdashboard) every so many minutes while it waits, and once when the run finishes.
  `AUTO_RELEASE` is off for the runs it starts, whatever the host's `config/local.env` says.
- With `CLUSTER` empty the run trains here, in the terminal, and stops with it.
  Calling it again resumes it.
  It needs `finetune` in `TARGETS`, and does not run on a cluster's login node, where the paper is not built.
- The paper built after a run on a host, or of some `RUNS` alone, trains nothing: `finetune` is left out of its `TARGETS`.

<details><summary>How it knows a run finished</summary>

- The controller records how it stands in `<ROOT>/logs/controller-state.json` (`flowlib.controllerstate`).
  It is `finished` only when a pass succeeded and a dry run after it plans nothing.
- A controller that is killed, cancelled or out of time records no end.
  Its record says `running` with no such job or process, which is a stopped run.
- A run whose controller left no record is judged by Slurm (`sacct`).
  Where that says nothing, the command says an earlier run left no record, and starts nothing without `RESTART=1`.
- When Slurm or the host does not answer, the state is not known.
  The first look then ends the command, and later ones are tried again.
- On a host without Slurm it starts the controller, which ends with the run.
  A coordinator (`task workflow:run`) has no end, so it is never waited for: the command says to stop it once its runs are done.

</details>

### The paper stage

On Slurm, `task workflow:train` runs two targets in turn: `finetune`, then `paper-development` (`flowlib.paperstage`).
The second starts once every run is trained and scored, and makes the development paper's results and stored inputs.
Rendering stays on the laptop (`task workflow:render`).

- With `RUNS`, `VARIANT` or `TARGET=finetune` there is no paper stage.
- `TARGET=paper-development` runs it alone, as after a failure.
  The record keeps that training finished.
- A failure in it leaves training and scores finished.
  `task workflow:status` names the stage that failed and those finished.
- It does not start if its plan has any job of training or scoring.
- It reads no held-out data and uploads nothing.
- Its jobs have no internet, so its data is fetched before the submit.
  The login node fetches the hospital data, the hub and the weights of the models compared with (`task workflow:fetch-paper`).
  The laptop fetches the hub rounds' releases, which need `gh`, and sends them.
  A failed fetch warns, and only the paper stage waits for it.
- It writes in the run's checkout: `paper/results/`, `paper/build/`, `results/germany/`, `results/forecasts.csv.gz`, `output/paper/synthetic-dev.csv.gz` and `output/endpoints/paper-*/`.
  `task workflow:results` copies them to the same places on the laptop, never over a newer file.
  With `ROOT=` they go into that ROOT's own folder.

## Run on a Slurm cluster

With `COMPUTE=slurm`, every job runs as a Slurm job through `snakemake-executor-plugin-slurm` (in the `paper` group), driven from a laptop.
The set-up, each run's commands, the settings and troubleshooting are on the docs site: [Run on a Slurm cluster](https://samabbott.co.uk/bdbv-hub-modelling/foundation/slurm/) (`docs/foundation/slurm.md`).

`task workflow:dashboard` serves the run's dashboards, copied every 5 minutes; its Workflow section shows the run's steps done and each rule's jobs done, running, queued and failed.

After a run on another host, `task workflow:results` brings it home; the paper and releases then build from it.
It copies what the run keeps into this machine's own ROOT, as the host lays it out, with the staged copies of its checkpoints in `output/endpoints/`, so the paper, dashboard and `task workflow:release-checkpoint` read it as a run here.
That includes the rounds' simulations (`rounds/r<N>/sims/`: counts, settings and latent paths, about 75 MB a round), which the round summaries, the simulation figures and the validation forecasts' inputs read; the test round's never come home.
Trainer state, blocks and caches stay behind (`hpc.LEFT`).
The code keys' files and the runs' links to their batches come over last with the host's times, even where this machine made its own first (`hpc.rsync_stamps`): one dated here would make the host's outputs from it run again.
Files keep the host's times, so `task paper` rebuilds the development target here without simulating, training or scoring again.
Committed data a rule reads (the Sierra Leone line list, `paper/data/reference-values.csv`) is keyed by its content (`data_key`), so a checkout's newer copy reruns nothing made from it on the host, and other content reruns it.
A checkpoint's units and validation forecasts, made whole on the HPC's GPUs in one shard, stay done on the laptop, which shards them 8 ways.
While runs still train, the paper reads the checkpoints they have saved and leaves pending what waits on others: a run's validation scores wait on its first checkpoint and the block combinations on their run's final one.
A machine with `finetune` in `TARGETS` (the default) asks for every checkpoint within reach and trains them, so on a laptop set `TARGETS=score` in `config/local.env`, or run `TARGETS=score task paper`.
There the paper scores nothing either (`PaperFlow.reads_only`): a German unit, a run's German tables and its validation scores are read once the host has made them, and are pending until then.
Until the reference unit is made, the German study runs on dummy data, as its randomwalknowcast is the German baseline.
A run on one machine holds its jobs to the machine's memory budget when the command line gives none (`flowlib.machine.pool_mem_mb`), so German scoring shards that each want most of it run one at a time.
It never overwrites a newer file here but a key's or a link, deletes nothing, and it stops, naming the run, where a run here has checkpoints of other settings than the host's.
With `ROOT=<folder>` it goes into a folder of that ROOT's own instead (see [From training to the paper](#from-training-to-the-paper)), and nothing kept here is touched.
`RUN=<run>` brings one run home; `task workflow:release-checkpoint` does so for its run before it releases.
A saved checkpoint is final (`Training.segment_inputs`), so the laptop's workflow does not retrain it for want of the simulations left behind.

- The profile is `workflow/profiles/slurm/config.yaml` (threads, runtimes, groups); each rule's memory is its measured peak with a margin (`flowlib.memory.CLUSTER_PEAK_MB`), or its last peak on the cluster if larger.
- Each run trains in one GPU job (`train_run`, `flowlib.trainrun`), and each checkpoint is the output of a wait on the controller (`await_segment`), so its scoring is submitted as it lands.
  Every checkpoint's wait runs at once: the controller's local rules run in a pool sized by `--cores` (`flowlib.compute.LOCAL_JOBS`), and each wait holds one of `--jobs`' places while it waits.
  The trainer's job waits on its first segment's batches alone and streams the later ones as they land.
  A wait starts once its segment's batches exist and gives up after 15 minutes with no run's trainer queued or running (`trainrun.GRACE_S`).
- `SLURM_SCORING=gpu`, the default, scores each checkpoint in one GPU job that runs its units whole in turn, and every zero-shot unit of one Chronos-3 size (the run's zero-shot validation loss, the synthetic references, the German reference and the zero-shot check and Ebola forecasts) in one GPU job, so a size waits for a GPU and loads its model once (`flowlib.compute.score_group`). A run's zero-shot validation forecasts, which only the dashboard reads, are a GPU job of their own, so their failure fails no score. The baselines (randomwalknowcast's check forecasts) run on CPUs.
  So does every GPU unit's CPU-only part, first, as a CPU job of its own (`flowlib.compute.CPU_PARTS`): the German nowcasts, the German reference's randomwalknowcast and the synthetic baselinenowcast reference's nowcasts. A group job starts once they are done and only loads them.
  Snakemake ranks a group job by its highest member, so every unit of a size's zero-shot job, step 0's included, takes the references' priority (`Scoring.base_priority`): it is picked before any checkpoint's job when the scoring GPU frees, as every relative score needs it. `gpu-shards` makes each shard a GPU job of its own, and `cpu` scores on the CPU nodes, 4 shards a job.
  A retry of a failed checkpoint job puts back the shards that had finished and runs only the rest (`flowlib.claims.kept`).
  By default (`HPC_SHARE=large`) the trainer takes one GPU and these jobs run in turn on the second (`SLURM_SCORE_GPUS`, `flowlib.compute.slurm_gpus`); `HPC_SHARE=normal` takes one GPU.
- `PARALLEL_RUNS=<n>` queues up to n runs' trainers at once, a GPU each on any listed GPU partition, beside the scoring's GPU (`flowlib.compute.parallel_runs`).
- Simulation batches go 10 consecutive to a job on 5 cores, 5 at a time, each checked and linked into the runs as it lands (`simulate_chunk`). At most `SLURM_SIM_CORES` cores at once (40 by default, so 8 jobs), held by the `sim_slots` resource. A chunk with some batches already in runs its missing ones the same way in one job, on a core each up to 5 (`simulate_part_<stem>`), and never remakes a finished batch. A chunk missing one batch runs it alone (`simulate_batch`).
  A Slurm group job runs its jobs one at a time, so batches are never grouped.
- The doctor (`task workflow:doctor`, `-- --plan finetune` for the run's footprint) checks the site's partitions and limits before a run.

## Score on a laptop

The training host scores its checkpoints on its own CPU, which can be slow: a validation-loss shard takes about 3 hours on archie and about 10 minutes on an M4 Max.
`task workflow:score-here` runs on a laptop the scoring shards a host still needs and puts their outputs into the host's `ROOT`, so the host's Snakemake and the dashboard treat them as done.
It covers the validation loss (`WHAT=loss`: step 0 and each checkpoint), the German units, the Ebola rounds and the synthetic validation of one run's saved checkpoints.
The host's running jobs are left alone.

Once, in the laptop's `config/local.env`, name the host (an ssh host and its checkout, relative to its home or absolute):

```sh
SCORE_HOSTS=trainer=gpu-box:bdbv-hub-modelling
```

The laptop needs Chronos-3 in its `HF_HOME`, GNU rsync 3.1 or later first on `PATH`, and a checkout at the host's scoring code.
The host's run must be on code whose shard rules take a claim (this page's version or later); `score-here` refuses otherwise.
Then, from the laptop:

```sh
task workflow:score-here HOST=trainer                 # every kind, run finetuned
task workflow:score-here HOST=trainer WHAT=loss CHECKPOINTS=800,1600
task workflow:score-here HOST=trainer OVERNIGHT=1     # until 07:00, kept awake
task workflow:score-here HOST=trainer UNTIL=18:30
task workflow:score-here-status HOST=trainer          # done, running, claimed, left
task workflow:score-here-stop HOST=trainer
```

Stopping is always safe.
Ctrl-C, `score-here-stop` and `UNTIL` end the jobs on the laptop and drop its claims; nothing half-made reaches the host.
A closed lid stops the laptop's heartbeat: after 15 minutes the host's own jobs take its shards back, and what the laptop finishes later is refused.
A later run starts again from what is left.

<details><summary>How it works</summary>

- Claims (`flowlib.claims`): before a shard runs on the laptop it is claimed in `<ROOT>/.score-here/claims/` on the host.
  The host's shard jobs take the same claim first (`claims.guard`), so a shard runs in one place only.
  A host job that meets a laptop's live claim waits for it and keeps its result.
  A shard a host job marks incomplete (`.snakemake/incomplete/` in any worktree of the host's checkout) is never claimed.
- Everything on the host goes through `flowlib/claims.py`, run there with the host's `python3` from the laptop's copy, standard library only.
- Inputs are copied from the host read-only into `<SCORE_HERE_ROOT>/<host>/inputs/` and hard-linked into a folder of each job's own, which stands in for `ROOT`.
  Snakemake's `--summary` of the shard names what the laptop must copy; the job runs only once its plan is that one shard.
  An Ebola shard also takes the hub's whole `hub/data/`, which its forecasts read beside the `target.csv` its rule declares.
- The laptop's Snakemake runs the shard's own rule with the host's shard counts (`EVAL_SHARDS`, `GERMANY_SHARDS`, `VALIDATION_SHARDS`, read from the host's local config), on the CPU by default (`SCORE_HERE_DEVICE`), niced (`SCORE_HERE_NICE`).
  It refuses to run when the code the shards run differs from the host checkout's (each file's blob at both `HEAD`s, and no uncommitted change).
  Each job's Snakemake log is `<SCORE_HERE_ROOT>/<host>/logs/<id>.log`; a failed job's rule log is kept beside it as `<id>-rule.log` before its folder is removed.
- Finished files (outputs, log, benchmark, side files such as a German unit's dates) are pushed to `<ROOT>/.score-here/stage/` and moved into place one rename each, the declared outputs last and dated now (`claims.commit`).
  Side files the host already has are kept.
- Each handed-back shard is recorded in `<ROOT>/.score-here/done/<id>/record.json` and `<ROOT>/.score-here/provenance.jsonl` (machine, platform, processor, device, precision, threads), and its log ends with the same line.
  Outputs with no record were made on the host.
- The laptop's own caches (`<SCORE_HERE_ROOT>/<host>/scores/`: Chronos-3's quantiles, the baselinenowcast nowcasts, validation-loss step 0) are never pushed, so the host's caches hold only what its CPU made.
- `JOBS` (`SCORE_HERE_JOBS`) shards run at once, by default as many as the laptop's cores hold at `SCORE_HERE_THREADS` each, within its memory less 8 GB.

</details>

<details><summary>Scoring device and float rounding</summary>

Results on an Apple CPU and on the host's x86 CPU agree only to float rounding, as results already do across shard and worker counts on one machine.
Results on a GPU at its half precision and on a CPU at fp32 differ by little more.
So score keys hold neither the CPU's kind, the device nor the precision: the validation loss, the German and Ebola scores and the validation scores are reported far coarser than these differences.
`SCORE_HERE_DEVICE=mps` scores on the laptop's GPU, and the host counts its shards as its own.
Each handed-back shard records the machine, device and precision that made it, so any can be found and made again on the host.

</details>

## Monitor

`task workflow:monitor` serves [Panoptes](https://github.com/panoptes-organization/panoptes), Snakemake's web monitor, showing every run's jobs and their state.
A fine-tuning or simulating run starts it if none is serving, and it keeps serving after the run ends.
On Slurm (`COMPUTE=slurm`) runs report to no monitor and start none.
The controller runs on a compute node, where `MONITOR_URL` does not reach a monitor the laptop can see, and the plugin cannot send the ids of Slurm's group jobs.
The dashboard's Workflow section shows a Slurm run's progress instead (see [Dashboard](#6-dashboard-workflowflowlibdashboard)).
It also serves the fine-tuning dashboard at `/finetune/`, the simulations at `/sims/`, the hub reports at `/hub/` and a DAG view at `/dag/`.

| Key | What it sets | Default |
|---|---|---|
| `MONITOR_HOST`, `MONITOR_PORT` | Where it serves | `127.0.0.1`, `8795` |
| `MONITOR_URL` | Where runs report. Empty switches reporting off, as does Slurm | `http://$MONITOR_HOST:$MONITOR_PORT` |
| `MONITOR_DAG` | Targets drawn at `/dag/`, as `NAME=TARGET` | none |
| `MONITOR_DAG_OPTIONS` | Snakemake options for those graphs | none |
| `MONITOR_DAG_EVERY` | Seconds between rebuilds | 900 |
| `STATUS_EVERY` | Seconds between each tick's status writes to `<ROOT>/status/<host>.json` | 60 |

<details><summary>Details</summary>

- Runs report through the logger plugin `snakemake-logger-plugin-panoptes` (`workflow/flowlib/monitor.py`). Events that cannot be sent are dropped, so a run goes on without a server.
- Its database is in `<ROOT>/monitor/`.
- The DAG view (`workflow/flowlib/monitor_server.py`, `workflow/flowlib/dag.py`) colours each job pending, running, done or failed.
- `task workflow:dag -- NAME=TARGET` builds one now. The rules `monitor_dag` and `monitor` (`rules/monitor.smk`) build them in the workflow and are opt-in.

</details>

## CI

| Target | On CI | Why |
|---|---|---|
| tests and dry runs of every target (`task workflow:check`) | yes | fast, no network |
| the paper and its figures and tables | yes (Site workflow) | from stored forecasts and pinned evidence |
| `score_table`, checkpoint forecasts | no | hours, needs the checkpoints |
| `simulate`, `finetune` | never | heavy compute and a GPU |
| `publish`, `land`, releases | never | writes outside the runner |

`all` is Snakemake's default target, this machine's `TARGETS` (`task workflow:this-machine`).
`task workflow:all` goes on to the paper.

Back to the [repository README](../README.md).
