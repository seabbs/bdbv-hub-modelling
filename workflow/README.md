# The workflow

One Snakemake workflow simulates outbreaks, fine-tunes Chronos-2 on them, scores the checkpoints and builds the paper.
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
   It also serves the fine-tuning dashboard at `/finetune/` and the simulations at `/sims/`.
   `task workflow:dashboard` serves the fine-tuning dashboard on its own, on `127.0.0.1`, port 8765, by default.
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
| `task workflow:all` | Simulate, fine-tune and score. Nothing leaves this machine. |
| `task workflow:simulate ROUNDS="4 5"` | Simulate rounds, with QC and manifests. Without `ROUNDS`, every round of the grid (`grid_rounds`). |
| `task workflow:push ROUNDS="19 18"` | Simulate this machine's seeds and push them to the rounds host. Without `ROUNDS`, its seeds of every round of the grid. |
| `task workflow:finetune` | Train every checkpoint of each run in `train_runs`. |
| `task workflow:finetune-realdata` | Train, score and stage the real-data run. |
| `task workflow:publish` | Verify and stage each checkpoint locally. |
| `task workflow:score` | Score each released checkpoint. |
| `task workflow:paper-inputs` | Make and stage the paper's stored inputs. |
| `task workflow:paper MODE=development` | Run the paper in a mode and render it. |
| `task workflow:render MODE=development` | Render the paper from a mode's results. |
| `task workflow:release-checkpoint RUN=<run>` | Upload a run's selected checkpoint. |
| `task workflow:release-hub-checkpoint ROUND=<date>` | Upload the checkpoint a hub round submits with. |
| `task workflow:release-paper-inputs` | Upload the staged paper inputs. |
| `task workflow:release-sims ROUNDS="34 35"` | Upload complete simulation rounds. |
| `task workflow:publish-zenodo WHAT=sims` | Deposit a Zenodo record: `sims`, `checkpoints` or `outputs`. |
| `task workflow:land` | Commit the score tables to `evidence/` and push. |
| `task workflow:publish-hf CK=n6400` | Write a checkpoint's Hugging Face folder. Uploads only with `UPLOAD=true`. |
| `task workflow:dashboard` | Serve the fine-tuning dashboard. |
| `task workflow:dashboard-static` | Write the dashboard as one static page. |
| `task workflow:dashboard-snapshot` | Write both dashboards once as files. |
| `task workflow:doctor` | Check this machine before starting the workflow, with a fix for each problem. |
| `task workflow:fetch` | Fetch the data the jobs read, where there is internet. |
| `task workflow:submit` | On a cluster's login node, submit the run's controller as a Slurm job. |
| `task workflow:hpc-setup`, `task workflow:hpc-submit`, `task workflow:hpc-status`, `task workflow:hpc-stop`, `task workflow:hpc-results` | Drive a cluster run from a laptop (`CLUSTER`). |
| `task workflow:hpc-clean` | On a cluster, remove what can be remade. |
| `task workflow:dashboard-remote` | Serve a cluster run's dashboards on a laptop. |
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
| `TARGETS` | What `all` runs here, for example `simulate score` on a CPU machine | `simulate finetune score` |
| `SIMS_FROM` | Where batches come from: `local`, `remote` or `release` | `finetune.sims_from` |
| `PUBLISH` | Any value stages each checkpoint as it is saved | empty |
| `DEVICE` | Training device: `auto` (CUDA, then MPS, then CPU), `cuda`, `mps` or `cpu` | `auto` |
| `BLOCK_LIMIT` | Most series in a training block: a number, or `auto`, what the training GPU fits up to `finetune.block_limit_cap`. Recorded in each checkpoint's settings, which its forecasts use | `finetune.block_limit` (`auto`) |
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

The main model, Chronos-3 base (`runs.chronos3base`), fine-tunes on an A40 (48 GB) of the LSHTM cluster, as do the Chronos-2 runs.
Chronos-3 mini and tiny (`runs.chronos3mini`, `runs.chronos3tiny`) fine-tune on an 8 GB card such as archie's RTX 2070, for development and tests.
Base does not fit an 8 GB card at the recipe's batch.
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
| `task workflow:release-hub-checkpoint ROUND=<date> [RUN=<run>] [CK=n<N>]` | `foundation-hub-submission-<date>` | the checkpoint the round's foundation submission loads, by default the main run's newest saved one, with its settings, `manifest.json` and `sha256sums.txt`. A round's existing release is refused unless `REPLACE=1` |
| `task workflow:release-paper-inputs [SETS="germany finetune"]` | `paper-<set>` | each staged paper set |
| `task workflow:release-sims ROUNDS="34 35"` | `sims-r<N>` | every batch of each complete round. A round with an unrecorded batch, or from a retired grid, is refused |

| Variable | Effect |
|---|---|
| `DRY_RUN=1` | Print what would be added or replaced, and upload nothing. |
| `FORCE=1` | Replace an asset the release already holds. Without it, the task refuses. |

Only the value 1 counts: `FORCE=0` or `DRY_RUN=false` is the same as leaving it unset.
The shared code is `nowcastutils.endpoints`, run by `workflow/scripts/release_endpoint.py` and `paperpipe.stored release`.

The hub submission's round releases (`.github/workflows/submit.yml`) and the Site workflow's `paper-build` release are made on CI.

### Zenodo records

The GitHub releases are the working copy that machines and CI read.
Zenodo holds the archival copy, as four records, each with its own concept DOI.

| Record | Made by | Holds | New version when |
|---|---|---|---|
| Simulations | `task workflow:publish-zenodo WHAT=sims` | every round of the current grid (validation, training and test), one `sims-r<N>.tar` per round, about 72 MB each | the grid file changes |
| Checkpoints | `task workflow:publish-zenodo WHAT=checkpoints` | every checkpoint of each run in `train_runs`, one `checkpoints-<run>.tar` per run, with its settings, training data record, validation losses and the run's reported checkpoint | a run's checkpoints change |
| Paper outputs | `task workflow:publish-zenodo WHAT=outputs` | each staged paper set, as `paper-<set>.tar.gz` | a set changes |
| Code | Zenodo's GitHub integration | the repository at each tagged GitHub release | a release is tagged |

Each data record also holds a README, which names the grid, the rounds' roles and seeds, or the checkpoint each analysis uses, and `sha256sums.txt`.
Its metadata links the repository, the code's DOI and the other records' DOIs.
The Hugging Face model card links the checkpoints record.

- The records' creators, licence (CC-BY-4.0), links and ids are in `workflow/zenodo.yaml`.
- A record is new, or a new version of the record `workflow/zenodo.yaml` names when its version differs. A record that already holds the version is refused.
- `sims` refuses a round with an unrecorded batch and a retired grid's round, `checkpoints` a run with no reported checkpoint, and `outputs` a set not staged.
- The files are written to `<ROOT>/zenodo/<WHAT>/` first.
- The deposit stays a draft to check on Zenodo unless `PUBLISH=1`. `DRY_RUN=1` writes the files and uploads nothing.
- The token is `ZENODO_TOKEN` in `config/local.env`, never committed: a personal access token with the `deposit:write` and `deposit:actions` scopes. `ZENODO_SANDBOX=1` deposits on sandbox.zenodo.org instead, with a sandbox token.
- Once published, the task prints the record id and concept DOI to copy into `workflow/zenodo.yaml`, and the paper's data availability statement cites the DOI.

To publish the simulations once rounds 69 to 80 are complete on the rounds host:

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
Rounds 69 to 80 are the simulator's version 2 (`SIMULATOR_VERSION`).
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
`placescale`, the recipe with a place's rows on one shared loc and scale (`finetune.scale: place`), is not in `train_runs` and the paper does not read it.
`task workflow:finetune RUNS=placescale` trains it from base Chronos-2, and scores it as every run.

A run validates on round 69, trains on rounds 70 to 73 and 75 to 80 and tests on round 74 (`grid_rounds`).
Its budget is 8,000 simulations, with checkpoints after 100, 200, 400, 800, 1600, 3200, 4800, 6400 and 8000 (`finetune.prefixes`).
Its learning rate falls linearly to zero over the whole budget (`finetune.outbreaks`) from the first step.
Training is one continuous run of `finetune-stream`, cut into one segment per checkpoint.
Each segment resumes from the state saved with the one before, so the segments together match a run that never stopped.
If the trainer stopped after reaching a segment's prefix but before Snakemake recorded the checkpoint, the next attempt sets that state aside as `train/state.n<N>-unsaved` and retrains the segment from the prefix before (`flowlib.segments.resume_state`).
Every run trains to its full budget, then reports the checkpoint with the lowest validation loss (`select_checkpoint`).

Each trainer takes one GPU slot.
Runs train in turn, in the order of `train_runs`, each to its last checkpoint before the next starts (`Training.run_before`).
With several GPUs, as many runs train at once as there are GPUs.
With one GPU, one run trains at a time.

Outputs are in `<ROOT>/runs/<run>/train/n<N>/`.

<details><summary>Rules</summary>

- `seed_list`: the training seeds in order, from the rounds or a fixed `seed_file`.
  Rounds 9 to 32 belong to earlier grids (`retired_rounds`) and are never simulated again.
  When the grid changes, its rounds join `retired_rounds` and it takes new ones.
- `fetch_batch`: a batch into `<ROOT>/runs/<run>/sims/`.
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
  - `evaluate_base` scores step 0 (base Chronos-2) once, cached in `held-out-base/`.
  - `evaluate_checkpoint` scores each checkpoint into `n<N>/held-out.json`.
  - One forward pass gives every loss and the coverage (`finetune.evaluate.validation_pass`), at the inference precision (`PRECISION`, checked against fp32 on a sample).
  - Each pass runs as `score.eval_shards` jobs (`evaluate_base_shard`, `evaluate_checkpoint_shard`; `EVAL_SHARDS` overrides it), each scoring its share of the pass's batches on a forecasting job's threads (`forecast.threads`), then one cheap job joins them (`evaluate_base`, `evaluate_checkpoint`). Results match one pass up to float rounding.
  - Shards start on whatever cores free up, so the evaluation goes on beside the German and BDBV scoring.
  - The shards run on a whole GPU once a GPU has no run to train (`compute.scoring_forecast`).
    While every GPU trains, they share the trainer's card where it has room for both, else run on the CPU (`flowlib.gpushare`).
    A shared card's trainer plans its steps in the rest of the card (`TRAINER_GPU_MB`) and recomputes those that would not fit: the same gradients and checkpoint hashes, more slowly.
    A card is shared only when the trainer's measured steps (`memory.csv`) fit beside `GPU_SCORERS` scoring jobs (1) of `GPU_SCORER_MB` each (from the GPU memory model) and the estimated slowdown is at most `GPU_SHARE_SLOWDOWN` (5%); `GPU_SHARE=off` turns it off.
    Each shard records its device, and the pass's result lists them (`device`); step 0's cache key and the German units' row keys hold the inference precision, never the device (`chronos2.precision_key`): a GPU at fp32 shares the CPU's keys, and a reduced precision (fp16, bf16) has its own.
  - They rerun only when the checkpoint, the validation set or the evaluator's stage value changes (`nowcastutils.stages`, which maps a change recorded as `[[equivalence]]` back to the code it replaced). The German reference and BDBV check are keyed on their code's files.
  - They are in the `evaluate` group, so `WORKER_GROUPS="evaluate=server"` runs them off the training machine.
- `seven_day_check`: each checkpoint's 7-day check on the validation blocks (`n<N>/seven-day.json`).
  It compares the 7-day row's median with the 7-day sums of the daily medians, and the roughness of the 7-day median with the truth's.
- `run_progress`: a run's progress tables from its saved checkpoints (`<run>/reports/progress/`), which the paper's `progress_<run>` rules plot.
- `select_checkpoint`: a run's reported checkpoint, `<run>/train/selected.json` (`nowcastfoundation.selection`).
  Once every checkpoint has a validation loss, it picks the lowest.
  A simulated run's validation loss is on its validation simulations, the real-data run's on its validation dates.
  The paper, the releases and the progress figures use this checkpoint.
  `uv run python -m nowcastfoundation.selection <run>/train --dir` prints its folder.
- `validation_synthetic`, `validation_synthetic_base`, `validation_scores`: each checkpoint's and zero-shot Chronos-2's WIS on the first `score.validation.outbreaks` validation simulations, in `<run>/reports/validation-scores.csv`. At most `synth_slots` (`SYNTH_SLOTS`) synthetic validations run at once.
  For reporting only. The test round is never read.
  - Zero-shot Chronos-2 is the same for every run scored on the same validation simulations, so it runs once for them all, in `<ROOT>/validation-synthetic/zero-shot-<key>/`, keyed by the scored seeds, outbreaks, draws and model.
    It reads the simulations of the first trained run scored on them.
  - Zero-shot on the random walk nowcast is a further reference row, made the same way in its own folder, `<ROOT>/validation-synthetic/baselinenowcast-zero-shot-<key>/` (`validation_synthetic_reference_shard`, `validation_synthetic_reference`).
  - Each checkpoint's forecasts and zero-shot's run as `score.validation.shards` jobs (`validation_synthetic_shard`, `validation_synthetic_base_shard`; `VALIDATION_SHARDS` overrides it), each forecasting every `shards`-th outbreak on a forecasting job's threads (`forecast.threads`).
    One cheap job joins them (`validation_synthetic`, `validation_synthetic_base`, `paper/scripts/gather_synthetic.py`) into what one job would give, row for row.
  - A shard claims the memory its last run took (`benchmarks/validation_synthetic_shard/`, `<ROOT>/validation-synthetic/benchmarks/`), at least that of one Chronos-2 process.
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

`task workflow:doctor -- --gpu` reports the GPU the trainer gets and what its `auto` settings take there: the precision, the block limit and the series above which group attention is recomputed.
On Slurm it asks a GPU node in a two-minute job; elsewhere it reads this machine.
The precision and the recomputation change only speed.
The block limit also changes what is trained on.
`auto` takes more series a block on a card with more memory, so the blocks and the settings hash differ between cards.
Set `BLOCK_LIMIT` in `config/local.env` to compare or resume a run trained on another card.

Each segment logs its device: the card, its memory, compute capability and bf16 support, and the torch and CUDA versions.
Two settings in `config/local.env` change only how fast the trainer steps, and neither enters the settings hash:

- `TRAIN_EMPTY_CACHE_EVERY`: the steps between returning the GPU memory PyTorch caches but does not use to the driver (1, every step, unless set; 0 never).
  Emptying it every step leaves the most room for scoring on the same card, but each step then takes its memory from the driver again.
  Where the trainer has the card to itself, a larger number keeps the memory for the next step.
- `TRAIN_PROFILE_STEPS`: profiles that many steps after the first five of each segment.
  It writes the operations that took the most time on the device and on the CPU to `train/profile/steps.txt`, and a trace that Perfetto opens to `train/profile/trace.json`.

To compare settings or cards, take a segment's `train_s` over its steps (`train/timings/n<N>.json`) at the same block limit.

</details>

### Real data alone (`rules/realdata.smk`)

A run with `data: real` trains on real data alone, with no simulations: the `realdata` run, whose reported checkpoint `foundation_real` loads (the SI's "Fine-tuning on real data").
It is not `finetune.real_training`, which mixes German blocks into a run's simulations (`real_training_blocks` above).
Its recipe is the fine-tuned model's, and only the data differ.
Its blocks are each study's forecast tasks laid out as the fine-tuned model forecasts them (`nowcastfoundation.finetune.realtasks`): the daily releases with each place's 7-day rows and lag series, with lags 0 to the study's maximum delay (40 days for Germany, 42 for Ebola), scaled in 10% of blocks by Normal(1, 0.05).
It trains with the attention biases in passes over every block, the learning rate falling to zero over them, as many passes as give the fine-tuned run's steps, at most 20.
The steps are read from the final checkpoint of the run `steps_from` names (`finetuned`), an input of every real checkpoint, so the run trains after it; `target_steps` is used only while that checkpoint is missing.
Its prefixes are thousandths of the whole training (1/8, 1/4, 1/2 and all).
It trains to the whole budget and reports the checkpoint with the lowest loss on its validation dates, the last 7 German nowcast dates (`finetune.toml` `[realdata_germany]`, `select_checkpoint`).
Every earlier German date trains, with its target cells on the days the validation targets depend on masked out of the loss.

- `realdata_blocks_germany`: the German triangle as available on the last day of the development half (2022-02-09), changes after 80 days left out. Each nowcast date whose truth is at least 40 days old by then (2021-04-20 to 2021-12-03) gives its two German tasks (Germany with its states, Germany with its age groups), as the benchmark builds them (`nowcastgermany.finetune_blocks --realdata`, `<run>/real/germany.pkl`). The window is `[realdata_germany]` in `packages/nowcastfoundation/config/finetune.toml`.
- `realdata_blocks_bdbv`: every public BDBV release up to `[realdata_bdbv]` `release` (2026-11-08), from the hub's tidy data (`hub_data`): each release's Ebola task as the forecasts build it, with the joint block of the country, its provinces and the active zones and a block per province of its zones, with the truth masked after `truth_until` (`bdbvhub.finetune_blocks`, `<run>/real/bdbv.pkl`).
- `realdata_blocks_sierra_leone`: the Sierra Leone Ebola line list of Fang et al. (2016), committed in `data/sierra-leone-ebola/` with its licence and checked against its SHA-256. Its strata are laid out as the simulation grid's systems (chiefdoms within districts, districts by age group, sexes) and cut as the simulated blocks are (`finetune.training_block`), at every day with daily releases and every seventh day with weekly releases, each block's layout drawn at the grid's shares. The last `validation_weeks` weeks of nowcast dates validate with the German validation dates; earlier blocks whose targets reach them are left out (`bdbvhub.sierra_leone_blocks`, `<run>/real/sierra-leone.pkl`). The source and cut are `[realdata_sierra_leone]` in `packages/nowcastfoundation/config/finetune.toml`.
- `train_real`: checkpoint `n<N>` on the GPU, resumed from the state kept with the one before (`finetune-real`, `nowcastfoundation.finetune.realdata`). The blocks of the validation dates, German and Sierra Leone, are not trained on and their loss is the checkpoint's validation loss.
- `finetune_realdata`: every checkpoint of each real run, its German unit (`score_run_germany`), the run's tables (`run_table`, `horizon_table`) and German report (`german_report`), the reported checkpoint (`select_checkpoint`) and, once selected, that checkpoint staged locally as `checkpoint-<hash>` (`verify_checkpoint`, `publish_checkpoint`); `task workflow:release-checkpoint RUN=realdata` releases it as `checkpoint-realdata`. Run it with `task workflow:finetune-realdata` on a machine with a GPU and the German and BDBV data (`germany_triangle` and `hub_data` fetch them); the Sierra Leone line list is in the repository.
The paper's German held-out and Ebola backtest rules take the reported checkpoint's staged record as an input and load it through `BDBV_CHRONOS_REAL` (`realdata_run` in `paper/workflow/config.yaml`).
Other users pin its hash, or `checkpoint-realdata`, as `realdata` in `packages/nowcastfoundation/config/finetune.toml`.

### 3. Publish (`rules/publish.smk`)

Publishing stages each checkpoint locally.
Nothing is uploaded.

<details><summary>Rules</summary>

- `verify_checkpoint`: the checkpoint's hash recomputes from its commit (`finetune-verify`).
- `publish_checkpoint`: stages the checkpoint under the local root as `checkpoint-slots-<hash>` or `checkpoint-<hash>`, with its `sha256sums.txt`. Its validation losses join it once scored.
- `ft_check_release`: a staged checkpoint's BDBV check page (`<ck>/ft-check.done`).
- `publish_hf`: opt-in. Writes a verified checkpoint's adapter, settings, `sha256sums.txt` and model card to `<ck>/huggingface/`, and uploads it to `[huggingface] repo` (`finetune.toml`) with the token `HF_TOKEN`. With `huggingface.dry_run` or no repository it only writes the folder.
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

- A German unit's dates are forecast in `score.germany_shards` jobs (`score_germany_shard`, `score_run_germany_shard`; `GERMANY_SHARDS` overrides it), each filling the unit's per-date cache, then the unit itself checks every date is done and stamps itself (`score_germany`, `score_run_germany`). Each shard splits its dates over worker processes of one thread each (`score.workers`, or `SCORE_WORKERS`). Results are the same however many shards and workers run, up to float rounding.
- The baselinenowcast models' nowcast to the cut-off does not depend on the checkpoint, so every scoring job keeps it in `<SCORE_CACHE>/baselinenowcast/` (`BASELINENOWCAST_CACHE`, `nowcastfoundation.forecaster.cached_nowcast`), keyed by a digest of its inputs, the code and the numpy and JAX versions, and each task and stream is nowcast once across checkpoints. Deleting the folder only makes them nowcast again.
- Chronos-2's quantiles of each group are kept in `<SCORE_CACHE>/chronos-quantiles/` (`CHRONOS_QUANTILE_CACHE`, `nowcastfoundation.forecaster.cached_quantiles`), one file a group under the quantile code key (`nowcastutils.stages` `chronos-quantiles`, the torch and Chronos versions, the device and its precision) and the weights. A block Chronos-2 sees again, at the same release, horizon and weights, is read instead of predicted: within a forecast's copula fit, across releases, shards, runs and reruns. The forecasts are bit for bit those of predicting it each time. Each code key and checkpoint has its own folder, so an old one can be deleted whole; deleting any of it only makes them predict again.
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
- `hub_rounds`: our last `hub_rounds.rounds` hub rounds against every hub team (`<ROOT>/hub/hub-rounds.html`, built by `hub_rounds_report`).
  `hub_data` tidies the hub's data, `hub_submissions_table` reads which model went out from the ledger branch, and `hub_comparison` scores the submitted files beside `hub_rounds.models`.
  They rerun when `workflow/scripts/hub_watch.sh` sees the hub's data commit move.
- `hub_head`: the hub's data commit (`<ROOT>/hub/head.txt`), read over git with no login or GitHub API read (`flowlib.hubdata`).
- `ft_check`: the BDBV check of `ft_check.checkpoint`, copied to `REVIEW_DIR` as `bdbv-ft-check.html`.
  `ft_check_page` builds one checkpoint's page, and `ft_check_forecast` forecasts every hub release with one model, keyed by code (`flowlib.scoring.ft_check_key`).
  The page gives each model's relative CRPS and log CRPS against `ft_check.reference`, with the forecasts.
- `rt_check`: the Rt check of a stored renewal fit before its `wk R_t` is submitted (`bdbvhub rt-check`).
- `this_round`: this week's candidates' forecasts against the data, the gate's pick and the renewal fits' convergence (`<ROOT>/hub/this-round.html`, built by `this_round_report`).
  `this_round_inputs` downloads the latest Submit run's artefacts and the fit store.
- `benchmarks`: opt-in. Seconds and peak memory of every forecast and score job, in `<SCORE_CACHE>/` (`flowlib.benchmarks`).

Hub reports are copied to `REVIEW_DIR` when it is set.
`task workflow:hub-reports` builds both hub reports now, and `task workflow:hub-watch` keeps them current, rebuilding when their inputs move.

### Ebola hub rounds (`rules/ebola.smk`)

`finetune` scores every Ebola hub round as it scores the German development half (`bdbvhub.devunit`).
No round is held out: the paper's prospective rounds, from `ebola.prospective_from` in paper/workflow/config.yaml, are forecast, scored and shown too.

- `ebola_reference`: the reference models (`ebola_dev.models`: randomwalknowcast and zero-shot Chronos-2 on the reporting triangle and complete counts), forecast once by `ft_check_forecast`, as the dashboard's quantile files in `<SCORE_CACHE>/ebola-hub/reference/`.
  Each release's forecasts are on the hub's weeks -4 to +3 from its round, each week against its first release at least 42 days after it ends.
- `ebola_reference_skill`: their pairwise relative CRPS and log CRPS, scaled to `ebola_dev.reference`, overall and by level (`<SCORE_CACHE>/ebola-skill/reference.csv`).
- `ebola_run_forecast`: a run's saved checkpoint n<N> on every development release, from its own segment folder in the layout it trained on, on the CPU (`<run>/scores/ebola-forecasts/n<N>/`).
  It keeps only the hub's places and weeks (`--hub-only`), all its unit and skill read.
- Each forecast, the references' and each checkpoint's, runs as `ebola_dev.shards` jobs by release (`ft_check_forecast_shard`, `ebola_run_forecast_shard`), each forecasting its share of the releases into the folder's `releases/`; the forecast itself then reuses them and writes `blocks.csv`.
  The release folders are the folder's only copy of its forecasts (`bdbvhub.ftcheck.read` stacks them).
- `ebola_run_unit`: its quantile files for the dashboard (`<run>/scores/ebola-hub/n<N>/`).
- `ebola_run_skill`: its pairwise relative skill with the reference models on the forecasts they share (`<run>/scores/ebola-skill/n<N>.csv`), shown in the dashboard's tables.

</details>

### 6. Dashboard (`workflow/flowlib/dashboard/`)

The dashboard shows a fine-tuning run's losses, scores and nowcasts, and the simulations.
It is not a Snakemake job, so it never holds the workflow's lock.

- **With a run.** `dashboard.serve: true` (the default) starts it when a run starts on a machine whose `TARGETS` include `finetune`, `simulate` or `push`. It stops when the coordinator stops.
- **Alone.** `task workflow:dashboard`, from any checkout.

```sh
LOCAL_CONFIG=/path/to/machine.env task workflow:dashboard -- --run finetuned
```

It shows the runs under `DASHBOARD_ROOT` (default `ROOT`), most recently active first.
`--run NAME` shows only the named runs, and `--ref` adds references.
`task workflow:dashboard-static` builds the rule `dashboard`, a static copy in `<ROOT>/reports/dashboard.html`.

<details><summary>What the pages show and where their settings live</summary>

The fine-tuning page has sections for status, loss, attention bias, performance on real data, nowcasts, recent activity and tables.
Every chart has an info marker (`page/explain.json`).
The loss section also shows each checkpoint's and base Chronos-2's forecasts of a fixed sample of validation blocks (rules `validation_forecasts` and `validation_forecasts_base`, `flowlib.dashboard.validation`).
A mixed-layout block's rows are named by series, daily counts then period totals or rolling sums, and period totals are drawn on period-end days only.

A checkpoint's scores are made in shard jobs, then joined.
Until the join, the page shows what the finished shards have written, marked partial with the shards done (`flowlib.dashboard.partial`).
The German and Ebola nowcast panels read each date or release as it is written, and their means are over the dates every model shown has.
A partial validation loss is over the finished shards' blocks, relative to step 0 on the same blocks.
A partial validation WIS is over the finished shards' outbreaks, relative to zero-shot on the same outbreaks.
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
- Ablations: each ablation run's reported checkpoint, once selected, forecast as the fine-tuned model and scored relative to it (`<study>-ablations` SI tables).
  Development data: `germany_ablation_development` stacks its German unit, and `ebola_ablation_development` backtests the Ebola rounds before `ebola.prospective_from`.
  Test data, paper mode only: `synthetic_ablation` (the test round), `germany_ablation` (the German test period) and `ebola_ablation` (every Ebola round).
- Round releases: `round_releases` reads the models each round did not submit from that round's release (`round-<reference date>`).
- Forecasts and scores: `forecasts`, `table`, `truth`, `scores`, `crps_scores` (fair CRPS of samples, Ebola only), `joint_scores` and `real_finetune`.
- Evidence read from git: `evidence_checkpoint_scores`, gathered by `evidence`.
- Outputs: `figures_synthetic`, `figures_germany`, `figures_ebola`, `score_tables_synthetic`, `score_tables_germany`, `score_tables_ebola`, `sim_examples`, `sim_summary`, `sim_realism`, `grid_tables`, `summary` and `publish_paper`.
- Paper-mode outputs: `pairing_ebola` (pairing on the Ebola backtest), `coupling_ebola` (Chronos-2's Ebola trajectories under each coupling) and `renewal_variants` (the renewal variants on the Ebola rounds).
- Progress figures: `progress_finetuned`, `progress_nobiases`, `progress_withinplace`, `progress_parentchild`, `progress_nodelays` and `progress_realdata`, one per paper run.
- Stored inputs: `stage_paper_synthetic`, `stage_paper_finetune`, `stage_paper_simulations` and `stage_paper_germany`, gathered by the opt-in target `paper_inputs`. `task workflow:release-paper-inputs` uploads them.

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

On a cluster, the same options go to `task workflow:hpc-submit`, with `REF=<branch or commit>` to run a pushed ref:

```sh
task workflow:hpc-submit REF=my-branch VARIANT=half-lr RUNS=finetuned
task workflow:hpc-status            # controllers by variant, each run's variant, commit and newest checkpoint
task workflow:hpc-stop VARIANT=half-lr
```

A `REF` runs in a worktree of its own beside the cluster's checkout (`<checkout>-<commit>`), so refs do not move each other's code.
One controller runs per `ROOT` at a time: two Snakemake runs from different checkouts each lock only their own, so on one `ROOT` they could write the same shared file at once. A second submit waits for the first (Slurm's `singleton`); give a ref its own `ROOT` to run it alongside.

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
- Priorities, highest first (`workflow/flowlib/compute.py`): the trainer, quick hand-offs, references, checkpoint scoring and evaluation (newest first), then simulation batches.
- Work that appears during a run waits for the next tick.
- Snakemake locks the worktree it runs in, so each machine has one driver worktree.
- A tick is skipped while another runs (a lock in `output/`) or when less than `MIN_FREE_GB` of memory or `MIN_DISK_GB` of disk is free. Its log is `output/workflow-tick.log`.
- The coordinator (`workflow/scripts/coordinate.py`) waits `COORDINATE_PAUSE` seconds (60) between ticks, or `COORDINATE_BACKOFF` (600) after a failed one.
- Start it once, under nohup or a service manager. Stop it with `touch output/coordinator.stop` or by its pid.

</details>

On CI, the Site workflow (`.github/workflows/pages.yml`) rebuilds the site and paper every 6 hours and whenever `evidence/` changes on main.

## Run on a Slurm cluster

With `COMPUTE=slurm`, every job runs as a Slurm job through `snakemake-executor-plugin-slurm` (in the `paper` group).
The nodes share the checkout and `ROOT`, so no files move.
Each rule's threads, runtime and GPU are in `workflow/profiles/slurm/config.yaml`.
Its memory is its measured peak with a margin (`flowlib.memory.CLUSTER_PEAK_MB`), or its last peak on the cluster if larger.
Everything is driven from a laptop; the login node runs only the set-up, the doctor, the data fetches and the submit command.

### From your laptop

Once, in the laptop's `config/local.env`, name the cluster (an ssh host from `~/.ssh/config`, and where the checkout goes there):

```sh
CLUSTER=hpc:bdbv-hub-modelling
```

Once, on the login node, write the cluster's own `config/local.env` (`hpc-setup` copies the example if there is none) and the partitions file:

```sh
COMPUTE=slurm
ROOT=$HOME/bdbv-rounds
SLURM_ACCOUNT=<account>
SLURM_PARTITIONS=$HOME/bdbv-site/partitions.yaml   # a copy of workflow/profiles/slurm/partitions.example.yaml
DEVICE=cuda
FORECAST_DEVICE=cpu
HF_HOME=$HOME/hf
```

Then, from the laptop, at a pushed commit:

```sh
task workflow:hpc-setup        # checkout at this commit, uv sync, data, Chronos-2, doctor
task workflow:hpc-submit       # doctor, fetch, then the controller as a Slurm job
task workflow:dashboard-remote # both dashboards on this laptop, / and /sims/
task workflow:hpc-status       # the run's jobs and newest checkpoints
task workflow:hpc-stop         # stop the controller; running jobs finish
task workflow:hpc-results      # copy checkpoints, scores and reports back
```

`hpc-submit TARGET=simulate` runs another target.
Neither `hpc-setup` nor `hpc-submit` moves the checkout while the workflow has jobs queued or running.
`task workflow:doctor -- --plan finetune` on the login node prints the run's planned jobs, core-hours, GPU-hours and largest job disk, to hold against the site's rules; `-- --gpu` asks a GPU node for its GPU and the precision and block limit `auto` picks there (the memory figures come from the uv environment; without it the GPU, its memory and precision alone).

### What runs where

On the LSHTM cluster (CPU nodes of 32 to 192 cores and 512 GB to 1 TB in `normal`, `amd` and `intel`, 17.5 days; two GPU nodes, `gpu` and `neilGPU`, each with two A40s of 48 GB, 3 days):

- Simulation batches go 16 to a job on the CPU nodes; the plugin keeps CPU jobs off the GPU partitions while a CPU partition fits them.
- Each run trains in one GPU job (`train_run`, `flowlib.trainrun`), one A40 with 8 cores, for the GPU partitions' 3-day limit; cutting runs in the trainer's own job.
  One trainer process trains from the first checkpoint left to the last, saving each checkpoint as it passes with the trainer's state beside it (`finetune-stream --keep-states`).
  It does not restart, reload the model or re-cut between checkpoints, and its checkpoints are bit for bit those one job a segment makes (`test_finetune_stream_continuous.py`).
  It stops at the end of a chunk once the next chunk, at 1.25 times the slowest so far, would end within 30 minutes of the job's limit (`--stop-by`), with its state saved; the run then plans the next part, which resumes from that state.
  A part that reaches its limit mid-chunk is retried and resumes from the trainer's last save, as a segment's job does.
- Each checkpoint is the output of a local job on the controller (`await_segment`), which takes no core and waits for the checkpoint to be saved whole with its state.
  Its scoring is submitted as it lands, while the trainer goes on.
  Runs train one after another, so a run's checkpoints wait while another run trains; a wait gives up when no run's trainer has been queued or running for 15 minutes.
- Each scoring shard is a GPU job of its own, on a whole A40, queued as its checkpoint lands: the validation-loss shards, the 7-day check, the validation forecasts, the synthetic validation shards, the German and Ebola units' shards and the BDBV check's shards.
  The joins after them forecast nothing and run on the CPU nodes.
  At most half the run's jobs in flight (`SLURM_JOBS`, else the profile's) are GPU jobs, so the CPU jobs keep the rest.
- With two or more GPU partitions in the partitions file, each GPU job is submitted to all of them (`-p gpu,neilGPU`) and starts on whichever frees a GPU first.
  `neilGPU` is commented out in the example; uncomment it once your account may use it.
- `SLURM_SCORING=cpu` scores on the CPU nodes instead, 4 shards to a job, while a run trains, and on the A40 once none does; with `HPC_SHARE=large` one A40 is kept for that scoring (`SLURM_SCORE_GPUS`, `compute.slurm_gpus`).
  `SLURM_TRAINER=segment` trains one job a segment, as on one machine.
- The run's trainers take one A40 at once, so runs train one after another; `HPC_SHARE=large` (or `task workflow:hpc-submit SHARE=large`) takes two nodes' cores.
  Two Slurm jobs never share a GPU.
- Precision `auto` picks bf16 on the A40s (compute capability 8.6).
- `workflow/profiles/slurm/partitions.example.yaml` holds these partitions.

The login node checks the code with git once per submit and passes the commit to the controller and every job (`flowlib.codestate`); a simulation batch refuses to run if the simulator differs from it.
The hub's data and the German triangle are fetched on the login node over HTTPS with no login (`task workflow:fetch`); every job running Chronos-2 reads it from `HF_HOME`.
The nodes need neither git, gh, a GitHub login nor the internet.
The controller job runs Snakemake, which submits the work jobs; where a job may not submit jobs, `submit` runs the controller on the login node under `nice -n 19` instead, and says so.
The controller writes both dashboards as files every 10 minutes (`<ROOT>/reports/dashboard-snapshot/`), with each simulation batch's summary written by its own job, so the laptop copies a few megabytes and never the simulations.

No GitHub login or token is needed anywhere.
The hub's data reads no GitHub API: its history comes over git and its files from GitHub's raw URLs, which the API's limit of 60 reads an hour (shared by everyone behind the login node's address) does not hold.
Only the release listings read the API, one read per 100 releases, and wait out its limit; a token only lifts that limit.
If you want one, make a fine-grained token of your own, read-only, public repositories only, expiring in 30 to 90 days, and store it with `gh auth login --with-token` on the login node.
Never put it in `config/local.env`, a job script, the profile or the jobs' environment; the doctor warns if it finds one there.

### The site's rules

The LSHTM HPC's good-practice rules, and what the workflow does for each:

- "Do not run jobs on the login node... testing is OK": the controller is a 1-core, 4 GB Slurm job (`task workflow:submit`); the login node runs the set-up, doctor, fetch and submit only.
- "Minimise the number of nodes; use all resources on one node before adding another": 16 simulation batches go in one job (`groups`, `group-components` in the profile); a run's trainer takes its GPU and its cores in one job for every segment.
- "Don't run many very short jobs": the same group; each scoring shard forecasts a share of a checkpoint's tasks on a GPU of its own; the doctor flags any other rule whose measured median runtime is under 5 minutes.
- "Delete temp data when the job finishes": each job makes its own TMPDIR under `SCRATCH` (or the node's TMPDIR) and removes it when it ends, failed or not (the profile's `precommand`).
- "Don't store data long term": `task workflow:hpc-results` copies back what a run keeps, then `task workflow:hpc-clean -- --yes` removes simulations, blocks, caches and trainer state; the doctor reports `ROOT`'s size and warns when home or `ROOT` is nearly full.
- "Not configured for sensitive data, anonymise": the inputs are public aggregated counts (the BDBV hub's, the German hospitalisations), simulations, and the published de-identified Sierra Leone line list in `data/sierra-leone-ebola/`; nothing personal goes to the cluster.
- At most 32 jobs queued or running (`SLURM_JOBS` sets another number), 20 submissions a minute, and Slurm asked for job states once a minute (`jobs`, `max-jobs-per-timespan`, `seconds-between-status-checks`).
  The doctor reads your limits from Slurm (`sacctmgr` association and QOS) and warns if the run, with its controller job, would pass them.
- Memory requests are each rule's peak measured on archie with a margin, or its last peak on the cluster if larger (`flowlib.memory`): a trainer asks for about 18 GB with 3 cutting workers and 1.5 GB more for each further one (26 GB at the profile's 8 threads).
- Every job has a runtime limit in the profile, a few times what it was seen to take, so a job that hangs is ended; a run's trainer asks for the GPU partitions' 3 days and ends before them at a checkpoint; a trainer that fails stops its cutting workers and exits at once, freeing its GPU.
- `slurm-efficiency-report` shows each job's use against its request.
- Caches live in one place each: Chronos-2 in `HF_HOME` (about 0.5 GB), uv's in `UV_CACHE_DIR` (several GB), JAX's compiles in `JAX_CACHE` (trimmed at `JAX_CACHE_GB`, 2 GB).

### What Slurm decides

Slurm places and sizes every job.
The single-machine budgets, including `TRAINER_CORES`, do not apply.
Each GPU job asks for one GPU (`--gpus=1`).
The run's trainers take its share's GPUs less those kept for scoring (`HPC_SHARE`, `SLURM_SCORE_GPUS`), one A40, so the runs in `train_runs` train one after another.
Its scoring shards queue for any GPU, at most half its jobs in flight; with `SLURM_SCORING=cpu` the run's GPU jobs are its share's.
When a GPU job starts is Slurm's: a scoring shard queues behind other users' jobs and the run's own trainer.

`task workflow:hpc-stop` stops the controller, not the run's trainer, which trains on until its part ends.
A submit refuses while it runs: wait for it, or `scancel` it, and the next part resumes from its last save.
At submit, the marks a stopped controller left on checkpoints the trainer has since saved whole are cleaned up (`hpc.clean_markers`); any other marked file stops the submit for a human to look at.

To change job sizes, copy `workflow/profiles/slurm` outside the repository, edit `set-resources` (a `mem_mb` there replaces the measured one) and `set-threads`, and set `SNAKEMAKE_PROFILE` to the copy.
That profile replaces the one `COMPUTE` gives, but the site's settings still come with it from `config/local.env` (`SLURM_ACCOUNT`, `SLURM_PARTITIONS`, the share and `SLURM_JOBS`), so leave the account and partitions file out of the copy.
The default resources and the `resources` caps are set on the command line too, which replaces those keys of the copy; size a rule with `set-resources`.

Where the compute nodes cannot reach Slurm's accounting database, `sacct` fails in the controller job and Snakemake cannot read its jobs' states.
Add `slurm-status-command: squeue` to the copy so it asks `squeue` instead.

## Score on a laptop

The training host scores its checkpoints on its own CPU, which can be slow: a validation-loss shard takes about 3 hours on archie and about 10 minutes on an M4 Max.
`task workflow:score-here` runs on a laptop the scoring shards a host still needs and puts their outputs into the host's `ROOT`, so the host's Snakemake and the dashboard treat them as done.
It covers the validation loss (`WHAT=loss`: step 0 and each checkpoint), the German units, the Ebola rounds and the synthetic validation of one run's saved checkpoints.
The host's running jobs are left alone.

Once, in the laptop's `config/local.env`, name the host (an ssh host and its checkout, relative to its home or absolute):

```sh
SCORE_HOSTS=trainer=gpu-box:bdbv-hub-modelling
```

The laptop needs Chronos-2 in its `HF_HOME`, GNU rsync 3.1 or later first on `PATH`, and a checkout at the host's scoring code.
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
- The laptop's Snakemake runs the shard's own rule with the host's shard counts (`EVAL_SHARDS`, `GERMANY_SHARDS`, `VALIDATION_SHARDS`, read from the host's local config) and the host's precision (`PRECISION`, fp32 unless the host names another), on the CPU by default (`SCORE_HERE_DEVICE`), niced (`SCORE_HERE_NICE`).
  It refuses to run when the code the shards run differs from the host checkout's (each file's blob at both `HEAD`s, and no uncommitted change).
  Each job's Snakemake log is `<SCORE_HERE_ROOT>/<host>/logs/<id>.log`; a failed job's rule log is kept beside it as `<id>-rule.log` before its folder is removed.
- Finished files (outputs, log, benchmark, side files such as a German unit's dates) are pushed to `<ROOT>/.score-here/stage/` and moved into place one rename each, the declared outputs last and dated now (`claims.commit`).
  Side files the host already has are kept.
- Each handed-back shard is recorded in `<ROOT>/.score-here/done/<id>/record.json` and `<ROOT>/.score-here/provenance.jsonl` (machine, platform, processor, device, precision, threads), and its log ends with the same line.
  Outputs with no record were made on the host.
- The laptop's own caches (`<SCORE_HERE_ROOT>/<host>/scores/`: Chronos-2's quantiles, the baselinenowcast nowcasts, validation-loss step 0) are never pushed, so the host's caches hold only what its CPU made.
- `JOBS` (`SCORE_HERE_JOBS`) shards run at once, by default as many as the laptop's cores hold at `SCORE_HERE_THREADS` each, within its memory less 8 GB.

</details>

<details><summary>Scoring device and float rounding</summary>

The laptop scores at the host's precision, fp32 unless the host's `PRECISION` names another, so no cache or score key moves.
Results on an Apple CPU and on the host's x86 CPU agree only to float rounding, as results already do across shard and worker counts on one machine.
Results on a GPU and a CPU at one precision likewise agree only to float rounding.
So score keys hold the precision (`precision_key` beside `inference_precision` in `nowcastfoundation.backends.chronos2`), not the CPU's kind or the device: the validation loss, the German and Ebola scores and the validation scores are reported far coarser than the rounding.
`SCORE_HERE_DEVICE=mps` scores on the laptop's GPU at that precision, and the host counts its shards as its own.
Each handed-back shard records the machine, device and precision that made it, so any can be found and made again on the host.

</details>

## Monitor

`task workflow:monitor` serves [Panoptes](https://github.com/panoptes-organization/panoptes), Snakemake's web monitor, showing every run's jobs and their state.
A fine-tuning or simulating run starts it if none is serving, and it keeps serving after the run ends.
It also serves the fine-tuning dashboard at `/finetune/`, the simulations at `/sims/` and a DAG view at `/dag/`.

| Key | What it sets | Default |
|---|---|---|
| `MONITOR_HOST`, `MONITOR_PORT` | Where it serves | `127.0.0.1`, `8795` |
| `MONITOR_URL` | Where runs report. Empty switches reporting off | `http://$MONITOR_HOST:$MONITOR_PORT` |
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

`all` is the default target.

Back to the [repository README](../README.md).
