# Run on a Slurm cluster

The workflow can run every job as a Slurm job (`COMPUTE=slurm`), through `snakemake-executor-plugin-slurm`.
You drive it from a laptop.
The cluster's login node only sets up, checks and submits.
The nodes share the checkout and `ROOT`, so no files move between jobs.
The nodes need no git, GitHub login or internet: the login node fetches the data and the foundation model's weights.

You need ssh access to the login node, and `git`, [uv](https://docs.astral.sh/uv/) and [Task](https://taskfile.dev) there.

## Running on the HPC

From the laptop, at a pushed commit, once the cluster is set up (steps 1 and 2):

```sh
task workflow:all                       # start every run, wait for it, bring it home and build the development paper
```

This one command goes from training to the paper.
Interrupt it at any time: the run on the cluster goes on, and calling it again picks up from there.
It never submits beside a live run of the same `ROOT`.
A failed or stopped run is reported and not submitted again unless you add `RESTART=1`.
Each step has its own task too:

```sh
task workflow:tiny-finetuned            # start tiny: bring the checkout to this commit, run the doctor, submit on two GPUs
task workflow:finetuned                 # start base the same way
task workflow:train                     # start every run of train_runs, one after another in its order, then the development paper's results
task workflow:status                    # jobs, each run's step and speed, newest checkpoint, checkpoints scored
task workflow:dashboard                 # copy the dashboard's snapshot every 5 minutes and serve it here
task workflow:logs RUN=tiny-finetuned   # the newest controller log and the run's newest trainer log
task workflow:stop                      # stop the controller and cancel its scoring jobs; sims and the trainer run on
task workflow:stop ALL=1                # cancel every job of this ROOT, sims and the trainer too
task workflow:results                   # bring the run home: its checkpoints, scores, reports and the rounds' simulations into the laptop's ROOT
```

Each goes to the cluster named by `CLUSTER` in the laptop's `config/local.env`.
The same tasks act on a run on this machine, or on any host `CLUSTER` names, whatever its `COMPUTE` (workflow/README.md, "Where the run lives").
`LOCAL=1` acts on this machine's run whatever `CLUSTER` says, such as `task workflow:mini-finetuned LOCAL=1`.
Each run of `runs` in `workflow/config.yaml` starts by its name; any other name is an error.
`task workflow:train` trains `train_runs` in its order: tiny, mini and base by speed, so the fallback checkpoint comes first, then nobiases, realdata and realdata-finetuned.
With one trainer GPU each run waits for the one before it to save its last checkpoint; the scoring GPU scores each run's checkpoints as they land, so tiny is scored while mini trains.
The development paper's results follow once every run is scored (workflow/README.md, "The paper stage").
If that stage fails, training stays finished, and `task workflow:train TARGET=paper-development` runs it again alone.
Give it the same `REF=`, so it finds the files it has already made.

## 1. Once, on the laptop

Name the cluster in the laptop's `config/local.env`: an ssh host from `~/.ssh/config`, and where the checkout goes on the cluster.

```sh
CLUSTER=<ssh-host>:<path-to-checkout>
```

Push the commit you want to run, then make the cluster's checkout:

```sh
task workflow:setup
```

This clones the repository at your pushed commit, runs `uv sync`, copies `config/local.env.example` to the cluster's `config/local.env` if there is none, fetches the data and the foundation model's weights, and runs the doctor.
Fill in that file and the partitions file next.

## 2. Once, on the cluster

On the login node, put this block in the checkout's `config/local.env`:

```sh
COMPUTE=slurm
ROOT=$HOME/bdbv-rounds
SLURM_ACCOUNT=<account>
SLURM_PARTITIONS=$HOME/bdbv-site/partitions.yaml
DEVICE=cuda
FORECAST_DEVICE=cuda
HF_HOME=$HOME/hf
SLURM_SCORING=gpu
SLURM_SIM_CORES=40
```

Copy the example partitions file outside the repository, to the path in `SLURM_PARTITIONS`:

```sh
mkdir -p $HOME/bdbv-site
cp workflow/profiles/slurm/partitions.example.yaml $HOME/bdbv-site/partitions.yaml
```

Find the cluster's partitions, their time limits, cores, memory and GPUs:

```sh
sinfo -o "%15P %12l %6D %8c %10m %20G"
```

If you use our global tasks, `task -g hpc:nodes` shows the same from the laptop, and `task -g hpc:access` checks you may submit to each partition.

Then edit the copy so it lists each partition as the cluster has it:

- A CPU partition gets `max_runtime` (minutes), `max_mem_mb` (its smallest node's memory) and `max_threads` (its smallest node's cores).
- A GPU partition gets the same and `max_gpu`, the GPUs on one node.
- Delete the example's partitions your account may not use.

```yaml
partitions:
  <cpu-partition>:
    max_runtime: 10080
    max_mem_mb: 500000
    max_threads: 64
  <gpu-partition>:
    max_runtime: 4320
    max_mem_mb: 500000
    max_threads: 32
    max_gpu: 2
```

The plugin sends a GPU job only to a partition with `max_gpu`, and a CPU job to the tightest CPU partition that fits it.
With two or more GPU partitions, each GPU job is submitted to all of them and starts on whichever frees a GPU first.
List every GPU partition your account may use: the example's `neilGPU` is commented out, so uncomment it in the copy to let the trainers and the scoring use that node too.

Rerun `task workflow:setup` from the laptop: the doctor should end with `Ready to start.`

A [run in a new folder](#a-run-in-a-new-folder) brings the finished simulations with it.

## 3. Each run

From the laptop, at a pushed commit:

Start and watch each run with the commands of [Running on the HPC](#running-on-the-hpc).
`task workflow:train TARGET=simulate` runs another target, and `SHARE=normal` takes one node's cores and one GPU.

The default share (`HPC_SHARE=large`) holds two GPUs, one kept for scoring (`SLURM_SCORE_GPUS=1`).
The trainer holds one GPU for the whole run.
Each checkpoint's scoring job and each zero-shot or reference job runs on the other, one at a time, as its checkpoint lands.
The German baselinenowcast nowcasts, which every German unit reads, are fitted on CPUs from the start of the run (`NOWCAST_PRIORITY`), so a size's zero-shot job does not wait on them.
The run never holds more than the two GPUs.

To train several runs at once when GPUs are free, set how many trainers may be queued at once:

```sh
task workflow:train PARALLEL_RUNS=3
```

Each run's trainer is one GPU job, at most `PARALLEL_RUNS` of them at once, started in `train_runs` order: each run waits for the run `PARALLEL_RUNS` places before it to save its last checkpoint. Slurm starts each as a GPU frees on any GPU partition in the partitions file.
The scoring keeps its own GPU beside them.
Runs past the cap wait for a trainer to end.
How many runs train at once changes no checkpoint.

The cluster is shared, so ask for more only when its GPUs are idle (`sinfo` or `task -g hpc:nodes`).
Each user may hold about 40 jobs, and a GPU job may run 3 days at most.
A queued trainer holds a GPU from other users once it starts and keeps it for up to those 3 days.
Neither `setup` nor `train` moves the checkout while a workflow controller is queued or running.
`task workflow:stop` cancels the run's scoring jobs, which the next run plans again with their finished dates kept. It does not stop the sims or the trainer.
`task workflow:stop ALL=1` cancels every job of the run's `ROOT`, the sims and the trainer too.
A job's name holds a key of its `ROOT`, so `stop`, `status` and a restart act on that `ROOT`'s jobs alone.
Where a name holds no key, the controller logs under `ROOT` say whether the job is one of its own.
Any other `bdbv` job is listed and left alone.
The GPU limit (`MAX_GPUS`) holds for each controller, so two `ROOT`s never run at once: a launch [queues behind the other's run](#a-run-in-a-new-folder).

A submit queues two controllers (`CONTROLLERS`), and the second starts once the first ends.
If the run finished, the second ends at once.
If not, whether the first ran out of time, lost its node or failed, it cancels the scoring jobs left, waits for the sims and trainers to end, and carries on.
A failure that would happen again is so tried once more for each controller queued.
`task workflow:stop` cancels them all; cancelling one by its id starts the next.

The trainer saves its state every 50 steps and at each checkpoint, and the next run resumes from the last save.

On the login node, `task workflow:doctor -- --plan finetune` prints the run's planned jobs, core-hours and GPU-hours, `task workflow:doctor -- --gpu` asks a GPU node for its GPU and the precision and block limit `auto` picks there, and `task workflow:clean -- --yes` removes what a run can remake (simulations, blocks, caches, trainer state) once its results are copied back.

### A run in a new folder

`ROOT=` starts a run in a folder of its own, and `REF=` runs a pushed branch or commit from a worktree of its own beside the checkout:

```bash
task workflow:train REF=main ROOT=bdbv-rounds-new
task workflow:status ROOT=bdbv-rounds-new
task workflow:dashboard ROOT=bdbv-rounds-new
task workflow:stop ROOT=bdbv-rounds-new
task workflow:results ROOT=bdbv-rounds-new
```

- A folder name, or a path from `~`, is under the home folder on the cluster.
- A branch behind GitHub's is GitHub's, so `REF=main` is what has been merged. The submit prints the commit.
- The controller and all its jobs use the `ROOT` given, and `config/local.env` on the cluster stays as it is. Do not change its `ROOT` while a run started without `ROOT=` is live, as that run still reads it.
- A setting in `config/local.env` with the old folder written out in full would not follow, so the submit refuses it. Write it with `$ROOT`.
- The submit first brings the finished simulation rounds of the `ROOT` in `config/local.env`, never the held-out one, so they are not simulated again. Nothing is submitted if a copy fails, and the same command carries on from there. For another folder's rounds, run `task workflow:copy-sims FROM=<old ROOT> ROOT=<new ROOT>` first.
- Rounds are brought whatever code made them. After a change to the simulator, name the new folder as `ROOT` in `config/local.env` instead, and none are brought.
- If another folder's run is live, the new controller waits for its controller and jobs to end, however they end, then starts by itself. The submit lists them.
- Without `ROOT=`, each command acts on the folder in the cluster's `config/local.env`.
- `results` copies into the laptop's own `ROOT`, and stops if a run of the same name there has other settings. Move that run aside first.
- `REF` needs no controller to end first, as the checkout stays where it is.

## Share your dashboard

`task workflow:dashboard-publish` puts a copy of your run's dashboard on the project's site, without anything private.

1. Set `DASHBOARD_NAME=<name>` in the laptop's `config/local.env`, a short name for your cluster.
2. Sign `gh` in with an account that can write to the repository.
3. Run `task workflow:dashboard-publish DRY_RUN=1` to check the copy, then again without `DRY_RUN=1` to upload it.

It is at `https://samabbott.co.uk/bdbv-hub-modelling/dashboard/<name>/` a few minutes later, and [the dashboards page](https://samabbott.co.uk/bdbv-hub-modelling/dashboard/) links it.
Add `EVERY=60` to update it every hour until the run ends, in a terminal or tmux on a machine that stays awake.
With `DASHBOARD_EVERY=60` in `config/local.env`, `task workflow:all` does it for you while it waits for the run.

## Settings

Each goes in the cluster's `config/local.env`.

| Setting | Default | When to change it |
|---|---|---|
| `SLURM_SCORING` | `gpu`: one GPU job a checkpoint, its scoring units each run whole in turn, and one GPU job for each Chronos-3 size's zero-shot units; the baselines on CPUs | `gpu-shards` (each scoring shard a GPU job of its own) on a cluster with many free GPUs; `cpu` (the CPU nodes, 4 shards a job) where GPUs are scarce |
| `SLURM_SIM_CORES` | 40 cores for simulation at once: jobs of 10 consecutive batches on 5 cores, so 8 jobs | A multiple of 5; lower when the cluster is busy. The doctor prints the jobs and their memory |
| `SLURM_JOBS` | 32 jobs queued or running | To the site's per-user limit; the doctor warns if the site allows fewer |
| `SLURM_TRAINER` | `run`: one GPU job a run, for every checkpoint | `segment` (one job a segment) where long GPU jobs are not allowed |
| `HPC_SHARE` | `large`: two CPU nodes' cores and two GPUs, one kept for scoring (`SLURM_SCORE_GPUS`) | `normal`: one node's cores and one GPU, where GPUs are scarce; scoring then queues for any free GPU |
| `PARALLEL_RUNS` | 1 trainer at once, beside the scoring's GPU | Up to one a run, to train runs at once while GPUs are idle; also `task workflow:train PARALLEL_RUNS=<n>` |
| `CONTROLLERS` | 2: a second controller queued behind the first, to carry the run on | More for a run that may outlast two time limits; 1 for none behind it |
| `MAX_CORES`, `MAX_GPUS` | from `HPC_SHARE` | To set the share outright |
| `SLURM_NICE` | none | A `--nice` for every job, to yield to others |
| `SCRATCH` | the node's `TMPDIR` | The site's scratch folder for each job's temporary files |
| `SNAKEMAKE_PROFILE` | `workflow/profiles/slurm` | A copy of the profile, to change threads, memory or time limits |

A simulation job runs 16 batches of 20 simulations, one core each.
A batch takes a median of about 7.5 minutes and peaks at 2.3 to 7.7 GB (simulator v2), so 8 jobs (128 cores) make 8,000 simulations in about 50 core-hours, 25 to 40 minutes of wall time.
The cap is a Snakemake resource (`sim_slots`, 16 a job), so the run never holds more.

Time limits are each rule's `runtime` (minutes) in `workflow/profiles/slurm/config.yaml`, a few times what it was seen to take, so a job that hangs is ended.
The trainer asks for the GPU partitions' 3 days and ends a part at a checkpoint before them; the next part resumes.
A scoring unit's limit is in its rule: as one GPU job a checkpoint, the job's limit is the sum of its units', which ends an hour before the tightest GPU partition's limit.
To change limits, threads or memory, copy `workflow/profiles/slurm` outside the repository, edit its `set-resources` and `set-threads`, and set `SNAKEMAKE_PROFILE` to the copy.
The account, partitions file, share and caps still come from `config/local.env`.

## What runs where

| Job | Asks for | Partition |
|---|---|---|
| Controller (Snakemake), its target again while work is left, so each run of `train_runs` trains in its turn; it stops once a pass fails, plans nothing, or leaves the same jobs planned, and records how it ended in `<ROOT>/logs/controller-state.json` (`hpc.py controller`) | 1 core, 8 GB, 14 days or the CPU partitions' shortest limit (7 days without `SLURM_PARTITIONS`) | the site's default |
| Simulation batches | 16 a job, one core and each batch's measured peak memory | CPU |
| Trainer (`train_run`), one a run, `PARALLEL_RUNS` at once, from when its first segment's batches exist; it streams the later ones as they land | one GPU and 8 cores, the GPU partitions' 3 days | any GPU partition listed |
| Wait for each checkpoint (`await_segment`), from when its segment's batches exist; it gives up after 15 minutes with no trainer queued or running | nothing: it runs in the controller | none |
| A checkpoint's scoring (`SLURM_SCORING=gpu`) | one GPU, the largest shard's memory and cores, the sum of the shards' runtimes | GPU |
| A reference's scoring, a BDBV check model's forecasts | as a checkpoint's | GPU |
| Joins, summaries and reports | one core and their measured memory | CPU |

A checkpoint's scoring job holds its validation loss, 7-day check, validation forecasts, synthetic validation, German and Ebola shards.
It runs them one at a time on its GPU, each as the same command as a job of its own, so the results are the same.
Each shard's output is written as it ends, so the dashboard shows it before the job ends.
The controller also writes the dashboards' snapshot (`<ROOT>/reports/dashboard-snapshot/`) every 5 minutes at the lowest priority, each build in a process of its own, under 1 GB.
Each build's time and outcome is logged in `<ROOT>/dashboard/serve.log`.
A build that fails, or runs past 2 hours and is ended, keeps the last snapshot, which its `build.json` marks stale, and `task workflow:dashboard` says so.
With a GPU kept for scoring (`HPC_SHARE=large`, the default), the run's GPU jobs in flight are its two GPUs: the trainer on one, the scoring and reference jobs in turn on the other.
With none kept (`HPC_SHARE=normal`, or `SLURM_SCORE_GPUS=0`), they are at most half its jobs, queued for any free GPU, so the CPU jobs keep the rest.
Precision `auto` picks bf16 on an A40.

## On a shared cluster

- The login node runs only the set-up, the doctor, the data fetches and the submit; where a job may not submit jobs, the controller runs there under `nice -n 19` instead, and says so.
- Small jobs go together: 16 simulation batches a job, and a checkpoint's scoring shards in one job.
- Each job makes its own temporary folder under `SCRATCH` and removes it when it ends, failed or not.
- The doctor reads your Slurm limits and warns if the run would pass them, and flags any ungrouped rule measured under 5 minutes a job.
- `task workflow:clean -- --yes` removes what a run can remake once `task workflow:results` has brought home what it keeps.
- The login node checks the code with git at each submit and passes the commit to every job, so the nodes need no git; a simulation batch refuses to run if the simulator differs from it.
- No GitHub token is needed: the hub's data comes over git and raw URLs.
  If you want one, to lift the release listings' rate limit, make it read-only for public repositories, store it with `gh auth login --with-token` on the login node, and never put it in `config/local.env`, a profile or a job's environment.

## Troubleshooting

- **No Slurm association, or an invalid account**: set `SLURM_ACCOUNT` to an account you may charge, from `sacctmgr -n -p show assoc where user=$USER format=account,partition,qos`, or ask the site to add you.
- **A partition refused, or a job pending with `PartitionTimeLimit` or `ReqNodeNotAvail`**: the partitions file must name only partitions your account may use, with each `max_runtime`, `max_mem_mb`, `max_threads` and `max_gpu` at or below what `sinfo` shows.
- **Out of memory**: a job ended `OUT_OF_MEMORY` runs again with twice its memory, twice at most (`retries` in the profile), a simulation batch once.
  A checkpoint's scoring job then runs only the shards that had not finished.
  Snakemake removes the outputs of a failed group job, the finished shards' too, so each shard keeps hard links to its outputs once it ends well, under `<ROOT>/.score-here/kept/`, and the retry puts them back (`flowlib.claims.kept`).
  A kept shard serves only a retry in the same run, with the same command and inputs, and only if its files are unchanged.
  No retry asks for more than the largest `max_mem_mb` in the partitions file.
  A rule with no measured peak asks for an estimate (`CLUSTER_FLOOR_MB` in `workflow/flowlib/memory.py`): the BDBV check shards of a Chronos-3 model 32 GB (a baseline's ask for their own peak, under 1 GB), their join 8 GB and the Ebola reference unit 16 GB and a run's Ebola forecast shards 32 GB, twice what each ran out at, a run's Ebola skill 4 GB, twice its measured peak, and the German shards 16 GB, above the 10.1 GB one peaked at, and the German gathers 4 GB, twice the request one ran out at.
  If a rule keeps running out, give it more `mem_mb` in a copy of the profile (`SNAKEMAKE_PROFILE`).
- **A stopped controller with the trainer still running**: `task workflow:train` (or `task workflow:<run>`) cancels any old scoring jobs and submits the new controller to start once the old sims and trainer end (`--dependency=afterany`), printing both sets of ids.
  To start sooner, cancel the trainer on the login node, and the next part resumes from its last save:

  ```sh
  squeue -u "$USER" -h -o "%i %k" | grep rule_train_run
  scancel <job-id>
  ```

- **The controller cannot read its jobs' states** (`sacct` fails on the compute nodes): add `slurm-status-command: squeue` to a copy of the profile.
- **`flock: command not found` in a scoring job's log**: the nodes lack util-linux's `flock`, which runs a checkpoint's shards in turn; set `SLURM_SCORING=gpu-shards`.
