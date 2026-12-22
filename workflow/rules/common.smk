# Shared settings and helper functions of the workflow's rules, kept
# apart from the rules themselves (rules/*.smk). Machine settings come
# from config/local.env (flowlib.localconfig).

import functools
import hashlib
import json
import shlex
import time
import tomllib
from types import SimpleNamespace

from flowlib import (
    claims,
    codestate,
    compute,
    evaluations,
    runs,
    hosts,
    localconfig,
    machine,
    manifest,
    memory,
    notify,
    progress,
    releases,
    rounds,
    scoring,
    segments,
    simulator,
    training,
    trainrun,
    variants,
    zenodo,
)

from nowcastfoundation.sidecar import SIDECAR, VALIDATION_SET

localconfig.check()
LOCAL = localconfig.read()
# This machine's ROOT, under which a scoring shard's claim is kept, so a
# helping machine never runs a shard a job here runs (flowlib.claims).
ROOT_DIR = LOCAL["ROOT"]
# A cluster holds each job to its request: there a measured rule asks for
# at least its peak (flowlib.memory.cluster_mb).
ON_CLUSTER = (LOCAL.get("COMPUTE") or "single") not in compute.MODES
# There no retry asks for more than the site's largest node
# (flowlib.compute.node_mem_mb), where its partitions file says.
memory.NODE_MB = (
    compute.node_mem_mb(LOCAL.get("SLURM_PARTITIONS")) if ON_CLUSTER else None
)
# A run on this machine holds its jobs together to its memory budget
# when the command line gives none (flowlib.machine.pool_mem_mb), so a
# bare `snakemake` call, such as a paper build's, never runs jobs past it.
if (_pool_mb := machine.pool_mem_mb(LOCAL, workflow.global_resources)) is not None:
    workflow.register_resource("mem_mb", _pool_mb)


def cluster_rule(rule):
    """`rule` on a cluster, whose measured peak its jobs ask for at least;
    None elsewhere (`memory.from_benchmark`'s `cluster`)."""
    return rule if ON_CLUSTER else None


# How a Slurm run trains (flowlib.compute.slurm_trainer): one job a run
# (rule train_run) under SLURM_TRAINER=run, its default; one job a
# segment (rule train_segment) otherwise and off Slurm.
TRAINS_BY_RUN = compute.trains_by_run(LOCAL)
# A Slurm GPU job's partitions: every GPU partition of the site's file,
# so it starts on whichever frees a GPU first (flowlib.compute).
GPU_PARTITIONS = compute.gpu_partitions(LOCAL)


# Each scoring shard rule's group (flowlib.compute.score_group): on Slurm
# with SLURM_SCORING=gpu, one GPU job a checkpoint or reference, its
# shards in turn (turn_shell); with cpu, 4 German or Ebola shards a job
# (the profile's group-components); else none, one shard a job.


def score_group(key, cpu=False):
    """A scoring shard rule's `group:` (flowlib.compute.score_group)."""
    return compute.score_group(LOCAL, key, cpu=cpu)


def germany_group():
    """score_germany_shard's group: a reference label in its size's
    zero-shot job, a released checkpoint's in its own; on CPUs, 4 shards
    to a job (flowlib.compute.score_group)."""
    got = zero_shot_group(lambda wc: scoring.reference_size(wc.label))
    if not callable(got):
        return score_group("germany", cpu=True)
    return lambda wc: got(wc) or compute.GPU_SCORE_GROUPS["germany"].format(
        label=wc.label
    )


def zero_shot_group(size_of):
    """A zero-shot unit's `group:`: its size's GPU job, the size from
    `size_of` a job's wildcards (flowlib.compute.score_group)."""
    return compute.score_group(LOCAL, "zero_shot", size=size_of)


def turn_shell(command):
    """A scoring shard rule's `shell:`, its turn on its group job's GPU
    and kept for a retry of the job where grouped
    (flowlib.compute.turn_shell)."""
    return compute.turn_shell(LOCAL, command, ROOT_DIR)


def gpu_turn():
    """A scoring shard's turn on its group job's GPU where grouped
    (flowlib.compute.GPU_TURN). Spread into a rule's resources."""
    return {compute.GPU_TURN: 1} if compute.grouped_gpu(LOCAL) else {}


def gpu_partition(gpu):
    """A job's `slurm_partition` where it takes `gpu` GPUs on Slurm and
    the site has several GPU partitions; else none, and the plugin picks
    one. Spread into a rule's resources."""
    return {"slurm_partition": GPU_PARTITIONS} if gpu and GPU_PARTITIONS else {}


def cluster_mb(rule):
    """The memory `rule`'s jobs ask for on a cluster, doubled at each
    attempt (flowlib.memory.per_attempt), else 0."""
    return memory.per_attempt(memory.cluster_mb(rule)) if ON_CLUSTER else 0


def slurm_grows(mb):
    """`mb` (MB) on one machine; on a cluster, doubled at each attempt
    (flowlib.memory.per_attempt), so a retry after running out asks for
    more."""
    return memory.per_attempt(mb) if ON_CLUSTER else mb


# A variant's overlay and its runs' names, and the runs to train, from
# VARIANT and RUNS (task options; flowlib.variants), checked against the
# schema again; every job reads the same, passed in its environment.
if LOCAL["VARIANT"] or LOCAL["RUNS"]:
    config.update(variants.apply(config, LOCAL["VARIANT"], LOCAL["RUNS"].split()))
    validate(config, "../schemas/config.schema.yaml")
    os.environ.update({"VARIANT": LOCAL["VARIANT"], "RUNS": LOCAL["RUNS"]})
    workflow.register_envvars("VARIANT", "RUNS")
# The German triangle at packages/nowcastgermany/config/germany.toml's commit
# (`germany_triangle`),
# which the German scoring units and the real-data blocks read.
GERMANY_TRIANGLE = f"{LOCAL['ROOT']}/{scoring.GERMANY_TRIANGLE}"
# The Sierra Leone Ebola line list, committed in data/sierra-leone-ebola/
# (`[realdata_sierra_leone]` in packages/nowcastfoundation/config/
# finetune.toml), which the real-data blocks and the delay reference read.
SIERRA_LEONE_LINELIST = tomllib.loads(
    Path("packages/nowcastfoundation/config/finetune.toml").read_text()
)["realdata_sierra_leone"]["path"]


def data_key(path):
    """The key file of committed data `path`'s content (`scoring.key_file`).

    A rule reads committed data as `ancient(path)` beside this key. A
    checkout dates its files when it writes them, so a newer file is no
    change to outputs made from it before or on another machine (the
    HPC's, brought home by `results`); other content is another key,
    dated now, and the rule reruns once.
    """
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
    name = f"data-{Path(path).stem}"
    return scoring.key_file(f"{LOCAL['ROOT']}/keys", name, digest)


# The BDBV foundation-model check's folder (rules/report.smk).
FTC_DIR = f"{LOCAL['ROOT']}/hub/ft-check"
# The training blocks every run cuts, kept once for all runs that cut the
# same (nowcastfoundation.finetune.blockstore).
BLOCK_STORE = f"{LOCAL['ROOT']}/blocks"
# The batch `finetune.batch_size: auto` timed on each card, for every run.
BATCH_CACHE = f"{LOCAL['ROOT']}/batches.json"


def ft_check_page(ckpt):
    """The BDBV check page of one fine-tuned checkpoint."""
    return f"{FTC_DIR}/{ckpt}/bdbv-ft-check-{ckpt}.html"


def ft_check_released(wc=None):
    """The BDBV check page of every released checkpoint of the trained
    runs: each segment or interim checkpoint with a published.json."""
    import glob

    pages = []
    for run in TRAINING.trained_runs():
        # A real-only run trained on BDBV: its checkpoints have no check.
        if TRAINING.runs[run].real:
            continue
        for path in sorted(
            glob.glob(f"{TRAINING.dir}/{run}/train/**/published.json", recursive=True)
        ):
            tag = json.loads(Path(path).read_text()).get("hash")
            if tag:
                pages.append(ft_check_page(f"slots-{tag}"))
    return pages


def released_ft_check_page(wc):
    """The BDBV check page of saved checkpoint `ck` of the run."""
    settings = Path(train_dir(wc.run), wc.ck, "settings.json")
    return ft_check_page(f"slots-{json.loads(settings.read_text())['hash']}")


def ft_check_record(wc):
    """The release record of a BDBV check forecast's checkpoint, when it
    is one of any run's saved checkpoints, so it is released before it is
    forecast."""
    import glob

    if not wc.fmodel.startswith("ft-slots-"):
        return []
    key = wc.fmodel.removeprefix("ft-slots-")
    for run in TRAINING.runs:
        if TRAINING.runs[run].real:
            continue
        train = train_dir(run)
        for settings in [
            *glob.glob(f"{train}/n*/settings.json"),
            *glob.glob(f"{train}/interim/*/settings.json"),
        ]:
            if json.loads(Path(settings).read_text()).get("hash") == key:
                return str(Path(settings).with_name("published.json"))
    return []


TARGETS = LOCAL["TARGETS"].split()
# The tools the shell rules call (envs/tools.yaml).
TOOLS_ENV = "../envs/tools.yaml"


# A mailbox line, when NOTIFY is set.
say = functools.partial(notify.post, cfg=LOCAL)


# From simulate.smk (flowlib.rounds).

ROUNDS = rounds.Rounds(config, LOCAL, rules)
SIM = ROUNDS.sim
ROUNDS_DIR = ROUNDS.dir
REMOTE = ROUNDS.remote
REMOTE_ROUNDS = ROUNDS.remote_dir
GRID_FILE = ROUNDS.grid_file
seeds_of = ROUNDS.seeds_of
round_of = ROUNDS.round_of
here = ROUNDS.here
batch_files = ROUNDS.batch_files
round_records = ROUNDS.round_records
round_sims = ROUNDS.round_sims
round_sources = ROUNDS.round_sources
summary_sources = ROUNDS.summary_sources
write_record = ROUNDS.write_record
mark_ready = ROUNDS.mark_ready
push_record = ROUNDS.push_record


def batch_tmp(wc, output):
    """A simulation batch's temporary folder: in the Slurm job's own
    TMPDIR (flowlib.compute.slurm_args), else beside the batch."""
    if LOCAL["COMPUTE"] == "slurm":
        return f'"${{TMPDIR:-/tmp}}/bdbv-sim-r{wc.round}-{wc.seed}"'
    return f"{Path(output.counts).parent}/tmp/{wc.seed}"


def batch_summary(wc, output):
    """On Slurm, the arguments of workflow/scripts/summarise_batch.py,
    which writes a batch's dashboard summary in its job, so the
    dashboard computes none; elsewhere, and for the grid's test round,
    which the dashboard never shows, none."""
    test = (config.get("grid_rounds") or {}).get("test_round")
    if LOCAL["COMPUTE"] != "slurm" or str(test) == str(wc.round):
        return ""
    cache = f"{LOCAL['DASHBOARD_ROOT']}/dashboard/sims"
    return f"{Path(output.counts).parent} {wc.seed} {cache} {GRID_FILE}"


def sim_chunk_rounds():
    """The rounds whose batches may go a chunk to a job: those to make,
    and those of the trained runs on this machine's rounds."""
    out = set(config["rounds"] or [])
    for run in TRAINING.trained_runs():
        there = TRAINING.runs[run]
        if there.real or there.ft["sims_from"] != "local":
            continue
        seeds = [
            *TRAINING.training_seeds(run),
            *TRAINING.held_seeds(run),
            *TRAINING.validation_seeds(run),
        ]
        out |= {ROUNDS.round_of(s) for s in seeds}
    return out


def chunk_seed_shell(seed, wc, params):
    """One batch of a simulate_chunk job, as simulate_batch
    runs it, in the job's own TMPDIR, checked, linked into the runs that
    read it and summarised as it lands."""
    q = shlex.quote
    sims = str(params.sims)
    log = f"{sims}/logs/{seed}.log"
    tmp = f'"${{TMPDIR:-/tmp}}/bdbv-sim-r{wc.round}-{seed}"'
    links = " ".join(q(x) for x in TRAINING.batch_links(seed))
    test = (config.get("grid_rounds") or {}).get("test_round")
    summary = (
        ""
        if str(test) == str(wc.round)
        else f"{sims} {seed} {LOCAL['DASHBOARD_ROOT']}/dashboard/sims {GRID_FILE}"
    )
    return f"""
        set -e
        uv=$(command -v uv)
        [ -s {log} ] && mv {log} {sims}/logs/{seed}.first.log
        tmp={tmp}
        rm -rf "$tmp" && mkdir -p "$tmp"
        trap 'rm -rf "$tmp"' EXIT
        TMPDIR="$tmp" ENW_DRAWS={params.draws} JAX_PLATFORMS=cpu {params.jax_env} \
            XLA_FLAGS=--xla_cpu_multi_thread_eigen=false \
            workflow/scripts/timed.sh \
            "$uv" run --frozen python -m nowcastfoundation.simulator \
            {params.grid} {params.batch} {seed} {sims} >{log} 2>&1
        gzip -t {sims}/counts-{seed}.csv.gz
        for to in {links}; do
            "$uv" run --frozen python workflow/flowlib/links.py \
                {sims}/counts-{seed}.csv.gz {sims}/settings-{seed}.csv "$to"/
        done
        if [ -n "{summary}" ]; then
            "$uv" run --frozen python workflow/scripts/summarise_batch.py \
                {summary} >>{log} 2>&1
        fi
    """


def simulate_chunk_run(params, wildcards, threads, log):
    """Rule simulate_chunk's job: the simulator checked once
    (flowlib.codestate), then its batches `threads` at once, each landing
    as it finishes; it fails if any failed, once all have ended."""
    from concurrent.futures import ThreadPoolExecutor

    check = subprocess.run(
        [
            "uv", "run", "--frozen", "python", "workflow/flowlib/codestate.py",
            "simulator", params.grid,
        ],
        capture_output=True, text=True,
    )  # fmt: skip
    if check.returncode:
        for path in log:
            Path(path).write_text(check.stdout + check.stderr)
        raise RuntimeError("the simulator differs from the planned commit")
    subprocess.run(
        [
            "workflow/scripts/trim_jax_cache.sh",
            str(params.jax_cache),
            str(params.jax_cache_gb),
        ],
        check=True,
    )

    def one(seed):
        return subprocess.run(
            ["bash", "-c", chunk_seed_shell(seed, wildcards, params)]
        ).returncode

    with ThreadPoolExecutor(threads) as pool:
        codes = dict(zip(params.seeds, pool.map(one, params.seeds)))
    failed = [s for s, c in codes.items() if c]
    if failed:
        raise RuntimeError(f"simulation batches {failed} failed")


# The code every job runs: read with git here, where the run plans the
# jobs (the login node on a cluster), once per invocation, and passed to
# each job in its environment, so a node needs no git (flowlib.codestate).
CODE = codestate.resolve(
    workflow.is_main_process, Path(workflow.basedir).parent, GRID_FILE
)
if CODE is not None:
    os.environ.update(CODE.env())
    workflow.register_envvars(*codestate.NAMES)
# The run, named once by the Snakemake that plans the jobs and passed to
# each: a grouped GPU job's retry puts back only shards kept in this run
# (flowlib.claims.kept).
if workflow.is_main_process:
    os.environ[claims.RUN] = f"{time.time_ns()}-{os.getpid()}"
workflow.register_envvars(claims.RUN)
# A Slurm job's own temporary folder goes under SCRATCH (the profile's
# `precommand`), the local config's or the site's.
if LOCAL["SCRATCH"]:
    os.environ.update({"SCRATCH": LOCAL["SCRATCH"]})


# From finetune.smk and evaluate.smk (flowlib.training): the fine-tuning
# runs (`runs` in workflow/config.yaml, flowlib.runs); each run's rules
# take the {run} wildcard, and its files are in <ROOT>/runs/<run>/.

TRAINING = training.Training(config, LOCAL, ROUNDS)


def record_variant():
    """Have each run this invocation trains record its variant, commit and
    overlay (<run>/variant.json): from `onstart`, so a dry run writes
    nothing."""
    if LOCAL["VARIANT"] and CODE is not None:
        for run in TRAINING.trained_runs():
            variants.record(TRAINING.runs[run].dir, LOCAL["VARIANT"], CODE.commit)


batch_priority = TRAINING.batch_priority
RUNS = TRAINING.runs
RUNS_DIR = TRAINING.dir
RUN = f"{RUNS_DIR}/{{run}}"
TRAIN = f"{RUN}/train"
EVALUATE_PY = "uv run --group chronos python workflow/scripts/evaluate_offloaded.py"
CHECKPOINT_PRIORITY = compute.CHECKPOINT_PRIORITY
EVALUATION_PRIORITY = compute.EVALUATION_PRIORITY
NOWCAST_PRIORITY = compute.NOWCAST_PRIORITY
REFERENCE_PRIORITY = compute.REFERENCE_PRIORITY
TRAIN_PRIORITY = compute.TRAIN_PRIORITY
HANDOFF_PRIORITY = compute.HANDOFF_PRIORITY
trained_runs = TRAINING.trained_runs
run_of = TRAINING.run_of
train_dir = TRAINING.train_dir
ft = TRAINING.ft
local_or_ft = TRAINING.local_or_ft
segment_copy_back = TRAINING.segment_copy_back
saved = TRAINING.saved
first_prefix = TRAINING.first_prefix
earlier_settings = TRAINING.earlier_settings
evaluate_inputs_from = TRAINING.evaluate_inputs_from
offloaded = TRAINING.offloaded
selection_inputs = TRAINING.selection_inputs
selected = TRAINING.selected
validation_set_key = TRAINING.validation_set_key
check_report = TRAINING.check_report
training_seeds = TRAINING.training_seeds
held_range = TRAINING.held_range
listed_batches = TRAINING.listed_batches
segment_inputs = TRAINING.segment_inputs
run_inputs = TRAINING.run_inputs
await_inputs = TRAINING.await_inputs
fetch_source = TRAINING.fetch_source
finetune_inputs = TRAINING.finetune_inputs
published_checkpoints = TRAINING.published_checkpoints


wildcard_constraints:
    run="[^/]+",


# The runs on real data alone (`data: real`) train with their own rule
# (rules/realdata.smk, `train_real`), the others with `train_segment`.
_REAL = "|".join(re.escape(r) for r in TRAINING.real_runs())
REAL_RUN = f"(?:{_REAL})" if _REAL else "(?!)"
# A run wildcard is always followed by "/" in the paths.
SIM_RUN = f"(?!(?:{_REAL})/)[^/]+" if _REAL else "[^/]+"


# From score.smk (flowlib.scoring).

SCORING = scoring.Scoring(config, LOCAL, TRAINING, checkpoints)
SC = SCORING.sc
CACHE = SCORING.cache
UNIT_THREADS = SCORING.unit_threads
SCORE_WORKERS = SCORING.score_workers
UNIT_MEMORY = SCORING.unit_memory_floor()
GERMANY_SHARDS = SCORING.germany_shard_count
NOWCAST_SHARD_COUNT = SCORING.nowcast_shard_count
german_nowcasts = SCORING.german_nowcasts
# Written as the workflow is read, before the DAG lists the keys folder.
NOWCAST_KEY = SCORING.nowcast_key_input()
germany_shards = SCORING.germany_shards
NOWCAST_WORKERS = SCORING.nowcast_workers
NOWCAST_MEMORY = SCORING.nowcast_memory_floor()
nowcast_shard = SCORING.nowcast_shard
nowcast_env = SCORING.nowcast_env
# A reference's models that need no GPU, forecast on CPUs first.
cpu_shards = SCORING.cpu_shards
cpu_unit_env = SCORING.cpu_unit_env
CPU_SHARDS = scoring.CPU_SHARDS
# A unit run after its shards finds every date done: one process, small.
JOIN_MEMORY = 2048
EVALUATION_THREADS = SCORING.evaluation_threads
EVALUATION_MEMORY = SCORING.evaluation_memory_floor()
EVAL_SHARDS = SCORING.eval_shards
base_shards = SCORING.base_shards
checkpoint_shards = SCORING.checkpoint_shards
FORECAST = SCORING.forecast
CHECKPOINT_FORECAST = SCORING.checkpoint_forecast
GERMANY_FORECAST = SCORING.germany_forecast
CHECK_FORECAST = SCORING.check_forecast
# The card memory (MB) a trainer plans in where scoring shares its card
# (flowlib.gpushare), 0 for all of it: its `gpu_mem_mb` claim and its
# TRAINER_GPU_MB.
TRAINER_GPU_MB = SCORING.trainer_gpu_mb()
TRAINER_GPU_ENV = f"TRAINER_GPU_MB={TRAINER_GPU_MB} " if TRAINER_GPU_MB else ""
# This machine's trainer speed settings (flowlib.machine.trainer_speed_env),
# beside it in the trainer's environment.
TRAINER_SPEED_ENV = machine.trainer_speed_env(LOCAL)
GERMANY_UNIT = scoring.GERMANY_UNIT
NOWCAST_SHARDS = scoring.NOWCAST_SHARDS
EVALUATE = scoring.EVALUATE
newest_first = compute.newest_first
checkpoint_labels = SCORING.checkpoint_labels
unit_priority = SCORING.unit_priority
ft_check_priority = SCORING.ft_check_priority
unit_env = SCORING.unit_env
checkpoint_env = SCORING.checkpoint_env
germany_env = SCORING.germany_env
join_env = SCORING.join_env
check_env = SCORING.check_env
evaluation_priority = SCORING.evaluation_priority
base_priority = SCORING.base_priority
unit_rows = SCORING.unit_rows
unit_shell = SCORING.unit_shell
run_scores_dir = SCORING.run_scores_dir
run_prefixes = SCORING.run_prefixes
run_units = SCORING.run_units
references = SCORING.references
run_references = SCORING.run_references
report_names = SCORING.report_names
run_scores = SCORING.run_scores
finetune_scores = SCORING.finetune_scores
table_inputs = SCORING.table_inputs
unit_stamps = SCORING.unit_stamps
land_tables = SCORING.land_tables


# The validation simulations a checkpoint is scored on (evaluate.smk's
# validation rules).
VALIDATION = SC["validation"]


def validation_scored_seeds(run):
    """The validation seeds whose batches hold the scored simulations."""
    seeds = TRAINING.validation_seeds(run)
    return seeds[: -(-VALIDATION["outbreaks"] // SIM["batch"])]


def validation_sims(wc):
    """The run's batches of those seeds (rule fetch_batch)."""
    return run_validation_sims(wc.run)


def run_validation_sims(run):
    """Run `run`'s batches of its scored validation seeds."""
    return [
        f"{RUNS[run].dir}/sims/{kind}-{seed}.{ext}"
        for seed in validation_scored_seeds(run)
        for kind, ext in (("counts", "csv.gz"), ("settings", "csv"))
    ]


# The jobs each validation forecast (a checkpoint's, zero-shot's) is
# made in (`score.validation.shards`, VALIDATION_SHARDS), and a shard's
# least memory: one runner process with Chronos-3 and every scored
# seed's counts, however few its outbreaks, as a validation forecasts
# job takes (rule validation_forecasts_base's peak, padded).
VALIDATION_SHARDS = SCORING.validation_shards
# The shards the synthetic references' nowcasts are fitted in, and the
# random walk nowcast is forecast in, on CPUs.
SYNTHETIC_NOWCAST_SHARDS = SCORING.synthetic_nowcast_shard_count
VALIDATION_MEMORY = memory.padded(3264)
# A shard's worker processes, each a runner process, on a GPU of its own
# (flowlib.compute.GPU_SYNTHETIC_WORKERS); its threads, one a worker at
# least, and its least memory, one runner process a worker.
SYNTHETIC_WORKERS = SCORING.synthetic_workers
SYNTHETIC_THREADS = SCORING.synthetic_threads
SYNTHETIC_MEMORY = VALIDATION_MEMORY * SYNTHETIC_WORKERS
# Their join streams the shards' rows: one small process.
VALIDATION_GATHER_MEMORY = slurm_grows(1024)
# Zero-shot Chronos-3 on the validation simulations is the same for
# every run scored on them, so it is made once for them all, outside the
# runs' folders, keyed by what it forecasts (`zero_shot_key`).
ZERO_SHOT_DIR = f"{Path(RUNS_DIR).parent}/validation-synthetic"
ZERO_SHOT = f"{ZERO_SHOT_DIR}/zero-shot-{{key}}"
ZERO_SHOT_MODEL = runs.ZERO_SHOT_MODEL


def zero_shot_key(run, model=ZERO_SHOT_MODEL):
    """The key of a zero-shot model's forecasts of run `run`'s validation
    simulations: its scored seeds, outbreaks, draws and model, and the
    run's Chronos-3 size where it is not the default
    (`flowlib.runs.zero_shot_key`, which the dashboard reads too)."""
    return runs.zero_shot_key(RUNS[run], config, model)


def zero_shot_run(key, model=ZERO_SHOT_MODEL):
    """The run whose simulations a zero-shot model's `key` reads: the
    first trained run on them (`trained_runs`), else the first other
    simulated run. The runs' batches are the same rounds' (rule
    fetch_batch)."""
    for run in dict.fromkeys([*trained_runs(), *RUNS]):
        if not RUNS[run].real and zero_shot_key(run, model) == key:
            return run
    raise ValueError(f"No simulated run is scored on {model} {key}.")


def zero_shot(run):
    """Zero-shot's forecasts of run `run`'s validation simulations."""
    return f"{ZERO_SHOT.format(key=zero_shot_key(run))}/zero-shot.csv.gz"


# Further zero-shot models on the validation simulations, each a
# reference row beside zero-shot, in a folder of its own: by the
# folder's prefix, its model.
REFERENCE = f"{ZERO_SHOT_DIR}/{{prefix}}-{{key}}"
REFERENCE_MODELS = {
    "baselinenowcast-zero-shot": "foundation_zeroshot_baselinenowcast",
}
# The random walk nowcast on them, a further reference row, forecast on
# the CPU: one for every size, as it has no Chronos-3.
RANDOM_WALK = "randomwalknowcast"
UNTUNED_MODELS = {**REFERENCE_MODELS, RANDOM_WALK: RANDOM_WALK}


def reference_key(run, prefix):
    """The key of reference `prefix`'s forecasts (`zero_shot_key`)."""
    return zero_shot_key(run, UNTUNED_MODELS[prefix])


def reference_run(prefix, key):
    """The run whose simulations reference `prefix` `key` reads."""
    return zero_shot_run(key, UNTUNED_MODELS[prefix])


def untuned_references(run):
    """The further untuned models' forecasts of run `run`'s validation
    simulations."""
    return [
        f"{REFERENCE.format(prefix=p, key=reference_key(run, p))}/forecasts.csv.gz"
        for p in UNTUNED_MODELS
    ]


def random_walks(wc=None):
    """The random walk nowcast's forecasts of the trained runs' validation
    simulations: `finetune` asks for them itself, so a finished score
    table without them is scored again."""
    return list(
        dict.fromkeys(
            f"{REFERENCE.format(prefix=RANDOM_WALK, key=key)}/forecasts.csv.gz"
            for run in TRAINING.turn_runs()
            if not RUNS[run].real and TRAINING.trainable(run)
            for key in [reference_key(run, RANDOM_WALK)]
        )
    )


def reference_shards(prefix, key):
    """Reference `prefix` `key`'s shard forecasts: a zero-shot model's
    `VALIDATION_SHARDS`, the random walk nowcast's
    `SYNTHETIC_NOWCAST_SHARDS`."""
    folder = f"{REFERENCE.format(prefix=prefix, key=key)}/shards"
    if prefix == RANDOM_WALK:
        return [f"{folder}/{k}.csv.gz" for k in range(SYNTHETIC_NOWCAST_SHARDS)]
    return synthetic_shards(folder)


def synthetic_shards(folder):
    """The runner's shard forecasts in `folder`, `VALIDATION_SHARDS` of
    them (rules validation_synthetic_shard, _base_shard)."""
    return [f"{folder}/{k}.csv.gz" for k in range(VALIDATION_SHARDS)]


def synthetic_outputs(forecasts):
    """The runner's forecasts `forecasts` and the files beside them
    (paperdata.synthetic.outputs, timings_file)."""
    stem = forecasts.removesuffix(".csv.gz")
    return {
        "forecasts": forecasts,
        "observations": f"{stem}-observations.csv",
        "factors": f"{stem}-factors.csv",
        "timings": f"{stem}-timings.csv",
    }


def synthetic_device(device):
    """The runner's device option: the CPU, else what torch finds."""
    return "cpu" if device == "cpu" else "auto"


# From realdata.smk: the runs on real data alone.
def realdata_inputs(wc=None):
    """What `finetune_realdata` asks of each real run: every checkpoint,
    its German unit, the run's tables and German report, the reported
    checkpoint's selection (its lowest validation loss on the validation
    real dates) and, once chosen, that checkpoint staged locally."""
    out = []
    for name in TRAINING.real_runs():
        run = RUNS[name]
        ns = run.ft["prefixes"]
        out += [f"{run.train}/n{n}/settings.json" for n in ns]
        out += [f"{run.dir}/scores/{GERMANY_UNIT}/n{n}.done" for n in ns]
        out += [
            f"{run.dir}/reports/checkpoint-scores.csv",
            f"{run.dir}/reports/horizon-scores.csv",
            f"{run.dir}/reports/german/index.html",
            TRAINING.selection(name),
        ]
        if (n := selected(name)) is not None:
            out.append(f"{run.train}/n{n}/published.json")
    return out


# The Hugging Face Hub upload (rules/publish.smk `publish_hf`).
def hf_repo():
    """The Hub repository `publish_hf` uploads to, from packages/nowcastfoundation/config/finetune.toml
    ([huggingface] repo); empty until one is chosen."""
    import tomllib

    conf = tomllib.loads(
        Path("packages/nowcastfoundation/config/finetune.toml").read_text()
    )
    return str(conf.get("huggingface", {}).get("repo", ""))


def hf_args():
    """`publish-hf`'s options: the repository, the scores, the Zenodo
    checkpoints record and the dry run."""
    hf = config["huggingface"]
    repo = hf_repo()
    args = [f"--repo {repo}"] if repo else []
    if hf["scores"]:
        args.append(f"--scores {hf['scores']}")
    # The card links the Zenodo checkpoints record once it is published.
    if doi := zenodo.concept_doi("checkpoints"):
        args.append(f"--checkpoints-doi {doi}")
    if hf["dry_run"] or not repo:
        args.append("--dry-run")
    return " ".join(args)


# The BDBV foundation-model check (report.smk's ft_check rules).
FTC = config["ft_check"]
FTC_SHARDS = FTC["shards"]
"""The jobs a check model's forecasts are split over, by release, on
CPUs; on a GPU of its own one (`ftc_shards`)."""


def check_on_gpu(fmodel):
    """Whether check model `fmodel` takes a GPU: Chronos-3 does, the
    baselines run on CPUs."""
    return CHECK_FORECAST.gpu and check_model(fmodel)[0].startswith("foundation")


def ftc_shards(fmodel):
    """The jobs check model `fmodel`'s forecasts are made in: one, whole,
    on a GPU of its own (`compute.whole_units`), else `FTC_SHARDS`."""
    return 1 if SCORING.whole(check_on_gpu(fmodel)) else FTC_SHARDS


def check_size(fmodel):
    """The size of a zero-shot check model on a GPU, whose forecasts join
    its size's zero-shot job; None for a fine-tuned or CPU one."""
    if fmodel.startswith("ft-") or not check_on_gpu(fmodel):
        return None
    return check_model(fmodel)[1]


def check_group():
    """ft_check_forecast_shard's group: a zero-shot model in its size's
    zero-shot job, a fine-tuned one in its own, a baseline in none."""
    got = zero_shot_group(lambda wc: check_size(wc.fmodel))
    if not callable(got):
        return got

    def group(wc):
        if not check_on_gpu(wc.fmodel):
            return None
        return got(wc) or compute.GPU_SCORE_GROUPS["check"].format(
            fmodel=wc.fmodel, key=wc.key
        )

    return group


def ft_check_checkpoint():
    """The fine-tuned checkpoint the check runs: the config's, else the one
    packages/nowcastfoundation/config/finetune.toml names, `latest` resolved to its release (read
    only when the check is asked for)."""
    from nowcastfoundation.forecaster import finetuned_label

    return FTC["checkpoint"] or finetuned_label()


def ft_check_key():
    """The code key every BDBV check forecast folder carries
    (`scoring.ft_check_key`), so a folder from other code is never used."""
    return scoring.ft_check_key()


def sized_model(model, size):
    """A check model's folder name at Chronos-3 size `size`: a Chronos-3
    model's `<model>-<size>` at a size other than the default, which
    forecasts at that size (`check_model`), else `model`."""
    if size == runs.SIZE or not model.startswith("foundation"):
        return model
    return f"{model}-{size}"


def check_model(fmodel):
    """The model and Chronos-3 size of a check forecast folder's name
    (`sized_model`); a fine-tuned checkpoint's (`ft-<ckpt>`) loads at the
    size its settings record."""
    if fmodel.startswith("ft-"):
        return FTC["finetuned"], runs.SIZE
    model, _, size = fmodel.rpartition("-")
    if model and size in runs.SIZES:
        return model, size
    return fmodel, runs.SIZE


def checkpoint_size(ckpt):
    """The size of a run's saved checkpoint `slots-<hash>` (its run's),
    the default for any other."""
    import glob

    key = ckpt.removeprefix("slots-")
    for run in TRAINING.runs:
        if TRAINING.runs[run].real:
            continue
        train = train_dir(run)
        for settings in [
            *glob.glob(f"{train}/n*/settings.json"),
            *glob.glob(f"{train}/interim/*/settings.json"),
        ]:
            if json.loads(Path(settings).read_text()).get("hash") == key:
                return RUNS[run].size
    return runs.SIZE


def ft_check_folders(ckpt):
    """The forecast folders of the check's models, at the checkpoint's
    size (`sized_model`), and the checkpoint's, each `<model>@<code key>`."""
    key = ft_check_key()
    size = checkpoint_size(ckpt)
    return [
        f"{FTC_DIR}/forecasts/{sized_model(m, size)}@{key}" for m in FTC["models"]
    ] + [f"{FTC_DIR}/forecasts/ft-{ckpt}@{key}"]


# The Ebola hub rounds (rules/ebola.smk).

EBOLA = config["ebola_dev"]
EBOLA_UNIT = EBOLA["unit"]
EBOLA_PRIORITY = CHECKPOINT_PRIORITY - 1
"""Below every German unit and the references."""
EBOLA_MEMORY = 16384
"""A Chronos-3 forecast of every release peaks near 16 GB on the CPU."""
EBOLA_SHARDS = 1 if SCORING.whole(GERMANY_FORECAST.gpu) else EBOLA["shards"]
"""The jobs a forecast's releases are split over, then joined by the
forecast itself."""

# A scoring shard's runtime limit on Slurm (flowlib.compute.shard_runtime):
# its own as a job of its own; where one GPU job runs a checkpoint's
# shards in turn, the most a group holds (a checkpoint's validation loss,
# 7-day check, validation forecasts, synthetic validation, German and
# Ebola shards, or a BDBV check model's) share the GPU limit. Spread
# into a rule's resources; none off Slurm.
SHARD_LIMIT = (
    {
        "runtime": compute.shard_runtime(
            LOCAL,
            max(
                EVAL_SHARDS + 2 + VALIDATION_SHARDS + GERMANY_SHARDS + EBOLA_SHARDS,
                FTC_SHARDS,
                compute.ZERO_SHOT_UNITS,
            ),
        )
    }
    if compute.slurm_scoring(LOCAL)
    else {}
)
FORECAST_JOIN_MEMORY = 4096
"""A forecast run after its shards only reads their releases."""


def ebola_reference_folders(size=runs.SIZE):
    """The reference models' BDBV check forecast folders at Chronos-3
    size `size` (`sized_model`)."""
    key = ft_check_key()
    return [
        f"{FTC_DIR}/forecasts/{sized_model(m, size)}@{key}" for m in EBOLA["models"]
    ]


def ebola_reference_size(ref):
    """The size of an Ebola reference label, `reference` or
    `reference-<size>` (`scoring.sized`)."""
    size = ref.removeprefix("reference-")
    return size if size != ref else runs.SIZE


def ebola_references():
    """The Ebola reference labels: at the default size and at each size a
    trained run on simulations fine-tunes."""
    sizes = [runs.SIZE] + [
        RUNS[r].size for r in TRAINING.trained_runs() if not RUNS[r].real
    ]
    return list(dict.fromkeys(scoring.sized("reference", s) for s in sizes))


def ebola_references_in_turn():
    """The Ebola reference labels whose size's turn has come
    (`Training.held_sizes`)."""
    held = TRAINING.held_sizes()
    return [r for r in ebola_references() if ebola_reference_size(r) not in held]


def ebola_model(segment):
    """The fine-tuned model of a segment's layout (as the German units')."""
    settings = json.loads(Path(segment, "settings.json").read_text())
    layout = str(settings.get("layout", "ragged"))
    return "foundation" if layout == "ragged" else f"foundation_{layout}"


def ebola_dev_outputs(wc=None):
    """Every Ebola unit and skill table `finetune` asks for: the
    references' and each checkpoint's in reach of each trained run, in
    their turns (`Training.turn_runs`, `ebola_references_in_turn`)."""
    out = []
    for ref in ebola_references_in_turn():
        out += [
            f"{CACHE}/{EBOLA_UNIT}/{ref}.done",
            f"{CACHE}/ebola-skill/{ref}.csv",
        ]
    for run in TRAINING.turn_runs():
        if TRAINING.runs[run].real:
            continue
        scores = run_scores_dir(run)
        for n in TRAINING.trainable(run):
            out += [
                f"{scores}/{EBOLA_UNIT}/n{n}.done",
                f"{scores}/ebola-skill/n{n}.csv",
            ]
    return out


def train_shell(n, prev, trainer_log, log, until=None, extra=""):
    """`SEGMENT_SHELL` from segment `n` to prefix `until` (n): its
    previous prefix's options (`runs.resume_options`), its trainer log
    (appended to over every attempt), its rule log, and further trainer
    options (`extra`)."""
    return (
        SEGMENT_SHELL.replace("@N@", n)
        .replace("@UNTIL@", until or n)
        .replace("@EXTRA@", extra)
        .replace("@PREV@", prev)
        .replace("@TRAINER_LOG@", trainer_log)
        .replace("@LOG@", log)
    )


def notify_shell(n, settings):
    """`NOTIFY_SHELL`: the line posted once prefix `n` is saved."""
    return NOTIFY_SHELL.replace("@N@", n).replace("@SETTINGS@", settings)


def segment_shell(n, prev, trainer_log, log, settings):
    """The commands of segment `n` (`train_shell`, `notify_shell`)."""
    return train_shell(n, prev, trainer_log, log) + notify_shell(n, settings)


def trainer_parts(wc=None):
    """Each trained run's next trainer part while a segment within reach
    is left (`trainrun.next_part`), under SLURM_TRAINER=run. A part ends
    with its record; the run then plans the next."""
    if not TRAINS_BY_RUN:
        return []
    out = []
    for run in TRAINING.trained_runs():
        # A run's parts wait their turn: the run before it trained to
        # its end (`Training.turn_come`).
        if RUNS[run].real or not TRAINING.turn_come(run):
            continue
        saved = [TRAINING.saved(run, n) for n in TRAINING.trainable(run)]
        part = trainrun.next_part(train_dir(run), saved)
        if part is not None:
            out.append(trainrun.part_file(train_dir(run), part))
    return out


def train_run_part(input, output, params, wildcards, resources, log):
    """Rule train_run's part: one trainer process from the first prefix
    left through each after it (`trainrun.span`), saving each with its
    state; it stops at a chunk's end before the part's time limit, less
    the lead its last save needs. Its arguments keep the names of the
    rule's, which `shell` formats the commands with."""
    span = trainrun.span(params.segments)
    stop_by = time.time() + 60 * resources.runtime - trainrun.LEAD_S
    first, last = (str(span[0]), str(span[-1])) if span else ("", "")
    if span:
        shell(
            train_shell(
                first,
                runs.resume_options(run_of(wildcards), span[0]),
                f"{params.train}/n{first}.log",
                log[0],
                until=last,
                extra=f" --keep-states --stop-by {stop_by:.0f}",
            )
        )
    trained = [n for n in span if trainrun.landed(params.train, n)]
    for n in trained:
        shell(notify_shell(str(n), f"{params.train}/n{n}/settings.json"))
    stopped = "done" if trained == span else "time"
    trainrun.record(output[0], int(wildcards.part), trained, stopped)
    with open(log[0], "a") as f:
        f.write(f"trained {trained}; stopped: {stopped}\n")


def auto_release_input(wc):
    """Return the staged record of the checkpoint the run reports.

    Read once rule select_checkpoint (a checkpoint) has chosen it.
    """
    checkpoints.select_checkpoint.get(run=wc.run)
    n = TRAINING.selected(wc.run)
    return f"{train_dir(wc.run)}/n{n}/published.json"
