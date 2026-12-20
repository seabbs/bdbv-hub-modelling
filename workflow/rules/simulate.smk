# Simulation rounds.
#
# Round r is the batches of `flowlib.segments.round_seeds`, each
# `batch` simulations of the grid (`simulate.grid_file`; each simulation
# the joint PyRenew model, nowcastrenewal.simulation) with exactly
# `draws` observation draws.
# Into
# <ROOT>/rounds/r<r>/sims/. Each batch gets a manifest row, the round's
# manifest joins them, the sim QC (`sim-qc`) checks the round
# against the grid's thresholds (its `qc`),
# and `round_ready` writes the seed lists and READY last. Every
# simulation is kept: the QC only records summaries (qc/).
#
# Target: `simulate` (the rounds in `rounds`). No rule uploads: `task
# workflow:release-sims` uploads each recorded batch to the release
# sims-r<r> on purpose (workflow/scripts/release_endpoint.py). Opt-in:
# <ROOT>/rounds/bench/simulator-<cpu|cuda>-n<n>-s<seed>.json, the
# simulator's benchmark on one seeded batch of the grid
# (nowcastfoundation.simulator.bench).
#
# Two hosts can share the rounds (flowlib.hosts): each lists the seeds
# it takes in its local config (SIM_SEEDS; empty: all). A helping
# host's target is `push`, which sends each of its batches to the rounds
# host (REMOTE) with its manifest row; the rounds host's `simulate`
# simulates its own seeds and waits for the rest.


wildcard_constraints:
    round=r"\d+",
    seed=r"\d+",
    n=r"\d+",
    device=r"cpu|cuda",


rule simulate_batch:
    output:
        counts=f"{ROUNDS_DIR}/r{{round}}/sims/counts-{{seed}}.csv.gz",
        settings=f"{ROUNDS_DIR}/r{{round}}/sims/settings-{{seed}}.csv",
        latent=f"{ROUNDS_DIR}/r{{round}}/sims/latent-{{seed}}.csv.gz",
    log:
        f"{ROUNDS_DIR}/r{{round}}/sims/logs/{{seed}}.log",
    # In one pool: those a segment still to train reads after the trainer
    # and its hand-offs and before every side job, the rest after the
    # scoring (flowlib.compute). Among themselves in seed order, the order
    # training reads them, so a run over several rounds finishes each
    # round before the next.
    priority: batch_priority
    retries: 1
    conda:
        TOOLS_ENV
    threads: 1
    # At most `--resources sim_slots=N` batches at once (SIM_SLOTS, 2 by
    # default), started as slots free up. Each claims its peak memory
    # (2.7 to 5.4 GB on archie), so more slots never start more batches
    # than fit beside the trainer and scoring. A batch uses about 1.25
    # cores (JAX's own threads beside its one). Kept free for each slot
    # while batches are wanted (flowlib.machine.other_mem). On a cluster,
    # its measured peak with a margin (flowlib.memory.cluster_mb).
    resources:
        mem_mb=cluster_mb("simulate_batch") or machine.BATCH_MB,
        other_mem_mb=0,
        sim_slots=1,
    params:
        sims=lambda wc, output: Path(output.counts).parent,
        batch=SIM["batch"],
        draws=SIM["draws"],
        grid=GRID_FILE,
        jax_cache=LOCAL["JAX_CACHE"],
        jax_cache_gb=LOCAL["JAX_CACHE_GB"],
        jax_env=simulator.jax_cache_env(LOCAL["JAX_CACHE"]),
        # Off the trainer's cores, below its priority (flowlib.launch);
        # sim_slots and the machine's resources decide when it starts.
        launch=lambda wc: machine.launch_prefix(LOCAL, threads=1),
        tmp=batch_tmp,
        summary=batch_summary,
        # The runs reading this machine's rounds link the batch as it lands
        # (Training.batch_links), with no job of their own.
        links=lambda wc: " ".join(TRAINING.batch_links(wc.seed)),
    shell:
        # The simulator (its code and the grid) must be the committed one,
        # as the manifest records the commit: as the run that planned the
        # jobs found it with git, and unchanged since (flowlib.codestate),
        # so the node needs no git. A retry keeps the first attempt's log.
        # The simulator writes temporary files to a folder of the batch's
        # own, removed however the batch ends. JAX runs on one thread, as
        # the job has one, and shares its compiles with the host's other
        # batches (flowlib.simulator.jax_cache_env). On Slurm the temporary
        # folder is in the job's own TMPDIR, and the job writes the batch's
        # dashboard summary, so the dashboard computes none
        # (`batch_tmp`, `batch_summary`).
        """
        uv=$(command -v uv)
        if ! why=$("$uv" run --frozen python workflow/flowlib/codestate.py \
            simulator {params.grid} 2>&1); then
            echo "$why" >{log}
            exit 1
        fi
        [ -s {log} ] && mv {log} {params.sims}/logs/{wildcards.seed}.first.log
        tmp={params.tmp}
        rm -rf "$tmp" && mkdir -p "$tmp"
        trap 'rm -rf "$tmp"' EXIT
        workflow/scripts/trim_jax_cache.sh "{params.jax_cache}" {params.jax_cache_gb}
        TMPDIR="$tmp" ENW_DRAWS={params.draws} JAX_PLATFORMS=cpu {params.jax_env} \
            XLA_FLAGS=--xla_cpu_multi_thread_eigen=false \
            {params.launch}workflow/scripts/timed.sh \
            "$uv" run --frozen python -m nowcastfoundation.simulator \
            {params.grid} {params.batch} {wildcards.seed} {params.sims} >{log} 2>&1
        gzip -t {output.counts}
        for to in {params.links}; do
            "$uv" run --frozen python workflow/flowlib/links.py \
                {output.counts} {output.settings} "$to"/
        done
        if [ -n "{params.summary}" ]; then
            "$uv" run --frozen python workflow/scripts/summarise_batch.py \
                {params.summary} >>{log} 2>&1
        fi
        """


# On Slurm, the batches go `compute.CHUNK_SEEDS` consecutive to a job,
# `compute.CHUNK_CORES` at once, so a job's setup is paid once for its
# rounds and no core idles; each batch is checked and linked as it
# lands, so the trainer reads it then. Chunks none of whose batches is
# in (`Rounds.fresh_chunks`) are rule simulate_chunk; a chunk with some
# in runs its missing batches as one job of its own below.
SIM_CHUNK_STEMS = (
    ROUNDS.fresh_chunks(sim_chunk_rounds(), compute.CHUNK_SEEDS)
    if LOCAL["COMPUTE"] == "slurm"
    else []
)
CHUNK = [f"{{stem}}{d}" for d in range(compute.CHUNK_SEEDS)]
CHUNK_SIMS = f"{ROUNDS_DIR}/r{{round}}/sims"


rule simulate_chunk:
    output:
        counts=[f"{CHUNK_SIMS}/counts-{c}.csv.gz" for c in CHUNK],
        settings=[f"{CHUNK_SIMS}/settings-{c}.csv" for c in CHUNK],
        latent=[f"{CHUNK_SIMS}/latent-{c}.csv.gz" for c in CHUNK],
    log:
        [f"{CHUNK_SIMS}/logs/{c}.log" for c in CHUNK],
    wildcard_constraints:
        stem="|".join(SIM_CHUNK_STEMS) or "(?!)",
    priority: lambda wc: batch_priority(SimpleNamespace(seed=f"{wc.stem}0"))
    retries: 1
    threads: compute.CHUNK_CORES
    resources:
        mem_mb=slurm_grows(compute.CHUNK_CORES * memory.cluster_mb("simulate_batch")),
        other_mem_mb=0,
        sim_slots=compute.CHUNK_CORES,
    params:
        seeds=lambda wc: [f"{wc.stem}{d}" for d in range(compute.CHUNK_SEEDS)],
        sims=lambda wc, output: Path(output.counts[0]).parent,
        batch=SIM["batch"],
        draws=SIM["draws"],
        grid=GRID_FILE,
        jax_cache=LOCAL["JAX_CACHE"],
        jax_cache_gb=LOCAL["JAX_CACHE_GB"],
        jax_env=simulator.jax_cache_env(LOCAL["JAX_CACHE"]),
    run:
        simulate_chunk_run(params, wildcards, threads, log)


ruleorder: simulate_chunk > simulate_batch


# A chunk some of whose batches are in (`Rounds.part_chunks`, on Slurm)
# runs its missing batches, two or more, as simulate_chunk does, on one
# core a batch up to `compute.CHUNK_CORES` (`compute.part_cores`), its
# memory theirs. Its outputs are those batches alone, so a finished one
# is never made again. One rule a chunk, as a rule's outputs are fixed;
# the controller keeps them across a restart and status counts them as
# one rule, `simulate_part` (workflow/scripts/hpc.py, flowlib.runstatus).
SIM_PART_CHUNKS = (
    ROUNDS.part_chunks(sim_chunk_rounds(), compute.CHUNK_SEEDS)
    if LOCAL["COMPUTE"] == "slurm"
    else []
)
for _round, _stem, _seeds in SIM_PART_CHUNKS:
    _sims = f"{ROUNDS_DIR}/r{_round}/sims"
    _cores = compute.part_cores(len(_seeds))

    rule:
        name:
            f"simulate_part_{_stem}"
        output:
            counts=[f"{_sims}/counts-{s}.csv.gz" for s in _seeds],
            settings=[f"{_sims}/settings-{s}.csv" for s in _seeds],
            latent=[f"{_sims}/latent-{s}.csv.gz" for s in _seeds],
        log:
            [f"{_sims}/logs/{s}.log" for s in _seeds],
        priority: batch_priority(SimpleNamespace(seed=str(_seeds[0])))
        retries: 1
        threads: _cores
        # The runtime and cores of simulate_chunk's in the Slurm profile,
        # which names rules, not these.
        resources:
            mem_mb=slurm_grows(_cores * memory.cluster_mb("simulate_batch")),
            other_mem_mb=0,
            sim_slots=_cores,
            runtime=60,
            cluster_cores=0,
        params:
            round=str(_round),
            seeds=[str(s) for s in _seeds],
            sims=_sims,
            batch=SIM["batch"],
            draws=SIM["draws"],
            grid=GRID_FILE,
            jax_cache=LOCAL["JAX_CACHE"],
            jax_cache_gb=LOCAL["JAX_CACHE_GB"],
            jax_env=simulator.jax_cache_env(LOCAL["JAX_CACHE"]),
        run:
            simulate_chunk_run(
                params, SimpleNamespace(round=params.round), threads, log
            )

    workflow.ruleorder(f"simulate_part_{_stem}", "simulate_batch")


rule simulator_benchmark:
    # Two passes of one batch, first then again, as a simulate_batch job
    # runs (one thread, the round's draws) on the given JAX device. The
    # benchmarks of one simulator code share a compile cache of their own,
    # kept between runs: the first pass is cold on an empty cache and,
    # after another seed's benchmark, times what a batch on a host with a
    # warm cache sees. Each code has its own folder, so two versions
    # benchmarked from one ROOT never read each other's compiles.
    output:
        f"{ROUNDS_DIR}/bench/simulator-{{device}}-n{{n}}-s{{seed}}.json",
    log:
        f"{ROUNDS_DIR}/bench/logs/simulator-{{device}}-n{{n}}-s{{seed}}.log",
    conda:
        TOOLS_ENV
    threads: 1
    # A cuda benchmark takes a GPU, as a scheduler must know.
    resources:
        gpu=lambda wc: int(wc.device == "cuda"),
    params:
        draws=SIM["draws"],
        grid=GRID_FILE,
        jax_env=lambda wc: simulator.jax_cache_env(
            f"{ROUNDS_DIR}/bench/jax-cache-{wc.device}-{simulator.engine_id()}"
        ),
    shell:
        """
        ENW_DRAWS={params.draws} JAX_PLATFORMS={wildcards.device} \
            {params.jax_env} \
            XLA_FLAGS=--xla_cpu_multi_thread_eigen=false \
            uv run --frozen python -m nowcastfoundation.simulator.bench \
            {params.grid} {wildcards.n} {wildcards.seed} {output} >{log} 2>&1
        """


rule await_batch:
    # A batch another host simulates (not in SIM_SEEDS): done once that
    # host has pushed its files and then its row to this round's
    # manifest. One waits at a time (`--resources awaiting=1`).
    output:
        f"{ROUNDS_DIR}/r{{round}}/arrived/{{seed}}.done",
    log:
        f"{ROUNDS_DIR}/r{{round}}/logs/await-{{seed}}.log",
    localrule: True
    conda:
        TOOLS_ENV
    # It takes no job's place (compute.WAIT_RESOURCES).
    resources:
        **compute.WAIT_RESOURCES,
        awaiting=1,
    params:
        manifest=f"{ROUNDS_DIR}/r{{round}}/manifest.csv",
        poll=60,
    shell:
        """
        exec >{log} 2>&1
        until grep -q '^{wildcards.round},{wildcards.seed},' \
            {params.manifest} 2>/dev/null; do
            sleep {params.poll}
        done
        touch {output}
        """


rule batch_record:
    input:
        unpack(batch_files),
    output:
        f"{ROUNDS_DIR}/r{{round}}/records/record-{{seed}}.csv",
    log:
        f"{ROUNDS_DIR}/r{{round}}/logs/record-{{seed}}.log",
    localrule: True
    params:
        sims=f"{ROUNDS_DIR}/r{{round}}/sims",
        old=f"{ROUNDS_DIR}/r{{round}}/manifest.csv",
    run:
        write_record(input, output, params, wildcards)


rule round_manifest:
    input:
        round_records,
    output:
        f"{ROUNDS_DIR}/r{{round}}/manifest.csv",
    log:
        f"{ROUNDS_DIR}/r{{round}}/logs/manifest.log",
    localrule: True
    run:
        manifest.join(input, output[0])


rule sim_qc:
    input:
        rules.round_manifest.output,
    output:
        summary=f"{ROUNDS_DIR}/r{{round}}/qc/summary.txt",
    log:
        f"{ROUNDS_DIR}/r{{round}}/qc/run.log",
    conda:
        TOOLS_ENV
    params:
        round_dir=lambda wc, input: Path(input[0]).parent,
    shell:
        "uv run sim-qc {params.round_dir} > {log} 2>&1"


rule round_ready:
    input:
        rules.sim_qc.output.summary,
    output:
        seeds=f"{ROUNDS_DIR}/r{{round}}/seeds.txt",
        ready=f"{ROUNDS_DIR}/r{{round}}/READY",
    log:
        f"{ROUNDS_DIR}/r{{round}}/logs/ready.log",
    localrule: True
    run:
        mark_ready(input, output, params, wildcards)


rule push_batch:
    # A helping host's batch, sent to the rounds host's round: its files,
    # then its manifest row (flowlib.hosts.push).
    input:
        counts=rules.simulate_batch.output.counts,
        settings=rules.simulate_batch.output.settings,
    output:
        touch(f"{ROUNDS_DIR}/r{{round}}/sent/{{seed}}.done"),
    log:
        f"{ROUNDS_DIR}/r{{round}}/logs/push-{{seed}}.log",
    retries: 3
    localrule: True
    params:
        sims=lambda wc, input: str(Path(input.counts).parent),
        there=lambda wc: f"{REMOTE_ROUNDS}/r{wc.round}",
    run:
        push_record(input, output, params, wildcards)


rule push:
    # A helping host's target: its seeds (SIM_SEEDS) of the rounds in
    # `rounds`.
    input:
        [
            f"{ROUNDS_DIR}/r{r}/sent/{s}.done"
            for r in config["rounds"]
            for s in seeds_of(r)
            if here(s)
        ],


rule simulate:
    input:
        expand(f"{ROUNDS_DIR}/r{{round}}/READY", round=config["rounds"]),
