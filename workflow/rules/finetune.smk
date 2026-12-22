# Fine-tuning.
#
# One continuous run of `finetune-stream`
# (nowcastfoundation.finetune.stream) from base Chronos-3,
# cut into one segment per checkpoint prefix: segment N resumes from the
# state kept with the prefix before and stops once n<N> is saved
# (`--until N`). Its inputs are the batches that hold the first N
# outbreaks of the seed list, one spare, and the validation batches,
# gathered in <ROOT>/runs/<run>/sims/: links to this machine's rounds,
# made with no job a batch (Training.batch_inputs, batch_links), or copies
# from the rounds host (REMOTE) or the sims-r<N> releases (`fetch_batch`).
#
# Targets: `finetune` (every prefix of each run in `train_runs`), or one
# checkpoint,
# <ROOT>/runs/<run>/train/n<N>/settings.json. Publishing is the publish
# module's.
#
# A machine without the rounds takes its batches from the rounds host
# (`sims_from: remote`, REMOTE and REMOTE_ROOT in config/local.env), as
# each round's manifest lists them, or from the sims-r<N> releases
# (`release`). A segment is planned only once its batches can be had: the
# training seeds count up to the first batch not yet listed, and nothing
# trains before the whole validation round is (`listed_batches`, listed
# afresh each time a run plans). From the rounds host, its rounds'
# manifests and QC summaries are mirrored in <ROOT>/runs/<run>/rounds/.


rule fetch_batch:
    input:
        unpack(fetch_source),
    output:
        counts=f"{RUN}/sims/counts-{{seed}}.csv.gz",
        settings=f"{RUN}/sims/settings-{{seed}}.csv",
    log:
        f"{RUN}/logs/fetch-{{seed}}.log",
    priority: HANDOFF_PRIORITY
    localrule: True
    conda:
        TOOLS_ENV
    params:
        source=ft("sims_from"),
        repo=SIM["repo"],
        tag=lambda wc: f"sims-r{round_of(wc.seed)}",
        sims=lambda wc, output: Path(output.counts).parent,
        src=lambda wc, input: input.get("counts", ""),
        src_settings=lambda wc, input: input.get("settings", ""),
        there=lambda wc: hosts._at(REMOTE, f"{REMOTE_ROUNDS}/r{round_of(wc.seed)}/sims"),
    shell:
        # A relative symbolic link where the rounds are on this machine,
        # so every run reads the round's one copy and the links survive
        # moving ROOT (not a hard link: Snakemake touches outputs one at a
        # time, which through a hard link moves the inputs' times too and
        # can leave the counts older than the settings input, while
        # through a symbolic link it moves only the link's), a copy from
        # the rounds host, else the batch's assets of its round's release.
        # A download is checked in a folder of its own, then moved in, so a
        # trainer never reads part of a batch (rsync already renames).
        """
        exec >{log} 2>&1
        if [ "{params.source}" = local ]; then
            python3 workflow/flowlib/links.py {params.src} {output.counts}
            python3 workflow/flowlib/links.py {params.src_settings} \
                {output.settings}
        elif [ "{params.source}" = remote ]; then
            rsync -a {params.there}/counts-{wildcards.seed}.csv.gz \
                {params.there}/settings-{wildcards.seed}.csv {params.sims}/
        else
            tmp={params.sims}/.fetch-{wildcards.seed}
            rm -rf "$tmp"
            gh release download {params.tag} -R {params.repo} \
                -D "$tmp" -p counts-{wildcards.seed}.csv.gz \
                -p settings-{wildcards.seed}.csv
            gzip -t "$tmp"/counts-{wildcards.seed}.csv.gz
            mv "$tmp"/settings-{wildcards.seed}.csv {params.sims}/
            mv "$tmp"/counts-{wildcards.seed}.csv.gz {params.sims}/
            rmdir "$tmp"
        fi
        gzip -t {output.counts}
        """


rule seed_list:
    output:
        f"{RUN}/seeds.txt",
    log:
        f"{RUN}/logs/seed-list.log",
    localrule: True
    run:
        manifest.write_seeds(training_seeds(wildcards.run), output[0])


# The commands of one training segment (rule train_segment): ready its
# state, train to its prefix, post a line. The run's own state resumes
# it; the state kept with the prefix before replaces it if missing or
# behind, or if it reached n without saving checkpoint n
# (flowlib.segments). Rule train_run trains from segment n through prefix
# `until` in one process, each prefix's state kept with it (`extra`).
SEGMENT_SHELL = """
        uv run python workflow/scripts/prepare_segment.py {params.train} \
            @PREV@ --n @N@ 2>&1 | tee -a @TRAINER_LOG@ >@LOG@
        {params.claim} {params.launch}{params.gpu_plan}DEVICE={params.device} \
            HF_HOME={params.hf_home} \
            HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO={params.watermark} \
            PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 MPLCONFIGDIR="${{TMPDIR:-/tmp}}" \
            uv run --group chronos finetune-stream \
            {params.run}/sims {params.train} --grid-file {params.grid_file} \
            --seed-list {input.seeds} --validation-seeds {params.held} \
            --holdout {params.holdout} --outbreaks {params.outbreaks} \
            --prefixes {params.prefixes} \
            --blocks-per-simulation {params.blocks} \
            --cuts {params.cuts} \
            --draws-per-simulation {params.draws} \
            --subset-seed {params.subset_seed} \
            --learning-rate {params.learning_rate} \
            --sources {params.sources} \
            --univariate-share {params.univariate_share} \
            --note "{params.note}" --chunk {params.chunk} \
            --cut-workers {params.cut_workers} \
            --block-store {params.block_store} \
            --eval-every {params.eval_every} \
            --by-source-every {params.by_source_every} \
            --eval {params.eval_mode} \
            {params.options} \
            --checkpoint-above {params.checkpoint} \
            --batch-size {params.batch_size} \
            --batch-cache {params.batch_cache} \
            --block-limit {params.block_limit} \
            --until @UNTIL@@EXTRA@ 2>&1 | tee -a @TRAINER_LOG@ >>@LOG@
"""

NOTIFY_SHELL = """        # An optional notification line; it never fails the rule.
        uv run python workflow/scripts/segment_saved.py @SETTINGS@ \
            @N@ || true
        """


# A trainer's settings beside its segment's: those of its run, the same
# for every segment it trains (rules train_segment and train_run).
TRAINER_PARAMS = dict(
    gpu_plan=TRAINER_GPU_ENV + TRAINER_SPEED_ENV,
    held=lambda wc: held_range(wc.run),
    prefixes=lambda wc: " ".join(str(p) for p in run_of(wc).ft["prefixes"]),
    blocks=lambda wc: run_of(wc).ft["cuts"] * run_of(wc).ft["draws"],
    cuts=lambda wc: run_of(wc).ft["cuts"],
    sources=lambda wc: " ".join(run_of(wc).ft["sources"]),
    options=lambda wc: runs.trainer_options(run_of(wc)),
    device=machine.device(LOCAL),
    # A GPU of its own, with several (flowlib.gpus), and on a shared
    # machine the cores kept for it and its memory (flowlib.launch):
    # all it needs, where its claim was capped.
    claim=machine.CLAIM,
    # The checkpoint threshold: this machine's, if set, else the
    # config's (memory only). Quoted: Snakemake reads a line starting
    # `checkpoint` as a rule.
    **{"checkpoint": local_or_ft("CHECKPOINT_ABOVE", "checkpoint_above")},
    batch_size=ft("batch_size"),
    # The block capacity: this machine's, if set, else the config's.
    block_limit=local_or_ft("BLOCK_LIMIT", "block_limit"),
    hf_home=machine.hf_home(LOCAL),
    watermark=LOCAL.get("MPS_HIGH_WATERMARK", "0.85"),
    # The run's folders, as functions: they hold the outputs.
    train=lambda wc: train_dir(wc.run),
    run=lambda wc: run_of(wc).dir,
    grid_file=GRID_FILE,
    holdout=ft("holdout"),
    outbreaks=ft("outbreaks"),
    draws=ft("draws"),
    subset_seed=ft("subset_seed"),
    learning_rate=ft("learning_rate"),
    univariate_share=ft("univariate_share"),
    note=ft("note"),
    chunk=ft("chunk"),
    cut_workers=lambda wc, threads: max(1, threads - 1),
    # Cut blocks shared by the runs (finetune.blockstore).
    block_store=BLOCK_STORE,
    batch_cache=BATCH_CACHE,
    eval_every=ft("eval_every"),
    by_source_every=ft("by_source_every"),
    eval_mode=ft("eval"),
)


# The runs each trainer rule trains: one job a segment (train_segment)
# off Slurm and with SLURM_TRAINER=segment; one job a run (train_run,
# and await_segment for its checkpoints) under SLURM_TRAINER=run, the
# Slurm default (flowlib.compute.slurm_trainer). The other matches none.
SEGMENT_RUN = "(?!)" if TRAINS_BY_RUN else SIM_RUN
WHOLE_RUN = SIM_RUN if TRAINS_BY_RUN else "(?!)"


# A segment's memory: its own last peak, or the run's other segments'
# (flowlib.memory). It claims at most what the launch kept for each
# trainer (`memory.reserve_mb` of Snakemake's pool), which the jobs beside
# it always leave; its launcher waits for the whole of it.
TRAINER_MB = memory.from_benchmark(
    f"{RUN}/{memory.TRAINER_BENCHMARK}",
    memory.TRAINER_MIN_MB,
    like=("n",),
    cluster=cluster_rule("train_segment"),
)


rule train_segment:
    input:
        unpack(segment_inputs),
    output:
        settings=protected(f"{TRAIN}/n{{n}}/settings.json"),
        adapter=protected(f"{TRAIN}/n{{n}}/finetuned-ckpt/adapter_model.safetensors"),
    # This attempt's output. Snakemake removes a job's log before it runs,
    # so the segment's own log, `trainer_log`, which a restart appends to,
    # is not the rule's.
    log:
        f"{TRAIN}/logs/train-segment-n{{n}}.log",
    benchmark:
        f"{RUN}/{memory.TRAINER_BENCHMARK}"
    # The simulation runs; a run on real data alone trains with
    # `train_real` (rules/realdata.smk).
    wildcard_constraints:
        run=SEGMENT_RUN,
    # The trainer, the run's critical path, goes before every other job;
    # runs past those that train at once wait their turn
    # (`Training.run_before`).
    priority: TRAINING.trainer_priority
    conda:
        TOOLS_ENV
    # The trainer and its block-cutting workers.
    threads: lambda wc: run_of(wc).ft["cut_workers"] + 1
    # None of the cores or memory the jobs beside it share
    # (flowlib.machine): its own are kept for it.
    resources:
        **gpu_partition(1),
        mem_mb=memory.within(TRAINER_MB, memory.reserve_mb(workflow.global_resources)),
        gpu=1,
        # On Slurm, the run's GPUs less those kept for scoring
        # (flowlib.compute.slurm_gpus); where scoring shares its card,
        # the part of it the trainer plans in (flowlib.gpushare).
        train_gpus=1,
        gpu_mem_mb=TRAINER_GPU_MB,
        side_cores=0,
        side_mem_mb=0,
    params:
        **TRAINER_PARAMS,
        prev_args=lambda wc: runs.resume_options(run_of(wc), int(wc.n)),
        launch=lambda wc, resources: machine.launch_prefix(
            LOCAL, trainer=True, mem_mb=max(resources.mem_mb, TRAINER_MB(wc))
        ),
        trainer_log=lambda wc: f"{train_dir(wc.run)}/n{wc.n}.log",
        copy_back=segment_copy_back,
    shell:
        segment_shell(
            "{wildcards.n}",
            "{params.prev_args}",
            "{params.trainer_log}",
            "{log}",
            "{output.settings}",
        )


# COMPUTE=slurm, SLURM_TRAINER=run (flowlib.trainrun): one GPU job a
# run trains its segments in turn, a part at a time, while each
# checkpoint is the output of a local job that waits for it, so its
# scoring starts as it lands. The trainer's job waits on its first
# segment's batches alone and streams the later ones as they land. A
# wait waits on its own segment's batches, so they are simulated
# meanwhile, and they hold the trainer's, so its clock
# (`trainrun.GRACE_S`) starts only once the trainer can be queued.
rule await_segment:
    input:
        unpack(await_inputs),
    output:
        settings=protected(f"{TRAIN}/n{{n}}/settings.json"),
        adapter=protected(f"{TRAIN}/n{{n}}/finetuned-ckpt/adapter_model.safetensors"),
    log:
        f"{TRAIN}/logs/await-n{{n}}.log",
    wildcard_constraints:
        run=WHOLE_RUN,
    localrule: True
    conda:
        TOOLS_ENV
    # A wait, not work: it takes none of the controller's cores, so
    # every checkpoint still to land waits at once.
    threads: 0
    # Nor one of the run's jobs' places (compute.WAIT_RESOURCES).
    resources:
        **compute.WAIT_RESOURCES,
    params:
        train=lambda wc: train_dir(wc.run),
        incomplete=".snakemake/incomplete",
    shell:
        "python3 workflow/flowlib/trainrun.py await {params.train} "
        "{wildcards.n} {params.incomplete} > {log} 2>&1"


# A part's memory: its run's last part's peak, else the trainer's
# measured peak (flowlib.memory).
RUN_TRAINER_MB = memory.from_benchmark(
    f"{RUN}/{memory.RUN_TRAINER_BENCHMARK}",
    memory.TRAINER_MIN_MB,
    like=("part",),
    cluster=cluster_rule("train_run"),
)


checkpoint train_run:
    input:
        unpack(run_inputs),
    output:
        f"{TRAIN}/{trainrun.PARTS}/part-{{part}}.json",
    log:
        f"{TRAIN}/logs/train-run-part-{{part}}.log",
    benchmark:
        f"{RUN}/{memory.RUN_TRAINER_BENCHMARK}"
    wildcard_constraints:
        run=WHOLE_RUN,
        part=r"\d+",
    priority: TRAINING.trainer_priority
    threads: lambda wc: run_of(wc).ft["cut_workers"] + 1
    resources:
        **gpu_partition(1),
        mem_mb=RUN_TRAINER_MB,
        gpu=1,
        train_gpus=1,
        side_cores=0,
        side_mem_mb=0,
    params:
        **TRAINER_PARAMS,
        launch="",
        segments=lambda wc: trainrun.segments(
            TRAINING.trainable(wc.run),
            run_of(wc).prev,
            lambda n: TRAINING.saved(wc.run, n),
        ),
    run:
        train_run_part(input, output, params, wildcards, resources, log)


rule checkpoint_check:
    # A report, never a gate: does checkpoint `check_at` beat zero-shot on
    # the validation simulations? An offloaded run's losses are in the
    # checkpoint's sidecar (rules/evaluate.smk).
    input:
        f"{TRAIN}/n{{n}}/settings.json",
        lambda wc: offloaded(wc.run, wc.n),
    output:
        f"{RUN}/reports/n{{n}}-check.txt",
    log:
        f"{RUN}/logs/n{{n}}-check.log",
    localrule: True
    run:
        check_report(input, output, params, wildcards)


checkpoint select_checkpoint:
    # The checkpoint a run reports: the saved one with the lowest
    # validation loss, once every checkpoint has one
    # (nowcastfoundation.selection). A simulated run's loss is on its
    # validation simulations, the real-data run's on its validation
    # real dates; no other score chooses.
    input:
        selection_inputs,
    output:
        f"{TRAIN}/selected.json",
    log:
        f"{TRAIN}/logs/select-checkpoint.log",
    localrule: True
    conda:
        TOOLS_ENV
    params:
        train=lambda wc: train_dir(wc.run),
        prefixes=lambda wc: " ".join(str(n) for n in run_of(wc).ft["prefixes"]),
        final=lambda wc: TRAINING.final_settings(wc.run),
        chain_ref=lambda wc: TRAINING.chain_reference(wc.run),
    shell:
        # The run trained on the chain's first run's code and precision,
        # once that run's final checkpoint is saved (flowlib.chain).
        "python3 workflow/scripts/check_chain.py {params.final} "
        "'{params.chain_ref}' > {log} 2>&1 && "
        "uv run python -m nowcastfoundation.selection {params.train} "
        "{params.prefixes} --out {output} >> {log} 2>&1"


rule block_combinations:
    # The realised share of each combination of block layout and options
    # over the run's training (the SI table), from its final checkpoint.
    input:
        lambda wc: Path(train_dir(wc.run), f"n{run_of(wc).ft['prefixes'][-1]}")
        / "settings.json",
    output:
        f"{TRAIN}/block-combinations.csv",
    log:
        f"{RUN}/logs/block-combinations.log",
    localrule: True
    conda:
        TOOLS_ENV
    shell:
        "uv run python workflow/scripts/block_combinations.py "
        "$(dirname {input}) {output} > {log} 2>&1"


# The German benchmark's settings: the real-data window's first scored
# date and truth delay.
GERMANY_CONFIG = tomllib.loads(
    Path("packages/nowcastgermany/config/germany.toml").read_text()
)


rule real_training_blocks:
    # A run's real-data training blocks (`finetune.real_training`): the
    # German triangle's reports before the first scored German date, cut
    # as the German tasks lay it out (nowcastgermany.finetune_blocks).
    input:
        GERMANY_TRIANGLE,
    output:
        f"{RUN}/real-training.pkl",
    log:
        f"{RUN}/logs/real-training.log",
    conda:
        TOOLS_ENV
    threads: 4
    params:
        first=GERMANY_CONFIG["nowcast"]["first_date"],
        delay=GERMANY_CONFIG["truth"]["delay"],
    shell:
        "uv run python -m nowcastgermany.finetune_blocks {input} {output} "
        "--first-date {params.first} --truth-delay {params.delay} "
        "--workers {threads} > {log} 2>&1"


rule finetune:
    input:
        finetune_inputs,
        # Under SLURM_TRAINER=run, each run's trainer, one job a part.
        trainer_parts,
        # Its own scoring: each checkpoint's German unit and the
        # references, on the forecasting device, and each trained run's
        # German report.
        finetune_scores,
        run_scores,
        # The German nowcasts, on CPUs from the top of the run, so no
        # German unit waits on them.
        german_nowcasts,
        # The random walk nowcast on the validation simulations, which
        # each run's validation scores are relative to.
        random_walks,
        # Each released checkpoint's BDBV check page.
        ft_check_released,
        # The Ebola hub rounds: the references' units and skill
        # and each checkpoint's (rules/ebola.smk).
        lambda wc: ebola_dev_outputs(wc),


rule dashboard:
    # A static render of the dashboard for the configured runs in one
    # file, for a finished run or the record; every run writes the
    # snapshot `task workflow:dashboard` serves.
    output:
        f"{LOCAL['ROOT']}/reports/dashboard.html",
    log:
        f"{LOCAL['ROOT']}/logs/dashboard.log",
    localrule: True
    conda:
        TOOLS_ENV
    shell:
        "uv run --group paper python workflow/scripts/dashboard.py "
        "--once {output} > {log} 2>&1"
