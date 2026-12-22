# Fine-tuning on real data alone (`foundation_real`).
#
# A run with `data: real` (workflow/config.yaml `runs.realdata`) trains
# Chronos-3 from base on the German development half, the public BDBV
# releases and the Sierra Leone Ebola line list, with the main run's
# recipe. Its blocks are the studies'
# forecast tasks laid out as the fine-tuned model forecasts them
# (nowcastfoundation.finetune.realtasks): the reporting triangle with its
# lag series at the data rule's lag count, every level in its blocks. It
# trains with the series bias, in passes. Its
# blocks are cut once (`realdata_blocks_germany`,
# `realdata_blocks_bdbv`, `realdata_blocks_sierra_leone`; the cut is
# packages/nowcastfoundation/config/finetune.toml `[realdata_germany]`,
# `[realdata_bdbv]`, `[realdata_sierra_leone]`), and each
# checkpoint n<N> (thousandths of the training) is trained by `train_real` from the one before
# (`finetune-real`, nowcastfoundation.finetune.realdata). Its checkpoints
# are then scored, reported and staged by the rules every run takes
# through the {run} wildcard (rules/score.smk, rules/report.smk,
# rules/publish.smk); a real checkpoint is staged locally as
# `checkpoint-<hash>`, and `task workflow:release-checkpoint
# RUN=realdata` releases the reported one as `checkpoint-realdata`.
#
# `runs.realdata-finetuned` (`foundation_finetuned_real`) is the same
# fine-tune from the reported checkpoint of the run `start_from` names in
# place of base Chronos-3, on `realdata`'s blocks (`blocks_from`).
#
# Target: `finetune_realdata` (task workflow:finetune-realdata, with
# RUNS=<run> for a run other than `realdata`), which
# trains every checkpoint, scores them on the German development half,
# writes the run's tables and German report, selects the reported
# checkpoint (its lowest loss on the validation dates) and,
# once selected, stages it locally. It uploads nothing; it is not part
# of `all`.
#
# This is not `finetune.real_training`, which mixes German blocks into a
# run's simulations (rule real_training_blocks).


rule realdata_blocks_germany:
    input:
        GERMANY_TRIANGLE,
    output:
        f"{RUN}/real/germany.pkl",
    log:
        f"{RUN}/logs/real-germany.log",
    benchmark:
        f"{RUN}/benchmarks/realdata_blocks_germany.tsv"
    # Every nowcast date with truth by the last day of the development
    # half: its German tasks (Germany with its states, with its ages),
    # from the triangle as available then, laid out as forecast.
    wildcard_constraints:
        run=REAL_RUN,
    conda:
        TOOLS_ENV
    # Its last peak; on a cluster at least its measured peak
    # (flowlib.memory.cluster_mb), doubled at each retry.
    resources:
        mem_mb=memory.from_benchmark(
            f"{RUN}/benchmarks/realdata_blocks_germany.tsv",
            machine.DEFAULT_MB,
            like=("run",),
            cluster=cluster_rule("realdata_blocks_germany"),
        ),
    params:
        block_limit=local_or_ft("BLOCK_LIMIT", "block_limit"),
        # `auto` is what the trainer's card fits for its size
        # (realtasks.block_limit): this machine's GPU, else GPU_CARD_MB.
        card_mb=lambda wc: machine.gpu_card_mb(LOCAL) or "",
        size=ft("size"),
    shell:
        "REAL_TRAIN_CARD_MB={params.card_mb} REAL_TRAIN_SIZE={params.size} "
        "uv run python -m nowcastgermany.finetune_blocks {input} {output} "
        "--realdata --block-limit {params.block_limit} > {log} 2>&1"


rule realdata_blocks_bdbv:
    input:
        f"{HUB}/data/target.csv",
    output:
        f"{RUN}/real/bdbv.pkl",
    log:
        f"{RUN}/logs/real-bdbv.log",
    # Every public BDBV release up to the one in `[realdata_bdbv]`: its
    # Ebola task laid out as forecast (the joint block of the country,
    # provinces and active zones, a block per province), truth masked
    # after `truth_until`.
    wildcard_constraints:
        run=REAL_RUN,
    conda:
        TOOLS_ENV
    params:
        data=lambda wc, input: Path(input[0]).parent,
        block_limit=local_or_ft("BLOCK_LIMIT", "block_limit"),
        # `auto` is what the trainer's card fits for its size
        # (realtasks.block_limit): this machine's GPU, else GPU_CARD_MB.
        card_mb=lambda wc: machine.gpu_card_mb(LOCAL) or "",
        size=ft("size"),
    shell:
        "REAL_TRAIN_CARD_MB={params.card_mb} REAL_TRAIN_SIZE={params.size} "
        "uv run python -m bdbvhub.finetune_blocks {params.data} {output} "
        "--block-limit {params.block_limit} > {log} 2>&1"


rule realdata_blocks_sierra_leone:
    input:
        # The committed line list by its content (`data_key`).
        linelist=ancient(SIERRA_LEONE_LINELIST),
        key=lambda wc: data_key(SIERRA_LEONE_LINELIST),
    output:
        f"{RUN}/real/sierra-leone.pkl",
    log:
        f"{RUN}/logs/real-sierra-leone.log",
    benchmark:
        f"{RUN}/benchmarks/realdata_blocks_sierra_leone.tsv"
    # Every nowcast date of the Sierra Leone line list with its truth,
    # daily and weekly, its strata laid out as the grid's systems and cut
    # as the simulated blocks are; the last weeks validate.
    wildcard_constraints:
        run=REAL_RUN,
    conda:
        TOOLS_ENV
    # One cutting worker a core. Each takes over 2 GB on the latest dates,
    # so two keep the job small.
    threads: 2
    # Its last peak; on a cluster at least its measured peak
    # (flowlib.memory.cluster_mb), doubled at each retry.
    resources:
        mem_mb=memory.from_benchmark(
            f"{RUN}/benchmarks/realdata_blocks_sierra_leone.tsv",
            machine.DEFAULT_MB,
            like=("run",),
            cluster=cluster_rule("realdata_blocks_sierra_leone"),
        ),
    params:
        block_limit=local_or_ft("BLOCK_LIMIT", "block_limit"),
        # `auto` is what the trainer's card fits for its size
        # (realtasks.block_limit): this machine's GPU, else GPU_CARD_MB.
        card_mb=lambda wc: machine.gpu_card_mb(LOCAL) or "",
        size=ft("size"),
    shell:
        "REAL_TRAIN_CARD_MB={params.card_mb} REAL_TRAIN_SIZE={params.size} "
        "uv run python -m bdbvhub.sierra_leone_blocks blocks {input.linelist} "
        "{output} --workers {threads} "
        "--block-limit {params.block_limit} > {log} 2>&1"


rule train_real:
    input:
        unpack(TRAINING.real_inputs),
    output:
        settings=protected(f"{TRAIN}/n{{n}}/settings.json"),
        adapter=protected(f"{TRAIN}/n{{n}}/finetuned-ckpt/adapter_model.safetensors"),
    log:
        f"{TRAIN}/logs/train-real-n{{n}}.log",
    # Checkpoint n<N> of a real run, N thousandths of its training, resumed from the state kept with
    # the checkpoint before, on a GPU of its own as a segment is.
    wildcard_constraints:
        run=REAL_RUN,
    priority: TRAINING.trainer_priority
    conda:
        TOOLS_ENV
    threads: 1
    # On a cluster, a trainer's measured peak (flowlib.memory.cluster_mb);
    # none claimed on one machine, which keeps the trainer's memory.
    resources:
        **gpu_partition(1),
        mem_mb=cluster_mb("train_real"),
        gpu=1,
        # On Slurm, the run's GPUs less those kept for scoring
        # (flowlib.compute.slurm_gpus); where scoring shares its card,
        # the part of it the trainer plans in (flowlib.gpushare).
        train_gpus=1,
        gpu_mem_mb=TRAINER_GPU_MB,
        side_cores=0,
        side_mem_mb=0,
    params:
        gpu_plan=TRAINER_GPU_ENV + TRAINER_SPEED_ENV,
        train=lambda wc: train_dir(wc.run),
        prev=lambda wc, input: (
            f"--prev {Path(input.get('prev')).parent}/state"
            if input.get("prev")
            else ""
        ),
        # Its passes aim at the series of the checkpoint `series_from`
        # names (an input), which the trainer reads. Its start is the
        # checkpoint the selection record of the run `start_from` names.
        options=lambda wc, input: runs.real_trainer_options(
            run_of(wc), input.get("series"), input.get("start")
        ),
        checkpoint=local_or_ft("CHECKPOINT_ABOVE", "checkpoint_above"),
        batch_cache=BATCH_CACHE,
        note=ft("note"),
        device=machine.device(LOCAL),
        claim=machine.CLAIM,
        hf_home=machine.hf_home(LOCAL),
    shell:
        "{params.claim} {params.gpu_plan}DEVICE={params.device} HF_HOME={params.hf_home} "
        'HF_HUB_OFFLINE=1 MPLCONFIGDIR="${{TMPDIR:-/tmp}}" '
        "uv run --group chronos finetune-real {params.train} "
        "--blocks {input.germany} {input.bdbv} {input.sierra_leone} "
        "{params.options} "
        "--until {wildcards.n} {params.prev} "
        "--checkpoint-above {params.checkpoint} "
        "--batch-cache {params.batch_cache} "
        '--note "{params.note}" > {log} 2>&1'


rule finetune_realdata:
    input:
        realdata_inputs,
