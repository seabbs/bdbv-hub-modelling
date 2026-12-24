# Offloaded validation-loss evaluation: with `finetune.eval: offload`,
# score step 0 and each checkpoint, in the `evaluate` group
# (WORKER_GROUPS places it). With the 7-day check and the validation
# forecasts, each runs on the checkpoint scoring device
# (`compute.scoring_forecast`): a share of the trainer's card where it
# has room (flowlib.gpushare), else the CPU, while a run trains; a whole
# GPU once none does, right after the hand-offs and the next segment's
# batches (`Scoring.evaluation_priority`). It never pauses training, and
# no release or check waits for it. Each validation-loss pass (step 0, a
# checkpoint) runs as `score.eval_shards` jobs on a forecasting job's
# threads, so they start on whatever cores free up, and one cheap job
# joins them (nowcastfoundation.finetune.evaluate.gather_shards).
# Files and readers: workflow/flowlib/evaluations.py.


rule evaluate_base_shard:
    # Shard `shard` of step 0's pass (base Chronos-3 on every validation
    # block): the start loss each checkpoint's sidecar needs.
    input:
        settings=lambda wc: (
            f"{train_dir(wc.run)}/n{first_prefix(wc.run)}/settings.json"
        ),
        # Its code and validation set, by content (`key_file`), so it
        # reruns when either changes, never on a restart.
        code=SCORING.evaluator_key_input,
        validation_set=validation_set_key,
    output:
        f"{TRAIN}/evals/step-0000000-shards/{{shard}}.pkl",
    log:
        f"{TRAIN}/logs/evaluate-base-shard-{{shard}}.log",
    benchmark:
        f"{TRAIN}/benchmarks/evaluate_base_shard/{{shard}}.tsv"
    wildcard_constraints:
        shard=r"\d+",
    priority: base_priority
    # One GPU job a checkpoint or reference, its shards in turn, where
    # Slurm scores on GPUs (score_group).
    group:
        zero_shot_group(lambda wc: RUNS[wc.run].size)
    conda:
        TOOLS_ENV
    threads: EVALUATION_THREADS
    resources:
        **gpu_partition(CHECKPOINT_FORECAST.gpu),
        **gpu_turn(),
        **SHARD_LIMIT,
        mem_mb=memory.from_benchmark(
            f"{TRAIN}/benchmarks/evaluate_base_shard/{{shard}}.tsv",
            EVALUATION_MEMORY,
            like=("run",),
            cluster=cluster_rule("evaluate_base_shard"),
        ),
        gpu=CHECKPOINT_FORECAST.gpu,
        gpu_mem_mb=CHECKPOINT_FORECAST.gpu_mem_mb,
        gpu_scorers=CHECKPOINT_FORECAST.gpu_scorers,
    params:
        where=lambda wc, input: Path(input.settings).parent,
        env=checkpoint_env,
        device=CHECKPOINT_FORECAST.device,
        hf_home=machine.hf_home(LOCAL),
        copy_in=lambda wc: [
            f"{train_dir(wc.run)}/evals/step-0000000/",
            f"{train_dir(wc.run)}/{VALIDATION_SET}",
        ],
        cache=f"{CACHE}/held-out-base",
        shards=EVAL_SHARDS,
    shell:
        turn_shell(
            claims.guard(
                ROOT_DIR,
                "{params.env} HF_HOME={params.hf_home} HF_HUB_OFFLINE=1 "
                f"{EVALUATE_PY} base {{params.where}} --device {{params.device}} "
                "--shard {wildcards.shard} --shards {params.shards} --out {output} "
                "--cache {params.cache} > {log} 2>&1",
            )
        )


rule evaluate_base:
    # Step 0's shards joined. Kept in the score cache by model, validation
    # set, evaluator and precision, so it is scored once.
    input:
        settings=lambda wc: (
            f"{train_dir(wc.run)}/n{first_prefix(wc.run)}/settings.json"
        ),
        code=SCORING.evaluator_key_input,
        validation_set=validation_set_key,
        shards=base_shards,
    output:
        f"{TRAIN}/evals/step-0000000.json",
    log:
        f"{TRAIN}/logs/evaluate-base.log",
    priority: evaluation_priority
    conda:
        TOOLS_ENV
    threads: 1
    resources:
        mem_mb=slurm_grows(EVALUATION_MEMORY),
    params:
        where=lambda wc, input: Path(input.settings).parent,
        device=CHECKPOINT_FORECAST.device,
        cache=f"{CACHE}/held-out-base",
    shell:
        f"{EVALUATE_PY} base {{params.where}} --device {{params.device}} "
        "--gather {input.shards} --cache {params.cache} > {log} 2>&1"


rule evaluate_checkpoint_shard:
    # Shard `shard` of checkpoint n<N>'s validation-loss pass.
    input:
        settings=f"{TRAIN}/n{{n}}/settings.json",
        adapter=f"{TRAIN}/n{{n}}/finetuned-ckpt/adapter_model.safetensors",
        # Its code and validation set, by content (`key_file`), so it
        # reruns when either changes, never on a restart.
        code=SCORING.evaluator_key_input,
        validation_set=validation_set_key,
    output:
        f"{TRAIN}/n{{n}}/held-out-shards/{{shard}}.pkl",
    log:
        f"{TRAIN}/logs/evaluate-checkpoint-n{{n}}-shard-{{shard}}.log",
    benchmark:
        f"{TRAIN}/benchmarks/evaluate_checkpoint_shard/n{{n}}-{{shard}}.tsv"
    wildcard_constraints:
        shard=r"\d+",
    priority: evaluation_priority
    # One GPU job a checkpoint or reference, its shards in turn, where
    # Slurm scores on GPUs (score_group).
    group:
        score_group("checkpoint")
    conda:
        TOOLS_ENV
    threads: EVALUATION_THREADS
    resources:
        **gpu_partition(CHECKPOINT_FORECAST.gpu),
        **gpu_turn(),
        **SHARD_LIMIT,
        mem_mb=memory.from_benchmark(
            f"{TRAIN}/benchmarks/evaluate_checkpoint_shard/n{{n}}-{{shard}}.tsv",
            EVALUATION_MEMORY,
            like=("n", "shard"),
            cluster=cluster_rule("evaluate_checkpoint_shard"),
        ),
        gpu=CHECKPOINT_FORECAST.gpu,
        gpu_mem_mb=CHECKPOINT_FORECAST.gpu_mem_mb,
        gpu_scorers=CHECKPOINT_FORECAST.gpu_scorers,
    params:
        where=lambda wc, input: Path(input.settings).parent,
        env=checkpoint_env,
        device=CHECKPOINT_FORECAST.device,
        hf_home=machine.hf_home(LOCAL),
        copy_in=evaluate_inputs_from,
        shards=EVAL_SHARDS,
    shell:
        turn_shell(
            claims.guard(
                ROOT_DIR,
                "{params.env} HF_HOME={params.hf_home} HF_HUB_OFFLINE=1 "
                f"{EVALUATE_PY} checkpoint {{params.where}} --device {{params.device}} "
                "--shard {wildcards.shard} --shards {params.shards} --out {output} "
                "> {log} 2>&1",
            )
        )


rule evaluate_checkpoint:
    # Checkpoint n<N>'s shards joined into its validation-loss sidecar.
    input:
        settings=f"{TRAIN}/n{{n}}/settings.json",
        # Step 0 (base Chronos-3) only, for the start loss: not the
        # segments' step evaluations, which queue behind the trainer.
        base=f"{TRAIN}/evals/step-0000000.json",
        # Earlier checkpoints' settings: `evaluations.start_loss` reads their
        # held_out_loss_start when the run evaluated them in the trainer.
        earlier=earlier_settings,
        code=SCORING.evaluator_key_input,
        validation_set=validation_set_key,
        shards=checkpoint_shards,
    output:
        f"{TRAIN}/n{{n}}/{SIDECAR}",
    log:
        f"{TRAIN}/logs/evaluate-checkpoint-n{{n}}.log",
    priority: evaluation_priority
    conda:
        TOOLS_ENV
    threads: 1
    resources:
        mem_mb=slurm_grows(EVALUATION_MEMORY),
    params:
        where=lambda wc, input: Path(input.settings).parent,
        device=CHECKPOINT_FORECAST.device,
    shell:
        f"{EVALUATE_PY} checkpoint {{params.where}} --device {{params.device}} "
        "--gather {input.shards} > {log} 2>&1"


rule seven_day_check:
    # Each checkpoint's aggregation head 7-day totals against the 7-day
    # sums of its daily medians (median ratio, sums in the head's 90%
    # interval) and the roughness of the head's median totals against the
    # truth's, on the run's validation
    # blocks (nowcastfoundation.finetune.evaluate.seven_day_check), on the
    # forecasting device beside the trainer, however the run evaluates.
    input:
        settings=f"{TRAIN}/n{{n}}/settings.json",
        adapter=f"{TRAIN}/n{{n}}/finetuned-ckpt/adapter_model.safetensors",
        # Its code and validation set, by content (`key_file`), so it
        # reruns when either changes, never on a restart.
        code=SCORING.evaluator_key_input,
        validation_set=validation_set_key,
    output:
        f"{TRAIN}/n{{n}}/seven-day.json",
    log:
        f"{TRAIN}/logs/seven-day-n{{n}}.log",
    benchmark:
        f"{TRAIN}/benchmarks/seven_day_check/n{{n}}.tsv"
    priority: evaluation_priority
    # One GPU job a checkpoint or reference, its shards in turn, where
    # Slurm scores on GPUs (score_group).
    group:
        score_group("checkpoint")
    conda:
        TOOLS_ENV
    threads: EVALUATION_THREADS
    resources:
        **gpu_partition(CHECKPOINT_FORECAST.gpu),
        **gpu_turn(),
        **SHARD_LIMIT,
        mem_mb=memory.from_benchmark(
            f"{TRAIN}/benchmarks/seven_day_check/n{{n}}.tsv",
            3072,
            like=("n",),
            cluster=cluster_rule("seven_day_check"),
        ),
        gpu=CHECKPOINT_FORECAST.gpu,
        gpu_mem_mb=CHECKPOINT_FORECAST.gpu_mem_mb,
        gpu_scorers=CHECKPOINT_FORECAST.gpu_scorers,
    params:
        where=lambda wc, input: Path(input.settings).parent,
        env=checkpoint_env,
        device=CHECKPOINT_FORECAST.device,
        hf_home=machine.hf_home(LOCAL),
        copy_in=lambda wc: [f"{train_dir(wc.run)}/{VALIDATION_SET}"],
    shell:
        turn_shell(
            "{params.env} HF_HOME={params.hf_home} HF_HUB_OFFLINE=1 "
            f"{EVALUATE_PY} seven-day {{params.where}} --device {{params.device}} "
            "> {log} 2>&1"
        )


rule validation_forecasts:
    # Each checkpoint's forecasts of a fixed sample of the run's validation
    # blocks, with their history and truth, which the
    # dashboard sets against the truth
    # (nowcastfoundation.finetune.evaluate.validation_forecasts), on the
    # checkpoint scoring device, at the validation-loss evaluation's priority.
    input:
        settings=f"{TRAIN}/n{{n}}/settings.json",
        adapter=f"{TRAIN}/n{{n}}/finetuned-ckpt/adapter_model.safetensors",
        # Its code and validation set, by content (`key_file`), so it
        # reruns when either changes, never on a restart.
        code=SCORING.evaluator_key_input,
        validation_set=validation_set_key,
    output:
        f"{TRAIN}/n{{n}}/{evaluations.VALIDATION_FILE}",
    log:
        f"{TRAIN}/logs/validation-forecasts-n{{n}}.log",
    benchmark:
        f"{TRAIN}/benchmarks/validation_forecasts/n{{n}}.tsv"
    priority: evaluation_priority
    # One GPU job a checkpoint or reference, its shards in turn, where
    # Slurm scores on GPUs (score_group).
    group:
        score_group("checkpoint")
    conda:
        TOOLS_ENV
    threads: EVALUATION_THREADS
    resources:
        **gpu_partition(CHECKPOINT_FORECAST.gpu),
        **gpu_turn(),
        **SHARD_LIMIT,
        mem_mb=memory.from_benchmark(
            f"{TRAIN}/benchmarks/validation_forecasts/n{{n}}.tsv",
            3072,
            like=("n",),
            cluster=cluster_rule("validation_forecasts"),
        ),
        gpu=CHECKPOINT_FORECAST.gpu,
        gpu_mem_mb=CHECKPOINT_FORECAST.gpu_mem_mb,
        gpu_scorers=CHECKPOINT_FORECAST.gpu_scorers,
    params:
        where=lambda wc, input: Path(input.settings).parent,
        env=checkpoint_env,
        device=CHECKPOINT_FORECAST.device,
        hf_home=machine.hf_home(LOCAL),
        copy_in=lambda wc: [f"{train_dir(wc.run)}/{VALIDATION_SET}"],
    shell:
        turn_shell(
            "{params.env} HF_HOME={params.hf_home} HF_HUB_OFFLINE=1 "
            f"{EVALUATE_PY} validation {{params.where}} --device {{params.device}} "
            "> {log} 2>&1"
        )


rule validation_forecasts_base:
    # Base Chronos-3's forecasts of the same blocks, once a run, for the
    # dashboard's zero-shot line beside the checkpoints'.
    input:
        settings=lambda wc: (
            f"{train_dir(wc.run)}/n{first_prefix(wc.run)}/settings.json"
        ),
        # Its code and validation set, by content (`key_file`), so it
        # reruns when either changes, never on a restart.
        code=SCORING.evaluator_key_input,
        validation_set=validation_set_key,
    output:
        f"{TRAIN}/{evaluations.VALIDATION_BASE}",
    log:
        f"{TRAIN}/logs/validation-forecasts-base.log",
    benchmark:
        f"{TRAIN}/benchmarks/validation_forecasts_base.tsv"
    priority: base_priority
    # A GPU job of its own where Slurm scores on GPUs (score_group): only
    # the dashboard reads it, so its failure fails no score.
    group:
        score_group("validation_base")
    conda:
        TOOLS_ENV
    threads: EVALUATION_THREADS
    resources:
        **gpu_partition(CHECKPOINT_FORECAST.gpu),
        **gpu_turn(),
        **SHARD_LIMIT,
        mem_mb=memory.from_benchmark(
            f"{TRAIN}/benchmarks/validation_forecasts_base.tsv",
            3072,
            like=("run",),
            cluster=cluster_rule("validation_forecasts_base"),
        ),
        gpu=CHECKPOINT_FORECAST.gpu,
        gpu_mem_mb=CHECKPOINT_FORECAST.gpu_mem_mb,
        gpu_scorers=CHECKPOINT_FORECAST.gpu_scorers,
    params:
        where=lambda wc, input: Path(input.settings).parent,
        env=checkpoint_env,
        device=CHECKPOINT_FORECAST.device,
        hf_home=machine.hf_home(LOCAL),
        copy_in=lambda wc: [f"{train_dir(wc.run)}/{VALIDATION_SET}"],
    shell:
        turn_shell(
            "{params.env} HF_HOME={params.hf_home} HF_HUB_OFFLINE=1 "
            f"{EVALUATE_PY} validation-base {{params.where}} "
            "--device {params.device} > {log} 2>&1"
        )


rule run_progress:
    # A run's fine-tuning progress tables from its own files, as they
    # stand: losses by step, the 7-day check and the BDBV check by
    # checkpoint, for its SI figure (flowlib.progress; the paper's
    # progress_<run> rule).
    input:
        lambda wc: [
            f
            for n in run_prefixes(wc.run)
            for f in [f"{train_dir(wc.run)}/n{n}/settings.json", *offloaded(wc.run, n)]
        ],
    output:
        loss=f"{RUN}/reports/progress/loss.csv",
        seven_day=f"{RUN}/reports/progress/seven-day.csv",
        bdbv=f"{RUN}/reports/progress/bdbv.csv",
    log:
        f"{RUN}/logs/progress.log",
    localrule: True
    params:
        train=lambda wc: train_dir(wc.run),
        prefixes=lambda wc: run_prefixes(wc.run),
    run:
        progress.write_progress(
            params.train,
            params.prefixes,
            FTC_DIR,
            output.loss,
            output.seven_day,
            output.bdbv,
        )


# Each checkpoint's WIS on its run's validation simulations, as the paper
# scores its studies (paperpipe.validation): the synthetic runner's
# forecasts (paper/scripts/run_synthetic.py) of the first
# `score.validation.outbreaks` simulations of the validation round, by the
# checkpoint (`foundation`, loaded from its folder) and by zero-shot
# Chronos-3, once for every run scored on the same simulations, scored on
# every horizon, the nowcasts and the forecasts to four weeks, by level,
# with coverage. Each is made in `VALIDATION_SHARDS` jobs, every
# `VALIDATION_SHARDS`-th outbreak each on a forecasting job's threads,
# then one cheap job joins them in the whole run's order
# (paper/scripts/gather_synthetic.py). For reporting and the checkpoint
# curves only: the reported checkpoint is the lowest validation loss (rule
# select_checkpoint). The test round is never read.
RUN_SYNTHETIC = (
    "PYTHONPATH=paper uv run --group chronos python paper/scripts/run_synthetic.py"
)
# In the forecasts' environment, whose versions key the nowcasts.
PRIME_SYNTHETIC = (
    "PYTHONPATH=paper uv run --group chronos python paper/scripts/prime_synthetic.py"
)
VALIDATION_SHARD_BENCHMARK = (
    f"{TRAIN}/benchmarks/validation_synthetic_shard/n{{n}}-{{shard}}.tsv"
)
ZERO_SHOT_SHARD_BENCHMARK = (
    f"{ZERO_SHOT_DIR}/benchmarks/validation_synthetic_base_shard/" "{key}-{shard}.tsv"
)


rule validation_synthetic_base_shard:
    # Shard `shard` of zero-shot Chronos-3 on the scored validation
    # simulations of every run keyed `key` (`zero_shot_key`), read from
    # the first of them (`zero_shot_run`), once its first checkpoint is
    # trained.
    input:
        settings=lambda wc: (
            f"{train_dir(zero_shot_run(wc.key))}/"
            f"n{first_prefix(zero_shot_run(wc.key))}/settings.json"
        ),
        sims=lambda wc: run_validation_sims(zero_shot_run(wc.key)),
    output:
        **synthetic_outputs(f"{ZERO_SHOT}/shards/{{shard}}.csv.gz"),
    log:
        f"{ZERO_SHOT_DIR}/logs/zero-shot-{{key}}-shard-{{shard}}.log",
    benchmark:
        ZERO_SHOT_SHARD_BENCHMARK
    wildcard_constraints:
        key=r"[0-9a-f]{12}",
        shard=r"\d+",
    priority: REFERENCE_PRIORITY
    # One GPU job a checkpoint or reference, its shards in turn, where
    # Slurm scores on GPUs (score_group).
    group:
        zero_shot_group(lambda wc: RUNS[zero_shot_run(wc.key)].size)
    conda:
        TOOLS_ENV
    threads: SYNTHETIC_THREADS
    resources:
        **gpu_partition(CHECKPOINT_FORECAST.gpu),
        **gpu_turn(),
        **SHARD_LIMIT,
        # At most SYNTH_SLOTS at once: each can run for days.
        mem_mb=memory.from_benchmark(
            ZERO_SHOT_SHARD_BENCHMARK,
            SYNTHETIC_MEMORY,
            like=[("shard",), ("key", "shard")],
            cluster=cluster_rule("validation_synthetic_base_shard"),
        ),
        gpu=CHECKPOINT_FORECAST.gpu,
        gpu_mem_mb=CHECKPOINT_FORECAST.gpu_mem_mb,
        gpu_scorers=CHECKPOINT_FORECAST.gpu_scorers,
        synth_slots=1,
    params:
        env=checkpoint_env,
        device=synthetic_device(CHECKPOINT_FORECAST.device),
        hf_home=machine.hf_home(LOCAL),
        sims=lambda wc: f"{RUNS[zero_shot_run(wc.key)].dir}/sims",
        seeds=lambda wc: " ".join(
            map(str, validation_scored_seeds(zero_shot_run(wc.key)))
        ),
        outbreaks=VALIDATION["outbreaks"],
        samples=VALIDATION["samples"],
        model=ZERO_SHOT_MODEL,
        # At the size of the runs keyed `key` (`zero_shot_key`).
        size=lambda wc: RUNS[zero_shot_run(wc.key)].size,
        shards=VALIDATION_SHARDS,
        workers=SYNTHETIC_WORKERS,
    shell:
        turn_shell(
            "{params.env} HF_HOME={params.hf_home} HF_HUB_OFFLINE=1 "
            "CHRONOS_SIZE={params.size} "
            f"{RUN_SYNTHETIC} {{params.sims}} {{output.forecasts}} "
            "--seeds {params.seeds} --models {params.model} "
            "--outbreaks {params.outbreaks} --samples {params.samples} "
            "--shard {wildcards.shard} --shards {params.shards} "
            "--device {params.device} --workers {params.workers} "
            "--threads {threads} > {log} 2>&1"
        )


rule validation_synthetic_base:
    # Zero-shot's shards joined: what every run keyed `key` reads.
    input:
        shards=lambda wc: synthetic_shards(
            os.path.join(ZERO_SHOT.format(key=wc.key), "shards")
        ),
    output:
        f"{ZERO_SHOT}/zero-shot.csv.gz",
    log:
        f"{ZERO_SHOT_DIR}/logs/zero-shot-{{key}}.log",
    wildcard_constraints:
        key=r"[0-9a-f]{12}",
    priority: REFERENCE_PRIORITY
    conda:
        TOOLS_ENV
    threads: 1
    resources:
        mem_mb=VALIDATION_GATHER_MEMORY,
    shell:
        "PYTHONPATH=paper uv run python paper/scripts/gather_synthetic.py "
        "{output} {input.shards} > {log} 2>&1"


REFERENCE_SHARD_BENCHMARK = (
    f"{ZERO_SHOT_DIR}/benchmarks/validation_synthetic_reference_shard/"
    "{prefix}-{key}-{shard}.tsv"
)


rule validation_synthetic_nowcasts_shard:
    # Shard `shard` of a further zero-shot model's baselinenowcast
    # nowcasts of the scored validation simulations, fitted on the CPU
    # into the score cache's nowcasts (prime_synthetic.py), with the
    # forecasts' arguments: its GPU shard then only reads them.
    input:
        sims=lambda wc: run_validation_sims(reference_run(wc.prefix, wc.key)),
    output:
        f"{REFERENCE}/{NOWCAST_SHARDS}/{{shard}}.done",
    log:
        f"{ZERO_SHOT_DIR}/logs/{{prefix}}-{{key}}-nowcasts-{{shard}}.log",
    benchmark:
        f"{ZERO_SHOT_DIR}/benchmarks/validation_synthetic_nowcasts_shard/"
        "{prefix}-{key}-{shard}.tsv"
    wildcard_constraints:
        prefix="|".join(REFERENCE_MODELS),
        key=r"[0-9a-f]{12}",
        shard=r"\d+",
    priority: REFERENCE_PRIORITY
    conda:
        TOOLS_ENV
    threads: 1
    resources:
        mem_mb=memory.from_benchmark(
            f"{ZERO_SHOT_DIR}/benchmarks/validation_synthetic_nowcasts_shard/"
            "{prefix}-{key}-{shard}.tsv",
            VALIDATION_MEMORY,
            like=[("prefix", "shard"), ("prefix", "key", "shard")],
            cluster=cluster_rule("validation_synthetic_nowcasts_shard"),
        ),
    params:
        env=nowcast_env,
        sims=lambda wc: f"{RUNS[reference_run(wc.prefix, wc.key)].dir}/sims",
        seeds=lambda wc: " ".join(
            map(str, validation_scored_seeds(reference_run(wc.prefix, wc.key)))
        ),
        outbreaks=VALIDATION["outbreaks"],
        samples=VALIDATION["samples"],
        model=lambda wc: REFERENCE_MODELS[wc.prefix],
        shards=SYNTHETIC_NOWCAST_SHARDS,
    shell:
        "env {params.env} "
        f"{PRIME_SYNTHETIC} {{params.sims}} "
        "--seeds {params.seeds} --models {params.model} "
        "--outbreaks {params.outbreaks} --samples {params.samples} "
        "--shard {wildcards.shard} --shards {params.shards} > {log} 2>&1 "
        "&& touch {output}"


rule validation_synthetic_reference_shard:
    # Shard `shard` of a further zero-shot model (`REFERENCE_MODELS`) on
    # the scored validation simulations of every run keyed `key`
    # (`reference_key`), as validation_synthetic_base_shard runs zero-shot.
    input:
        settings=lambda wc: (
            f"{train_dir(reference_run(wc.prefix, wc.key))}/"
            f"n{first_prefix(reference_run(wc.prefix, wc.key))}/settings.json"
        ),
        sims=lambda wc: run_validation_sims(reference_run(wc.prefix, wc.key)),
        # Its baselinenowcast nowcasts, fitted on the CPU first.
        nowcasts=lambda wc: SCORING.synthetic_nowcasts(
            wc, REFERENCE.format(prefix=wc.prefix, key=wc.key)
        ),
    output:
        **synthetic_outputs(f"{REFERENCE}/shards/{{shard}}.csv.gz"),
    log:
        f"{ZERO_SHOT_DIR}/logs/{{prefix}}-{{key}}-shard-{{shard}}.log",
    benchmark:
        REFERENCE_SHARD_BENCHMARK
    wildcard_constraints:
        prefix="|".join(REFERENCE_MODELS),
        key=r"[0-9a-f]{12}",
        shard=r"\d+",
    priority: REFERENCE_PRIORITY
    # One GPU job a checkpoint or reference, its shards in turn, where
    # Slurm scores on GPUs (score_group).
    group:
        zero_shot_group(lambda wc: RUNS[reference_run(wc.prefix, wc.key)].size)
    conda:
        TOOLS_ENV
    threads: SYNTHETIC_THREADS
    resources:
        **gpu_partition(CHECKPOINT_FORECAST.gpu),
        **gpu_turn(),
        **SHARD_LIMIT,
        # At most SYNTH_SLOTS at once: each can run for days.
        mem_mb=memory.from_benchmark(
            REFERENCE_SHARD_BENCHMARK,
            SYNTHETIC_MEMORY,
            like=[("prefix", "shard"), ("prefix", "key", "shard")],
            cluster=cluster_rule("validation_synthetic_reference_shard"),
        ),
        gpu=CHECKPOINT_FORECAST.gpu,
        gpu_mem_mb=CHECKPOINT_FORECAST.gpu_mem_mb,
        gpu_scorers=CHECKPOINT_FORECAST.gpu_scorers,
        synth_slots=1,
    params:
        env=checkpoint_env,
        device=synthetic_device(CHECKPOINT_FORECAST.device),
        hf_home=machine.hf_home(LOCAL),
        sims=lambda wc: f"{RUNS[reference_run(wc.prefix, wc.key)].dir}/sims",
        seeds=lambda wc: " ".join(
            map(str, validation_scored_seeds(reference_run(wc.prefix, wc.key)))
        ),
        outbreaks=VALIDATION["outbreaks"],
        samples=VALIDATION["samples"],
        model=lambda wc: REFERENCE_MODELS[wc.prefix],
        size=lambda wc: RUNS[reference_run(wc.prefix, wc.key)].size,
        shards=VALIDATION_SHARDS,
        workers=SYNTHETIC_WORKERS,
    shell:
        turn_shell(
            "{params.env} HF_HOME={params.hf_home} HF_HUB_OFFLINE=1 "
            "CHRONOS_SIZE={params.size} "
            f"{RUN_SYNTHETIC} {{params.sims}} {{output.forecasts}} "
            "--seeds {params.seeds} --models {params.model} "
            "--outbreaks {params.outbreaks} --samples {params.samples} "
            "--shard {wildcards.shard} --shards {params.shards} "
            "--device {params.device} --workers {params.workers} "
            "--threads {threads} > {log} 2>&1"
        )


rule validation_synthetic_baseline_shard:
    # Shard `shard` of a baseline (`BASELINE_MODELS`) on the scored
    # validation simulations of every run keyed `key`: the outbreaks the
    # checkpoints' shards forecast, on the CPU, as it needs no Chronos-3.
    input:
        sims=lambda wc: run_validation_sims(reference_run(wc.prefix, wc.key)),
    output:
        **synthetic_outputs(f"{REFERENCE}/shards/{{shard}}.csv.gz"),
    log:
        f"{ZERO_SHOT_DIR}/logs/{{prefix}}-{{key}}-shard-{{shard}}.log",
    benchmark:
        f"{ZERO_SHOT_DIR}/benchmarks/validation_synthetic_baseline_shard/"
        "{prefix}-{key}-{shard}.tsv"
    wildcard_constraints:
        prefix="|".join(BASELINE_MODELS),
        key=r"[0-9a-f]{12}",
        shard=r"\d+",
    priority: REFERENCE_PRIORITY
    conda:
        TOOLS_ENV
    threads: 1
    resources:
        mem_mb=memory.from_benchmark(
            f"{ZERO_SHOT_DIR}/benchmarks/validation_synthetic_baseline_shard/"
            "{prefix}-{key}-{shard}.tsv",
            VALIDATION_MEMORY,
            like=[("prefix", "shard"), ("prefix", "key", "shard")],
            cluster=cluster_rule("validation_synthetic_baseline_shard"),
        ),
    params:
        env=nowcast_env,
        sims=lambda wc: f"{RUNS[reference_run(wc.prefix, wc.key)].dir}/sims",
        seeds=lambda wc: " ".join(
            map(str, validation_scored_seeds(reference_run(wc.prefix, wc.key)))
        ),
        outbreaks=VALIDATION["outbreaks"],
        samples=VALIDATION["samples"],
        model=lambda wc: BASELINE_MODELS[wc.prefix],
        shards=VALIDATION_SHARDS,
    shell:
        "env {params.env} "
        f"{RUN_SYNTHETIC} {{params.sims}} {{output.forecasts}} "
        "--seeds {params.seeds} --models {params.model} "
        "--outbreaks {params.outbreaks} --samples {params.samples} "
        "--shard {wildcards.shard} --shards {params.shards} "
        "--threads {threads} > {log} 2>&1"


rule validation_synthetic_reference:
    # A further zero-shot model's or a baseline's shards joined: what every run keyed
    # `key` reads.
    input:
        shards=lambda wc: synthetic_shards(
            os.path.join(REFERENCE.format(prefix=wc.prefix, key=wc.key), "shards")
        ),
    output:
        f"{REFERENCE}/forecasts.csv.gz",
    log:
        f"{ZERO_SHOT_DIR}/logs/{{prefix}}-{{key}}.log",
    wildcard_constraints:
        prefix="|".join(FURTHER_REFERENCES),
        key=r"[0-9a-f]{12}",
    priority: REFERENCE_PRIORITY
    conda:
        TOOLS_ENV
    threads: 1
    resources:
        mem_mb=VALIDATION_GATHER_MEMORY,
    shell:
        "PYTHONPATH=paper uv run python paper/scripts/gather_synthetic.py "
        "{output} {input.shards} > {log} 2>&1"


rule validation_synthetic_shard:
    # Shard `shard` of checkpoint n<N> (`foundation`, loaded from its
    # folder) on the run's scored validation simulations.
    input:
        settings=f"{TRAIN}/n{{n}}/settings.json",
        adapter=f"{TRAIN}/n{{n}}/finetuned-ckpt/adapter_model.safetensors",
        sims=validation_sims,
    output:
        **synthetic_outputs(
            f"{TRAIN}/n{{n}}/validation-synthetic-shards/{{shard}}.csv.gz"
        ),
    log:
        f"{TRAIN}/logs/validation-synthetic-n{{n}}-shard-{{shard}}.log",
    benchmark:
        VALIDATION_SHARD_BENCHMARK
    wildcard_constraints:
        shard=r"\d+",
    priority: evaluation_priority
    # One GPU job a checkpoint or reference, its shards in turn, where
    # Slurm scores on GPUs (score_group).
    group:
        score_group("checkpoint")
    conda:
        TOOLS_ENV
    threads: SYNTHETIC_THREADS
    resources:
        **gpu_partition(CHECKPOINT_FORECAST.gpu),
        **gpu_turn(),
        **SHARD_LIMIT,
        # At most SYNTH_SLOTS at once: each can run for days.
        mem_mb=memory.from_benchmark(
            VALIDATION_SHARD_BENCHMARK,
            SYNTHETIC_MEMORY,
            like=[("shard",), ("n", "shard"), ("run", "n", "shard")],
            cluster=cluster_rule("validation_synthetic_shard"),
        ),
        gpu=CHECKPOINT_FORECAST.gpu,
        gpu_mem_mb=CHECKPOINT_FORECAST.gpu_mem_mb,
        gpu_scorers=CHECKPOINT_FORECAST.gpu_scorers,
        synth_slots=1,
    params:
        env=checkpoint_env,
        device=synthetic_device(CHECKPOINT_FORECAST.device),
        hf_home=machine.hf_home(LOCAL),
        where=lambda wc, input: Path(input.settings).parent,
        sims=lambda wc: f"{RUNS[wc.run].dir}/sims",
        seeds=lambda wc: " ".join(map(str, validation_scored_seeds(wc.run))),
        outbreaks=VALIDATION["outbreaks"],
        samples=VALIDATION["samples"],
        shards=VALIDATION_SHARDS,
        workers=SYNTHETIC_WORKERS,
    shell:
        turn_shell(
            claims.guard(
                ROOT_DIR,
                "{params.env} HF_HOME={params.hf_home} HF_HUB_OFFLINE=1 "
                "BDBV_CHRONOS_FT={params.where} "
                f"{RUN_SYNTHETIC} {{params.sims}} {{output.forecasts}} "
                "--seeds {params.seeds} --models foundation "
                "--outbreaks {params.outbreaks} --samples {params.samples} "
                "--shard {wildcards.shard} --shards {params.shards} "
                "--device {params.device} --workers {params.workers} "
                "--threads {threads} > {log} 2>&1",
                output="{output.forecasts}",
            )
        )


rule validation_synthetic:
    # Checkpoint n<N>'s shards joined.
    input:
        shards=lambda wc: synthetic_shards(
            f"{train_dir(wc.run)}/n{wc.n}/validation-synthetic-shards"
        ),
    output:
        f"{TRAIN}/n{{n}}/validation-synthetic.csv.gz",
    log:
        f"{TRAIN}/logs/validation-synthetic-n{{n}}.log",
    priority: evaluation_priority
    conda:
        TOOLS_ENV
    threads: 1
    resources:
        mem_mb=VALIDATION_GATHER_MEMORY,
    shell:
        "PYTHONPATH=paper uv run python paper/scripts/gather_synthetic.py "
        "{output} {input.shards} > {log} 2>&1"


rule validation_scores:
    # The run's checkpoints and zero-shot scored on the validation
    # simulations, in one table (paperpipe validation-scores).
    input:
        base=lambda wc: zero_shot(wc.run),
        references=lambda wc: zero_shot_references(wc.run),
        checkpoints=lambda wc: [
            f"{train_dir(wc.run)}/n{n}/validation-synthetic.csv.gz"
            for n in run_prefixes(wc.run)
        ],
    output:
        f"{RUN}/reports/validation-scores.csv",
    log:
        f"{RUN}/logs/validation-scores.log",
    benchmark:
        f"{TRAIN}/benchmarks/validation_scores.tsv"
    conda:
        TOOLS_ENV
    # Its last peak; on a cluster at least its table entry
    # (flowlib.memory.cluster_mb), doubled at each retry.
    resources:
        mem_mb=memory.from_benchmark(
            f"{TRAIN}/benchmarks/validation_scores.tsv",
            machine.DEFAULT_MB,
            like=("run",),
            cluster=cluster_rule("validation_scores"),
        ),
    params:
        checkpoints=lambda wc, input: " ".join(
            f"--checkpoint {Path(f).parent.name}="
            f"{Path(f).parent.name.removeprefix('n')}={f}"
            for f in input.checkpoints
        ),
        references=lambda wc, input: " ".join(
            f"--reference {f}" for f in input.references
        ),
        seeds=lambda wc: " ".join(map(str, validation_scored_seeds(wc.run))),
        test=" ".join(map(str, TRAINING.test_seeds())),
    shell:
        "PYTHONPATH=paper uv run python -m paperpipe validation-scores "
        "--run-name {wildcards.run} --base {input.base} {params.references} "
        "{params.checkpoints} "
        "--seeds {params.seeds} --held-out-seeds {params.test} "
        "--out {output} > {log} 2>&1"
