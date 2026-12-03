# Offloaded held-out evaluation: with `finetune.eval: offload`,
# score step 0 and each checkpoint, in the `evaluate` group
# (WORKER_GROUPS places it). With the 7-day check and the validation
# forecasts, each runs on the checkpoint scoring device
# (`compute.scoring_forecast`): the CPU while a run trains, a whole GPU
# once none does, right after the hand-offs and the next segment's
# batches (`Scoring.evaluation_priority`). It never pauses training, and
# no release or check waits for it. Each held-out pass (step 0, a
# checkpoint) runs as `score.eval_shards` jobs on a forecasting job's
# threads, so they start on whatever cores free up, and one cheap job
# joins them (nowcastfoundation.finetune.evaluate.gather_shards).
# Files and readers: workflow/flowlib/evaluations.py.


rule evaluate_base_shard:
    # Shard `shard` of step 0's pass (base Chronos-2 on every held-out
    # block): the start loss each checkpoint's sidecar needs.
    input:
        settings=lambda wc: (
            f"{train_dir(wc.run)}/n{first_prefix(wc.run)}/settings.json"
        ),
        # Its code and held-out set, by content (`key_file`), so it
        # reruns when either changes, never on a restart.
        code=SCORING.evaluator_key_input,
        held_out=held_out_key,
    output:
        f"{TRAIN}/evals/step-0000000-shards/{{shard}}.pkl",
    log:
        f"{TRAIN}/logs/evaluate-base-shard-{{shard}}.log",
    benchmark:
        f"{TRAIN}/benchmarks/evaluate_base_shard/{{shard}}.tsv"
    wildcard_constraints:
        shard=r"\d+",
    priority: evaluation_priority
    conda:
        TOOLS_ENV
    threads: EVALUATION_THREADS
    resources:
        mem_mb=memory.from_benchmark(
            f"{TRAIN}/benchmarks/evaluate_base_shard/{{shard}}.tsv",
            EVALUATION_MEMORY,
            like=("run",),
        ),
        gpu=CHECKPOINT_FORECAST.gpu,
    params:
        where=lambda wc, input: Path(input.settings).parent,
        env=checkpoint_env,
        device=CHECKPOINT_FORECAST.device,
        hf_home=LOCAL.get("HF_HOME", "output/finetune/hf"),
        copy_in=lambda wc: [
            f"{train_dir(wc.run)}/evals/step-0000000/",
            f"{train_dir(wc.run)}/{HELD_OUT_BLOCKS}",
        ],
        cache=f"{CACHE}/held-out-base",
        shards=EVAL_SHARDS,
    shell:
        "{params.env} HF_HOME={params.hf_home} HF_HUB_OFFLINE=1 "
        f"{EVALUATE_PY} base {{params.where}} --device {{params.device}} "
        "--shard {wildcards.shard} --shards {params.shards} --out {output} "
        "--cache {params.cache} > {log} 2>&1"


rule evaluate_base:
    # Step 0's shards joined. Kept in the score cache by model, held-out
    # set, evaluator and precision, so it is scored once.
    input:
        settings=lambda wc: (
            f"{train_dir(wc.run)}/n{first_prefix(wc.run)}/settings.json"
        ),
        code=SCORING.evaluator_key_input,
        held_out=held_out_key,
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
        mem_mb=EVALUATION_MEMORY,
    params:
        where=lambda wc, input: Path(input.settings).parent,
        device=CHECKPOINT_FORECAST.device,
        cache=f"{CACHE}/held-out-base",
    shell:
        f"{EVALUATE_PY} base {{params.where}} --device {{params.device}} "
        "--gather {input.shards} --cache {params.cache} > {log} 2>&1"


rule evaluate_checkpoint_shard:
    # Shard `shard` of checkpoint n<N>'s held-out pass.
    input:
        settings=f"{TRAIN}/n{{n}}/settings.json",
        adapter=f"{TRAIN}/n{{n}}/finetuned-ckpt/adapter_model.safetensors",
        # Its code and held-out set, by content (`key_file`), so it
        # reruns when either changes, never on a restart.
        code=SCORING.evaluator_key_input,
        held_out=held_out_key,
    output:
        f"{TRAIN}/n{{n}}/held-out-shards/{{shard}}.pkl",
    log:
        f"{TRAIN}/logs/evaluate-checkpoint-n{{n}}-shard-{{shard}}.log",
    benchmark:
        f"{TRAIN}/benchmarks/evaluate_checkpoint_shard/n{{n}}-{{shard}}.tsv"
    wildcard_constraints:
        shard=r"\d+",
    priority: evaluation_priority
    conda:
        TOOLS_ENV
    threads: EVALUATION_THREADS
    resources:
        mem_mb=memory.from_benchmark(
            f"{TRAIN}/benchmarks/evaluate_checkpoint_shard/n{{n}}-{{shard}}.tsv",
            EVALUATION_MEMORY,
            like=("n", "shard"),
        ),
        gpu=CHECKPOINT_FORECAST.gpu,
    params:
        where=lambda wc, input: Path(input.settings).parent,
        env=checkpoint_env,
        device=CHECKPOINT_FORECAST.device,
        hf_home=LOCAL.get("HF_HOME", "output/finetune/hf"),
        copy_in=evaluate_inputs_from,
        shards=EVAL_SHARDS,
    shell:
        "{params.env} HF_HOME={params.hf_home} HF_HUB_OFFLINE=1 "
        f"{EVALUATE_PY} checkpoint {{params.where}} --device {{params.device}} "
        "--shard {wildcards.shard} --shards {params.shards} --out {output} "
        "> {log} 2>&1"


rule evaluate_checkpoint:
    # Checkpoint n<N>'s shards joined into its held-out sidecar.
    input:
        settings=f"{TRAIN}/n{{n}}/settings.json",
        # Step 0 (base Chronos-2) only, for the start loss: not the
        # segments' step evaluations, which queue behind the trainer.
        base=f"{TRAIN}/evals/step-0000000.json",
        # Earlier checkpoints' settings: `evaluations.start_loss` reads their
        # held_out_loss_start when the run evaluated them in the trainer.
        earlier=earlier_settings,
        code=SCORING.evaluator_key_input,
        held_out=held_out_key,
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
        mem_mb=EVALUATION_MEMORY,
    params:
        where=lambda wc, input: Path(input.settings).parent,
        device=CHECKPOINT_FORECAST.device,
    shell:
        f"{EVALUATE_PY} checkpoint {{params.where}} --device {{params.device}} "
        "--gather {input.shards} > {log} 2>&1"


rule seven_day_check:
    # Each checkpoint's 7-day row against the 7-day sums
    # of its daily rows (median ratio, sums in its 90% interval) and the
    # roughness of its median against the truth's, on the run's held-out
    # blocks (nowcastfoundation.finetune.evaluate.seven_day_check), on the
    # forecasting device beside the trainer, however the run evaluates.
    input:
        settings=f"{TRAIN}/n{{n}}/settings.json",
        adapter=f"{TRAIN}/n{{n}}/finetuned-ckpt/adapter_model.safetensors",
        # Its code and held-out set, by content (`key_file`), so it
        # reruns when either changes, never on a restart.
        code=SCORING.evaluator_key_input,
        held_out=held_out_key,
    output:
        f"{TRAIN}/n{{n}}/seven-day.json",
    log:
        f"{TRAIN}/logs/seven-day-n{{n}}.log",
    benchmark:
        f"{TRAIN}/benchmarks/seven_day_check/n{{n}}.tsv"
    priority: evaluation_priority
    conda:
        TOOLS_ENV
    threads: EVALUATION_THREADS
    resources:
        mem_mb=memory.from_benchmark(
            f"{TRAIN}/benchmarks/seven_day_check/n{{n}}.tsv", 3072, like=("n",)
        ),
        gpu=CHECKPOINT_FORECAST.gpu,
    params:
        where=lambda wc, input: Path(input.settings).parent,
        env=checkpoint_env,
        device=CHECKPOINT_FORECAST.device,
        hf_home=LOCAL.get("HF_HOME", "output/finetune/hf"),
        copy_in=lambda wc: [f"{train_dir(wc.run)}/{HELD_OUT_BLOCKS}"],
    shell:
        "{params.env} HF_HOME={params.hf_home} HF_HUB_OFFLINE=1 "
        f"{EVALUATE_PY} seven-day {{params.where}} --device {{params.device}} "
        "> {log} 2>&1"


rule validation_forecasts:
    # Each checkpoint's forecasts of a fixed sample of the run's held-out
    # (validation) blocks, with their history and truth, which the
    # dashboard sets against the truth
    # (nowcastfoundation.finetune.evaluate.validation_forecasts), on the
    # checkpoint scoring device, at the held-out evaluation's priority.
    input:
        settings=f"{TRAIN}/n{{n}}/settings.json",
        adapter=f"{TRAIN}/n{{n}}/finetuned-ckpt/adapter_model.safetensors",
        # Its code and held-out set, by content (`key_file`), so it
        # reruns when either changes, never on a restart.
        code=SCORING.evaluator_key_input,
        held_out=held_out_key,
    output:
        f"{TRAIN}/n{{n}}/{evaluations.VALIDATION_FILE}",
    log:
        f"{TRAIN}/logs/validation-forecasts-n{{n}}.log",
    benchmark:
        f"{TRAIN}/benchmarks/validation_forecasts/n{{n}}.tsv"
    priority: evaluation_priority
    conda:
        TOOLS_ENV
    threads: EVALUATION_THREADS
    resources:
        mem_mb=memory.from_benchmark(
            f"{TRAIN}/benchmarks/validation_forecasts/n{{n}}.tsv", 3072, like=("n",)
        ),
        gpu=CHECKPOINT_FORECAST.gpu,
    params:
        where=lambda wc, input: Path(input.settings).parent,
        env=checkpoint_env,
        device=CHECKPOINT_FORECAST.device,
        hf_home=LOCAL.get("HF_HOME", "output/finetune/hf"),
        copy_in=lambda wc: [f"{train_dir(wc.run)}/{HELD_OUT_BLOCKS}"],
    shell:
        "{params.env} HF_HOME={params.hf_home} HF_HUB_OFFLINE=1 "
        f"{EVALUATE_PY} validation {{params.where}} --device {{params.device}} "
        "> {log} 2>&1"


rule validation_forecasts_base:
    # Base Chronos-2's forecasts of the same blocks, once a run, for the
    # dashboard's zero-shot line beside the checkpoints'.
    input:
        settings=lambda wc: (
            f"{train_dir(wc.run)}/n{first_prefix(wc.run)}/settings.json"
        ),
        # Its code and held-out set, by content (`key_file`), so it
        # reruns when either changes, never on a restart.
        code=SCORING.evaluator_key_input,
        held_out=held_out_key,
    output:
        f"{TRAIN}/{evaluations.VALIDATION_BASE}",
    log:
        f"{TRAIN}/logs/validation-forecasts-base.log",
    benchmark:
        f"{TRAIN}/benchmarks/validation_forecasts_base.tsv"
    priority: evaluation_priority
    conda:
        TOOLS_ENV
    threads: EVALUATION_THREADS
    resources:
        mem_mb=memory.from_benchmark(
            f"{TRAIN}/benchmarks/validation_forecasts_base.tsv", 3072, like=("run",)
        ),
        gpu=CHECKPOINT_FORECAST.gpu,
    params:
        where=lambda wc, input: Path(input.settings).parent,
        env=checkpoint_env,
        device=CHECKPOINT_FORECAST.device,
        hf_home=LOCAL.get("HF_HOME", "output/finetune/hf"),
        copy_in=lambda wc: [f"{train_dir(wc.run)}/{HELD_OUT_BLOCKS}"],
    shell:
        "{params.env} HF_HOME={params.hf_home} HF_HUB_OFFLINE=1 "
        f"{EVALUATE_PY} validation-base {{params.where}} "
        "--device {params.device} > {log} 2>&1"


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
# checkpoint (`foundation`, loaded from its folder) and once a run by
# zero-shot Chronos-2, scored on every horizon, the nowcasts and the
# forecasts to four weeks, by level, with coverage. For reporting and the
# checkpoint curves only: the reported checkpoint is the lowest held-out
# loss (rule select_checkpoint). The test round is never read.
RUN_SYNTHETIC = (
    "PYTHONPATH=paper uv run --group chronos python paper/scripts/run_synthetic.py"
)


rule validation_synthetic_base:
    # Zero-shot Chronos-2 on the run's scored validation simulations, once.
    input:
        settings=lambda wc: (
            f"{train_dir(wc.run)}/n{first_prefix(wc.run)}/settings.json"
        ),
        sims=validation_sims,
    output:
        f"{TRAIN}/validation-synthetic/zero-shot.csv.gz",
    log:
        f"{TRAIN}/logs/validation-synthetic-base.log",
    priority: evaluation_priority
    conda:
        TOOLS_ENV
    threads: EVALUATION_THREADS
    resources:
        gpu=CHECKPOINT_FORECAST.gpu,
        # At most SYNTH_SLOTS at once (config/local.env): one can run for
        # days and holds its cores throughout (#1406).
        synth_slots=1,
    params:
        env=checkpoint_env,
        device=synthetic_device(CHECKPOINT_FORECAST.device),
        hf_home=LOCAL.get("HF_HOME", "output/finetune/hf"),
        sims=lambda wc: f"{RUNS[wc.run].dir}/sims",
        seeds=lambda wc: " ".join(map(str, validation_scored_seeds(wc.run))),
        outbreaks=VALIDATION["outbreaks"],
        samples=VALIDATION["samples"],
    shell:
        "{params.env} HF_HOME={params.hf_home} HF_HUB_OFFLINE=1 "
        f"{RUN_SYNTHETIC} {{params.sims}} {{output}} "
        "--seeds {params.seeds} --models foundation_zeroshot "
        "--outbreaks {params.outbreaks} --samples {params.samples} "
        "--device {params.device} --threads {threads} > {log} 2>&1"


rule validation_synthetic:
    # Checkpoint n<N> (`foundation`, loaded from its folder) on the same
    # simulations.
    input:
        settings=f"{TRAIN}/n{{n}}/settings.json",
        adapter=f"{TRAIN}/n{{n}}/finetuned-ckpt/adapter_model.safetensors",
        sims=validation_sims,
    output:
        f"{TRAIN}/n{{n}}/validation-synthetic.csv.gz",
    log:
        f"{TRAIN}/logs/validation-synthetic-n{{n}}.log",
    priority: evaluation_priority
    conda:
        TOOLS_ENV
    threads: EVALUATION_THREADS
    resources:
        gpu=CHECKPOINT_FORECAST.gpu,
        # At most SYNTH_SLOTS at once (config/local.env): one can run for
        # days and holds its cores throughout (#1406).
        synth_slots=1,
    params:
        env=checkpoint_env,
        device=synthetic_device(CHECKPOINT_FORECAST.device),
        hf_home=LOCAL.get("HF_HOME", "output/finetune/hf"),
        where=lambda wc, input: Path(input.settings).parent,
        sims=lambda wc: f"{RUNS[wc.run].dir}/sims",
        seeds=lambda wc: " ".join(map(str, validation_scored_seeds(wc.run))),
        outbreaks=VALIDATION["outbreaks"],
        samples=VALIDATION["samples"],
    shell:
        "{params.env} HF_HOME={params.hf_home} HF_HUB_OFFLINE=1 "
        "BDBV_CHRONOS_FT={params.where} "
        f"{RUN_SYNTHETIC} {{params.sims}} {{output}} "
        "--seeds {params.seeds} --models foundation "
        "--outbreaks {params.outbreaks} --samples {params.samples} "
        "--device {params.device} --threads {threads} > {log} 2>&1"


rule validation_scores:
    # The run's checkpoints and zero-shot scored on the validation
    # simulations, in one table (paperpipe validation-scores).
    input:
        base=f"{TRAIN}/validation-synthetic/zero-shot.csv.gz",
        checkpoints=lambda wc: [
            f"{train_dir(wc.run)}/n{n}/validation-synthetic.csv.gz"
            for n in run_prefixes(wc.run)
        ],
    output:
        f"{RUN}/reports/validation-scores.csv",
    log:
        f"{RUN}/logs/validation-scores.log",
    conda:
        TOOLS_ENV
    params:
        checkpoints=lambda wc, input: " ".join(
            f"--checkpoint {Path(f).parent.name}="
            f"{Path(f).parent.name.removeprefix('n')}={f}"
            for f in input.checkpoints
        ),
        seeds=lambda wc: " ".join(map(str, validation_scored_seeds(wc.run))),
        test=" ".join(map(str, TRAINING.test_seeds())),
    shell:
        "PYTHONPATH=paper uv run python -m paperpipe validation-scores "
        "--run-name {wildcards.run} --base {input.base} {params.checkpoints} "
        "--seeds {params.seeds} --held-out-seeds {params.test} "
        "--out {output} > {log} 2>&1"
