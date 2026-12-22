# The Ebola hub's rounds in fine-tuning (bdbvhub.devunit);
# see workflow/README.md, "Ebola hub rounds".


# The reference models at each size a trained run fine-tunes:
# `reference` at the default size, `reference-<size>` at another
# (`ebola_references`).
EBOLA_REFERENCE = r"reference(-(" + "|".join(runs.SIZES) + "))?"


rule ebola_reference:
    input:
        data=rules.hub_data.output,
        folders=lambda wc: [
            f"{f}.done" for f in ebola_reference_folders(ebola_reference_size(wc.ref))
        ],
    output:
        touch(f"{CACHE}/{EBOLA_UNIT}/{{ref}}.done"),
    log:
        f"{CACHE}/log/{EBOLA_UNIT}-{{ref}}.log",
    benchmark:
        f"{CACHE}/benchmarks/ebola_{{ref}}.tsv"
    wildcard_constraints:
        ref=EBOLA_REFERENCE,
    priority: REFERENCE_PRIORITY
    conda:
        TOOLS_ENV
    # Its last peak; on a cluster at least its measured one
    # (flowlib.memory.cluster_mb), doubled at each retry.
    resources:
        mem_mb=memory.from_benchmark(
            f"{CACHE}/benchmarks/ebola_{{ref}}.tsv",
            machine.DEFAULT_MB,
            like=("ref",),
            cluster=cluster_rule("ebola_reference"),
        ),
    params:
        data=lambda wc, input: Path(input.data[0]).parent,
        out=lambda wc, output: Path(output[0]).with_suffix(""),
        folders=lambda wc: " ".join(
            ebola_reference_folders(ebola_reference_size(wc.ref))
        ),
    shell:
        "BDBV_DATA_DIR={params.data} uv run bdbvhub ft-check unit "
        "--data {params.data} --out {params.out} "
        "{params.folders} > {log} 2>&1"


rule ebola_reference_skill:
    # The reference models scored once at each size: their skill table
    # and their complete-week scores, which each checkpoint's skill at
    # that size reads rather than scoring them again.
    input:
        data=rules.hub_data.output,
        folders=lambda wc: [
            f"{f}.done" for f in ebola_reference_folders(ebola_reference_size(wc.ref))
        ],
    output:
        table=f"{CACHE}/ebola-skill/{{ref}}.csv",
        scores=f"{CACHE}/ebola-scores/{{ref}}.csv.gz",
    log:
        f"{CACHE}/log/ebola-skill-{{ref}}.log",
    benchmark:
        f"{CACHE}/benchmarks/ebola_{{ref}}_skill.tsv"
    wildcard_constraints:
        ref=EBOLA_REFERENCE,
    priority: REFERENCE_PRIORITY
    conda:
        TOOLS_ENV
    # Its last peak; on a cluster at least its measured one
    # (flowlib.memory.cluster_mb), doubled at each retry.
    resources:
        mem_mb=memory.from_benchmark(
            f"{CACHE}/benchmarks/ebola_{{ref}}_skill.tsv",
            machine.DEFAULT_MB,
            like=("ref",),
            cluster=cluster_rule("ebola_reference_skill"),
        ),
    params:
        data=lambda wc, input: Path(input.data[0]).parent,
        folders=lambda wc: " ".join(
            ebola_reference_folders(ebola_reference_size(wc.ref))
        ),
        reference=EBOLA["reference"],
    shell:
        "BDBV_DATA_DIR={params.data} uv run bdbvhub ft-check skill "
        "--data {params.data} --out {output.table} "
        "--save-scores {output.scores} "
        "--reference {params.reference} "
        "{params.folders} > {log} 2>&1"


rule ebola_run_forecast_shard:
    # Shard `shard` of a run's own checkpoint n<N>'s releases, loaded from
    # its segment folder with no release (`ebola_dev.shards`).
    input:
        settings=f"{TRAIN}/n{{n}}/settings.json",
        adapter=f"{TRAIN}/n{{n}}/finetuned-ckpt/adapter_model.safetensors",
        data=rules.hub_data.output,
    output:
        touch(f"{RUN}/scores/ebola-forecasts/shards/n{{n}}-{{shard}}.done"),
    log:
        f"{RUN}/scores/log/ebola-forecast-n{{n}}-shard-{{shard}}.log",
    benchmark:
        f"{RUN}/scores/benchmarks/ebola_run_forecast_shard/n{{n}}-{{shard}}.tsv"
    wildcard_constraints:
        run=SIM_RUN,
        shard=r"\d+",
    priority: newest_first(EBOLA_PRIORITY)
    # One GPU job a checkpoint or reference, its shards in turn, where
    # Slurm scores on GPUs; 4 to a job where it scores on the CPU
    # (score_group).
    group:
        score_group("checkpoint", cpu=True)
    conda:
        TOOLS_ENV
    threads: UNIT_THREADS
    resources:
        **gpu_partition(GERMANY_FORECAST.gpu),
        **gpu_turn(),
        **SHARD_LIMIT,
        mem_mb=memory.from_benchmark(
            f"{RUN}/scores/benchmarks/ebola_run_forecast_shard/n{{n}}-{{shard}}.tsv",
            EBOLA_MEMORY,
            like=(("n", "shard"), ("shard",)),
            cluster=cluster_rule("ebola_run_forecast_shard"),
        ),
        gpu=GERMANY_FORECAST.gpu,
        gpu_mem_mb=GERMANY_FORECAST.gpu_mem_mb,
        gpu_scorers=GERMANY_FORECAST.gpu_scorers,
    params:
        env=germany_env,
        data=lambda wc, input: Path(input.data[0]).parent,
        segment=lambda wc, input: Path(input.settings).parent,
        model=lambda wc, input: ebola_model(Path(input.settings).parent),
        out=lambda wc: f"{run_scores_dir(wc.run)}/ebola-forecasts/n{wc.n}",
        shards=EBOLA_SHARDS,
    shell:
        turn_shell(
            claims.guard(
                ROOT_DIR,
                "env {params.env} BDBV_DATA_DIR={params.data} "
                "uv run --group chronos bdbvhub ft-check forecast "
                "--model {params.model} --checkpoint {params.segment} "
                "--data {params.data} --out {params.out} "
                "--hub-only --shard {wildcards.shard}/{params.shards} > {log} 2>&1",
            )
        )


rule ebola_run_forecast:
    # The checkpoint's forecasts after its shards: every release is
    # forecast, so it only joins them.
    input:
        settings=f"{TRAIN}/n{{n}}/settings.json",
        adapter=f"{TRAIN}/n{{n}}/finetuned-ckpt/adapter_model.safetensors",
        data=rules.hub_data.output,
        shards=lambda wc: [
            f"{run_scores_dir(wc.run)}/ebola-forecasts/shards/n{wc.n}-{k}.done"
            for k in range(EBOLA_SHARDS)
        ],
    output:
        touch(f"{RUN}/scores/ebola-forecasts/n{{n}}.done"),
    log:
        f"{RUN}/scores/log/ebola-forecast-n{{n}}.log",
    wildcard_constraints:
        run=SIM_RUN,
    priority: newest_first(EBOLA_PRIORITY)
    conda:
        TOOLS_ENV
    threads: 1
    resources:
        mem_mb=lambda wc, attempt: FORECAST_JOIN_MEMORY * attempt,
    params:
        env=join_env,
        data=lambda wc, input: Path(input.data[0]).parent,
        segment=lambda wc, input: Path(input.settings).parent,
        model=lambda wc, input: ebola_model(Path(input.settings).parent),
        out=lambda wc: f"{run_scores_dir(wc.run)}/ebola-forecasts/n{wc.n}",
    shell:
        "env {params.env} BDBV_DATA_DIR={params.data} "
        "uv run --group chronos bdbvhub ft-check forecast "
        "--model {params.model} --checkpoint {params.segment} "
        "--data {params.data} --out {params.out} "
        "--hub-only > {log} 2>&1"


rule ebola_run_unit:
    input:
        f"{RUN}/scores/ebola-forecasts/n{{n}}.done",
        data=rules.hub_data.output,
    output:
        touch(f"{RUN}/scores/{EBOLA_UNIT}/n{{n}}.done"),
    log:
        f"{RUN}/scores/log/{EBOLA_UNIT}-n{{n}}.log",
    wildcard_constraints:
        run=SIM_RUN,
    priority: newest_first(EBOLA_PRIORITY)
    conda:
        TOOLS_ENV
    params:
        data=lambda wc, input: Path(input.data[0]).parent,
        folder=lambda wc: f"{run_scores_dir(wc.run)}/ebola-forecasts/n{wc.n}",
        out=lambda wc: f"{run_scores_dir(wc.run)}/{EBOLA_UNIT}/n{wc.n}",
    shell:
        "BDBV_DATA_DIR={params.data} uv run bdbvhub ft-check unit "
        "--data {params.data} --out {params.out} "
        "{params.folder} > {log} 2>&1"


rule ebola_run_skill:
    # The checkpoint scored with the reference models at its run's size
    # on the forecasts they share, so its skill does not move as the run
    # saves more. Only its own forecasts are scored; the references'
    # scores are their skill table's (`ebola_reference_skill`).
    input:
        f"{RUN}/scores/ebola-forecasts/n{{n}}.done",
        data=rules.hub_data.output,
        scores=lambda wc: (
            f"{CACHE}/ebola-scores/"
            f"{scoring.sized('reference', RUNS[wc.run].size)}.csv.gz"
        ),
    output:
        f"{RUN}/scores/ebola-skill/n{{n}}.csv",
    log:
        f"{RUN}/scores/log/ebola-skill-n{{n}}.log",
    benchmark:
        f"{RUN}/scores/benchmarks/ebola_run_skill/n{{n}}.tsv"
    wildcard_constraints:
        run=SIM_RUN,
    priority: newest_first(EBOLA_PRIORITY)
    conda:
        TOOLS_ENV
    # Its last peak; on a cluster at least its floor
    # (flowlib.memory.cluster_mb), doubled at each retry.
    resources:
        mem_mb=memory.from_benchmark(
            f"{RUN}/scores/benchmarks/ebola_run_skill/n{{n}}.tsv",
            machine.DEFAULT_MB,
            like=("n",),
            cluster=cluster_rule("ebola_run_skill"),
        ),
    params:
        data=lambda wc, input: Path(input.data[0]).parent,
        label=lambda wc: shlex.quote(
            f"n{wc.n}={run_scores_dir(wc.run)}/ebola-forecasts/n{wc.n}"
        ),
        reference=EBOLA["reference"],
    shell:
        "BDBV_DATA_DIR={params.data} uv run bdbvhub ft-check skill "
        "--data {params.data} --out {output} "
        "--reference {params.reference} "
        "--scores {input.scores} "
        "--label {params.label} > {log} 2>&1"
