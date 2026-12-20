# Checkpoint scoring.
#
# Each checkpoint label gets the units of nowcastgermany.checkpoint:
# `germany` (WIS on the German development half) and `release` (the
# release's settings, with the trainer's validation loss).
# No BDBV unit runs here: each released checkpoint's BDBV check is
# `finetune`'s (`ft_check_page`); BDBV rows already in the tables stay.
# A unit caches one file per date or origin in <SCORE_CACHE>/<study>/
# <label>/ and resumes from it; its done stamp is written when it exits
# cleanly. `score_table` merges every label's rows into the evidence
# tables in <SCORE_CACHE>/tables/, newest checkpoint first. A German
# unit's dates are forecast in `score.germany_shards` shard jobs, each
# on `score.device` in the config (the CPU), beside the trainer, its
# dates split over worker processes (`score.workers`); unset, on the
# checkpoint scoring device (`compute.germany_forecast`). The unit then
# runs once more, finds every date cached and stamps itself done.
#
# Targets: `score`, or one unit, <SCORE_CACHE>/germany-days/<label>.done
# (`GERMANY_UNIT`); `germany` is the unit's study name.
# Opt-in, not in `score`: <SCORE_CACHE>/coupling/<label>-summary.csv, the
# SI's evidence on joining quantiles into trajectories
# (nowcasteval.coupling), from that unit's cached quantiles, on the CPU.
# `land` (opt-in) commits the tables to evidence/ and pushes.


wildcard_constraints:
    label=r"slots-[0-9a-f]+|[0-9a-f]+|reference[a-z-]*",


checkpoint release_list:
    # Lists the releases and the staged checkpoints to score
    # (flowlib.releases); `task workflow:score` reruns it.
    output:
        f"{CACHE}/releases.json",
    log:
        f"{CACHE}/log/release-list.log",
    localrule: True
    conda:
        TOOLS_ENV
    params:
        repo=SIM["repo"],
    shell:
        # Over plain HTTPS where the workflow starts (flowlib.releases): no
        # gh or login is needed; a token, where there is one, only lifts
        # GitHub's limit.
        'GITHUB_TOKEN="${{GITHUB_TOKEN:-$(gh auth token 2>/dev/null)}}" '
        "uv run python workflow/flowlib/releases.py list {params.repo} "
        "> {output} 2>{log}"


rule germany_nowcasts_shard:
    # Shard `shard` of the German development dates' baselinenowcast
    # nowcasts, fitted once on the CPU into the score cache's nowcast
    # folder, which every German unit's shard `shard` then reads.
    input:
        germany=GERMANY_TRIANGLE,
        # Fitted again when the nowcast's code moves (a key file).
        code=NOWCAST_KEY,
    output:
        f"{CACHE}/{NOWCAST_SHARDS}/{{shard}}.done",
    log:
        f"{CACHE}/log/germany-nowcasts-{{shard}}.log",
    benchmark:
        f"{CACHE}/benchmarks/germany_nowcasts_shard/{{shard}}.tsv"
    wildcard_constraints:
        shard=r"\d+",
    priority: NOWCAST_PRIORITY
    conda:
        TOOLS_ENV
    # Each thread is a worker process of one thread.
    threads: NOWCAST_WORKERS
    resources:
        mem_mb=memory.from_benchmark(
            f"{CACHE}/benchmarks/germany_nowcasts_shard/{{shard}}.tsv",
            NOWCAST_MEMORY,
            like=("shard",),
            cluster=cluster_rule("germany_nowcasts_shard"),
        ),
    params:
        env=nowcast_env,
        cache=lambda wc, output: Path(output[0]).parents[1],
        shards=NOWCAST_SHARD_COUNT,
    shell:
        "env {params.env} SCORE_WORKERS={threads} "
        "GERMANY_TRIANGLE={input.germany} "
        "SCORE_SHARD={wildcards.shard}/{params.shards} "
        f"{EVALUATE} nowcasts {{params.cache}} > {{log}} 2>&1 "
        "&& touch {output}"


rule score_germany_cpu_shard:
    # Shard `shard` of a reference's German unit, its models that need no
    # GPU alone (randomwalknowcast, SCORE_MODELS=cpu), on the CPU into the
    # unit's per-date cache, which the unit's GPU shard then finds done.
    input:
        germany=GERMANY_TRIANGLE,
        # Its unit's code key: redone when it moves, as the unit is.
        code=SCORING.germany_key_input,
    output:
        f"{CACHE}/{GERMANY_UNIT}/{CPU_SHARDS}/{{label}}-{{shard}}.done",
    log:
        f"{CACHE}/log/{GERMANY_UNIT}-{{label}}-cpu-shard-{{shard}}.log",
    benchmark:
        f"{CACHE}/benchmarks/score_germany_cpu_shard/{{label}}-{{shard}}.tsv"
    wildcard_constraints:
        label=r"reference[a-z-]*",
        shard=r"\d+",
    priority: REFERENCE_PRIORITY
    conda:
        TOOLS_ENV
    # Each thread is a worker process of one thread.
    threads: NOWCAST_WORKERS
    resources:
        mem_mb=memory.from_benchmark(
            f"{CACHE}/benchmarks/score_germany_cpu_shard/{{label}}-{{shard}}.tsv",
            # Its workers fit as the nowcasts' do, and a retry doubles it.
            NOWCAST_MEMORY,
            like=("label", "shard"),
            cluster=cluster_rule("score_germany_cpu_shard"),
        ),
    params:
        env=cpu_unit_env,
        copy_back=unit_rows(GERMANY_UNIT),
        cache=lambda wc, output: Path(output[0]).parents[2],
        label=lambda wc: wc.label,
        shards=NOWCAST_SHARD_COUNT,
    shell:
        unit_shell("germany", shard="each")


rule score_germany_shard:
    # Shard `shard` of a German unit's dates, into the unit's per-date
    # cache (`score.germany_shards`).
    input:
        germany=GERMANY_TRIANGLE,
        # A unit's shards rerun when its models' code changes (a key file,
        # as reruns follow file times); each redoes only the rows of the
        # models whose key moved, so its gather finds every row current.
        code=SCORING.germany_key_input,
        # Its dates' baselinenowcast nowcasts, fitted on the CPU first.
        nowcasts=nowcast_shard,
        # A reference's randomwalknowcast, forecast on the CPU first.
        cpu=cpu_shards,
    output:
        f"{CACHE}/{GERMANY_UNIT}/shards/{{label}}-{{shard}}.done",
    log:
        f"{CACHE}/log/{GERMANY_UNIT}-{{label}}-shard-{{shard}}.log",
    benchmark:
        f"{CACHE}/benchmarks/score_germany_shard/{{label}}-{{shard}}.tsv"
    wildcard_constraints:
        shard=r"\d+",
    priority: unit_priority(CHECKPOINT_PRIORITY, REFERENCE_PRIORITY)
    # One GPU job a checkpoint or reference, its shards in turn, where
    # Slurm scores on GPUs; 4 to a job where it scores on the CPU
    # (score_group).
    group:
        germany_group()
    conda:
        TOOLS_ENV
    # Each thread is a worker process of one thread (flowlib.scoring).
    threads: SCORE_WORKERS
    resources:
        **gpu_partition(GERMANY_FORECAST.gpu),
        **gpu_turn(),
        **SHARD_LIMIT,
        mem_mb=memory.from_benchmark(
            f"{CACHE}/benchmarks/score_germany_shard/{{label}}-{{shard}}.tsv",
            UNIT_MEMORY,
            like=("label", "shard"),
            cluster=cluster_rule("score_germany_shard"),
        ),
        gpu=GERMANY_FORECAST.gpu,
        gpu_mem_mb=GERMANY_FORECAST.gpu_mem_mb,
        gpu_scorers=GERMANY_FORECAST.gpu_scorers,
    params:
        env=germany_env,
        copy_back=unit_rows(GERMANY_UNIT),
        cache=lambda wc, output: Path(output[0]).parents[2],
        label=lambda wc: wc.label,
        shards=GERMANY_SHARDS,
    shell:
        turn_shell(unit_shell("germany", shard="each"))


rule score_germany:
    # The unit after its shards: it checks every date is cached, forecasts
    # none, and stamps the unit done.
    input:
        germany=GERMANY_TRIANGLE,
        code=SCORING.germany_key_input,
        shards=germany_shards,
    output:
        f"{CACHE}/{GERMANY_UNIT}/{{label}}.done",
    log:
        f"{CACHE}/log/{GERMANY_UNIT}-{{label}}.log",
    benchmark:
        f"{CACHE}/benchmarks/score_germany/{{label}}.tsv"
    priority: unit_priority(CHECKPOINT_PRIORITY, REFERENCE_PRIORITY)
    conda:
        TOOLS_ENV
    threads: 1
    # Its last peak; on a cluster at least its floor
    # (flowlib.memory.cluster_mb), doubled at each retry.
    resources:
        mem_mb=memory.from_benchmark(
            f"{CACHE}/benchmarks/score_germany/{{label}}.tsv",
            JOIN_MEMORY,
            like=("label",),
            cluster=cluster_rule("score_germany"),
        ),
    params:
        env=join_env,
        copy_back=unit_rows(GERMANY_UNIT),
        cache=lambda wc, output: Path(output[0]).parents[1],
        label=lambda wc: wc.label,
    shell:
        unit_shell("germany", shard="check")


rule score_run_germany_shard:
    # Shard `shard` of a run's own checkpoint n<N>'s German unit, loaded
    # from its segment folder with no release, cached in the run's folder.
    input:
        settings=f"{TRAIN}/n{{n}}/settings.json",
        adapter=f"{TRAIN}/n{{n}}/finetuned-ckpt/adapter_model.safetensors",
        germany=GERMANY_TRIANGLE,
        # Its unit's code key: done on other code, it runs again.
        code=SCORING.germany_key_input,
        nowcasts=nowcast_shard,
    output:
        f"{RUN}/scores/{GERMANY_UNIT}/shards/n{{n}}-{{shard}}.done",
    log:
        f"{RUN}/scores/log/{GERMANY_UNIT}-n{{n}}-shard-{{shard}}.log",
    benchmark:
        f"{RUN}/scores/benchmarks/score_run_germany_shard/n{{n}}-{{shard}}.tsv"
    wildcard_constraints:
        shard=r"\d+",
    priority: newest_first(CHECKPOINT_PRIORITY)
    # One GPU job a checkpoint or reference, its shards in turn, where
    # Slurm scores on GPUs; 4 to a job where it scores on the CPU
    # (score_group).
    group:
        score_group("checkpoint", cpu=True)
    conda:
        TOOLS_ENV
    threads: SCORE_WORKERS
    resources:
        **gpu_partition(GERMANY_FORECAST.gpu),
        **gpu_turn(),
        **SHARD_LIMIT,
        mem_mb=memory.from_benchmark(
            f"{RUN}/scores/benchmarks/score_run_germany_shard/n{{n}}-{{shard}}.tsv",
            UNIT_MEMORY,
            like=("n", "shard"),
            cluster=cluster_rule("score_run_germany_shard"),
        ),
        gpu=GERMANY_FORECAST.gpu,
        gpu_mem_mb=GERMANY_FORECAST.gpu_mem_mb,
        gpu_scorers=GERMANY_FORECAST.gpu_scorers,
    params:
        env=germany_env,
        copy_back=lambda wc: f"{run_scores_dir(wc.run)}/{GERMANY_UNIT}/n{wc.n}/",
        cache=lambda wc, output: Path(output[0]).parents[2],
        label=lambda wc: f"n{wc.n}",
        segment=lambda wc, input: Path(input.settings).parent,
        shards=GERMANY_SHARDS,
    shell:
        turn_shell(
            claims.guard(
                ROOT_DIR,
                unit_shell("germany", "{params.segment} ", shard="each"),
            )
        )


rule score_run_germany:
    # The run checkpoint's unit after its shards (`score_germany`).
    input:
        settings=f"{TRAIN}/n{{n}}/settings.json",
        adapter=f"{TRAIN}/n{{n}}/finetuned-ckpt/adapter_model.safetensors",
        germany=GERMANY_TRIANGLE,
        shards=germany_shards,
    output:
        f"{RUN}/scores/{GERMANY_UNIT}/n{{n}}.done",
    log:
        f"{RUN}/scores/log/{GERMANY_UNIT}-n{{n}}.log",
    benchmark:
        f"{RUN}/scores/benchmarks/score_run_germany/n{{n}}.tsv"
    priority: newest_first(CHECKPOINT_PRIORITY)
    conda:
        TOOLS_ENV
    threads: 1
    # Its last peak; on a cluster at least its floor
    # (flowlib.memory.cluster_mb), doubled at each retry.
    resources:
        mem_mb=memory.from_benchmark(
            f"{RUN}/scores/benchmarks/score_run_germany/n{{n}}.tsv",
            JOIN_MEMORY,
            like=("n",),
            cluster=cluster_rule("score_run_germany"),
        ),
    params:
        env=join_env,
        copy_back=lambda wc: f"{run_scores_dir(wc.run)}/{GERMANY_UNIT}/n{wc.n}/",
        cache=lambda wc, output: Path(output[0]).parents[1],
        label=lambda wc: f"n{wc.n}",
        segment=lambda wc, input: Path(input.settings).parent,
    shell:
        unit_shell("germany", "{params.segment} ", shard="check")


rule run_scores:
    # Each trained run's saved checkpoints, scored and reported.
    input:
        run_scores,


rule run_table:
    # A run's saved checkpoints in the tables' rows (German relative
    # scores and validation losses), under the run's name.
    input:
        references=lambda wc: run_references(wc.run),
        units=lambda wc: run_units(wc.run),
        offloaded=lambda wc: [
            f for n in run_prefixes(wc.run) for f in offloaded(wc.run, n)
        ],
    output:
        f"{RUN}/reports/checkpoint-scores.csv",
    log:
        f"{RUN}/logs/run-table.log",
    localrule: True
    conda:
        TOOLS_ENV
    params:
        evaluate=EVALUATE,
        train=lambda wc: train_dir(wc.run),
        scores=lambda wc: f"{run_scores_dir(wc.run)}/{GERMANY_UNIT}",
        reference=lambda wc, input: input.references[0].removesuffix(".done"),
    shell:
        "{params.evaluate} run {params.train} {params.scores} "
        "{params.reference} {wildcards.run} {output} > {log} 2>&1"


rule daily_table:
    # A run's saved checkpoints on both German views, daily counts and
    # 7-day sums, relative to the German config's references.
    input:
        references=lambda wc: run_references(wc.run),
        units=lambda wc: run_units(wc.run),
    output:
        f"{RUN}/reports/compare-daily.csv",
    log:
        f"{RUN}/logs/daily-table.log",
    localrule: True
    conda:
        TOOLS_ENV
    params:
        evaluate=EVALUATE,
        train=lambda wc: train_dir(wc.run),
        scores=lambda wc: f"{run_scores_dir(wc.run)}/{GERMANY_UNIT}",
        reference=lambda wc, input: input.references[0].removesuffix(".done"),
    shell:
        "{params.evaluate} daily {params.train} {params.scores} "
        "{params.reference} {wildcards.run} {output} > {log} 2>&1"


rule horizon_table:
    # A run's saved checkpoints on every German horizon, the nowcasts and
    # the forecasts, relative to the German config's references, for its
    # SI progress figure (nowcastgermany.checkpoint.horizon_table).
    input:
        references=lambda wc: run_references(wc.run),
        units=lambda wc: run_units(wc.run),
    output:
        f"{RUN}/reports/horizon-scores.csv",
    log:
        f"{RUN}/logs/horizon-table.log",
    localrule: True
    conda:
        TOOLS_ENV
    params:
        evaluate=EVALUATE,
        train=lambda wc: train_dir(wc.run),
        scores=lambda wc: f"{run_scores_dir(wc.run)}/{GERMANY_UNIT}",
        reference=lambda wc, input: input.references[0].removesuffix(".done"),
    shell:
        "{params.evaluate} horizons {params.train} {params.scores} "
        "{params.reference} {wildcards.run} {output} > {log} 2>&1"


# The runs the paper compares: its live run and each comparison's run
# (paper config `live_run`, `comparisons`), not every run the workflow
# config names.
PAPER_RUNS = list(
    dict.fromkeys([config["live_run"], *(config.get("comparisons") or {}).values()])
)


rule compare_daily:
    # The paper's runs' daily tables in one, the paper's `compare_daily`.
    input:
        expand(f"{RUN}/reports/compare-daily.csv", run=PAPER_RUNS),
    output:
        f"{RUNS_DIR}/compare-daily.csv",
    log:
        f"{RUNS_DIR}/logs/compare-daily.log",
    localrule: True
    conda:
        TOOLS_ENV
    params:
        evaluate=EVALUATE,
    shell:
        "{params.evaluate} compare {output} {input} > {log} 2>&1"


rule comparison:
    # The paper's runs' checkpoints in one table, for the fine-tuning
    # comparisons (paperpipe.evidence.COMPARISONS).
    input:
        expand(f"{RUN}/reports/checkpoint-scores.csv", run=PAPER_RUNS),
    output:
        f"{RUNS_DIR}/comparison.csv",
    log:
        f"{RUNS_DIR}/logs/comparison.log",
    localrule: True
    conda:
        TOOLS_ENV
    params:
        evaluate=EVALUATE,
    shell:
        "{params.evaluate} compare {output} {input} > {log} 2>&1"


rule coupling_germany:
    input:
        f"{CACHE}/{GERMANY_UNIT}/{{label}}.done",
    output:
        scores=f"{CACHE}/coupling/{{label}}-scores.csv",
        summary=f"{CACHE}/coupling/{{label}}-summary.csv",
    log:
        f"{CACHE}/log/coupling-{{label}}.log",
    benchmark:
        f"{CACHE}/benchmarks/coupling_germany/{{label}}.tsv"
    conda:
        TOOLS_ENV
    threads: 4
    params:
        unit=lambda wc: f"{CACHE}/{GERMANY_UNIT}/{wc.label}",
    shell:
        "uv run python -m nowcasteval.coupling {params.unit} "
        "{output.scores} {output.summary} > {log} 2>&1"


rule score_release:
    output:
        f"{CACHE}/heldout/{{label}}.done",
    log:
        f"{CACHE}/log/heldout-{{label}}.log",
    localrule: True
    conda:
        TOOLS_ENV
    params:
        evaluate=EVALUATE,
        cache=lambda wc: CACHE,
    shell:
        "{params.evaluate} release {params.cache} {wildcards.label} > {log} 2>&1 "
        "&& touch {output}"


rule score_table:
    input:
        unpack(table_inputs),
    output:
        evidence=f"{CACHE}/tables/checkpoint-scores.csv",
        checkpoints=f"{CACHE}/tables/checkpoints.csv",
    log:
        f"{CACHE}/log/score-table.log",
    localrule: True
    conda:
        TOOLS_ENV
    params:
        labels=lambda wc: " ".join(checkpoint_labels()),
        evidence=SC["evidence"],
        checkpoints=SC["checkpoints"],
        cache=lambda wc: CACHE,
        evaluate=EVALUATE,
    shell:
        # Rows of other rules in the committed tables are kept.
        """
        exec >{log} 2>&1
        [ -f {params.evidence} ] && cp {params.evidence} {output.evidence}
        [ -f {params.checkpoints} ] && cp {params.checkpoints} {output.checkpoints}
        {params.evaluate} table {params.cache} \
            {output.evidence} {output.checkpoints} {params.labels}
        """


rule land:
    # Opt-in: commit the tables to evidence/ on the evidence branch only
    # (never main) and push, checking the commit reached origin.
    input:
        rules.score_table.output,
    output:
        touch(f"{CACHE}/tables/landed"),
    log:
        f"{CACHE}/log/land.log",
    localrule: True
    params:
        evidence=SC["evidence"],
        checkpoints=SC["checkpoints"],
        branch=SC["branch"],
    run:
        land_tables(input, output, params, wildcards)


rule score:
    input:
        # The units are asked for themselves too: with mtime triggers alone
        # (the profiles'), a new label's units missing under tables already
        # built would be "missing, no update" and never scored.
        unit_stamps,
        rules.score_table.output,
        run_scores,
