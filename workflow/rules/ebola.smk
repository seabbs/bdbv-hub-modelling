# The Ebola hub's development rounds in fine-tuning (bdbvhub.devunit);
# see workflow/README.md, "Ebola development rounds".

import shlex


EBOLA = config["ebola_dev"]
EBOLA_UNIT = EBOLA["unit"]
EBOLA_PRIORITY = CHECKPOINT_PRIORITY - 1
"""Below every German unit and the references."""
EBOLA_MEMORY = 16384
"""A Chronos-2 forecast of every release peaks near 16 GB on the CPU."""


def ebola_before():
    """`--before <round>` while the Ebola test part is set, else nothing."""
    first = (config.get("heldout") or {}).get("ebola_from")
    return f"--before {first}" if first else ""


def ebola_reference_folders():
    """The reference models' BDBV check forecast folders."""
    key = ft_check_key()
    return [f"{FTC_DIR}/forecasts/{m}@{key}" for m in EBOLA["models"]]


def ebola_model(segment):
    """The fine-tuned model of a segment's layout (as the German units')."""
    settings = json.loads(Path(segment, "settings.json").read_text())
    layout = str(settings.get("layout", "ragged"))
    return "foundation" if layout == "ragged" else f"foundation_{layout}"


def ebola_dev_outputs(wc=None):
    """Every Ebola unit and skill table `finetune` asks for: the
    reference's and each checkpoint's in reach of each trained run."""
    out = [
        f"{CACHE}/{EBOLA_UNIT}/reference.done",
        f"{CACHE}/ebola-skill/reference.csv",
    ]
    for run in TRAINING.trained_runs():
        if TRAINING.runs[run].real:
            continue
        scores = run_scores_dir(run)
        for n in TRAINING.trainable(run):
            out += [
                f"{scores}/{EBOLA_UNIT}/n{n}.done",
                f"{scores}/ebola-skill/n{n}.csv",
            ]
    return out


rule ebola_reference:
    input:
        data=rules.hub_data.output,
        folders=lambda wc: [f"{f}.done" for f in ebola_reference_folders()],
    output:
        touch(f"{CACHE}/{EBOLA_UNIT}/reference.done"),
    log:
        f"{CACHE}/log/{EBOLA_UNIT}-reference.log",
    priority: REFERENCE_PRIORITY
    conda:
        TOOLS_ENV
    params:
        data=lambda wc, input: Path(input.data[0]).parent,
        out=f"{CACHE}/{EBOLA_UNIT}/reference",
        folders=lambda wc: " ".join(ebola_reference_folders()),
        before=lambda wc: ebola_before(),
    shell:
        "BDBV_DATA_DIR={params.data} uv run bdbvhub ft-check unit "
        "--data {params.data} --out {params.out} {params.before} "
        "{params.folders} > {log} 2>&1"


rule ebola_reference_skill:
    input:
        data=rules.hub_data.output,
        folders=lambda wc: [f"{f}.done" for f in ebola_reference_folders()],
    output:
        f"{CACHE}/ebola-skill/reference.csv",
    log:
        f"{CACHE}/log/ebola-skill-reference.log",
    priority: REFERENCE_PRIORITY
    conda:
        TOOLS_ENV
    params:
        data=lambda wc, input: Path(input.data[0]).parent,
        folders=lambda wc: " ".join(ebola_reference_folders()),
        reference=EBOLA["reference"],
        before=lambda wc: ebola_before(),
    shell:
        "BDBV_DATA_DIR={params.data} uv run bdbvhub ft-check skill "
        "--data {params.data} --out {output} "
        "--reference {params.reference} {params.before} "
        "{params.folders} > {log} 2>&1"


rule ebola_run_forecast:
    # A run's own checkpoint n<N>, loaded from its segment folder with no
    # release, on every development release.
    input:
        settings=f"{TRAIN}/n{{n}}/settings.json",
        adapter=f"{TRAIN}/n{{n}}/finetuned-ckpt/adapter_model.safetensors",
        data=rules.hub_data.output,
    output:
        touch(f"{RUN}/scores/ebola-forecasts/n{{n}}.done"),
    log:
        f"{RUN}/scores/log/ebola-forecast-n{{n}}.log",
    benchmark:
        f"{RUN}/scores/benchmarks/ebola_run_forecast/n{{n}}.tsv"
    wildcard_constraints:
        run=SIM_RUN,
    priority: newest_first(EBOLA_PRIORITY)
    conda:
        TOOLS_ENV
    threads: UNIT_THREADS
    resources:
        mem_mb=memory.from_benchmark(
            f"{RUN}/scores/benchmarks/ebola_run_forecast/n{{n}}.tsv",
            EBOLA_MEMORY,
            like=("n",),
        ),
        gpu=GERMANY_FORECAST.gpu,
    params:
        env=germany_env,
        data=lambda wc, input: Path(input.data[0]).parent,
        segment=lambda wc, input: Path(input.settings).parent,
        model=lambda wc, input: ebola_model(Path(input.settings).parent),
        out=lambda wc: f"{run_scores_dir(wc.run)}/ebola-forecasts/n{wc.n}",
        before=lambda wc: ebola_before(),
    shell:
        "env {params.env} BDBV_DATA_DIR={params.data} "
        "uv run --group chronos bdbvhub ft-check forecast "
        "--model {params.model} --checkpoint {params.segment} "
        "--data {params.data} --out {params.out} {params.before} "
        "> {log} 2>&1"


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
        before=lambda wc: ebola_before(),
    shell:
        "BDBV_DATA_DIR={params.data} uv run bdbvhub ft-check unit "
        "--data {params.data} --out {params.out} {params.before} "
        "{params.folder} > {log} 2>&1"


rule ebola_run_skill:
    # The checkpoint scored with the reference models on the forecasts
    # they share, so its skill does not move as the run saves more.
    input:
        f"{RUN}/scores/ebola-forecasts/n{{n}}.done",
        data=rules.hub_data.output,
        folders=lambda wc: [f"{f}.done" for f in ebola_reference_folders()],
    output:
        f"{RUN}/scores/ebola-skill/n{{n}}.csv",
    log:
        f"{RUN}/scores/log/ebola-skill-n{{n}}.log",
    wildcard_constraints:
        run=SIM_RUN,
    priority: newest_first(EBOLA_PRIORITY)
    conda:
        TOOLS_ENV
    params:
        data=lambda wc, input: Path(input.data[0]).parent,
        label=lambda wc: shlex.quote(
            f"n{wc.n}={run_scores_dir(wc.run)}/ebola-forecasts/n{wc.n}"
        ),
        folders=lambda wc: " ".join(ebola_reference_folders()),
        reference=EBOLA["reference"],
        before=lambda wc: ebola_before(),
    shell:
        "BDBV_DATA_DIR={params.data} uv run bdbvhub ft-check skill "
        "--data {params.data} --out {output} "
        "--reference {params.reference} {params.before} "
        "--label {params.label} {params.folders} > {log} 2>&1"
