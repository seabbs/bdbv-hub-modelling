# Publishing checkpoints.
#
# A checkpoint is a run's `n<N>` folder or an interim one,
# `interim/s<step>` (`finetune.interim`), the `{ck}` wildcard.
#
# `verify_checkpoint` checks that a checkpoint's hash recomputes from its
# commit (`finetune-verify`); `publish_checkpoint` stages a verified one
# under the local root (workflow/scripts/publish_checkpoint.py,
# `nowcastutils.endpoints`), where readers find it before any release; its
# held-out losses join it there once scored (rules/evaluate.smk), as the
# staged folder is the checkpoint's own; `publish_hf` uploads a verified
# one to the Hugging Face Hub (opt-in, named by its output only); and
# `promote_main` names the live run's reported checkpoint (its newest
# while it trains) in the local `chronos-main` record. No rule here
# uploads to GitHub: a run's final checkpoint and the `chronos-main`
# record are released on purpose with `task workflow:release-checkpoint`
# and `task workflow:release-chronos-main`
# (workflow/scripts/release_endpoint.py).


wildcard_constraints:
    ck=r"n\d+|interim/s\d+",


rule verify_checkpoint:
    input:
        settings=f"{TRAIN}/{{ck}}/settings.json",
        adapter=f"{TRAIN}/{{ck}}/finetuned-ckpt/adapter_model.safetensors",
    output:
        f"{TRAIN}/{{ck}}/verified.txt",
    log:
        f"{TRAIN}/{{ck}}/verify.log",
    priority: HANDOFF_PRIORITY
    localrule: True
    conda:
        TOOLS_ENV
    params:
        where=lambda wc, input: Path(input.settings).parent,
    shell:
        "uv run finetune-verify {params.where} > {output} 2>{log}"


rule publish_checkpoint:
    input:
        rules.verify_checkpoint.output,
    output:
        f"{TRAIN}/{{ck}}/published.json",
    log:
        f"{TRAIN}/{{ck}}/publish.log",
    priority: HANDOFF_PRIORITY
    localrule: True
    conda:
        TOOLS_ENV
    params:
        where=lambda wc, output: Path(output[0]).parent,
    shell:
        """
        exec >{log} 2>&1
        uv run python workflow/scripts/publish_checkpoint.py {params.where} {output}
        # An optional notification line; it never fails the rule.
        uv run python workflow/scripts/notify.py "checkpoint {wildcards.ck} published:" \
            "$(cat {output})" || true
        """


rule promote_main:
    # The live run's (the paper's `live_run`) reported checkpoint once
    # chosen (`select_checkpoint`), else its newest staged one while it
    # trains, named in the local `chronos-main` record, which the
    # fine-tuned models load (`bdbvhub finetuned-checkpoint`). A change
    # of that checkpoint changes the input, so it reruns; no other run's
    # checkpoint reaches it.
    input:
        TRAINING.main_checkpoint,
    output:
        TRAINING.main_record,
    log:
        f"{TRAINING.dir}/promote-main.log",
    priority: HANDOFF_PRIORITY
    localrule: True
    conda:
        TOOLS_ENV
    params:
        run=config["live_run"],
        where=lambda wc, input: Path(input[0]).parent,
    shell:
        "uv run python workflow/scripts/publish_checkpoint.py --main "
        "{params.run} {params.where} {output} > {log} 2>&1"


rule ft_check_release:
    # A saved checkpoint's BDBV check page (rules/report.smk), named by the
    # hash in its settings; its forecasts wait for its release
    # (`ft_check_record`).
    input:
        released_ft_check_page,
    output:
        touch(f"{TRAIN}/{{ck}}/ft-check.done"),
    priority: HANDOFF_PRIORITY
    localrule: True


rule publish_hf:
    # A verified checkpoint's Hub repository folder: its adapter, settings,
    # sha256sums.txt and model card (nowcastfoundation.hubpublish), in
    # <ck>/huggingface/, uploaded as the revision tagged with its spec to
    # [huggingface] repo in packages/nowcastfoundation/config/finetune.toml. A
    # dry run
    # (`huggingface.dry_run`, or no repo) writes the folder only. The
    # token is HF_TOKEN from the environment, never logged. The `chronos`
    # group brings huggingface_hub, which the upload imports. Opt-in: no
    # target asks for it; name its output to run it.
    input:
        rules.verify_checkpoint.output,
    output:
        f"{TRAIN}/{{ck}}/huggingface.json",
    log:
        f"{TRAIN}/{{ck}}/huggingface.log",
    localrule: True
    conda:
        TOOLS_ENV
    params:
        where=lambda wc, output: Path(output[0]).parent,
        args=lambda wc: hf_args(),
    shell:
        "uv run --group chronos publish-hf {params.where} {output} "
        "{params.args} > {log} 2>&1"


rule publish:
    # The checkpoints saved so far, so it never schedules training and can
    # run beside a training run.
    input:
        published_checkpoints,
