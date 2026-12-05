# How it is used in the workflow

The [workflow](https://github.com/seabbs/bdbv-hub-modelling/blob/main/workflow/README.md) runs this package in four steps.

| Step | Rules | Uses |
|---|---|---|
| Simulate | `workflow/rules/simulate.smk` | `python -m nowcastfoundation.simulator` for each batch of simulated outbreaks |
| Fine-tune | `workflow/rules/finetune.smk` | the streaming trainer, `nowcastfoundation.finetune.stream` |
| Evaluate | `workflow/rules/evaluate.smk` | validation losses of each checkpoint on validation simulations |
| Publish | `workflow/rules/publish.smk` | checks each checkpoint and stages it locally. `nowcastfoundation.hubpublish` writes its Hugging Face Hub folder on request |

Uploading a checkpoint is a separate manual task, `task workflow:release-checkpoint`.

The hub models `foundation_zeroshot` and `foundation` are registered in `nowcastfoundation.forecaster`.
`bdbvhub` fits them in the Fit store workflow (`.github/workflows/fit-store.yml`) and submits `seabbs-foundation` when `hub.toml` says so.
`packages/nowcastfoundation/config/finetune.toml` says which checkpoint they load.
The German benchmark and the paper score the same checkpoints.
