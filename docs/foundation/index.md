# Fine-tuned foundation

We fine-tune the Chronos-3 forecasting model on simulated outbreaks so that it can nowcast from a reporting triangle laid out as series.
The fine-tuned model forecasts the country, the provinces and the health zones as joint blocks of series, daily or weekly.
We compare it with `randomwalknowcast` from [nowcastbaselines](https://samabbott.co.uk/bdbv-hub-modelling/nowcastbaselines/), our JAX port of baselinenowcast with a random walk on top, which we develop as part of the paper.
This section is for readers of the paper and for anyone who wants to use the fine-tuned checkpoints on their own data.

```mermaid
flowchart LR
    SIM["Outbreaks simulated<br/>with a joint renewal model"] --> TRI["Reporting triangles<br/>as series"]
    TRI --> FT["Chronos-3 fine-tuned<br/>LoRA and attention biases"]
    FT --> OUT["Joint blocks<br/>daily or weekly<br/>country, provinces, zones"]
```

The outbreaks come from one PyRenew model, from latent infections to reported counts (`nowcastrenewal.simulation`), with each simulation's settings drawn from a grid (`nowcastfoundation.simulator`).

## Where to start

- To use a checkpoint, start with [Using the fine-tuned model](../methods/finetuned-chronos.md).
- To reproduce the simulation, training and scoring, start with the [workflow](https://github.com/seabbs/bdbv-hub-modelling/blob/main/workflow/README.md), one Snakemake target per step.

## In this section

- [Paper](../paper.md): the main text and the supporting information, which hold the methods (the simulation grid, the training and the evaluation) and the results.
- [Using the fine-tuned model](../methods/finetuned-chronos.md): loading a released checkpoint and nowcasting your own reporting triangle.
- [German nowcast benchmark](../germany.md): the paper's retrospective case study.
- [Run on a Slurm cluster](slurm.md): setting up and running the workflow on a cluster.
- [Training dashboard](https://samabbott.co.uk/bdbv-hub-modelling/dashboard/): a snapshot of the fine-tuning runs, their newest checkpoints' nowcasts and the simulated outbreaks.

The code is in [nowcastfoundation](../packages/index.md#nowcastfoundation), [nowcastrenewal](../packages/index.md#nowcastrenewal) and [nowcastbaselines](https://samabbott.co.uk/bdbv-hub-modelling/nowcastbaselines/).
How the hub submission uses these models is on [Foundation models](../methods/foundation.md) and [Baseline models](../methods/baselines.md), under Hub submission.

Next: [Paper](../paper.md).
