# Fine-tuned foundation

We fine-tune the Chronos-3 forecasting model on simulated outbreaks so that it can nowcast from a reporting triangle laid out as series.
This model, which our plots and tables call Synthetic reporting, forecasts the country, the provinces and the health zones as joint blocks of series, daily or weekly.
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

## Use the models and data

The fine-tuned models and the simulated outbreaks are on the Hugging Face Hub, free to reuse.

| | On the Hub | Licence |
|---|---|---|
| Tiny model | [chronos-3-tiny-nowcast](https://huggingface.co/seabbs/chronos-3-tiny-nowcast) | Apache-2.0 |
| Mini model | [chronos-3-mini-nowcast](https://huggingface.co/seabbs/chronos-3-mini-nowcast) | Apache-2.0 |
| Base model | [chronos-3-base-nowcast](https://huggingface.co/seabbs/chronos-3-base-nowcast) | Apache-2.0 |
| Simulated outbreaks | [simulated-outbreak-reporting](https://huggingface.co/datasets/seabbs/simulated-outbreak-reporting) | CC-BY-4.0 |
| Demo of both models | [chronos-3-nowcast](https://huggingface.co/spaces/seabbs/chronos-3-nowcast) | MIT |

The demo nowcasts and forecasts example data or your own reporting triangle, with nothing to install.
Its [video](../demo.md) shows it in use.

The models nowcast counts that are still being reported and forecast a few steps ahead, from a reporting triangle.
With a `triangle` that has one row per date and one column per reporting delay:

```python
from nowcastfoundation import checkpoints

model = checkpoints.load("tiny")
forecast = checkpoints.forecast_triangle(triangle, horizon=2, model=model)
```

[Using the fine-tuned model](../methods/finetuned-chronos.md) has the install commands and a full example.

- Load the adapters with this package. PEFT alone drops their learned attention biases, and the forecasts are then wrong.
- They were trained on simulated outbreaks only, so check them on your own data first.
- The dataset holds the training and validation simulations. The test simulations are held back.

## Run the demo

The demo is a web page that nowcasts and forecasts example data or your own reporting triangle with the tiny, mini and base models.
It runs on your own computer and needs only [uv](https://docs.astral.sh/uv/getting-started/installation/), with no clone and no GPU:

```sh
uvx -p 3.12 --from "https://github.com/seabbs/bdbv-hub-modelling/archive/main.zip#subdirectory=demo/huggingface" nowcast-demo
```

The first run downloads about 350 MB.
On Linux, add `--torch-backend cpu` after `uvx` to leave out about 2 GB of GPU libraries.
From a clone, `task demo` does the same.
The [demo's README](https://github.com/seabbs/bdbv-hub-modelling/blob/main/demo/huggingface/README.md) says what it downloads and what data it reads.

## In this section

- [Paper](../paper.md): the main text and the supporting information, which hold the methods (the simulation grid, the training and the evaluation) and the results.
- [Using the fine-tuned model](../methods/finetuned-chronos.md): loading a released checkpoint and nowcasting your own reporting triangle.
- [German nowcast benchmark](../germany.md): the paper's retrospective case study.
- [Run on a Slurm cluster](slurm.md): setting up and running the workflow on a cluster.
- [Training dashboards](https://samabbott.co.uk/bdbv-hub-modelling/dashboard/): for each cluster we train on, a snapshot of the fine-tuning runs, their newest checkpoints' nowcasts and the simulated outbreaks.

The code is in [nowcastfoundation](../packages/index.md#nowcastfoundation), [nowcastrenewal](../packages/index.md#nowcastrenewal) and [nowcastbaselines](https://samabbott.co.uk/bdbv-hub-modelling/nowcastbaselines/).
How the hub submission uses these models is on [Foundation models](../methods/foundation.md) and [Baseline models](../methods/baselines.md), under Hub submission.

Next: [Paper](../paper.md).
