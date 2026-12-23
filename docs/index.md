# ![bdbv-hub-modelling](assets/logo.svg#only-light){ .title-logo width="336" height="44" } ![](assets/logo-dark.svg#only-dark){ .title-logo width="336" height="44" }

Nowcasts and forecasts of confirmed Bundibugyo virus disease cases for the BDBV Modeling Hub.
{ .page-subtitle }

We forecast cases of the 2026 Bundibugyo virus disease (BDBV) outbreak in the Democratic Republic of the Congo each week for the [BDBV Modeling Hub](https://github.com/InsightNet-US/BDBV-Modeling-Hub).
This site documents the models, their evaluation and the [paper](paper/main.html), for anyone who wants to use, check or reproduce them.
To try the models, start with [Getting started](getting-started.ipynb) or the [online demo](https://huggingface.co/spaces/seabbs/chronos-3-nowcast).
To use our fine-tuned models or simulated outbreaks, see [Use the models and data](foundation/index.md#use-the-models-and-data).
To try the models in your browser, [run the demo](foundation/index.md#run-the-demo) with one command.

<!-- demo-video -->

## Getting started

```bash
git clone https://github.com/seabbs/bdbv-hub-modelling && cd bdbv-hub-modelling
uv sync                                        # every package
cp config/local.env.example config/local.env   # this machine's settings
task --list-all                                # every task
```

Then [Getting started](getting-started.ipynb) makes and scores forecasts in Python.
[Setup](setup.md) covers working in a REPL or notebook and running a forecast from a script.
The renewal model needs PyRenew (`uv sync --extra model`) and Chronos-3 needs torch (`uv sync --group chronos`).

## Quick links

The three projects:

<div class="grid cards" markdown>

-   [![](assets/logos/fine-tuned-foundation/logo-mark.svg#only-light){ width="32" height="32" }![](assets/logos/fine-tuned-foundation/logo-mark-dark.svg#only-dark){ width="32" height="32" } **Fine-tuned foundation**](foundation/index.md)

    Chronos-3 fine-tuned on simulated outbreaks to nowcast from reporting triangles, with its paper.

-   [![](assets/logos/joint-model-informed-renewal/logo-mark.svg#only-light){ width="32" height="32" }![](assets/logos/joint-model-informed-renewal/logo-mark-dark.svg#only-dark){ width="32" height="32" } **Joint-model-informed renewal**](renewal/index.md)

    Renewal models fitted on their own and informed by BVDOutbreakSize.

-   [![](assets/logos/hub-submission/logo-mark.svg#only-light){ width="32" height="32" }![](assets/logos/hub-submission/logo-mark-dark.svg#only-dark){ width="32" height="32" } **Hub submission**](hub/index.md)

    The weekly submission to the BDBV Modeling Hub, with its data, methods and log.

</div>

The packages they are built from:

| Group | Package | What it is |
|---|---|---|
| Shared | [![](assets/logos/nowcastutils/logo-mark.svg#only-light){ width="24" height="24" }![](assets/logos/nowcastutils/logo-mark-dark.svg#only-dark){ width="24" height="24" } **nowcastutils**](nowcastutils/) | Releases, snapshots, location hierarchies, the forecast task and sample trajectories. |
|  | [![](assets/logos/nowcasteval/logo-mark.svg#only-light){ width="24" height="24" }![](assets/logos/nowcasteval/logo-mark-dark.svg#only-dark){ width="24" height="24" } **nowcasteval**](nowcasteval/) | Scores, backtests and trajectory pairing. |
| Models | [![](assets/logos/nowcastbaselines/logo-mark.svg#only-light){ width="24" height="24" }![](assets/logos/nowcastbaselines/logo-mark-dark.svg#only-dark){ width="24" height="24" } **nowcastbaselines**](nowcastbaselines/) | The random walk and the random walk nowcast, the baselines. |
|  | [![](assets/logos/nowcastfoundation/logo-mark.svg#only-light){ width="24" height="24" }![](assets/logos/nowcastfoundation/logo-mark-dark.svg#only-dark){ width="24" height="24" } **nowcastfoundation**](nowcastfoundation/) | Chronos-3 forecasts, the simulation grid and fine-tuning on simulated outbreaks. |
|  | [![](assets/logos/nowcastrenewal/logo-mark.svg#only-light){ width="24" height="24" }![](assets/logos/nowcastrenewal/logo-mark-dark.svg#only-dark){ width="24" height="24" } **nowcastrenewal**](nowcastrenewal/) | The renewal models and the joint model that simulates outbreaks. |
| Studies | [![](assets/logos/bdbvhub/logo-mark.svg#only-light){ width="24" height="24" }![](assets/logos/bdbvhub/logo-mark-dark.svg#only-dark){ width="24" height="24" } **bdbvhub**](bdbvhub/) | The BDBV hub's data, the fit store, the hub file and the submission. |
|  | [![](assets/logos/nowcastbdbv/logo-mark.svg#only-light){ width="24" height="24" }![](assets/logos/nowcastbdbv/logo-mark-dark.svg#only-dark){ width="24" height="24" } **nowcastbdbv**](nowcastbdbv/) | The BDBV outbreak as a case study: the hub's data streams, health zones and delays. |
|  | [![](assets/logos/nowcastgermany/logo-mark.svg#only-light){ width="24" height="24" }![](assets/logos/nowcastgermany/logo-mark-dark.svg#only-dark){ width="24" height="24" } **nowcastgermany**](nowcastgermany/) | The German COVID-19 hospitalisation nowcasting hub as a case study. |

## What we do

The hub collects forecasts of confirmed cases by week of symptom onset, for the country, its provinces and its health zones.
Recent weeks are incomplete because cases take time to be reported.
A nowcast estimates how many cases those weeks will finally hold.

### Models

- **Fine-tuned foundation model.** Surveillance expertise, built into a forecasting model. We fine-tune Chronos-3, a general-purpose forecasting model, on simulated outbreaks so it can nowcast from data still being reported.
  Our plots and tables call it Synthetic reporting.
- **Baselines.** A standard nowcasting method with a random walk for forecasts, and the random walk on its own.
- **Renewal models.** These describe how new infections arise from earlier ones. The main one takes its estimates of spread from [BVDOutbreakSize](https://github.com/epiforecasts/BVDOutbreakSize), a model of the whole outbreak. Two simpler versions, one without those estimates and one fitting each province on its own, show what each part adds.

### Weekly submissions

- The baseline nowcast with its random walk.
- The first renewal model that passes our checks, trying the main model first.
- The synthetic reporting model, once it is switched on for submission.

We also submit weekly estimates of the reproduction number, Rt, from the renewal model submitted that week.
We do not recommend using them.
They come from cases by date of symptom onset, including onsets the hub imputes, so they are likely to lag transmission.
For Rt, use our [BVDOutbreakSize estimates](https://epiforecasts.io/BVDOutbreakSize/stable/) instead.

### Evaluation

We backtest every model: we rerun it on the data as they stood at past dates and score it against what was reported later.
Every model is scored against the two random walk baselines and compared with the other hub teams.
The baselines and the synthetic reporting model are also scored on held-out simulations and a German COVID-19 hospitalisation benchmark.
See the [German benchmark](germany.md) page.
The scores on the hub's data are in each round's [release](https://github.com/seabbs/bdbv-hub-modelling/releases).

## Data credit

Surveillance data: Institut National de Santé Publique (INSP) and the Incident Management Support Team (IMST), Democratic Republic of the Congo.
Processed by ACCIDDA and the Kinshasa School of Public Health, University of Kinshasa, and distributed through the [BDBV Modeling Hub](https://github.com/InsightNet-US/BDBV-Modeling-Hub).
