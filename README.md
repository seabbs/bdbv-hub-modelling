<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="bdbv-hub-modelling" width="336" height="44">
  </picture>
</h1>

**Nowcasts and forecasts of the 2026 Bundibugyo virus disease outbreak in the Democratic Republic of the Congo for the BDBV Modeling Hub.**

We forecast cases of the 2026 Bundibugyo virus disease (BDBV) outbreak in the Democratic Republic of the Congo each week for the [BDBV Modeling Hub](https://github.com/InsightNet-US/BDBV-Modeling-Hub).
The hub collects forecasts of confirmed cases by week of symptom onset, for the country, its provinces and its health zones.
Recent weeks are incomplete because cases take time to be reported.
A nowcast estimates how many cases those weeks will finally hold.

There are three projects here:

- **[Fine-tuned foundation](https://samabbott.co.uk/bdbv-hub-modelling/foundation/).** Surveillance expertise, built into a forecasting model. Chronos-3 is a general-purpose forecasting model that was not built for counts that are still being reported. We train it on simulated outbreaks with reporting delays, giving it the counts reported so far at each delay. It learns to use those delays to estimate the final counts for recent dates, and to forecast from there. We compare it with simpler baselines on held-out simulations, German COVID-19 hospitalisations and the Ebola outbreak, and describe the work in a paper.
- **[Joint-model-informed renewal](https://samabbott.co.uk/bdbv-hub-modelling/renewal/).** Renewal models describe how new infections arise from earlier ones. Our main one takes its estimates of spread from [BVDOutbreakSize](https://github.com/epiforecasts/BVDOutbreakSize), a model of the whole outbreak. Two simpler versions, one without those estimates and one fitting each province on its own, show what each part adds.
- **[Hub submission](https://samabbott.co.uk/bdbv-hub-modelling/hub/).** Each week we submit forecasts from these models and a baseline to the hub, and compare them with the other teams' forecasts.

This repository holds the models, their evaluation and the paper, for anyone who wants to use, check or reproduce them.
To start, run `uv sync`, then see [Getting started](#getting-started).

[![Animation of the demo: a simulated outbreak from one nowcast date, with the forecasts of three models shown in turn and then together](assets/demo/nowcast-demo-loop.gif)](https://samabbott.co.uk/bdbv-hub-modelling/demo/)

This is the demo from our [Fine-tuned foundation](https://samabbott.co.uk/bdbv-hub-modelling/foundation/) project.
It shows Chronos-3 given only complete counts, then Chronos-3 given counts with their reporting delays, then our fine-tuned model.
All three are the tiny size, on one simulated outbreak and one nowcast date, chosen as an example.
Watch the [full video](https://samabbott.co.uk/bdbv-hub-modelling/demo/) or [try the demo](https://huggingface.co/spaces/seabbs/chronos-3-nowcast).

## Quick links

The three projects:

<table><tr><td align="center" valign="top" width="33%"><a href="https://samabbott.co.uk/bdbv-hub-modelling/foundation/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/fine-tuned-foundation/logo-mark-dark.svg"><img src="assets/logos/fine-tuned-foundation/logo-mark.svg" alt="Fine-tuned foundation" width="48" height="48"></picture><br><b>Fine-tuned foundation</b></a></td><td align="center" valign="top" width="33%"><a href="https://samabbott.co.uk/bdbv-hub-modelling/renewal/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/joint-model-informed-renewal/logo-mark-dark.svg"><img src="assets/logos/joint-model-informed-renewal/logo-mark.svg" alt="Joint-model-informed renewal" width="48" height="48"></picture><br><b>Joint-model-informed renewal</b></a></td><td align="center" valign="top" width="33%"><a href="https://samabbott.co.uk/bdbv-hub-modelling/hub/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/hub-submission/logo-mark-dark.svg"><img src="assets/logos/hub-submission/logo-mark.svg" alt="Hub submission" width="48" height="48"></picture><br><b>Hub submission</b></a></td></tr></table>

The packages they are built from:

<!-- packages table -->
<table>
<tr><th>Group</th><th>Package</th><th>What it is</th></tr>
<tr><td rowspan="2">Shared</td><td><a href="https://samabbott.co.uk/bdbv-hub-modelling/nowcastutils/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/nowcastutils/logo-mark-dark.svg"><img src="assets/logos/nowcastutils/logo-mark.svg" alt="nowcastutils" width="24" height="24"></picture> <b>nowcastutils</b></a></td><td>Releases, snapshots, location hierarchies, the forecast task and sample trajectories.</td></tr>
<tr><td><a href="https://samabbott.co.uk/bdbv-hub-modelling/nowcasteval/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/nowcasteval/logo-mark-dark.svg"><img src="assets/logos/nowcasteval/logo-mark.svg" alt="nowcasteval" width="24" height="24"></picture> <b>nowcasteval</b></a></td><td>Scores, backtests and trajectory pairing.</td></tr>
<tr><td rowspan="3">Models</td><td><a href="https://samabbott.co.uk/bdbv-hub-modelling/nowcastbaselines/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/nowcastbaselines/logo-mark-dark.svg"><img src="assets/logos/nowcastbaselines/logo-mark.svg" alt="nowcastbaselines" width="24" height="24"></picture> <b>nowcastbaselines</b></a></td><td>The random walk and the random walk nowcast, the baselines.</td></tr>
<tr><td><a href="https://samabbott.co.uk/bdbv-hub-modelling/nowcastfoundation/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/nowcastfoundation/logo-mark-dark.svg"><img src="assets/logos/nowcastfoundation/logo-mark.svg" alt="nowcastfoundation" width="24" height="24"></picture> <b>nowcastfoundation</b></a></td><td>Chronos-3 forecasts, the simulation grid and fine-tuning on simulated outbreaks.</td></tr>
<tr><td><a href="https://samabbott.co.uk/bdbv-hub-modelling/nowcastrenewal/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/nowcastrenewal/logo-mark-dark.svg"><img src="assets/logos/nowcastrenewal/logo-mark.svg" alt="nowcastrenewal" width="24" height="24"></picture> <b>nowcastrenewal</b></a></td><td>The renewal models and the joint model that simulates outbreaks.</td></tr>
<tr><td rowspan="3">Studies</td><td><a href="https://samabbott.co.uk/bdbv-hub-modelling/bdbvhub/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/bdbvhub/logo-mark-dark.svg"><img src="assets/logos/bdbvhub/logo-mark.svg" alt="bdbvhub" width="24" height="24"></picture> <b>bdbvhub</b></a></td><td>The BDBV hub's data, the fit store, the hub file and the submission.</td></tr>
<tr><td><a href="https://samabbott.co.uk/bdbv-hub-modelling/nowcastbdbv/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/nowcastbdbv/logo-mark-dark.svg"><img src="assets/logos/nowcastbdbv/logo-mark.svg" alt="nowcastbdbv" width="24" height="24"></picture> <b>nowcastbdbv</b></a></td><td>The BDBV outbreak as a case study: the hub's data streams, health zones and delays.</td></tr>
<tr><td><a href="https://samabbott.co.uk/bdbv-hub-modelling/nowcastgermany/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/nowcastgermany/logo-mark-dark.svg"><img src="assets/logos/nowcastgermany/logo-mark.svg" alt="nowcastgermany" width="24" height="24"></picture> <b>nowcastgermany</b></a></td><td>The German COVID-19 hospitalisation nowcasting hub as a case study.</td></tr>
</table>
<!-- /packages table -->

## Status

[![Docs](https://img.shields.io/badge/docs-online-blue.svg)](https://samabbott.co.uk/bdbv-hub-modelling/)
[![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml)
[![Coverage](https://codecov.io/gh/seabbs/bdbv-hub-modelling/branch/main/graph/badge.svg?flag=package)](https://codecov.io/gh/seabbs/bdbv-hub-modelling?flags%5B0%5D=package)
[![DOI](https://zenodo.org/badge/1435982169.svg)](https://doi.org/10.5281/zenodo.23942616)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

<details><summary>Status of each package and component</summary>

| Component | Tests | Lint | Coverage |
| --- | --- | --- | --- |
| [`nowcastutils`](packages/nowcastutils) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![package coverage](https://codecov.io/gh/seabbs/bdbv-hub-modelling/branch/main/graph/badge.svg?flag=package)](https://codecov.io/gh/seabbs/bdbv-hub-modelling?flags%5B0%5D=package) |
| [`nowcasteval`](packages/nowcasteval) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![package coverage](https://codecov.io/gh/seabbs/bdbv-hub-modelling/branch/main/graph/badge.svg?flag=package)](https://codecov.io/gh/seabbs/bdbv-hub-modelling?flags%5B0%5D=package) |
| [`nowcastbaselines`](packages/nowcastbaselines) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![package coverage](https://codecov.io/gh/seabbs/bdbv-hub-modelling/branch/main/graph/badge.svg?flag=package)](https://codecov.io/gh/seabbs/bdbv-hub-modelling?flags%5B0%5D=package) |
| [`nowcastfoundation`](packages/nowcastfoundation) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![package coverage](https://codecov.io/gh/seabbs/bdbv-hub-modelling/branch/main/graph/badge.svg?flag=package)](https://codecov.io/gh/seabbs/bdbv-hub-modelling?flags%5B0%5D=package) |
| [`nowcastrenewal`](packages/nowcastrenewal) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![package coverage](https://codecov.io/gh/seabbs/bdbv-hub-modelling/branch/main/graph/badge.svg?flag=package)](https://codecov.io/gh/seabbs/bdbv-hub-modelling?flags%5B0%5D=package) |
| [`bdbvhub`](packages/bdbvhub) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![package coverage](https://codecov.io/gh/seabbs/bdbv-hub-modelling/branch/main/graph/badge.svg?flag=package)](https://codecov.io/gh/seabbs/bdbv-hub-modelling?flags%5B0%5D=package) |
| [`nowcastbdbv`](packages/nowcastbdbv) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![package coverage](https://codecov.io/gh/seabbs/bdbv-hub-modelling/branch/main/graph/badge.svg?flag=package)](https://codecov.io/gh/seabbs/bdbv-hub-modelling?flags%5B0%5D=package) |
| [`nowcastgermany`](packages/nowcastgermany) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![package coverage](https://codecov.io/gh/seabbs/bdbv-hub-modelling/branch/main/graph/badge.svg?flag=package)](https://codecov.io/gh/seabbs/bdbv-hub-modelling?flags%5B0%5D=package) |
| Submission CI (`packages/bdbvsubmission/`) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![ci coverage](https://codecov.io/gh/seabbs/bdbv-hub-modelling/branch/main/graph/badge.svg?flag=ci)](https://codecov.io/gh/seabbs/bdbv-hub-modelling?flags%5B0%5D=ci) |
| Workflow (`workflow/`) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | |
| Paper (`paper/`) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | [![Tests](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/tests.yml) | |
| Docs site | [![Site](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/pages.yml/badge.svg)](https://github.com/seabbs/bdbv-hub-modelling/actions/workflows/pages.yml) | | |

</details>

## Getting started

```bash
git clone https://github.com/seabbs/bdbv-hub-modelling
cd bdbv-hub-modelling
uv sync                                         # every package (https://docs.astral.sh/uv/)
cp config/local.env.example config/local.env    # this machine's settings, then edit
task --list-all                                 # every task
```

| To | Run or read |
|---|---|
| Run the tests and checks | `task test` and `task lint` |
| Try the models | the [Getting started](https://samabbott.co.uk/bdbv-hub-modelling/getting-started/) page |
| Simulate, fine-tune and score | `task workflow:all`, see the [workflow](workflow/README.md) |
| Render the paper | `task paper`, see the [paper](paper/README.md) |
| Look at our current training runs | the [training dashboards](https://samabbott.co.uk/bdbv-hub-modelling/dashboard/), see [how to share one](docs/foundation/slurm.md#share-your-dashboard) |
| Start and watch a run on the HPC | `task workflow:<run>`, `task workflow:status`, `task workflow:dashboard` |

Some parts need extras:

- the renewal model needs PyRenew: `uv sync --extra model`;
- Chronos-3 needs torch: `uv sync --group chronos` (a GPU is optional);
- the live R checks need R.

The other folders each have a README: [packages](packages/README.md), [hub submission](packages/bdbvsubmission/README.md), [docs site](docs/README.md), [config](config/README.md), [data](data/README.md), [tests](tests/README.md), [logos](assets/README.md) and [CI workflows](.github/workflows/README.md).

## Run the demo yourself

To run the [demo](demo/huggingface/README.md#run-it-locally) of our fine-tuned nowcasting models on your own computer, install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
uvx -p 3.12 --from "https://github.com/seabbs/bdbv-hub-modelling/archive/main.zip#subdirectory=demo/huggingface" nowcast-demo
```

The first run downloads about 350 MB.
On Linux, add `--torch-backend cpu` after `uvx` to leave out about 2 GB of GPU libraries.
From a clone, `task demo` does the same.
The [tiny](https://huggingface.co/seabbs/chronos-3-tiny-nowcast), [mini](https://huggingface.co/seabbs/chronos-3-mini-nowcast) and [base](https://huggingface.co/seabbs/chronos-3-base-nowcast) models and the [simulated outbreaks](https://huggingface.co/datasets/seabbs/simulated-outbreak-reporting) are on the Hugging Face Hub.

## What we do

### Weekly submissions

- The baseline, a standard nowcasting method with a random walk for forecasts.
- The first renewal model that passes our checks, trying the main model first.
- The fine-tuned foundation model, which our plots and tables call Synthetic reporting.

We also submit weekly estimates of the reproduction number, Rt, from the renewal model submitted that week.
We do not recommend using them.
They come from cases by date of symptom onset, including onsets the hub imputes, so they are likely to lag transmission.
For Rt, use our [BVDOutbreakSize estimates](https://epiforecasts.io/BVDOutbreakSize/stable/) instead.

### Evaluation

We backtest every model: we rerun it on the data as they stood at past dates and score it against what was reported later.
Every model is scored against the two random walk baselines and compared with the other hub teams.
The baselines and the synthetic reporting model are also scored on held-out simulations and a German COVID-19 hospitalisation benchmark.
See the [German benchmark](https://samabbott.co.uk/bdbv-hub-modelling/germany/) page.
The scores on the hub's data are in each round's [release](https://github.com/seabbs/bdbv-hub-modelling/releases).
The paper describes the fine-tuning work.

## Data

The surveillance data are from the Institut National de Santé Publique (INSP) and the Incident Management Support Team (IMST), Democratic Republic of the Congo.
They are processed by the Atlantic Coast Center for Infectious Disease Dynamics and Analytics (ACCIDDA) and the Kinshasa School of Public Health, University of Kinshasa, and distributed through the [BDBV Modeling Hub](https://github.com/InsightNet-US/BDBV-Modeling-Hub).

## Contributing

Contributions are welcome.
See [CONTRIBUTING.md](CONTRIBUTING.md).

## Citing

[![DOI](https://zenodo.org/badge/1435982169.svg)](https://doi.org/10.5281/zenodo.23942616)

Holt C, Schmid N, Brand SPC, Abbott S (2026). Nowcasts and forecasts of the 2026 Bundibugyo virus disease outbreak in the Democratic Republic of the Congo for the BDBV Modeling Hub. Zenodo. <https://doi.org/10.5281/zenodo.23942616>.

```bibtex
@software{holt_bdbv_hub_modelling,
  author = {Holt, Charlotte and Schmid, Nina and Brand, Samuel P. C. and Abbott, Sam},
  title = {Nowcasts and forecasts of the 2026 {Bundibugyo} virus disease outbreak in the {Democratic Republic of the Congo} for the {BDBV} Modeling Hub},
  year = {2026},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.23942616},
  url = {https://doi.org/10.5281/zenodo.23942616}
}
```

The DOI covers all versions, and each release has its own DOI on Zenodo.
The metadata are in [CITATION.cff](CITATION.cff), which GitHub shows as the "Cite this repository" button.
That entry cites the whole repository.
Each subproject has its own citation, with its own authors: [bdbvhub](packages/bdbvhub/CITATION.cff), [nowcastbaselines](packages/nowcastbaselines/CITATION.cff), [nowcastbdbv](packages/nowcastbdbv/CITATION.cff), [nowcasteval](packages/nowcasteval/CITATION.cff), [nowcastfoundation](packages/nowcastfoundation/CITATION.cff), [nowcastgermany](packages/nowcastgermany/CITATION.cff), [nowcastrenewal](packages/nowcastrenewal/CITATION.cff), [nowcastutils](packages/nowcastutils/CITATION.cff), [bdbvsubmission](packages/bdbvsubmission/CITATION.cff) and the [paper](paper/CITATION.cff).

## Funding

This study is funded by the National Institute for Health and Care Research (NIHR) Health Protection Research Unit in Health Analytics & Modelling, a partnership between the UK Health Security Agency, Imperial College London and the London School of Hygiene & Tropical Medicine (grant code NIHR207404).
The views expressed are those of the author(s) and not necessarily those of the NIHR, UK Health Security Agency or the Department of Health and Social Care.

## Licence

The code is under the MIT licence, see [LICENSE](LICENSE).
The [fine-tuned models and simulated outbreaks](https://samabbott.co.uk/bdbv-hub-modelling/foundation/#use-the-models-and-data) on the Hugging Face Hub are under Apache-2.0 and CC-BY-4.0.

## Support

**Support this project.** This work is limited by compute and capacity. We would like to hear from organisations with either, especially those training foundation models, who want to collaborate on work of this kind. Get in touch: [contact@samabbott.co.uk](mailto:contact@samabbott.co.uk).
