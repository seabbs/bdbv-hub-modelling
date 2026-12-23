---
title: Nowcast a Reporting Triangle
colorFrom: blue
colorTo: yellow
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12.12"
app_file: app.py
license: mit
short_description: Nowcasts from reporting triangles with Chronos-3
models:
  - seabbs/chronos-3-tiny-nowcast
  - seabbs/chronos-3-mini-nowcast
  - seabbs/chronos-3-base-nowcast
  - amazon/chronos-3-tiny
  - amazon/chronos-3-mini
  - amazon/chronos-3-base
datasets:
  - seabbs/simulated-outbreak-reporting
preload_from_hub:
  - amazon/chronos-3-tiny config.json,model.safetensors 2e83f1493447bff4ff28c9e810298afca3d52273
  - amazon/chronos-3-mini config.json,model.safetensors 5cb6b99d5bc3d8c2817dd54045e683835aba4746
  - amazon/chronos-3-base config.json,model.safetensors 82143e8cca0640097599f53020829e66423e1f20
  - seabbs/chronos-3-tiny-nowcast adapter_config.json,adapter_model.safetensors,settings.json,sha256sums.txt 99245f72b2b815aef16c2ebcd01323e6e0655065
  - seabbs/chronos-3-mini-nowcast adapter_config.json,adapter_model.safetensors,settings.json,sha256sums.txt 96dd57f581f6ba73b2c6ad3db7902dfb0fe9b4fc
  - seabbs/chronos-3-base-nowcast adapter_config.json,adapter_model.safetensors,settings.json,sha256sums.txt b8e7281c0749e9f05fc056b0b6f5cbe54ce615fc
tags:
  - nowcasting
  - forecasting
  - epidemiology
  - time-series
---

# Nowcast a reporting triangle

**Surveillance expertise, built into a forecasting model.**
The most recent counts in an outbreak are almost always too low, because reports take time to arrive.
We fine-tuned Amazon's Chronos-3 on thousands of simulated outbreaks so it could learn how surveillance data behave.
Give it counts by event date and report date, and it estimates what recent counts will become (a nowcast) and where they are heading (a forecast), with no model to configure.

This page runs the tiny, mini and base sizes, as LoRA adapters fine-tuned in [seabbs/bdbv-hub-modelling](https://github.com/seabbs/bdbv-hub-modelling).
The [draft paper](https://samabbott.co.uk/bdbv-hub-modelling/paper/) describes the methods.

## Limits

- This is a research demo.
- It forecasts up to 4 weeks past the nowcast date.
- It runs at most 6 nowcast dates at once, each from only what had been reported by that date.
- It reads at most 20 locations at once, 365 days or weeks up to the nowcast date and 60,000 rows.

## Run it locally

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), which also gets Python if you need it.
You do not need a GPU.
Without cloning anything:

```sh
uvx -p 3.12 --from "https://github.com/seabbs/bdbv-hub-modelling/archive/main.zip#subdirectory=demo/huggingface" nowcast-demo
```

From a clone of the repository, with [Task](https://taskfile.dev/):

```sh
task demo
```

From a clone with uv alone:

```sh
uvx -p 3.12 --from ./demo/huggingface nowcast-demo
```

Each opens the page in your browser, and prints its address.
Press Ctrl+C to stop it.
The first run downloads about 350 MB on a Mac, takes about 2.5 GB of disk and opens in a few minutes.
Later runs open in under a minute.
On Linux, add `--torch-backend cpu` after `uvx`, or the first run also downloads GPU libraries, about 2.8 GB in all.
Each model downloads when first used, about 1.1 GB for all three sizes.

## Checks shown

Where the final counts are known, the page gives the share of them in the 50% and 90% intervals.
It also gives the weighted interval score on the log scale, as a ratio to that of a random walk nowcast (`randomwalknowcast` in the repository) for the same counts.
Under Options, each of three models can be shown alone or beside the others.

| Model | In the repository |
|---|---|
| Chronos-3, complete data only | `foundation_zeroshot_complete` |
| Chronos-3, with reporting delays | `foundation_zeroshot` |
| Fine-tuned, with reporting delays | `foundation` |

On the examples here our forecasts score better than the random walk nowcast in most cases, and our nowcasts mostly score worse.
A few dates from one outbreak are a small check, not an overall measure of the model.

## Your data

The browser reads your file and sends its text to the Space with each change.
The Space uses it in memory and keeps the results in memory until you close the page or for an hour after your last change.
Nothing is saved or logged.
Do not give data that could identify anyone.

## Examples and licences

The files `examples/simulated-*.csv` are simulated outbreaks that were not used in training.
`examples/german-hospitalisations.csv` and `examples/german-states.csv` hold German COVID-19 hospitalisations by age group and by state as reported by 9 February 2022, from the Robert Koch Institute ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) through the [German nowcasting hub](https://github.com/KITmetricslab/hospitalization-nowcast-hub).
The rows were cut to those dates and put in the demo's columns.
The colours are the Blue_Pitta palette of the R package [birdcolors](https://cran.r-project.org/package=birdcolors) by Ben Tonelli and Casey Youngflesh, under the MIT licence.
The code is under the MIT licence, and the models are under Apache-2.0.

## Support

**Support this project.** This work is limited by compute and capacity. We would like to hear from organisations with either, especially those training foundation models, who want to collaborate on work of this kind. Get in touch: [contact@samabbott.co.uk](mailto:contact@samabbott.co.uk).
