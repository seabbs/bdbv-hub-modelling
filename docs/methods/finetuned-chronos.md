# Using the fine-tuned model

How to nowcast your own reporting triangle with the Chronos-3 checkpoints we fine-tuned on simulated outbreaks.
{ .page-subtitle }

This page is for anyone who wants to nowcast their own data with our fine-tuned Chronos-3.
Install the package, then call `chronos_ft.load` with `"tiny"`, `"mini"` or `"base"`, and `chronos_ft.forecast_triangle`.

Those three sizes are on the [Hugging Face Hub](../foundation/index.md#use-the-models-and-data), under Apache-2.0.
Load them with this package.
PEFT alone drops the attention biases with a warning, and the forecasts are then wrong.

Each fine-tuning run's selected checkpoint is a GitHub release of this repository, `checkpoint-<run>`.
A release holds a LoRA adapter for Chronos-3 with its attention biases, the settings that made it (`settings.json`) and the SHA-256 of each file (`sha256sums.txt`).
The main run's release is `checkpoint-finetuned`, and `checkpoint-finetuned-dev` holds a development checkpoint of the same run.
How the checkpoints are made is in the paper's [supporting information](../paper/si.html#fine-tuning).

## The fine-tuned model

- Chronos-3 `tiny`, `mini` or `base` (`amazon/chronos-3-<size>`) with a LoRA adapter of rank 8 and alpha 16 on the time attention, group attention and feed-forward network of every layer and on the output layer, fine-tuned on simulated outbreaks whose reporting follows epinowcast's observation model.
- Three learned attention biases, each one value per layer and attention head: `delays` between a place's count series and its own lag series, `up` for a child's series reading its parent's, and `down` for a parent's series reading its child's.
- Each training block is one simulated system at one cut-off, laid out daily, weekly or every 3 days, with every place as its own series. Small blocks are packed into one step and do not attend to each other.
- A place's count and lag series share one location and scale, the mean and standard deviation of the place's observed values to its cut-off.
- Totals over several steps, such as a week of days, come from Chronos-3's aggregation head, frozen as released.
- Each run reports the checkpoint with the lowest validation loss.

The details are under [Fine-tuning](foundation.md#fine-tuning).

## Install

```sh
uv add "nowcastfoundation @ git+https://github.com/seabbs/bdbv-hub-modelling#subdirectory=packages/nowcastfoundation"
uv add chronos-forecasting==3.0.0 "peft>=0.17" "torch>=2.7"
```

This works on Python 3.12 or later.
With pip, name the two packages it needs as well, as in the [package's README](https://github.com/seabbs/bdbv-hub-modelling/tree/main/packages/nowcastfoundation#install).
In a clone of this repository, on Python 3.13, `uv sync --group chronos` does the same.
Chronos-3 runs on the CPU unless `forecast_triangle`'s `device`, or the environment variable `DEVICE`, names a CUDA GPU (`cuda`) or an Apple GPU (`mps`).
Set `GH_TOKEN` or `GITHUB_TOKEN` to a GitHub token if you list releases often, as anonymous requests are rate limited.

## Load a checkpoint

`chronos_ft.load` takes one of:

- `"tiny"`, `"mini"` or `"base"`, the default: that size's adapter on the Hugging Face Hub, at the commit this package pins;
- `"latest"`: the main fine-tuning run's release, which holds its selected checkpoint;
- `checkpoint-<run>`: a run's released checkpoint;
- a settings hash, which pins that checkpoint, staged on this machine or held by the main run's release.

A size is downloaded once to the Hugging Face cache, and refused if it is not the checkpoint pinned.
A checkpoint staged on this machine by the workflow is read in place; otherwise its release is downloaded.
It downloads a release's adapter once to `~/.cache/bdbv-hub-modelling/<release>`.
It checks each adapter file against the `sha256sums.txt` beside it, on download and on every later use, and fails if one differs.
The check catches a damaged download, not a release whose files were replaced, as the sums come from the same release.
Pin a hash for reproducible work, and record the SHA-256 in `model.checkpoint.sha256` with your results.
A process resolves `"latest"` once, so restart it to pick up a newer release.

```python
from nowcastfoundation import checkpoints as chronos_ft

model = chronos_ft.load("base")
model.checkpoint.hash, model.adapter
```

## Forecast a reporting triangle

`chronos_ft.forecast_triangle` takes a data frame with one row per reference time and one column per delay from 0.
Each cell is the count first reported at that delay.
The rows must be in increasing, equally spaced order, the columns the delays 0, 1, 2 and so on, and the last row's cut-off sets what is known: row $t$ of $T$ is reported up to delay $T - 1 - t$.
Cells after that are ignored, so they may be NaN.
A missing cell before it is an error; give 0 where nothing was reported.
The last delay is taken as final.

The rows reported at every delay are Chronos-3's context.
Each count at each earlier delay is a covariate, known up to the last cut-off.
This is the reporting-triangle layout of the `foundation` model ([Layouts](foundation.md#layouts)).
Our checkpoints were fine-tuned with last delays of 2 to 7 weeks or 14 to 49 days, so triangles in those ranges match their training best.

The output has one row per place, reference time and quantile level:

| Column | Meaning |
|---|---|
| `place` | `series`, or the key of each triangle when given a dict of places |
| `reference` | the row's reference time, extended past the last row for dates and numbers |
| `step` | rows after the last: 0 is the last row, below 0 the rows still being reported, above 0 rows ahead (`horizon`) |
| `quantile_level` | the level, Chronos-3's own unless `quantile_levels` is given |
| `value` | the quantile of the row's final count |

A dict of triangles, one per place with the same rows and delays, is forecast as one group, so Chronos-3 sees every place at once.
A place named with another's name, a dash and its own (`N-1` in `N`) is read as part of it.
With many places or delays, `low_memory` groups the delays into fewer covariates, each holding the latest count within its group:

- `"widening"`: groups of 1, 2, 4 and so on delays, so short delays keep the most detail.
- `"equal"`: groups of one width, about the square root of the number of delays.
- `"tail"`: the first half of the delays on their own, and the rest as one group.
  Set another share with, for example, `"tail:0.25"`; training covers shares from 0.25 to 0.75.

Checkpoints released before this option were trained only with every delay on its own, so their low memory forecasts can be worse.

`model=None` uses the pretrained Chronos-3, for a comparison with the fine-tuned one.

## Example

<!-- fmt: off -->
```python
--8<-- "chronos_ft.py"
```
<!-- fmt: on -->

The test suite runs this example from a pip install with the tiny model on the Hub (`packages/nowcastfoundation/tests/test_installed.py`).

## Limits

- The checkpoints were fine-tuned on simulated Ebola-like outbreaks for the BDBV hub. Check them on your own data before relying on them.
- Quantiles are Chronos-3's for each row on its own. They are not joint draws, so they do not give the distribution of sums over rows.
- `"latest"` changes when a new release is published. Record `model.checkpoint.hash` with your results.
