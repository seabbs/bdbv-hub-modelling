# nowcastfoundation

Chronos-3 nowcasts and forecasts from reporting triangles, and the code that fine-tunes Chronos-3 on simulated outbreaks.
Use it to nowcast your own data with a released fine-tuned checkpoint.

In this project the workflow (`workflow/`) runs its simulator, trainer, publishing and scoring.
`bdbvhub` forecasts with it as the hub model `seabbs-foundation`; `submit` in [`hub.toml`](../bdbvhub/config/hub.toml) sets whether that model is submitted.
The German benchmark and the paper score its checkpoints.

## Start here

- To nowcast your own triangle with a released checkpoint, read [`checkpoints`](src/nowcastfoundation/checkpoints.py) and the [Using the fine-tuned model](https://samabbott.co.uk/bdbv-hub-modelling/methods/finetuned-chronos/) page.
- To see how a forecast is made, read [`forecaster`](src/nowcastfoundation/forecaster.py) (`FoundationModel`).
- To simulate one batch: `uv run python -m nowcastfoundation.simulator --help`.

## Modules

- [`forecaster`](src/nowcastfoundation/forecaster.py): Chronos-3 forecasters on the hub target's releases, zero-shot or fine-tuned.
- [`backends`](src/nowcastfoundation/backends/): the Chronos-3 backend (`chronos3`), its sizes and weights, Chronos-2 and Mantis 2 for the comparison with them (`chronos2`), and the device, precision and batched quantiles (`runtime`).
- [`checkpoints`](src/nowcastfoundation/checkpoints.py): loading a released checkpoint for your own reporting triangle.
- [`simulator`](src/nowcastfoundation/simulator/): the grid simulator. It draws each simulation's design and values (`draws`) and runs batches (`batch`) through the joint model in `nowcastrenewal.simulation`.
- [`finetune`](src/nowcastfoundation/finetune/): training blocks (`chronos`), the LoRA adapter (`adapter`), the streaming trainer (`stream`), validation-loss scoring (`evaluate`) and hash checks (`verify`).
- [`hubpublish`](src/nowcastfoundation/hubpublish.py), [`modelcard`](src/nowcastfoundation/modelcard.py): a checkpoint published to the Hugging Face Hub, with its model card.
- [`series_bias`](src/nowcastfoundation/series_bias.py): the learned attention biases between a place's count and lag rows (`delays`) and between parent and child places (`up`, `down`).
- [`group_attention`](src/nowcastfoundation/group_attention.py): Chronos-3's group attention with one group a block and the biases in its mask.
- [`place_scale`](src/nowcastfoundation/place_scale.py): one loc and scale for each place's rows.
- [`sidecar`](src/nowcastfoundation/sidecar.py): an offloaded checkpoint's validation losses.
- [`live_checkpoint`](src/nowcastfoundation/live_checkpoint.py), [`live_checkpoint_page`](src/nowcastfoundation/live_checkpoint_page.py): the live run's newest checkpoints as preliminary results.

## Next

- The workflow steps that run this package: [simulate](../../workflow/README.md#1-simulate-rulessimulatesmk), [fine-tune](../../workflow/README.md#2-fine-tune-rulesfinetunesmk), [publish](../../workflow/README.md#3-publish-rulespublishsmk) and [score](../../workflow/README.md#4-score-rulesscoresmk).
- The methods are in the [paper](https://samabbott.co.uk/bdbv-hub-modelling/paper/).
- The hub models built on it: [Foundation models](https://samabbott.co.uk/bdbv-hub-modelling/methods/foundation/).

## Install

From a clone of the repository:

```sh
uv sync --package nowcastfoundation             # this package and the ones it needs
```

Chronos-3 needs torch, the `chronos` group: `uv sync --group chronos` (a GPU is optional; set `DEVICE` and `forecast.device`).
Simulating and training need the `train` extra: `uv sync --package nowcastfoundation --extra train`.

To forecast with a published checkpoint and no clone, install with pip on Python 3.12 or later:

```sh
repo="git+https://github.com/seabbs/bdbv-hub-modelling"
pip install \
  "nowcastutils @ $repo#subdirectory=packages/nowcastutils" \
  "nowcastbaselines @ $repo#subdirectory=packages/nowcastbaselines" \
  "nowcastfoundation @ $repo#subdirectory=packages/nowcastfoundation" \
  chronos-forecasting==3.0.0 "peft>=0.17" "torch>=2.7"
```

The `train` extra needs Python 3.13.

## Example

```python
import nowcastfoundation.forecaster  # registers the Chronos-3 models
from nowcastutils.base import get_model

model = get_model("foundation_zeroshot")
forecasts = model.forecast(task)
```

The fine-tuning: [Fine-tuned foundation](https://samabbott.co.uk/bdbv-hub-modelling/foundation/).

## Tasks

`task nowcastfoundation:test` runs its tests (`task --list-all` lists the rest).

## Citation

Cite it with [CITATION.cff](CITATION.cff); the repository as a whole has [its own](../../CITATION.cff).

```bibtex
@software{holt_nowcastfoundation,
  author = {Holt, Charlotte and Schmid, Nina and Abbott, Sam},
  title = {{nowcastfoundation: foundation-model nowcasts and forecasts: Chronos-3 forecasters, fine-tuning helpers and checkpoint scoring}},
  year = {2026},
  url = {https://github.com/seabbs/bdbv-hub-modelling/tree/main/packages/nowcastfoundation}
}
```
