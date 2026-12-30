# Foundation models

The `foundation` model and its comparison variants give the hub target's releases to the Chronos-3 time series foundation model[^chronos3].
{ .page-subtitle }

This page is for readers who want to know how the foundation models turn the hub's data into forecasts.
`foundation` is Chronos-3 fine-tuned on simulated outbreaks ([Fine-tuning](#fine-tuning)), reading the data as a reporting triangle.
The data and notation are on the [Data methods page](data.md#target-and-notation).

| Model | Name in plots and tables | Weights | Layout |
|---|---|---|---|
| `foundation` | Synthetic reporting (reporting triangle) | fine-tuned on simulations | reporting triangle |
| `foundation_zeroshot` | Zero-shot (reporting triangle) | pretrained | reporting triangle |
| `foundation_complete` | not shown | fine-tuned on simulations | complete |
| `foundation_zeroshot_complete` | Zero-shot (complete data) | pretrained | complete |
| `foundation_baselinenowcast` | Synthetic reporting (baselinenowcast) | fine-tuned on simulations | baselinenowcast |
| `foundation_zeroshot_baselinenowcast` | Zero-shot (baselinenowcast) | pretrained | baselinenowcast |
| `foundation_real` | Real data (reporting triangle) | fine-tuned on real data alone | reporting triangle |
| `foundation_finetuned_real` | Synthetic reporting, then real data (reporting triangle) | fine-tuned on simulations, then real data | reporting triangle |

- None is fitted to these data. Chronos-3 forecasts in context.
- They run Chronos-3 `base` (`amazon/chronos-3-base`) unless `CHRONOS_SIZE` names another size (`tiny`, `mini`, `small`, `base` or `large`). The Fit store's CI runs `tiny`.
- Only `foundation` runs in the Fit store and the submission. The paper's workflow runs the variants.
- Each model reads the cadence from the data. Daily releases give daily counts and the weekly hub target. Weekly releases give the weekly target only.
- The hub model `seabbs-foundation` submits `foundation` once it is opted in ([Opting in](../submission/opting-in.md)).

In brief, each model:

1. lays out the hub target of every release by place, step and release lag ([Releases](#releases));
2. puts every hub target, the country, the provinces and their health zones, each as its own series, in blocks that Chronos-3 forecasts jointly ([Layouts](#layouts));
3. draws 100 trajectories from Chronos-3's quantiles ([Trajectories](#trajectories));
4. rounds the draws to counts ([Counts](#counts)).

## Releases

The target is the hub's: confirmed cases by onset week, known and imputed onsets together.
Two sources give it with its updates; a model takes the daily one when the task has daily releases.

- **Daily**: the daily counts of each release, known plus imputed onsets.
  A step is an onset day.
- **Weekly**: the weekly counts of each release of the target data, for the country, the provinces and the zones.
  A step is an onset week.

For place $p$, step $t$ and release $r$ with cut-off in step $c_r$, the release lag is $d = c_r - t$.
$Y_{p,t,d}$ is the count of step $t$ at lag $d$, from the release whose cut-off is $d$ steps after $t$.
Release $r$ gives lag $d$ only at step $c_r - d$, so each lag has at most one value per release and is missing at other steps.
$X_{p,t}$ is the count of step $t$ at the vintage, with cut-off step $c$.

## Layouts

Every hub target is a series: the country, all 26 provinces, and every health zone of those provinces.
Each is the hub target itself, so the country is not the sum of the provinces and the zones are not split from them.
Zone counts are zero before the zone releases start.
One joint block holds the country, every province and the active zones, those with at least 20 cases in the 8 weeks to the cut-off and one case in the last 4 weeks (`active_zone_cases` in `packages/nowcastfoundation/config/finetune.toml`).
Each province has a block of itself and all its zones, which forecasts its zones not in the joint block.
Every series of a block attends to every other, and blocks packed into one pass do not attend to each other.
Chronos-3 forecasts every target series in a block jointly, from one shared last step of context, $t^*$, which each layout sets differently.

- **Complete** (`*_complete`): the targets $X_{p,t}$ for $t \le t^*$.
  $t^*$ is the earliest over places of the week `randomwalk` starts its walk from, the latest week 95% complete under its delay ([supporting information](../paper/si.html#baselines)).
  It comes from the delay alone, so it needs no walk spread.
- **Reporting triangle** (`*_ragged`): the same targets, with one lag series per place with cases and lag $d < D$, indexed by onset step as in a regression nowcast.
  Lag series $d$ holds $Y_{p,t,d}$, missing where it is not yet reported, and Chronos-3 masks the missing values.
  $t^* = c - D$, the last step whose count is at lag $D$ or more, with $D$ estimated from the data (`lag_count`).
  $D$ is the first lag at which the steps 28 to 112 days (4 to 16 weeks) before the cut-off had 99% of their counts reported, pooled over places and releases, read from no release after the cut-off.
  It is at most 112 days or 16 weeks and at most what the history allows, with two steps of context before the longest lag, and that many when the window has no counts or never reaches 99%.
  A model can fix $D$ instead (`lags`); the SI compares the estimate with 4 weeks or 28 days.
  With a known truth delay $T$ (`truth_delay`), lag series past $T$ repeat each step's count $T$ days on (`stop_lags`), as the training blocks lay them out.
  With `low_memory`, lags are grouped and each group is one series, holding each step's latest count within it, so no step loses its latest count.
  The options are `widening` (groups of 1, 2, 4 and so on lags), `equal` (groups of one width, a week at 43 daily lags) and `tail` (the first half of the lags kept, the rest one group).
  At 43 lags they give 6, 7 and 23 lag series.
  `tail:0.25` keeps the first quarter instead, and so on for any share.
  $D$ and $t^*$ stay the same.
  Every lag is the default.
  In training, 10% of blocks have their lags grouped by one of these options, each as likely (`lag_patterns` in the release layer).
  The share `tail` keeps is drawn uniformly from 0.25 to 0.75.
  A third of the other training systems over the block limit are kept whole by an option that fits, in place of being cut into views.
  The lag series run past $t^*$ as known future values, which is how recent counts reach the nowcast.
  A place with no cases has no lag series, as they would be all zero.
  So the daily block, where 75 of 546 places have cases, fits in memory.

Chronos-3 standardises each series and takes its arcsinh, so counts go in as they are.
A place's count and lag series share one location and scale, the mean and standard deviation of the place's observed values to its cut-off (`nowcastfoundation.place_scale`).
A place of one series keeps Chronos-3's own scaling.
The zero-shot models scale the same way.

## Trajectories

Chronos-3 gives 103 quantiles, from 0.1% to 99.9%, of each series at each step ahead.
Each of the 100 trajectories reads each series and step's quantile function at a uniform level: linear between the quantiles and flat beyond them.
The levels are joined by a Gaussian copula (`nowcastutils.trajectories.couple`), with correlation `rho` between consecutive steps of a series and `s` between series at a step.
Both are fitted at each forecast (`fit_coupling`) from the model's own earlier forecasts.
The earlier releases are every release in the 56 days before the task's (`coupling_releases`), and the model forecasts the same block at each.
Each of those forecasts is scored at the steps that are final by the task's release, as normal scores of its randomised PIT (`pit_scores`).
`rho` and `s` are the correlations of those scores at consecutive steps and between series, each shrunk towards zero as far as the scores' own noise says.
With fewer than two earlier releases there is no evidence, so the draws are independent.
The fit is written beside a submission (`copula.json`).
The 56-day window is the only setting.

## Counts

A draw is rounded to the nearest count and floored at zero.
Steps up to $t^*$ are their count at the vintage.
The hub's target is weekly.
A daily model sums each week's days up to the forecast start and adds the total of its later days from Chronos-3's aggregation head, drawn by the same copula.

## Patches and context

Chronos-3 reads a series in patches of 16 steps.
The context is every step from the first onset in the releases to $t^*$.

## Scoring

The models forecast final counts and model no delay.
So the release backtest scores them on the complete target only, each week against the first release the truth delay after it ends ([Evaluation](evaluation.md#real-releases)).

## Health zones

The models forecast the zones themselves, as series of the block.
The country, provinces and zones all come straight from the block, daily or weekly as the model runs.
Nothing is summed or split, so zones need not sum to their province.
Each zone keeps its published count, as every series does.
So the stored forecasts, the hub file and the scores all have the zones as submitted.
The renewal models fit the zones and sum them to their provinces instead ([Health zones](model.md#health-zones)).

## Fine-tuning

The fine-tuned models (`foundation`, `foundation_complete`, `foundation_baselinenowcast`) load one LoRA checkpoint of Chronos-3, fine-tuned on simulated outbreaks whose reporting follows epinowcast's observation model.
The checkpoint also holds three learned attention biases (`nowcastfoundation.series_bias`, `nowcastfoundation.group_attention`).
Each is one value per layer and attention head, starting at zero and added to the attention between a kind of series pair:

- `delays`, a place's count series and its own lag series;
- `up`, a child's series reading its parent's;
- `down`, a parent's series reading its child's.

A run can also train a delay layer (`nowcastfoundation.delay_layer`), which adds a learned label for its delay to each lag series after the input embedding.
The reported runs have none. `VARIANT=delay-layer` trains it.

Totals over several days, such as a week, come from Chronos-3's aggregation head, frozen as released (`head_windows` in `nowcastfoundation.finetune.adapter`).
Upstream Chronos-3 has no fine-tuning (`Chronos3Pipeline.fit` raises `NotImplementedError`), so our trainer (`nowcastfoundation.finetune.stream`) is the only training path.

- A training block is one simulated dataset at one cut-off, laid out daily, weekly or every 3 days (`source_shares` in `BLOCK_DESIGN`).
- A step trains one block, or several small blocks packed together while they hold at most 256 series. Packed blocks do not attend to each other.
- The LoRA adapter has rank 8 and alpha 16, on the time attention, group attention and feed-forward network of every layer and on the output layer. It trains at a learning rate of 1e-5 and the biases at 1e-3 (`finetune` in `workflow/config.yaml`).
- `precision = "auto"` trains in bf16 autocast on an A40 or A100, fp16 autocast with a gradient scaler on an RTX 2070, and fp32 on a CPU or an Apple GPU. The adapter, the biases and the loss stay fp32.
- The runs are `finetuned` (the main run), `realdata` (real data alone), `realdata-finetuned` (the same real data from the main run's reported checkpoint, for the SI), `nobiases` (no attention biases, for the SI), `tiny-finetuned` and `mini-finetuned` (the smaller sizes, for the SI, released as `checkpoint-tiny-finetuned` and `checkpoint-mini-finetuned`), and both real-data runs at those sizes (`tiny-realdata`, `tiny-realdata-finetuned`, `mini-realdata` and `mini-realdata-finetuned`) and from `nobiases` (`nobiases-realdata`).
The simulations, the training and the checkpoints' scores are in the paper's [supporting information](../paper/si.html#fine-tuning), and how to load a checkpoint is on [Using the fine-tuned model](finetuned-chronos.md).

| Part | Where |
|---|---|
| Simulator | `nowcastfoundation.simulator`, each simulation the joint PyRenew model in `nowcastrenewal.simulation.outbreak` |
| Simulation grid | `packages/nowcastfoundation/config/finetune/grid.yaml`, run by the workflow's `simulate_batch` rule |
| Training blocks | `nowcastfoundation.finetune.training_block` |
| Block design and release cadences | `BLOCK_DESIGN` in `nowcastfoundation.finetune.chronos`, `finetune.release_days` |
| Rounds a run trains on | the [workflow README](https://github.com/seabbs/bdbv-hub-modelling/blob/main/workflow/README.md#2-fine-tune-rulesfinetunesmk) |


### Checkpoints

A checkpoint is named by its settings hash, of the blocks, the code and the training settings.
Retraining from this repository gives the same hash.

- The workflow stages each checkpoint locally as `checkpoint-slots-<hash>` (with the attention biases) or `checkpoint-<hash>`, with a `sha256sums.txt`, and uploads nothing.
- Each run reports the checkpoint with the lowest validation loss.
- That checkpoint is released by hand to the run's one release, `checkpoint-<run>`, and replaced only when forced (`task workflow:release-checkpoint`, see [Endpoint releases](https://github.com/seabbs/bdbv-hub-modelling/blob/main/workflow/README.md#endpoint-releases)).

### Which checkpoint the models load

- By default (`hash = "latest"` in `packages/nowcastfoundation/config/finetune.toml`) the models load the main run's release, `checkpoint-<run>`, with `run` in the same file. A run's release or a settings hash there pins one checkpoint instead.
- The main run is the paper's `live_run` in `paper/workflow/config.yaml`. Ablation runs' releases are never taken.
- With no release of the main run, the lookup fails rather than take another run's checkpoint.
- A hub submission loads its round's own release, `foundation-hub-submission-<reference date>` ([Submission workflow](../submission/workflow.md#fine-tuned-checkpoint)).
- A checkpoint staged on this machine is read first, then its release (`BDBV_OUTPUT_SOURCE`: `local`, `release` or `local-then-release`, the default).
- `source` in `finetune.toml` says where to read it from: `github` (the release), `huggingface` (the Hugging Face Hub repository of the Chronos-3 size, at a pinned revision with the same files, refused unless it holds the pinned settings hash) or `local` (a training segment folder). A Hub copy keys the same stored fits as its release.

### Downloads and the fit store

- The adapter is downloaded once and checked against `sha256sums.txt` and the settings hash.
- Forecasts run in fp32 on a CPU, bf16 on an A40, A100 or Apple GPU, and fp16 on an RTX 2070 (`PRECISION`, `auto` by default). Score keys carry no precision, as forecasts at another precision differ only at float rounding.
- The checkpoint's hash and adapter SHA-256 key the stored fits, so a new checkpoint refits the fine-tuned models. Each stored fit records its checkpoint.
- The fit store resolves the release once per run and passes its hash to every fit in `BDBV_CHRONOS_FT`.
- If GitHub cannot be reached, building a model fails rather than fall back to an older download.
- A fit whose adapter cannot be downloaded is stored as failed until its inputs change. To retry, run the Fit store workflow with `retry_failed`:

  ```sh
  gh workflow run fit-store.yml -R seabbs/bdbv-hub-modelling -f retry_failed=true -f models="foundation foundation"
  ```

## Limitations

- The zero-shot models use Chronos-3 as pretrained. It has not seen these data or outbreaks like them.
- The fine-tuned models have seen only simulated outbreaks, whose delays and dynamics may not match these data.
- The fine-tuned models were trained on blocks no larger than the memory budget allows, but forecast each block whole.
- With fewer than two earlier releases, draws are independent across steps and places, so sums over weeks or places are too narrow.

[^chronos3]: Amazon Science (2026) Chronos-3. Model card: <https://huggingface.co/amazon/chronos-3-base>. Code: <https://github.com/amazon-science/chronos-forecasting>, version 3.0.0.
