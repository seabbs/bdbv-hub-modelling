# Submission workflow

How a round goes from new hub data to a pull request.
{ .page-subtitle }

This page is for anyone checking or changing the weekly submission.
`.github/workflows/submit.yml` runs while the hub's window is open (Sunday to Tuesday, Kinshasa time) and on demand.
It submits only the hub models opted in ([Opting in](opting-in.md)), and pushes nothing while `DRY_RUN` is on.
To try it locally, run `task submission:dry`.

## Weekly routine

1. Sunday or Monday: read the round's report and decide go or no-go.
2. Tuesday: release the round's fine-tuned checkpoint, make its forecast on the HPC and upload it ([Base forecast](#base-forecast)), then run the submission.

## Jobs

| job | what it does |
| --- | --- |
| `detect` | Stops unless the open round has new hub data, or if its PR is already open or merged. A change to the model code on main since the round's PR reruns it and updates the PR, as does a manual dispatch. |
| `foundation-release` | With the foundation model opted in, checks that the round's checkpoint release exists and holds every file. A gap fails this job and skips `chronos` in a live run, and only warns in a dry run. |
| `freeze` | Freezes the page of every round once each hub model's pull request is merged or closed. |
| `release` | Makes a GitHub release `round-<reference date>` of every round whose window has closed and whose hub pull requests are all merged or closed, at the commit it was submitted from. It lists each hub model the ledger records as submitted. The Pages build then adds every model's results to it. Zenodo archives each release with a DOI. |
| `prepare` | Pins the data, builds `randomwalk` and `randomwalknowcast`, and decides which hub models run. |
| `baseline` | The baseline hub model: checks and submits `randomwalknowcast`, or skips the round if it is ruled out. |
| `await-fits` | Waits for the fit store to hold `bvd`, `renewalsp` and `main` at the round's origin, and with the foundation model opted in its forecast of the round's checkpoint, starting the Fit store workflow if it does not. |
| `fit` | The renewal hub model: forecasts from the stored fits of `bvd`, `renewalsp` and `main` in parallel. |
| `gate`, `submit` | Walks the chain, validates, and opens or updates the pull request. |
| `chronos` | The foundation hub model: reads the fit store's forecast of the round's fine-tuned checkpoint (the HPC's base forecast, else the small checkpoint's from CI), checks and submits it, or skips the round. |
| `record` | Live runs only: writes the round, and each hub model's submission under its id, to the `submission-ledger` branch. |
| `outcome` | Fails the run if a round was skipped or a job broke. |

## renewal chain

The first candidate that clears the checks is submitted, under `seabbs-renewal`.

The chain runs from the most to the least complex renewal model, then the random walks.

1. `bvd`: `renewalbvd`, the renewal model informed by BVDOutbreakSize Rt.
2. `renewalsp`: the renewal model fitted to each province on its own.
3. `main`: `renewal`, the zone renewal model.
4. `randomwalknowcast`: random walk on a nowcast.
5. `randomwalk`.

`[submission] model` in `packages/bdbvhub/config/hub.toml` says where the chain starts.

### Stored fits

The submission never fits.
Each fitted candidate reads the stored fit of the same code and data (`fit-store unpack`), so the submitted forecast is the one the docs and the backtest show.

- The Fit store workflow fits a new release's origin first and runs one at a time, so each release is fitted once.
- A candidate the store lacks when the wait ends, or whose stored fit failed, is ruled out.
- The wait stops before the window closes (`[timing]` in `packages/bdbvsubmission/policy.toml`).
- A stored fit forecasts one week past its own round, so a round with no new release uses last week's fit.
- Every stored fit is 2 chains of 500 warm-up and 750 kept draws, run in parallel, with no refit. Target acceptance is 0.95 for `renewalbvd` and 0.9 for the others.

`randomwalk` and `randomwalknowcast` pair their draws inside their forecast ([Correlated trajectories](../methods/evaluation.md#correlated-trajectories)), so a submission uses the same paired draws as the backtest.
Each round's $\rho_p$, the pairs behind it and any fall-back to the prior are recorded in the round's `copula.json`.

## Fine-tuned checkpoint

Each round's `seabbs-foundation` submission loads the checkpoint in the release `foundation-hub-submission-<reference date>`, such as `foundation-hub-submission-2026-12-05`.
The releases of the rounds from 2026-12-05 to 2026-12-19 hold fine-tuned Chronos-2 adapters.

- Sam releases it by hand each week, before the window closes:

  ```sh
  task workflow:release-hub-checkpoint ROUND=2026-12-05
  ```

- By default it holds the main fine-tuning run's newest saved checkpoint. `CK=n<N>` or a settings hash chooses another, and `RUN=` another run.
- The release holds the adapter, its `settings.json`, `manifest.json` (run, checkpoint, settings hash, adapter SHA-256 and code commit) and `sha256sums.txt`.
- A round's release is never replaced unless `REPLACE=1`. `DRY_RUN=1` previews it. Nothing releases it automatically.
- The `foundation-release` job checks the release (`submission-preflight --foundation-release`), and names the command to run if it is missing. `task submission:preflight` checks the open round's release too. `chronos` does not wait for it.
- The release is Chronos-3 base, which the HPC forecasts with at the open round's origin (`BDBV_CHRONOS_ROUND`). That one fit forecasts the round and fits its copula from the checkpoint's forecasts at the earlier releases. The store keeps the forecast with the checkpoint and the copula fit.
- CI's fit store forecasts at the small size `CHRONOS_SIZE` (`tiny`), with that size's run's checkpoint at every origin. A small size never loads the round's release.
- `await-fits` picks the forecast to submit (`steps/pin_finetuned.sh`, `fit-store round-size`): the HPC's base forecast when the round's release holds it for this code and data, else the small checkpoint's, which it waits for. The hub model id is the same either way.
- The `chronos` job pins that checkpoint and reads only its stored forecast for this code and data (`fit-store unpack --current-only`, `nowcast --stored`). It never forecasts.
- If the store has no such forecast the round is skipped, and the log says to run Fit store. No other model is submitted under the id.
- The PR body and the round's `run.json` in the ledger name the stored forecast and its copula (`copula-source.json`).
- The PR body and the ledger record the release, the size (base or the small one), the settings hash and the adapter's SHA-256.
- A round's record names the release it loaded, `foundation-hub-submission-<date>` or `checkpoint-<run>`, which resolves again (`nowcastfoundation.forecaster.recorded_checkpoint`).

### Base forecast

The HPC makes the round's base forecast, and the round's release carries it to the submission.
Run these from a laptop checkout of `main`, with `CLUSTER` set in `config/local.env` ([Run on a Slurm cluster](../foundation/slurm.md)), once the hub's data for the round is out:

```sh
task workflow:results RUN=finetuned                                        # bring the run's checkpoints here
task workflow:release-hub-checkpoint ROUND=<date> RUN=finetuned CK=n<N>    # release the round's checkpoint
task workflow:hub-forecast ROUND=<date> DRY_RUN=1                          # set up on the HPC and print the job
task workflow:hub-forecast ROUND=<date>                                    # submit the job: one GPU
task workflow:hub-forecast-upload ROUND=<date>                             # once it ends, add the forecast to the release
gh workflow run submit.yml -R seabbs/bdbv-hub-modelling -f force=true      # submit with it
```

- The forecast is the fit store's own fit at the newest hub release (`ORIGIN=` for another), made from `origin/main` (`REF=` for another commit) in a worktree of its own on the HPC.
- The job asks for one GPU, 8 cores, 32 GB and 2 hours. The memory and time are estimates.
- The job and its log are in `<ROOT>/hub-forecast/foundation-hub-submission-<date>/` on the HPC.
- The upload adds one asset, `foundation-forecast-<origin>-<key>.json.gz`. It refuses a failed forecast, and one of other code, data or checkpoint than the laptop's checkout asks for.
- The submission adds the asset to its copy of the fit store after each fetch (`bdbvhub.store.round_forecast`). It takes only the forecast at the exact base key of its code, the data and the release, made without error. It ignores any other with a warning and submits the small checkpoint's.
- A change on `main` to the model's code, or a new hub release, changes the key, so the forecast is made and uploaded again.
- The fit store artifact does not hold the forecast, so pruning the store never drops it. Replacing the round's checkpoint (`REPLACE=1`) deletes it with the old checkpoint.

## Checks

An invalid file, a fit past the convergence failure thresholds or a forecast far from the recent data rules a candidate out.
Thresholds are in `packages/bdbvsubmission/policy.toml`.

| check | rules out | warns |
| --- | --- | --- |
| max R-hat | > 1.1 | > 1.05 |
| min bulk and tail ESS | < 25 | < 100 |
| divergent share | > 5% | > 1% |
| 90% predictive coverage | | < 0.70 |
| schema, values, 100 samples per trajectory | any | |
| hub validation (Python and hubValidations) | any error | |
| plausible (median and 97.5% quantile against the recent maximum) | any | |
| national equals the provinces plus the unassigned part in `national.json` | any | |
| bounds, growth, against observed, random walk and last week | | yes |

The synthetic reporting model has no fallback, so its bounds check can also leave a location out.
A location whose 95th centile in any week is over 100 times its bound base (`bound_fail`) is left out of its submission.
The bound base is the largest weekly count the location has had, or 20 if that is larger.
The other locations are sent as the model made them, and the PR body lists each location left out.

The [hub specification](hub-spec.md) lists the hub's rules.

## Pull request

It goes from `seabbs-bot/BDBV-Modeling-Hub`, branch `<model_id>-<reference_date>`, into the hub's `main`.
The body shows what was submitted, one status line, the plot and a link to the round's page.
The details sit in collapsed sections.

Every row carries a `forecast_date`, the day the PR is opened.
If the hub's `main` already has this model's file for the round, the gate reads it (read only) and writes the file the PR holds as the hub's rows unchanged plus the new rows with one new `forecast_date` ([hub specification](hub-spec.md)).
The same file goes through both validators.
The submit step stops, without pushing, if the hub's file changed after the gate.

A round's page is frozen once its pull request merges, and later docs builds do not change it ([Submission log](rounds/index.md)).

<div class="pr-body-example" markdown>

--8<-- "pr-body.md"

</div>

## Running it locally

| command | what it does |
| --- | --- |
| `task submission:dry` | Every path through the workflow on fixture data. |
| `task submission:test` | Tests of the CI scripts. |
| `task bdbvhub:ci-fit` | Fits and forecasts one config as a candidate does. |
| `task submission:preflight` | Lists what a live run still needs. |
| `gh workflow run submit.yml -R seabbs/bdbv-hub-modelling -f force=true -f ignore_window=true -f reference_date=<date>` | A dry run on a past round. |
| `task submission:reconcile -- --round <date>` | Records on the ledger each hub model whose merged hub pull request it lacks. A dry run unless `DRY_RUN=false`. |
| `task submission:release -- --update --round <date>` | Releases a closed round, or updates a released round's notes to the ledger. A dry run unless `DRY_RUN=false`. |

## Submissions outside CI

A hub model can be submitted from a local run of the same steps, for example when its CI job runs out of time.
`steps/submit.sh` run live outside GitHub Actions records the submission on the `submission-ledger` branch (`steps/record_local.sh`).
The model's record says submitted, with its pull request, the commit and no run, and its gate's files are archived under `archive/<date>/local/<model id>`.
A CI run in the round that could not submit the model leaves that record as it is.

A submission the ledger lacks is added with `task submission:reconcile`.
It finds the bot's merged hub pull request for each model and round, by the `<!-- bdbv-submission:<model id>:<date> -->` marker in its body or by the model's hub file among its files (`bdbvsubmission.reconcile_ledger`).
`--produced-by` names the chosen model when the pull request body has no `Model:` line.

A round already released then needs `task submission:release -- --update --round <date>`.
It edits the release's notes in place and keeps the tag and the results section.
It attaches the hub file, from the pull request's merge commit, of each model with no run.
Zenodo archived the release as first published, and editing its notes does not change that archive.
