# Setting up automated hub submissions

This bundle submits each week's forecast to the [BDBV Modeling Hub](https://github.com/InsightNet-US/BDBV-Modeling-Hub) as an automated pull request from `seabbs-bot`'s fork.
Nobody approves the PR in CI.
The gate decides, and the PR body states what was submitted and why.
It is safe to install as is, because `DRY_RUN` is on until you turn it off.

## What it does

| Job | What it does |
| --- | --- |
| `detect` | Stops unless the open round has new hub data. |
| `prepare` | Pins the hub data and reads the random walk candidates from the fit store. |
| `await-fits` | Waits for the fit store to hold the renewal candidates' fits. |
| `fit` | Forecasts from each renewal candidate's stored fit, in parallel. |
| `gate` | Walks the chain and rules out failing candidates. |
| `submit` | Opens or updates the PR. A dry run prints the body instead. |
| `record` | Live runs only. Writes the outcome to the `submission-ledger` branch. |
| `release` | Releases each finished round as `round-<date>`, with its run's artefacts and each hub model the ledger records as submitted. |
| `outcome` | Fails the run if the round was skipped, a job broke or the candidates were not archived, so you are notified. |

<details><summary>Each job in detail</summary>

- **`detect`** runs on schedule from Saturday 23:00 UTC (Sunday 00:00 Kinshasa) to Tuesday.
  It compares the hub's newest data commit and `as_of` with the ledger.
- **`prepare`** reads the random walks from the fit store, which stores their forecasts at each origin like a fit.
  Plain random walk is also the baseline for the checks.
  If the store lacks them, it starts the Fit store workflow and waits at most an hour.
- **`await-fits`** reads the `fit-store` Actions artifact, keyed on the code and data.
  If a fit is missing, it starts the Fit store workflow and waits at most the `[timing]` fit timeout.
- **`fit`** is a matrix over `bvd`, `renewalsp` and `main`.
  Each reads its stored fit (`fit-store unpack`), and one the store lacks is ruled out.
  A round with no new release reads last week's fit, which forecasts one week past its own round.
- **`gate`** walks `bvd` → `renewalsp` → `main` → `randomwalknowcast` → `randomwalk`.
  A candidate is ruled out if its fit is past the convergence failure thresholds, its forecast is far from the recent data, or its file is invalid.
- **`submit`** publishes the plot, builds the PR body and opens or updates the PR.
- **`record`** writes `state.json` and archives the round's files on the `submission-ledger` branch.
  It rewrites `submissions.csv`: each round's submitted model per hub id, the chain's start, whether it was substituted and what was ruled out and why (`bdbvsubmission.submissions`).
  The hub comparison scores substituted weeks apart (`packages/bdbvhub/config/hub-comparison.toml`).
  After the docs rebuild, a later step adds `candidates.csv.gz`: the hub file every stored model and candidate would submit, with each fit's key, commit and `fitted_at`.
  A failure in that step does not stop the round being recorded, and `outcome` reports it.
- **`release`** acts once a round's window has closed and its hub PRs are done.
  It attaches `round-<date>-run-<id>.tar.gz`: every candidate's hub file, checks and run record, the gates' provenance and validation logs, and the round's inputs (`packages/bdbvsubmission/steps/round_assets.sh`).
  So the models a round did not submit are kept.
  The Round assets workflow (`round-assets.yml`, dispatched with run ids) backfills past rounds while their artefacts last.
  A model submitted outside CI is on the ledger through `steps/record_local.sh` or `task submission:reconcile`, and `task submission:release -- --update` adds it to a round already released ([Submissions outside CI](../../docs/submission/workflow.md#submissions-outside-ci)).

</details>

Each run uploads these artefacts: `inputs`, `candidate-<id>` (7 days), `fit-<id>` (3 days, as in BVDOutbreakSize), and `gate` and `pr` (90 days).

## Before the first live run

### 1. The bot's fork

As `seabbs-bot`, fork the hub once:

```sh
gh repo fork InsightNet-US/BDBV-Modeling-Hub --clone=false
```

Then, in the fork's Settings → Actions → General, disable Actions.
The hub's own workflows should not run there.
The fork's `main` is never used or synced.
Each round's branch, `<model_id>-<reference_date>`, is cut from the hub's `main`.
The plots go on an orphan `submission-assets` branch of the fork.

### 2. The token

Create a **classic** personal access token on `seabbs-bot` with the scopes **`public_repo`** and **`workflow`**.

- `public_repo` is what `epiforecasts/cityforecasts` uses for the same job (`bin/submit_to_hub.sh`, secret `HUB_PR_TOKEN`).
  It pushes to the fork and opens PRs into the hub.
- `workflow` is needed when the hub's `main` has changed a file under `.github/workflows/` since the fork was made.
  The branch we push then carries that change, and GitHub refuses the push without this scope.
  The hub changes its workflows often.
- A fine-grained token will not work.
  Fine-grained tokens cannot open pull requests on a repository the bot neither owns nor collaborates on.

Give the token an expiry, for example 90 days, and put a reminder in your calendar.
When it expires, the `submit` job fails with an authentication error, and the run fails visibly.

### 3. Secrets and variables in this repo

Settings → Environments → **New environment** `hub-submission`:

- Deployment branches: **Selected branches**, `main` only.
- Required reviewers: **none**.
  The gate is the approval.
- Environment secret: **`HUB_SUBMIT_TOKEN`**, the token above.
  It is not a repository secret, so only jobs on `main` can read it: `submit`, and the `release` step that tags each round.

Settings → Secrets and variables → Actions → **Variables**:

| variable | default when unset | meaning |
| --- | --- | --- |
| `DRY_RUN` | dry run | Set to `false` to go live. Any other value, or none, is a dry run. |
| `HUB_FORK` | `seabbs-bot/BDBV-Modeling-Hub` | The fork to push to. |
| `EXPECTED_LOCATIONS` | none | For example `CD,CD-IT,CD-NK,CD-HU,CD-TO`. The coverage check fails if any is missing. |
| `HUB_VALIDATIONS` | on | `false` skips the R hubValidations step and keeps the Python checks. |
| `FIT_RUNNER` | `ubuntu-latest` | Runner label for the fit jobs (see Runtimes). |

### 4. Repository settings

- Settings → Actions → General → Workflow permissions: **Read repository contents** is enough.
  Only the `record` job asks for `contents: write`, to push the `submission-ledger` branch.
  The `release` job tags each round's commit with the bot's token, which has the `workflow` scope, as the workflow token is refused a tag on a commit whose workflow files differ from `main`'s.
  If a ruleset covers all branches, exclude `submission-ledger`.
- "Allow GitHub Actions to create and approve pull requests" is not needed.
  PRs are opened with the bot's token on another repo.

### 5. Tell the hub organisers

The first PR from `seabbs-bot` is a first-time contribution from a fork.
The hub's validation workflow will wait for a maintainer to click **Approve and run**.
Ask Justin Lessler or Claire Smith to approve it, and say that weekly bot PRs will follow.
The [open questions for the organisers](https://github.com/seabbs/EpidemicDates/issues/3) also apply here.

## Switching off DRY_RUN

1. Run **Actions → Submit to the BDBV hub → Run workflow** with the defaults.
   This is a dry run.
   Read the PR body in the `submit` job summary and the `gate` artefact.
2. For a past vintage outside the window, set `force` and `ignore_window`, and give a `reference_date`.
   These are allowed only in a dry run.
   This is also how to time the fits (see Runtimes).
3. Inside a window, with you watching, run it once with `dry_run: false`.
   Check the PR on the hub.
4. Set the repository variable `DRY_RUN` to `false`.
   Scheduled runs are then live.

To pause submissions, set `DRY_RUN` back to `true`, or disable the workflow.

## Being told when something goes wrong

No issues are opened anywhere.
A round that is skipped (every candidate failed), a broken job, a PR the hub had already closed, or candidates not archived all make the `outcome` job fail.
The run's summary gives the reason, and the `gate` artefact has the details.
Ways to see the failure:

- **Default.** GitHub emails failed runs.
  For scheduled runs it notifies only the user who last changed the `cron` lines in `submit.yml`.
  Commits default to `seabbs-bot` here, so make the last edit to those lines yourself (`/commit --as-me`).
  Otherwise the bot gets the email.
- Settings → Notifications → System → Actions: set "Notify me on failed workflows only", by email or on the web and mobile.
- Watch the repository with the custom **Actions** event, or check the Actions tab from GitHub Mobile.
- Optional and not wired in: a Slack or email step on failure.
  It needs a webhook or SMTP secret.
  Add one to the `outcome` job if email is not enough.

Warnings do not fail the run.
They are stated in the PR body and the job summary.

Scheduled workflows in a public repository are switched off after 60 days without activity on the repository.
GitHub emails before it does this.
Ledger commits are on a side branch, so an occasional commit to `main` keeps the schedule alive.

## Runtimes and limits

GitHub-hosted `ubuntu-latest` on a public repository: 4 vCPUs, 16 GB RAM, 14 GB disk, and a **6-hour cap per job**.
The wait for the fit store, and each fit job's timeout, is at most 350 minutes, and stops 45 minutes before the window closes (`packages/bdbvsubmission/policy.toml` `[timing]`).
Artefacts are kept for 90 days at most, so the ledger branch is the durable archive.
Scheduled starts can be late, by hours at the top of the hour, or dropped when GitHub is busy, so every check is off the hour.
If a check is dropped, the next one, 3 hours later, runs the round.

Every fit runs 2 chains of 500 warm-up in parallel (`packages/bdbvsubmission/policy.toml`).
Each candidate takes 750 draws, `renewalbvd` at target acceptance 0.95 and the others at 0.9.
On hosted runners with the 2026-11-01 vintage and province delays, sampling took 250 minutes for `renewalbvd` (1000 draws), 170 for `renewal` and 63 for `renewalsp` (500 draws).
Nearly every `renewalbvd` and `renewal` draw reaches the maximum tree depth, so cost follows the number of NUTS iterations.
The candidates fit in separate jobs at the same time, so the fit stage takes about 30 minutes.
Time a real fit with a dry run on a past vintage (see above), and read the `Fit took N s` line in the job summary.

The chain runs prepare (the random walks), then every renewal fit in parallel, then the gate.
Scheduled runs check every 3 hours through the window, at 17 minutes past 00:00, 03:00 and so on to 21:00 UTC on Sunday, Monday and Tuesday, after the Saturday 23:17 UTC run as the window opens.
So a round the hub merges into its `tasks.json` during the day is picked up within hours.
A round is submitted once: when the ledger records its PR, later scheduled runs stop, and a manual dispatch resubmits.
The exception is a change to the model code on main (`src/`, `config/`, `packages/bdbvsubmission/policy.toml`, `uv.lock` or `packages/bdbvsubmission/steps/`) since the commit the ledger records for the round.
A scheduled run in the window then reruns and updates the round's PR.
A round is normally run by the first check after its data and its `tasks.json` entry land, well before the close, which leaves the organisers time to approve the PR's checks.
Every fit job's timeout leaves `reserve_minutes` (45) before the close for the gate and the pull request.
So a fit that runs to its timeout still reaches the fallback or random walk before the close.
`max_tree_depth` is set per candidate in `packages/bdbvsubmission/policy.toml`.

If fits come close to the cap:

1. Make each fit cheaper.
   Use fewer warm-up iterations or draws, start from last week's posterior, and keep the JAX compilation cache warm (`setup-forecast-env` restores it).
2. Start earlier.
   Data usually land on Friday or Saturday, and the window opens Sunday.
   A round runs at the first check after its data land, within 3 hours; the last check, Tuesday 21:17 UTC, only catches a round that missed the others.
3. Use a bigger machine through `FIT_RUNNER`.
   GitHub's larger runners need a paid Team or Enterprise organisation, for example if the repo moves to `epiforecasts`.
   A self-hosted runner works too.
   The workflow only runs on `schedule` and `workflow_dispatch`, never on fork pull requests, so a self-hosted runner on this public repo is not exposed to outside code.

## The fallback chain

The chain is set in `packages/bdbvsubmission/policy.toml`.
Problems are handled where they can be, and the PR body leads with a `Handled:` line saying what was handled and how.
For example: "Handled: delays: used the 2026-10-17 vintage, the latest available."
When a fallback is used, the status line names it and why, for example "Fallback model used (random walk baseline): main model was ruled out (convergence: min bulk ESS is 8, past the failure threshold 10)."
The same text goes to `provenance.json` in the `gate` artefact, to the job summary and to the ledger.
A round is skipped only if even random walk fails hub validation.

A suggested general line for the model metadata's `methods_long`:

> Submissions are produced automatically each week.
> If a renewal model's fit does not converge, we submit the next, simpler renewal model, and a random walk baseline if none converges.
> Each submission's pull request states which was used and why.

## Where this approach comes from

- **Fit monitoring and the matrix.** These follow `epiforecasts/BVDOutbreakSize`: `docs.yml`, `docs/fits/convergence.jl`, `docs/fits/check_convergence.jl` and `scripts/fetch_fits.sh`.
  That means the same fail and warn thresholds, two levels, and treating a fit that cannot be judged as a failure.
  It also means one matrix job per fit, content-addressed fits (the fit store), a once-a-minute progress heartbeat, short-lived fit artefacts, and a report in the job summary.
- **Fork and PR mechanics.** These follow `epiforecasts/cityforecasts` (`bin/submit_to_hub.sh` and `.github/workflows/submit-to-hub.yaml`).
  That means a classic PAT, a branch per round cut from the hub's `main`, a force push, finding the open PR by head branch and fork owner, and `gh pr create --head owner:branch`.
- **Scheduled fits on hosted runners with artefacts.** `seabbs/ecdc-weekly-growth-forecasts` (`.github/workflows/forecast.yaml`) shows this works.
  It did not open PRs.
  Its submissions were made by hand.
