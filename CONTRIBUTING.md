# Contributing

This page is for anyone sending a change to this repository.
Set up with `task setup`, then run the checks below before you open a pull request.

## Checks

```bash
task lint             # ruff and strict mypy
task test-all         # every test, the model fit tests included
task submission:test  # the submission workflow tests
task dry:submit       # the submission workflow dry runs
task docs             # the site, built in strict mode
```

`task test` leaves out the model fit tests (marked `slow`), which CI runs weekly and on demand.
A change to `packages/nowcastrenewal/`, the simulator or the renewal forecaster needs `task test-all` to pass first.

## Tasks

`task --list` shows every task.
Each Taskfile lives beside its code and runs in its own folder.
The root Taskfile includes them, so every task runs from the repository root as `task <namespace>:<task>`, or as `task <task>` inside its folder.

| Taskfile | Namespace |
|---|---|
| `packages/<package>/Taskfile.yml` | the package name, for example `task bdbvhub:nowcast` |
| `workflow/Taskfile.yml` | `workflow` |
| `packages/bdbvsubmission/Taskfile.yml` | `submission` |
| `paper/Taskfile.yml` | `paper` |

The root Taskfile also has the top-level tasks: setup, test, lint, format, docs, serve, getting-started and paper.
The named dry runs are `task dry:tick`, `task dry:paper`, `task dry:submit` and `task dry:fit-store`.

<details><summary>Old task names and their new names</summary>

The tasks' names before the project Taskfiles:

| Old | New |
|---|---|
| `paper:render` | `paper` |
| `data` | `nowcastbdbv:data` |
| `data-bvd` | `nowcastbdbv:data-bvd` |
| `backtest` | `bdbvhub:backtest` |
| `backtest-lopo` | `bdbvhub:backtest-lopo` |
| `backtest-zones` | `bdbvhub:backtest-zones` |
| `results` | `bdbvhub:results` |
| `score-history` | `nowcasteval:score-history` |
| `germany` | `nowcastgermany:benchmark` |
| `compare-hub` | `bdbvhub:compare-hub` |
| `plots` | `bdbvhub:plots` |
| `simulate` | `workflow:simulate` |
| `push` | `workflow:push` |
| `release` | `workflow:release-sims` |
| `finetune` | `workflow:finetune` |
| `publish` | `workflow:publish` |
| `score` | `workflow:score` |
| `land` | `workflow:land` |
| `dashboard` | `workflow:dashboard` |
| `dashboard:static` | `workflow:dashboard-write` |
| `all` | `workflow:this-machine` |
| `tick` | `workflow:tick` |
| `run` | `workflow:run` |
| `monitor` | `workflow:monitor` |
| `dag` | `workflow:dag` |
| `rulegraph` | `workflow:rulegraph` |
| `progress` | `workflow:progress` |
| `report` | `workflow:report` |
| `workflow:check` | `workflow:check` |
| `nowcast` | `bdbvhub:nowcast` |
| `metadata` | `bdbvhub:metadata` |
| `validate-hub` | `bdbvhub:validate` |
| `submission-preflight` | `submission:preflight` |
| `ci-test` | `submission:test` |
| `ci-dry` | `submission:dry` |
| `ci-fit` | `bdbvhub:ci-fit` |
| `fit-store` | `bdbvhub:fit-store` |
| `fit-store-plan` | `bdbvhub:fit-store-plan` |

</details>

## Commits

Write a failing test, commit it, make it pass, commit again.
Keep each commit to one change.
