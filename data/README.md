# data

Data fetched from outside the repository: the BDBV Modeling Hub's releases, the BVDOutbreakSize estimates, the hub teams' forecasts and the German benchmark.
Only this file and `sierra-leone-ebola/` are committed. Each command below rebuilds its part.

In this project the packages read the hub's tidy tables from here, unless `BDBV_DATA_DIR` points elsewhere.
The fit store, the backtests, the submission and the paper all start from it.
The tests read the frozen copy in `tests/fixtures/data/` instead.

## What is fetched where

| Folder or files | Holds | Command |
|---|---|---|
| `target.csv`, `daily.csv`, `delays.csv.gz`, `health_zones.csv.gz`, `daily_zones.csv.gz`, `locations.csv`, `national-coherence.csv`, `sources.json`, `hub-config/` | The hub's tidy tables and task configuration, from every hub release. Raw files go in `raw/`. | `task nowcastbdbv:data` (`bdbvhub data`) |
| `bvd/` | The BVDOutbreakSize releases each backtest vintage may use (for `renewalbvd`) | `task nowcastbdbv:data-bvd` (`bdbvhub bvd`) |
| `hub-submissions/` | Every team's weekly-round forecasts and metadata under CC0-1.0 or CC-BY-4.0, ours included. Other licences go to `raw/hub-submissions/`. | `bdbvhub compare-hub --fetch` |
| `raw/submission-ledger/` | Each round's submitted model per hub id, from the `submission-ledger` branch | `bdbvhub compare-hub --fetch` |
| `raw/germany/` | The German hospitalisation benchmark at the config's commits | `nowcastgermany fetch` |

The workflows fetch what they need before use, so a run on a new machine starts from a fresh checkout.

## Committed

`sierra-leone-ebola/` holds the Sierra Leone Ebola line list of Fang et al. (2016, doi:10.1073/pnas.1518587113) with its licence, citation and checksum, for the real-data fine-tune and the simulation reports' delay reference.
Its README gives the source and the terms.
