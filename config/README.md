# config

This folder holds each machine's own settings: paths, hosts, cores and devices.
The Taskfile, the Snakemake workflow and the shell scripts all read them through `workflow/flowlib/localconfig.py`, so they see the same values.
To set up a machine, copy [`local.env.example`](local.env.example) to `config/local.env` (not committed) and set what differs.

## How the settings are read

- `local.env.example` lists the settings and their defaults. A line left out takes its default.
- With no `config/local.env`, everything runs on this machine with the defaults.
- A variable set in the environment wins over the file.
- A git worktree without its own `config/local.env` reads the main checkout's.
- `LOCAL_CONFIG` names a file to read instead.
- `localconfig.py` rejects a key that nothing reads.

The workflow's [Machine settings](../workflow/README.md#machine-settings) section explains the main keys.

## Other settings

Settings that are the same on every machine live beside the code that reads them:

| Settings | File |
|---|---|
| The workflow | [`workflow/config.yaml`](../workflow/config.yaml) |
| Fine-tuning, the simulation grid and the release pins | [`packages/nowcastfoundation/config/`](../packages/nowcastfoundation/config) |
| The hub submission | [`packages/bdbvhub/config/`](../packages/bdbvhub/config) (`hub.toml`, `hub-comparison.toml`) |
| The BDBV backtest | [`packages/nowcastbdbv/config/backtest.toml`](../packages/nowcastbdbv/config/backtest.toml) |
| The German benchmark | [`packages/nowcastgermany/config/germany.toml`](../packages/nowcastgermany/config/germany.toml) |
| The docs site | [`docs/site.toml`](../docs/site.toml) |

Back to the [repository README](../README.md).
