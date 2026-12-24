"""The synthetic scenario grid tables and SI notes, read from the grid config.

The grid config (`packages/nowcastfoundation/config/finetune/grid.yaml`, the
one the main
workflow's `simulate.grid_file` names) defines the grid: categorical
`factors` (levels with weights, drawn independently for each simulation),
each placed in a layer by `factor_layers`, and named sampling
`distributions`, each with its layer and the reason for it. The simulator
(`nowcastfoundation.simulator`) reads the same file, so the tables cannot
drift from what is simulated.

- `grid_table`: the SI's one grid table, by layer: each factor's levels
  and each sampling distribution with its reason, then the release layer
  the paper's run draws at fine-tune time;
- `model_note` and `heldout_note`: the SI notes on the simulator and on
  the held-out set (the `synthetic` block of the paper workflow config).

The workflow's `grid_tables` rule runs it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Final

import pandas as pd
import yaml

from paperdata.synthetic_runner import (
    DRAW,
    HORIZON_WEEKS,
    HORIZONS,
    MIN_RELEASES,
    ORIGINS,
)

__all__ = [
    "LAYERS",
    "RELEASE_NAME",
    "TABLE_HEADERS",
    "distribution",
    "factor_shares",
    "grid_table",
    "heldout_note",
    "model_note",
    "read_grid",
    "release_rows",
    "to_markdown",
]

LAYERS: Final = ("strata", "infections", "observation", "delays", "reporting")
"""The grid's layers, in the order the SI describes them."""

LAYER_NAMES: Final = {
    "strata": "Strata and aggregation",
    "infections": "Infections",
    "observation": "Observation",
    "delays": "Reporting delays",
    "reporting": "Reporting system",
}
"""Each layer's name in the tables."""

RELEASE_NAME: Final = "Release layer, at fine-tune time"
"""The grid table's last group: drawn per block, not simulated."""

TABLE_HEADERS: Final = {
    "setting": "Setting",
    "values": "Levels or sampling distribution",
    "why": "Reason",
}
"""Headers of the SI grid table."""

RELEASE_WHY: Final = {
    "start": "releases that begin after the outbreak, so the first kept"
    " release fills in earlier onsets, as the Ebola hub's first release did",
    "no_lags": "counts alone, as when only the latest data are at hand",
    "lag_jitter": "lag counts near the rule's, so the model does not rely on"
    " its exact value",
    "lag_patterns": "lags grouped into fewer series, so large blocks"
    " need less memory",
    "cadences": "release cadences of the daily blocks",
}
"""The reason for each part of the release layer."""


def read_grid(path: Path | str) -> dict[str, Any]:
    """Return a grid config."""
    return yaml.safe_load(Path(path).read_text())


def factor_shares(grid: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Return each factor's levels with their shares (weights normalised)."""
    out = {}
    for name, levels in grid["factors"].items():
        total = sum(levels.values())
        out[name] = {str(k): v / total for k, v in levels.items()}
    return out


def _number(x: float) -> str:
    """Return a number as short text: 7, 0.55, 1e-04."""
    x = float(x)
    if x == int(x) and abs(x) < 1e6:
        return str(int(x))
    if abs(x) < 1e-3:
        return f"{x:.0e}"
    return f"{x:.3g}"


def distribution(entry: dict[str, Any]) -> str:
    """Return a sampling distribution as text, as LogNormal(7, 0.55)."""
    d = entry["dist"]
    n = _number
    if d == "lognormal":
        return (
            f"LogNormal(median {n(entry['median'])}, sdlog {n(entry['sdlog'])})"
        )
    if d == "normal":
        return f"Normal({n(entry['mean'])}, {n(entry['sd'])})"
    if d == "halfnormal":
        return f"HalfNormal({n(entry['scale'])})"
    if d == "gamma":
        return f"Gamma(mean {n(entry['mean'])}, sd {n(entry['sd'])})"
    if d == "uniform":
        return f"Uniform({n(entry['lower'])}, {n(entry['upper'])})"
    if d == "beta":
        text = f"Beta({n(entry['a'])}, {n(entry['b'])})"
        lower, upper = float(entry["lower"]), float(entry["upper"])
        if (lower, upper) != (0.0, 1.0):
            text += f" on [{n(lower)}, {n(upper)}]"
        return text
    raise ValueError(f"unknown sampling distribution {d!r}")


def _levels(shares: dict[str, float]) -> str:
    """Return levels as `a`, `b`, with shares where they are not even."""
    even = len({round(s, 6) for s in shares.values()}) == 1
    return ", ".join(
        f"`{k}`" if even else f"`{k}` ({s:.0%})" for k, s in shares.items()
    )


TEMPORAL_LAYERS: Final = {
    "rt": "infections",
    "ascertainment": "observation",
    "incubation": "observation",
    "delay": "delays",
}
"""The layer of each process that changes over time by the shared menu
(the grid's `temporal`)."""


def temporal_row(grid: dict[str, Any], process: str) -> dict[str, str]:
    """Return a process's row: each component's chance and the share fixed.

    Components are on independently, so the share fixed (none on) is the
    product of one less each chance.
    """
    chance = grid["temporal"][process]["chance"]
    fixed = 1.0
    for p in chance.values():
        fixed *= 1 - float(p)
    parts = ", ".join(f"`{k}` ({float(p):.0%})" for k, p in chance.items())
    return {
        "setting": f"`{process}` over time",
        "values": f"{parts}; fixed {fixed:.0%}",
        "why": "each component on independently (`temporal`)",
    }


def _grid_rows(grid: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
    """Return each layer's factors and then its sampling distributions.

    A factor or distribution whose layer is not one of `LAYERS` fails, so
    a new one is placed.
    """
    rows: dict[str, list[dict[str, str]]] = {k: [] for k in LAYERS}
    shares = factor_shares(grid)
    for name, layer in grid["factor_layers"].items():
        if layer not in rows:
            raise KeyError(f"factor {name} has layer {layer}, not in LAYERS")
        rows[layer].append(
            {"setting": f"`{name}`", "values": _levels(shares[name]), "why": ""}
        )
    missing = set(shares) - set(grid["factor_layers"])
    if missing:
        raise KeyError(f"factors with no layer: {sorted(missing)}")
    for process, layer in TEMPORAL_LAYERS.items():
        if process in grid.get("temporal", {}):
            rows[layer].append(temporal_row(grid, process))
    for name, entry in grid["distributions"].items():
        if entry["layer"] not in rows:
            raise KeyError(f"{name} has layer {entry['layer']}, not in LAYERS")
        rows[entry["layer"]].append(
            {
                "setting": f"`{name}`",
                "values": distribution(entry),
                "why": entry.get("why", ""),
            }
        )
    return rows


def release_rows(release: dict[str, Any]) -> list[dict[str, str]]:
    """Return the release layer's rows: what each part draws, per block."""
    out = []
    if start := release.get("start"):
        out.append(
            {
                "setting": "`start`",
                "values": f"{start['share']:.0%} of blocks; at "
                f"{distribution(start['age_share'])} of the time from the "
                "first report to the cut-off",
                "why": RELEASE_WHY["start"],
            }
        )
    if no_lags := release.get("no_lags"):
        out.append(
            {
                "setting": "`no_lags`",
                "values": f"{no_lags['share']:.0%} of blocks",
                "why": RELEASE_WHY["no_lags"],
            }
        )
    if jitter := release.get("lag_jitter"):
        out.append(
            {
                "setting": "`lag_jitter`",
                "values": f"{jitter['share']:.0%} of blocks; lag count times "
                f"Normal(1, {_number(jitter['sd'])}), rounded",
                "why": RELEASE_WHY["lag_jitter"],
            }
        )
    if patterns := release.get("lag_patterns"):
        out.append(
            {
                "setting": "`lag_patterns`",
                "values": f"{patterns['share']:.0%} of blocks, and "
                f"{patterns['oversize_share']:.0%} of other systems over the "
                "block limit, by a low memory option: "
                f"{_levels(patterns['mix'])}; `tail` keeps "
                f"{distribution(patterns['tail_share'])} of the lags",
                "why": RELEASE_WHY["lag_patterns"],
            }
        )
    for width, shares in (release.get("cadences") or {}).items():
        out.append(
            {
                "setting": f"`cadences` ({width})",
                "values": _levels(shares),
                "why": RELEASE_WHY["cadences"].replace("daily", width),
            }
        )
    return out


def grid_table(
    grid: dict[str, Any], release: dict[str, Any] | None
) -> pd.DataFrame:
    """Return the SI's grid table: a header row per layer, then its rows.

    The release layer (`release`, the paper's run's file, or None for a
    run with none) is the last group. A header row has its name in
    `header` and empty cells; a setting's row has an empty `header`.
    """
    groups = [(LAYER_NAMES[k], v) for k, v in _grid_rows(grid).items()]
    if release:
        groups.append((RELEASE_NAME, release_rows(release)))
    out = []
    for name, rows in groups:
        out.append({"header": name, "setting": "", "values": "", "why": ""})
        out += [{"header": ""} | r for r in rows]
    return pd.DataFrame(out)


def to_markdown(table: pd.DataFrame) -> str:
    """Return the grid table as Markdown, header rows in bold."""
    cols = list(TABLE_HEADERS)
    lines = [
        "| " + " | ".join(TABLE_HEADERS[c] for c in cols) + " |",
        "|" + "---|" * len(cols),
    ]
    for _, row in table.iterrows():
        if row["header"]:
            lines.append(f"| **{row['header']}** | | |")
            continue
        cells = [str(row[c]).replace("|", "\\|") for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def model_note(grid: dict[str, Any], grid_file: str) -> str:
    """Return the SI note on the simulator, from its grid config."""
    floors = grid["floors"]
    lines = [
        "#### The simulator",
        "",
        "We simulated each synthetic outbreak in five layers: strata and"
        " aggregation, infections, observation, reporting delays and the"
        " reporting system.",
        "Infections follow a renewal process with susceptible depletion in"
        " each stratum, mixing between places, imports, shifts in"
        " transmission and immune-escape variants.",
        "Expected reference events are the infections convolved with the"
        " incubation period and scaled by the ascertainment.",
        "The release triangle is drawn from one numpyro model built from"
        " PyRenew components @placeholder, sampled forward with the grid's"
        " values fixed, whose reporting step follows epinowcast's"
        " observation model @abbottepinowcast.",
        f"The simulator runs on the grid config `{grid_file}`.",
        "Each simulation draws every categorical setting independently from"
        " its levels' shares, and every continuous setting from its named"
        " sampling distribution, as the grid table lists.",
        "A parameter we did not set is drawn from its epinowcast prior.",
        f"Seed infections are at least {floors['seed']} and series at least"
        f" {floors['weeks']} weeks long.",
        "A draw that errors or reports no cases is drawn again, up to"
        f" {grid['tries']} times, then from a new design.",
    ]
    return "\n".join(lines) + "\n"


def _seeds(seeds: list[int]) -> str:
    """Return seeds as `seed 7001` or `seeds 8016 to 8025`."""
    if len(seeds) == 1:
        return f"seed {seeds[0]}"
    return f"seeds {seeds[0]} to {seeds[-1]}"


def _ordinal(n: int) -> str:
    """Return `n` as an ordinal, such as 6th."""
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    if 10 <= n % 100 <= 20:
        suffix = "th"
    return f"{n}{suffix}"


def heldout_note(config: dict) -> str:
    """Return the SI note on the held-out set, from its config.

    `config` is the workflow config's `synthetic` block with the run's
    `heldout_seeds` and `development_seeds`.
    """
    seeds = config["heldout_seeds"]
    n = config["simulations_per_seed"]
    dev = config["development_seeds"]
    lines = [
        "#### The held-out synthetic set",
        "",
        f"The held-out set is simulated from the grid config"
        f" `{config['grid_file']}` with {_seeds(seeds)}, {n} simulations"
        " each.",
        f"We evaluate draw {DRAW} of each simulation, so the"
        " outbreaks are independent.",
        "The fine-tune never trains on these seeds.",
        "The workflow config records the seeds.",
        "The synthetic runner runs the models on the set.",
        "",
        "The held-out set was reserved for the final evaluation.",
        "No model was scored on it during development.",
        f"We checked the pipeline on the validation round {_seeds(dev)}, whose"
        " forecasts are not results.",
        "",
        "##### Protocol",
        "",
        "Each outbreak is released weekly, on one weekday from Wednesday to"
        " Saturday drawn from its id, and a release's cut-off is its origin.",
        f"Each outbreak has {ORIGINS} origins, spread evenly from its"
        f" {_ordinal(MIN_RELEASES)} release to the last release at least its"
        f" longest delay plus {HORIZON_WEEKS} weeks before its last report.",
        f"Each forecast covers weeks {HORIZONS[0]} to {HORIZONS[-1]} from"
        " the week of the cut-off, as weekly totals by onset week for the"
        " country and each stratum.",
        "Scores use rolling truth, the count reported D days after the end"
        " of a target week, with D the outbreak's own 98% reporting delay in"
        " whole days, and are relative to `randomwalknowcast`.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Write the grid tables and the SI notes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--grid", type=Path, required=True, help="The grid config file."
    )
    parser.add_argument(
        "--grid-name", required=True, help="The grid file's repository path."
    )
    parser.add_argument(
        "--config", required=True, help="The `synthetic` block as JSON."
    )
    parser.add_argument(
        "--release-layer",
        type=Path,
        default=None,
        help="The paper's run's release layer file, if it has one.",
    )
    parser.add_argument("--si-dir", type=Path, required=True)
    args = parser.parse_args()
    grid = read_grid(args.grid)
    release = read_grid(args.release_layer) if args.release_layer else None
    args.si_dir.mkdir(parents=True, exist_ok=True)
    (args.si_dir / "grid.md").write_text(to_markdown(grid_table(grid, release)))
    (args.si_dir / "epinowcast-model.md").write_text(
        model_note(grid, args.grid_name)
    )
    config = json.loads(args.config)
    (args.si_dir / "heldout-set.md").write_text(heldout_note(config))


if __name__ == "__main__":
    main()
