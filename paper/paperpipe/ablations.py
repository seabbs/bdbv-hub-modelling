"""The ablation runs' forecasts, named as models of their own.

Each ablation run's reported checkpoint forecasts as the fine-tuned model
does, as `foundation` (or `foundation_complete`, for a run on complete
counts), from its own segment folder (`BDBV_CHRONOS_FT`). `relabel`
names those forecasts after the ablation (`ablation_model`), so they join
a study's forecasts beside the fine-tuned model's, and
`outputs.ablation_table` scores them relative to it.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from paperfigs.checkpoints import ABLATIONS, ablation_model
from paperpipe.outputs import ablation_table

__all__ = [
    "ABLATIONS",
    "ablation_model",
    "ablation_table",
    "main",
    "relabel",
]


def relabel(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """Return one ablation's forecasts under its own model name.

    Raises
    ------
    ValueError
        If `frame` holds more than one model.
    """
    models = frame["model"].unique()
    if len(models) > 1:
        raise ValueError(
            f"An ablation's forecasts hold one model, not {sorted(models)}."
        )
    return frame.assign(model=ablation_model(name))


def main(argv: Sequence[str] | None = None) -> None:
    """Relabel an ablation's forecast file.

    `python -m paperpipe.ablations NAME INPUT OUTPUT`.
    """
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("name", choices=ABLATIONS)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    frame = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    frame = relabel(frame, args.name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
