"""Each study's run notes: where its data came from.

The `data` step writes `<study>-meta.json` beside the study's data, with
`source` either `real` or `dummy` (`paperpipe.studies.missing`),
whether the Ebola hub's forecasts join (`with_hub`,
`paperpipe.studies.hub_scorable`), and a note on what is provisional.
Later steps read it, so figures and the paper mark dummy and provisional
results as such.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

__all__ = ["DUMMY_LABEL", "baseline_of", "read_meta", "write_meta"]

DUMMY_LABEL: Final = "Illustrative, dummy data"
"""Title of every figure, and part of every caption, from dummy data."""


def write_meta(
    path: Path,
    study: str,
    source: str,
    note: str = "",
    with_hub: bool | None = None,
) -> None:
    """Write a study's run notes.

    `note` says what is provisional, and `with_hub`, where given, whether
    the hub's forecasts join the study's.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {"study": study, "source": source, "note": note}
    if with_hub is not None:
        meta["with_hub"] = with_hub
    path.write_text(json.dumps(meta, indent=2) + "\n")


def read_meta(path: Path) -> dict[str, Any]:
    """Read a study's run notes."""
    return json.loads(Path(path).read_text())


def baseline_of(meta: dict[str, Any]) -> str:
    """Return the model a study's scores are relative to."""
    from paperfigs.scores import STUDY_BASELINES

    return meta.get("baseline") or STUDY_BASELINES[meta["study"]]
