"""Each stored paper set is staged locally by its own target.

Each stored paper set is staged under the local root (target
`paper_inputs`), never uploaded. Releasing them is a `task
workflow:release-*` command, outside the workflow.
"""

import re

import pytest
from test_workflow_dryrun import dry_run

pytest.importorskip("snakemake")


def _edges(tmp_path, target, config=None):
    """Return a dry run's rule-to-rule edges, by rule name."""
    out = dry_run(tmp_path, target, config=config, extra=["--rulegraph"])
    assert out.returncode == 0, out.stderr + out.stdout
    names = dict(re.findall(r'^\s*(\d+)\[label = "(\w+)"', out.stdout, re.M))
    pairs = re.findall(r"^\s*(\d+) -> (\d+)", out.stdout, re.M)
    return names, {(names[a], names[b]) for a, b in pairs}


def test_paper_inputs_stages_each_set_and_uploads_none(tmp_path):
    names, edges = _edges(tmp_path, "paper_inputs")
    staged = {n.removeprefix("stage_paper_") for n in names.values()
              if n.startswith("stage_paper_")}  # fmt: skip
    assert staged
    for name in staged:
        assert (f"stage_paper_{name}", "paper_inputs") in edges
    assert not any("release" in n or "promote" in n for n in names.values())
