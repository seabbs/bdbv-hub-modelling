"""Each key endpoint is staged locally by its own target, never uploaded.

The main run's checkpoint is named in the local `chronos-main` record
(target `publish`), after its checkpoint is staged; each stored paper set
is staged under the local root (target `paper_inputs`). Releasing them
is a `task workflow:release-*` command, outside the workflow.
"""

import re

import pytest
from test_workflow_dryrun import FT, _checkpoint, dry, dry_run

pytest.importorskip("snakemake")


def _edges(tmp_path, target, config=None):
    """Return a dry run's rule-to-rule edges, by rule name."""
    out = dry_run(tmp_path, target, config=config, extra=["--rulegraph"])
    assert out.returncode == 0, out.stderr + out.stdout
    names = dict(re.findall(r'^\s*(\d+)\[label = "(\w+)"', out.stdout, re.M))
    pairs = re.findall(r"^\s*(\d+) -> (\d+)", out.stdout, re.M)
    return names, {(names[a], names[b]) for a, b in pairs}


def test_publish_promotes_the_main_run_s_checkpoint(tmp_path):
    _checkpoint(tmp_path, 250)
    jobs = dry(tmp_path, "publish", config={**FT, "live_run": "finetuned"})
    assert jobs["promote_main"] == 1
    _, edges = _edges(tmp_path, "publish", {**FT, "live_run": "finetuned"})
    assert ("publish_checkpoint", "promote_main") in edges


def test_an_ablation_run_never_promotes(tmp_path):
    _checkpoint(tmp_path, 250)
    jobs = dry(tmp_path, "publish", config={**FT, "live_run": "other"})
    assert "promote_main" not in jobs


def test_paper_inputs_stages_each_set_and_uploads_none(tmp_path):
    names, edges = _edges(tmp_path, "paper_inputs")
    staged = {n.removeprefix("stage_paper_") for n in names.values()
              if n.startswith("stage_paper_")}  # fmt: skip
    assert staged
    for name in staged:
        assert (f"stage_paper_{name}", "paper_inputs") in edges
    assert not any("release" in n or "promote" in n for n in names.values())
