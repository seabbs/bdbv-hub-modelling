"""No workflow target uploads anything: every step writes local output.

The opt-in rules `land`, `publish_hf` and `auto_release` (`RULES`, the
last only with AUTO_RELEASE set) are the exceptions, which no target here
asks for (workflow/README.md, "Endpoint releases").

Uploading is a `task workflow:release-*` command
(workflow/scripts/release_endpoint.py, `paperpipe.stored release`) or
`task workflow:publish-zenodo` (workflow/scripts/publish_zenodo.py), never
a job. Each target's dry run, with its shell commands printed, holds no
`gh release` write, no `git push` and no rule that would make one, with
a checkpoint saved and a machine that publishes as it trains.
"""

import re

import pytest
from test_workflow_dryrun import FT, _checkpoint, _hub, dry_run

pytest.importorskip("snakemake")

UPLOADS = re.compile(
    r"gh release (create|upload|edit|delete)|git push|upload_folder"
    r"|publish_zenodo|release_hf_data"
)
"""A command that writes to GitHub, the Hugging Face Hub or Zenodo."""

RULES = {
    "land",
    "publish_hf",
    "release_batch",
    "release_held_out",
    "auto_release",
}
"""Rules that upload, or did, by name."""


@pytest.mark.parametrize(
    "target",
    ["all", "finetune", "publish", "score", "paper_inputs", "development"],
)
def test_a_target_uploads_nothing(tmp_path, target):
    _hub(tmp_path)
    _checkpoint(tmp_path, 250)
    seg = tmp_path / "runs" / "finetuned" / "train" / "n250"
    (seg / "settings.json").write_text('{"hash": "abcdef"}')
    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\nPUBLISH=1\n"
        "TARGETS=simulate finetune score\n"
    )
    config = {**FT, "live_run": "finetuned"}
    out = dry_run(tmp_path, target, config=config, quiet=False, extra=["-p"])
    assert out.returncode == 0, out.stderr + out.stdout
    assert not UPLOADS.search(out.stdout)
    ran = set(re.findall(r"^rule (\w+):", out.stdout, re.M))
    assert not ran & RULES
    assert not {r for r in ran if r.startswith(("promote_paper", "release_"))}
