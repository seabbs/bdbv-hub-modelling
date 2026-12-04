"""The hub's data is read with no login and no GitHub API call.

GitHub's API allows 60 reads an hour without a token, shared by everyone
behind a cluster's login node; it ran out there. The data commit comes
from a clone of the hub's commits and trees (git over HTTPS), and the
data from its raw files (`nowcastbdbv.data.tidy.fetch_hub_data`).
"""

import re
import subprocess
from pathlib import Path

from flowlib import doctor, hubdata

ROOT = Path(__file__).parents[2]


def _git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env={
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t",
            "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
            "HOME": str(repo),
        },
    ).stdout.strip()


def _commit(repo, path, text):
    dest = repo / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", path)
    return _git(repo, "rev-parse", "HEAD")


def test_the_head_is_the_last_commit_of_the_target_data(tmp_path):
    repo = tmp_path / "hub"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    data = _commit(repo, hubdata.TARGET, "a\n")
    _commit(repo, "README.md", "x\n")
    mirror = tmp_path / "hub.git"
    assert hubdata.head(mirror, url=f"file://{repo}") == data
    # A later fetch takes the new commits.
    newer = _commit(repo, hubdata.TARGET, "b\n")
    assert hubdata.head(mirror, url=f"file://{repo}") == newer


def test_no_hub_rule_reads_the_api_or_needs_a_token():
    text = (ROOT / "workflow" / "rules" / "report.smk").read_text()
    for rule in ("hub_head", "hub_data"):
        body = re.search(rf"rule {rule}:\n(.*?)\n\n\n", text, re.S)[1]
        assert "gh " not in body, rule
        assert "TOKEN" not in body, rule
    assert "hubdata.py head" in text
    assert not hasattr(hubdata, "HEAD_URL")


def test_the_doctor_checks_github_answers_over_git(tmp_path):
    cfg = {"ROOT": str(tmp_path)}
    got = doctor.check_hub_data(cfg, reach=lambda: None)
    assert got.status == doctor.OK
    assert "API" in got.detail
    got = doctor.check_hub_data(cfg, reach=lambda: "timed out")
    assert got.status == doctor.FAIL
    assert "timed out" in got.detail
    data = tmp_path / "hub" / "data"
    data.mkdir(parents=True)
    (data / "target.csv").write_text("x\n")
    assert doctor.check_hub_data(cfg, reach=lambda: "x").status == doctor.OK
