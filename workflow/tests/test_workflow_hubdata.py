"""The hub's data is read over plain HTTPS where the workflow starts."""

import io
import json
import re
from pathlib import Path

from flowlib import hubdata

ROOT = Path(__file__).parents[2]


class _Opener:
    """Answers each URL from `answers`, recording the requests."""

    def __init__(self, answers):
        self.answers = answers
        self.requests = []

    def __call__(self, request, timeout):  # noqa: ARG002
        self.requests.append(request)
        return io.BytesIO(json.dumps(self.answers[request.full_url]).encode())


def test_the_head_is_the_last_commit_of_the_target_data():
    opener = _Opener({hubdata.HEAD_URL: [{"sha": "abc123"}]})
    assert hubdata.head(opener=opener) == "abc123"
    assert "Authorization" not in opener.requests[0].headers


def test_a_token_is_sent_when_there_is_one():
    opener = _Opener({hubdata.HEAD_URL: [{"sha": "abc123"}]})
    hubdata.head(token="t0k", opener=opener)
    assert opener.requests[0].headers["Authorization"] == "Bearer t0k"


def test_the_reads_left_this_hour_come_from_the_rate_limit():
    opener = _Opener(
        {hubdata.RATE_URL: {"resources": {"core": {"remaining": 42}}}}
    )
    assert hubdata.reads_left(opener=opener) == 42


def test_no_rule_needs_gh_for_the_hub_data():
    # Neither a login nor gh on the cluster: the head and the data come
    # over plain HTTPS. A token, from GITHUB_TOKEN or a logged-in gh where
    # there is one, only raises GitHub's limit; none is needed.
    text = (ROOT / "workflow" / "rules" / "report.smk").read_text()
    for rule in ("hub_head", "hub_data"):
        body = re.search(rf"rule {rule}:\n(.*?)\n\n\n", text, re.S)[1]
        assert "gh api" not in body, rule
        assert "gh auth token 2>/dev/null" in body, rule
        assert "hubdata.py head" in body or rule == "hub_data", rule
