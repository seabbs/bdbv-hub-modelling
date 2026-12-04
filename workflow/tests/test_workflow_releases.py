"""Checkpoint labels from the repository's releases."""

from pathlib import Path

from flowlib import releases

LISTING = [
    {"tagName": "chronos-ft-old", "publishedAt": "2026-11-10T00:00:00Z"},
    {"tagName": "chronos-ft-aaa", "publishedAt": "2026-11-16T12:00:00Z"},
    {"tagName": "chronos-slots-bbb", "publishedAt": "2026-11-16T15:00:00Z"},
    {"tagName": "chronos-slots-ccc", "publishedAt": "2026-11-16T10:00:00Z"},
    {"tagName": "sims-r90", "publishedAt": "2026-11-16T11:00:00Z"},
    {"tagName": "germany-ft-de", "publishedAt": "2026-11-16T11:00:00Z"},
]


def test_slots_checkpoints_first_then_oldest_first():
    got = releases.labels(LISTING, "2026-11-16T09:00:00Z")
    assert got == ["slots-ccc", "slots-bbb", "aaa"]


def test_earlier_releases_are_left_out():
    got = releases.labels(LISTING, "2026-11-01T00:00:00Z")
    assert got[-1] == "aaa"
    assert "old" in got


def test_a_batch_is_released_once_both_its_files_are():
    names = [
        "counts-30900.csv.gz",
        "settings-30900.csv",
        "counts-30901.csv.gz",
        "settings-30902.csv",
        "qc.csv",
    ]
    assert releases.released_seeds(names) == {30900}


def test_checkpoints_by_publication_time_across_kinds():
    got = releases.by_time(LISTING, "2026-11-16T09:00:00Z")
    assert got == ["slots-ccc", "aaa", "slots-bbb"]


def test_the_newest_checkpoint_has_the_highest_priority_within_its_band():
    order = ["slots-ccc", "aaa", "slots-bbb"]
    got = [releases.priority(order, label, 10) for label in order]
    assert got == sorted(got)
    assert all(10 < p < 11 for p in got)
    # Labels outside the order (the reference) sit at the band's base.
    assert releases.priority(order, "reference", 10) == 10


def test_only_r7_checkpoints_are_scored():
    # The shipped config scores only checkpoints released after
    # `published_from`.
    from pathlib import Path

    import yaml

    config = yaml.safe_load(
        (Path(__file__).parents[2] / "workflow" / "config.yaml").read_text()
    )["score"]
    assert config["labels"] is None
    last_r6 = {
        "tagName": "chronos-slots-deadbeef0002",
        "publishedAt": "2026-11-19T14:12:48Z",
    }
    assert releases.labels([*LISTING, last_r6], config["published_from"]) == []


class _Opener:
    """Answers each URL from `answers`, else 404, recording the requests."""

    def __init__(self, answers):
        self.answers = answers
        self.urls = []

    def __call__(self, request, timeout):  # noqa: ARG002
        import io
        import json
        import urllib.error

        self.urls.append(request.full_url)
        if request.full_url not in self.answers:
            raise urllib.error.HTTPError(request.full_url, 404, "", {}, None)
        return io.BytesIO(json.dumps(self.answers[request.full_url]).encode())


API = "https://api.github.com/repos/o/r"


def test_a_release_s_batches_and_none_before_it_is_made():
    # Over plain HTTPS, with no gh or login: the repository is public.
    assets = ["counts-9801.csv.gz", "settings-9801.csv", "counts-9802.csv.gz"]
    found = {"assets": [{"name": a} for a in assets]}
    opener = _Opener({f"{API}/releases/tags/sims-r98": found})
    assert releases.release_seeds("o/r", 98, opener=opener) == {9801}
    assert releases.release_seeds("o/r", 97, opener=opener) == set()


def test_the_release_list_comes_over_https_as_gh_listed_it():
    page = [
        {
            "tag_name": f"chronos-ft-{i:04d}",
            "published_at": f"2026-11-{i % 28 + 1:02d}T00:00:00Z",
        }
        for i in range(100)
    ]
    last = [{"tag_name": "sims-r1", "published_at": None}]
    opener = _Opener(
        {
            f"{API}/releases?per_page=100&page=1": page,
            f"{API}/releases?per_page=100&page=2": last,
        }
    )
    got = releases.listing("o/r", opener=opener)
    assert len(got) == 101
    assert got[0] == {
        "tagName": "chronos-ft-0000",
        "publishedAt": "2026-11-01T00:00:00Z",
    }
    # A draft has no publication time, as gh lists it.
    assert got[-1] == {"tagName": "sims-r1", "publishedAt": ""}
    assert len(opener.urls) == 2


def test_no_rule_lists_releases_with_gh():
    rules = Path(__file__).parents[1] / "rules" / "score.smk"
    assert "gh release" not in rules.read_text()


def _cfg(**over):
    return {"labels": None, "published_from": "2026-11-16T09:00:00Z"} | over


def test_configured_labels_win_over_the_listing(tmp_path):
    cfg = _cfg(labels=["x"])
    assert releases.chosen(tmp_path / "none.json", cfg) == ["x"]
    assert releases.oldest_first(tmp_path / "none.json", cfg) == ["x"]


def test_listed_checkpoints_are_chosen_less_skipped(tmp_path):
    import json

    listing = tmp_path / "releases.json"
    listing.write_text(json.dumps(LISTING))
    got = releases.chosen(listing, _cfg(skip=["slots-bbb"]))
    assert got == ["slots-ccc", "aaa"]
    assert releases.oldest_first(listing, _cfg()) == [
        "slots-ccc",
        "aaa",
        "slots-bbb",
    ]


def test_no_order_before_the_releases_are_listed(tmp_path):
    assert releases.oldest_first(tmp_path / "none.json", _cfg()) == []


def test_a_rate_limited_listing_waits_and_reads_again(monkeypatch):
    # The login node's address is shared: GitHub's limit may be spent.
    import io
    import urllib.error

    answers = _Opener({f"{API}/releases?per_page=100&page=1": []})
    calls = []

    def opener(request, timeout):
        calls.append(request.full_url)
        if len(calls) == 1:
            raise urllib.error.HTTPError(
                request.full_url,
                403,
                "rate limit exceeded",
                {"Retry-After": "2", "X-RateLimit-Remaining": "0"},
                io.BytesIO(b"API rate limit exceeded"),
            )
        return answers(request, timeout)

    waits = []
    monkeypatch.setattr(releases, "SLEEP", waits.append)
    assert releases.listing("o/r", opener=opener) == []
    assert waits == [2]
    assert len(calls) == 2
