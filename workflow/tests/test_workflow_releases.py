"""Checkpoint labels from the staged checkpoints and the run releases."""

import datetime as dt
import json
import os
from pathlib import Path

from flowlib import releases

MAIN = "checkpoint-finetuned"
FROM = "2026-11-28T00:00:00Z"

LISTING = [
    {
        "tagName": MAIN,
        "publishedAt": "2026-11-29T12:00:00Z",
        "label": "slots-aaa",
    },
    {
        "tagName": "checkpoint-finetuned-dev",
        "publishedAt": "2026-11-30T00:00:00Z",
    },
    {"tagName": "chronos-slots-old", "publishedAt": "2026-11-29T00:00:00Z"},
    {"tagName": "sims-r90", "publishedAt": "2026-11-29T11:00:00Z"},
    {
        "staged": "checkpoint-slots-bbb",
        "publishedAt": "2026-11-29T15:00:00Z",
        "label": "slots-bbb",
    },
    {
        "staged": "checkpoint-ccc",
        "publishedAt": "2026-11-29T10:00:00Z",
        "label": "ccc",
    },
    {
        "staged": "checkpoint-old",
        "publishedAt": "2026-11-20T10:00:00Z",
        "label": "old",
    },
]


def test_staged_and_main_run_checkpoints_oldest_first():
    got = releases.labels(LISTING, FROM)
    assert got == ["ccc", "slots-aaa", "slots-bbb"]


def test_earlier_checkpoints_are_left_out():
    assert releases.labels(LISTING, "2026-11-01T00:00:00Z")[0] == "old"


def test_a_checkpoint_staged_and_released_is_listed_once():
    both = {
        "staged": "checkpoint-slots-aaa",
        "publishedAt": "2026-11-29T09:00:00Z",
        "label": "slots-aaa",
    }
    got = releases.labels([*LISTING, both], FROM)
    assert got == ["slots-aaa", "ccc", "slots-bbb"]


def test_a_batch_is_released_once_both_its_files_are():
    names = [
        "counts-30900.csv.gz",
        "settings-30900.csv",
        "counts-30901.csv.gz",
        "settings-30902.csv",
        "qc.csv",
    ]
    assert releases.released_seeds(names) == {30900}


def test_the_newest_checkpoint_has_the_highest_priority_within_its_band():
    order = ["slots-ccc", "aaa", "slots-bbb"]
    got = [releases.priority(order, label, 10) for label in order]
    assert got == sorted(got)
    assert all(10 < p < 11 for p in got)
    # Labels outside the order (the reference) sit at the band's base.
    assert releases.priority(order, "reference", 10) == 10


def test_the_shipped_config_scores_only_current_checkpoints():
    import yaml

    config = yaml.safe_load(
        (Path(__file__).parents[2] / "workflow" / "config.yaml").read_text()
    )["score"]
    assert config["labels"] is None
    earlier = {
        "staged": "checkpoint-slots-deadbeef0002",
        "publishedAt": "2026-11-19T14:12:48Z",
        "label": "slots-deadbeef0002",
    }
    assert releases.labels([earlier], config["published_from"]) == []


def _stage(root, name, settings, at):
    where = root / name
    where.mkdir(parents=True)
    (where / "settings.json").write_text(json.dumps(settings))
    os.utime(where / "settings.json", (at, at))


def test_staged_checkpoints_are_listed_by_their_spec(tmp_path):
    at = dt.datetime(2026, 12, 1, 12, tzinfo=dt.UTC).timestamp()
    _stage(
        tmp_path,
        "checkpoint-slots-aaa",
        {"hash": "aaa", "series_bias": True},
        at,
    )
    _stage(tmp_path, "checkpoint-bbb", {"hash": "bbb"}, at)
    # A real-data checkpoint has trained on the German development half.
    _stage(tmp_path, "checkpoint-ccc", {"hash": "ccc", "data": "real"}, at)
    # Not a checkpoint staged by its spec.
    _stage(tmp_path, "checkpoint-finetuned", {"hash": "ddd"}, at)
    _stage(tmp_path, "sims-r9", {"hash": "fff"}, at)
    (tmp_path / "checkpoint-eee").mkdir()
    assert releases.staged(tmp_path) == [
        {
            "staged": "checkpoint-bbb",
            "publishedAt": "2026-12-01T12:00:00Z",
            "label": "bbb",
        },
        {
            "staged": "checkpoint-slots-aaa",
            "publishedAt": "2026-12-01T12:00:00Z",
            "label": "slots-aaa",
        },
    ]
    assert releases.staged(tmp_path / "none") == []


class _Opener:
    """Answers each URL from `answers`, else 404, recording the requests."""

    def __init__(self, answers):
        self.answers = answers
        self.urls = []

    def __call__(self, request, timeout):  # noqa: ARG002
        import io
        import urllib.error

        self.urls.append(request.full_url)
        if request.full_url not in self.answers:
            raise urllib.error.HTTPError(request.full_url, 404, "", {}, None)
        return io.BytesIO(json.dumps(self.answers[request.full_url]).encode())


API = "https://api.github.com/repos/o/r"
DOWNLOAD = "https://github.com/o/r/releases/download"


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
            "tag_name": f"sims-r{i}",
            "published_at": f"2026-11-{i % 28 + 1:02d}T00:00:00Z",
        }
        for i in range(100)
    ]
    last = [{"tag_name": "sims-r100", "published_at": None}]
    opener = _Opener(
        {
            f"{API}/releases?per_page=100&page=1": page,
            f"{API}/releases?per_page=100&page=2": last,
        }
    )
    got = releases.listing("o/r", opener=opener, main=MAIN)
    assert len(got) == 101
    assert got[0] == {
        "tagName": "sims-r0",
        "publishedAt": "2026-11-01T00:00:00Z",
    }
    # A draft has no publication time, as gh lists it.
    assert got[-1] == {"tagName": "sims-r100", "publishedAt": ""}
    assert len(opener.urls) == 2


def test_the_main_run_s_release_is_labelled_by_the_settings_it_holds():
    page = [
        {"tag_name": MAIN, "published_at": "2026-12-04T16:07:38Z"},
        {
            "tag_name": "checkpoint-nobiases",
            "published_at": "2026-12-04T10:00:00Z",
        },
        {
            "tag_name": "checkpoint-finetuned-dev",
            "published_at": "2026-11-30T18:18:32Z",
        },
        {
            "tag_name": "chronos-slots-c44bbe122e6c",
            "published_at": "2026-11-24T17:36:39Z",
        },
    ]
    opener = _Opener(
        {
            f"{API}/releases?per_page=100&page=1": page,
            f"{DOWNLOAD}/{MAIN}/settings.json": {
                "hash": "abc123",
                "series_bias": True,
            },
        }
    )
    got = releases.listing("o/r", opener=opener, main=MAIN)
    assert got[0] == {
        "tagName": MAIN,
        "publishedAt": "2026-12-04T16:07:38Z",
        "label": "slots-abc123",
    }
    assert all("label" not in r for r in got[1:])
    # One read of the list and one of the main run's settings.
    assert len(opener.urls) == 2


def test_a_main_run_not_released_has_no_label():
    page = [{"tag_name": "sims-r1", "published_at": "2026-12-04T16:07:38Z"}]
    opener = _Opener({f"{API}/releases?per_page=100&page=1": page})
    got = releases.listing("o/r", opener=opener, main=MAIN)
    assert got == [
        {"tagName": "sims-r1", "publishedAt": "2026-12-04T16:07:38Z"}
    ]


def test_the_main_release_is_the_one_latest_loads():
    from nowcastfoundation.forecaster import latest_release

    assert releases.main_release() == latest_release()


def test_a_label_is_the_spec_the_forecaster_loads():
    from nowcastfoundation.forecaster import checkpoint_spec

    for settings in ({"hash": "a", "series_bias": True}, {"hash": "b"}):
        assert releases.spec(settings) == checkpoint_spec(settings)


def test_no_rule_lists_releases_with_gh():
    rules = Path(__file__).parents[1] / "rules" / "score.smk"
    assert "gh release" not in rules.read_text()


def test_no_legacy_release_names_are_read():
    text = (Path(releases.__file__)).read_text()
    assert "chronos-" not in text


def _cfg(**over):
    return {"labels": None, "published_from": FROM} | over


def test_configured_labels_win_over_the_listing(tmp_path):
    cfg = _cfg(labels=["x"])
    assert releases.chosen(tmp_path / "none.json", cfg) == ["x"]
    assert releases.oldest_first(tmp_path / "none.json", cfg) == ["x"]


def test_listed_checkpoints_are_chosen_less_skipped(tmp_path):
    listing = tmp_path / "releases.json"
    listing.write_text(json.dumps(LISTING))
    got = releases.chosen(listing, _cfg(skip=["slots-bbb"]))
    assert got == ["ccc", "slots-aaa"]
    assert releases.oldest_first(listing, _cfg()) == [
        "ccc",
        "slots-aaa",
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
    assert releases.listing("o/r", opener=opener, main=MAIN) == []
    assert waits == [2]
    assert len(calls) == 2
