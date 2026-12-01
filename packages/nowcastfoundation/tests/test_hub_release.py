"""Each hub round's foundation submission loads a release of its own.

`foundation-hub-submission-<reference date>` holds the checkpoint a round
submits with, by default the main run's newest saved one
(`nowcastfoundation.hub_release`). The submission resolves a round's
checkpoint from it and fails when it is missing, never taking another
checkpoint. A past round's record still resolves by the release it names.
No test reaches GitHub: releases are folders under a file URL, and `gh`
is a stand-in.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from nowcastfoundation import forecaster as fc
from nowcastfoundation import hub_release as hr
from nowcastutils import endpoints

ADAPTER = {"adapter_config.json": b"{}", "adapter_model.safetensors": b"w"}
ROUND = "2026-12-05"
TAG = "foundation-hub-submission-2026-12-05"


def _segment(train: Path, n: int, key: str, bias: bool = True) -> Path:
    """Write saved checkpoint n of a run, as its trainer leaves it."""
    where = train / f"n{n}"
    (where / "finetuned-ckpt").mkdir(parents=True)
    for name, data in ADAPTER.items():
        (where / "finetuned-ckpt" / name).write_bytes(data + key.encode())
    settings = {"hash": key, "n_outbreaks": n}
    if bias:
        settings["series_bias"] = {"lr": 1}
    (where / "settings.json").write_text(json.dumps(settings))
    return where


@pytest.fixture
def train(tmp_path: Path) -> Path:
    """A run's training folder with three checkpoints, n3200 the newest
    saved; n4800 is still training (no settings yet)."""
    train = tmp_path / "runs" / "finetuned" / "train"
    _segment(train, 800, "aaa")
    _segment(train, 1600, "bbb")
    _segment(train, 3200, "ccc")
    (train / "n4800" / "finetuned-ckpt").mkdir(parents=True)
    return train


@pytest.fixture
def releases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "releases"
    root.mkdir()
    monkeypatch.setattr(fc, "FINETUNED_URL", root.as_uri())
    monkeypatch.setattr(fc, "FINETUNED_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(fc, "RETRY_SECONDS", (0, 0, 0))
    monkeypatch.delenv(fc.FINETUNED_ENV, raising=False)
    fc.resolve_checkpoint.cache_clear()
    yield root
    fc.resolve_checkpoint.cache_clear()


def _publish(fake, train: Path, root: Path, **kwargs) -> str:
    """Release the newest checkpoint, then lay its assets out at `root`."""
    tag = hr.release_round(
        ROUND, hr.choose(train), "finetuned", commit="c0ffee", run=fake,
        **kwargs,
    )  # fmt: skip
    folder = root / tag
    folder.mkdir(exist_ok=True)
    for name, text in fake.releases[tag].items():
        (folder / name).write_text(text)
    return tag


# Naming and choosing --------------------------------------------------


def test_a_round_s_release_is_named_by_its_reference_date() -> None:
    assert fc.hub_release_tag(ROUND) == TAG
    assert "chronos" not in fc.hub_release_tag(ROUND)


@pytest.mark.parametrize("bad", ["2026-12-04", "5 December", "2026-13-05"])
def test_a_round_is_a_hub_reference_date(bad: str) -> None:
    # Reference dates are Saturdays; a typo never names a release.
    with pytest.raises(ValueError, match="reference date"):
        fc.hub_release_tag(bad)


def test_the_default_is_the_run_s_newest_saved_checkpoint(train: Path) -> None:
    assert hr.choose(train) == train / "n3200"


@pytest.mark.parametrize(
    ("given", "n"), [("n1600", 1600), ("bbb", 1600), ("slots-aaa", 800)]
)
def test_a_checkpoint_is_chosen_by_n_or_hash(
    train: Path, given: str, n: int
) -> None:
    assert hr.choose(train, given) == train / f"n{n}"


@pytest.mark.parametrize("given", ["n4800", "n9999", "zzz"])
def test_an_unsaved_or_unknown_checkpoint_is_refused(
    train: Path, given: str
) -> None:
    with pytest.raises(LookupError, match=given):
        hr.choose(train, given)


def test_a_run_with_no_saved_checkpoint_is_refused(tmp_path: Path) -> None:
    with pytest.raises(LookupError, match="no saved checkpoint"):
        hr.choose(tmp_path / "empty" / "train")


# Releasing -------------------------------------------------------------


def test_the_release_holds_the_adapter_settings_and_manifest(
    train: Path, fake_releases
) -> None:
    fake = fake_releases()
    tag = hr.release_round(
        ROUND, train / "n3200", "finetuned", commit="c0ffee", run=fake
    )
    assert tag == TAG
    assets = fake.releases[TAG]
    assert set(assets) == {
        "adapter_config.json",
        "adapter_model.safetensors",
        "settings.json",
        hr.MANIFEST,
        fc.SUMS_FILE,
    }
    manifest = json.loads(assets[hr.MANIFEST])
    sha = hashlib.sha256(b"wccc").hexdigest()
    assert manifest == {
        "round": ROUND,
        "tag": TAG,
        "run": "finetuned",
        "n": 3200,
        "spec": "slots-ccc",
        "settings_hash": "ccc",
        "adapter_sha256": sha,
        "commit": "c0ffee",
    }
    assert f"{sha}  adapter_model.safetensors" in assets[fc.SUMS_FILE]
    # Nothing is written into the run's own folder.
    assert sorted(p.name for p in (train / "n3200").iterdir()) == [
        "finetuned-ckpt",
        "settings.json",
    ]
    create = next(c for c in fake.calls if c[2] == "create")
    title = create[create.index("--title") + 1]
    assert title == (
        "Fine-tuned foundation model for the 2026-12-05 round (main run, n3200)"
    )


def test_another_run_is_named_in_the_title(train: Path, fake_releases) -> None:
    fake = fake_releases()
    hr.release_round(
        ROUND, train / "n800", "ablate", commit="c", main=False, run=fake
    )
    create = next(c for c in fake.calls if c[2] == "create")
    assert "(ablate run, n800)" in create[create.index("--title") + 1]


def test_an_existing_round_release_is_never_overwritten(
    train: Path, fake_releases
) -> None:
    fake = fake_releases({TAG: {"manifest.json": "{}"}})
    with pytest.raises(endpoints.ReleaseExistsError, match="--replace"):
        hr.release_round(
            ROUND, train / "n3200", "finetuned", commit="c", run=fake
        )
    with pytest.raises(endpoints.ReleaseExistsError):
        hr.release_round(
            ROUND, train / "n3200", "finetuned", commit="c", run=fake,
            dry_run=True,
        )  # fmt: skip
    assert fake.releases[TAG] == {"manifest.json": "{}"}
    assert all(c[2] == "view" for c in fake.calls)


def test_replace_overwrites_a_round_s_release(
    train: Path, fake_releases
) -> None:
    fake = fake_releases({TAG: {"manifest.json": "{}", "old.txt": "x"}})
    hr.release_round(
        ROUND, train / "n3200", "finetuned", commit="c", run=fake,
        replace=True,
    )  # fmt: skip
    assert json.loads(fake.releases[TAG][hr.MANIFEST])["n"] == 3200
    assert "old.txt" not in fake.releases[TAG]


def test_a_dry_run_uploads_nothing(train: Path, fake_releases) -> None:
    fake = fake_releases()
    hr.release_round(
        ROUND, train / "n3200", "finetuned", commit="c", run=fake,
        dry_run=True,
    )  # fmt: skip
    assert fake.releases == {}
    assert all(c[2] == "view" for c in fake.calls)


# Resolving -------------------------------------------------------------


def test_a_round_resolves_to_its_own_release(
    train: Path, releases: Path, fake_releases
) -> None:
    _publish(fake_releases(), train, releases)
    checkpoint = fc.round_checkpoint(ROUND)
    assert checkpoint.hash == "slots-ccc"
    assert checkpoint.tag == TAG
    sums = dict(checkpoint.sha256)
    assert sums["adapter_model.safetensors"] == (
        hashlib.sha256(b"wccc").hexdigest()
    )
    # The models load it when a run pins the round's release.
    assert fc.resolve_checkpoint(TAG) == checkpoint


def test_a_pinned_round_release_is_what_the_models_load(
    train: Path,
    releases: Path,
    fake_releases,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _publish(fake_releases(), train, releases)
    conf = tmp_path / "finetune.toml"
    conf.write_text('source = "github"\nhash = "latest"\n')
    monkeypatch.setenv(fc.FINETUNED_ENV, TAG)
    checkpoint = fc.finetuned_checkpoint(conf)
    assert checkpoint.tag == TAG
    adapter = fc.finetuned_adapter(checkpoint)
    assert (adapter / "adapter_model.safetensors").read_bytes() == b"wccc"


def test_a_round_with_no_release_fails_clearly(
    releases: Path, write_release, point_main
) -> None:
    # An older checkpoint is released and named the main run's newest,
    # and is still never taken for the round.
    write_release(releases, "old", ADAPTER, "old")
    point_main(releases, "old")
    with pytest.raises(LookupError) as err:
        fc.round_checkpoint(ROUND)
    message = str(err.value)
    assert TAG in message
    assert "release-hub-checkpoint" in message


def test_a_round_release_is_not_read_from_a_staged_copy(
    train: Path, releases: Path, fake_releases
) -> None:
    # A staged copy of the same checkpoint would record its own release,
    # not the round's.
    _publish(fake_releases(), train, releases)
    where = train / "n3200"
    endpoints.stage(
        fc.release_tag("slots-ccc"),
        [where / "settings.json", *(where / "finetuned-ckpt").iterdir()],
    )
    assert fc.round_checkpoint(ROUND).tag == TAG


@pytest.mark.parametrize(
    ("tag", "prefix", "spec"),
    [
        ("chronos-ft-old", "chronos-ft", "old"),
        ("chronos-slots-old", "chronos-slots", "slots-old"),
    ],
)
def test_a_past_round_s_record_resolves_by_its_old_release(
    releases: Path, write_release, tag: str, prefix: str, spec: str
) -> None:
    write_release(releases, "old", ADAPTER, "old", prefix)
    checkpoint = fc.recorded_checkpoint(tag)
    assert checkpoint.hash == spec
    assert checkpoint.tag == tag


def test_a_past_round_s_record_resolves_by_its_run_release(
    releases: Path, write_release
) -> None:
    write_release(releases, "finetuned", ADAPTER, "old", "checkpoint")
    checkpoint = fc.recorded_checkpoint("checkpoint-finetuned")
    assert checkpoint.hash == "old"
    assert checkpoint.tag == "checkpoint-finetuned"


def test_a_round_s_record_resolves_by_its_round_release(
    train: Path, releases: Path, fake_releases
) -> None:
    _publish(fake_releases(), train, releases)
    assert fc.recorded_checkpoint(TAG).tag == TAG


@pytest.mark.usefixtures("releases")
def test_an_unknown_recorded_release_is_refused() -> None:
    with pytest.raises(ValueError, match="not a checkpoint release"):
        fc.recorded_checkpoint("round-2026-12-05")
