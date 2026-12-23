"""The demo's pins, the folder its Space holds, and its upload."""

import importlib.util
import re
import shutil
from pathlib import Path

import pytest
import yaml

from nowcastfoundation.checkpoints import PUBLISHED

ROOT = Path(__file__).parents[1]
DEMO = ROOT / "demo/huggingface"
spec = importlib.util.spec_from_file_location("release", DEMO / "release.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


@pytest.fixture
def demo(tmp_path):
    """A copy of the demo to change."""
    out = tmp_path / "demo"
    skip = shutil.ignore_patterns(".venv", "tests", "__pycache__")
    shutil.copytree(DEMO, out, ignore=skip)
    return out


def recording(tmp_path):
    """A folder as `video/record.py` writes it."""
    made = tmp_path / "recording"
    made.mkdir()
    for name in ("nowcast-demo.mp4", "nowcast-demo-still.png"):
        (made / name).write_bytes(b"media")
    return made


def test_the_demo_is_at_the_published_models():
    assert release.problems(DEMO) == []


@pytest.mark.parametrize(
    ("name", "old", "new", "said"),
    [
        ("README.md", PUBLISHED["tiny"].revision, "0" * 40, "README.md"),
        ("opening.csv", PUBLISHED["tiny"].revision, "0" * 40, "opening.csv"),
        ("requirements.txt", "packages/nowcastutils", "x", "requirements"),
    ],
)
def test_a_pin_that_differs_is_named(demo, name, old, new, said):
    path = demo / name
    path.write_text(path.read_text().replace(old, new))
    (problem,) = release.problems(demo)
    assert said in problem


def test_the_pins_are_set_from_the_published_models(demo, monkeypatch):
    monkeypatch.setattr(release, "published_at", lambda _: None)
    readme = demo / "README.md"
    want = readme.read_text()
    readme.write_text(want.replace(PUBLISHED["mini"].revision, "0" * 40))
    release.set_pins(demo, "a" * 40)
    assert readme.read_text() == want
    pins = re.findall(
        r"archive/(\w+)\.zip", (demo / "requirements.txt").read_text()
    )
    assert pins == ["a" * 40] * 3


def test_a_commit_without_these_models_is_refused(demo, monkeypatch):
    monkeypatch.setattr(release, "_git", lambda *_: "origin/main")
    before = (demo / "requirements.txt").read_text()
    with pytest.raises(SystemExit, match="does not publish"):
        release.set_pins(demo, "a" * 40)
    monkeypatch.setattr(release, "_git", lambda *_: "")
    with pytest.raises(SystemExit, match="not on GitHub"):
        release.set_pins(demo, "a" * 40)
    with pytest.raises(SystemExit, match="full commit"):
        release.set_pins(demo, "main")
    assert (demo / "requirements.txt").read_text() == before


def test_the_folder_holds_what_the_space_needs_and_no_more(tmp_path):
    out = release.build(DEMO, tmp_path / "space", recording(tmp_path))
    made = {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()}
    assert made == {
        *release.FILES,
        *(f"examples/{p.name}" for p in (DEMO / "examples").glob("*.csv")),
        "media/nowcast-demo.mp4",
        "media/nowcast-demo.png",
    }
    front = yaml.safe_load((out / "README.md").read_text().split("---")[1])
    assert (out / front["app_file"]).is_file()
    # Every module of the page that another imports is there.
    names = {p.stem for p in DEMO.glob("*.py")}
    used = {
        m
        for p in out.glob("*.py")
        for m in re.findall(r"^\s*import (\w+)", p.read_text(), re.M)
    }
    assert used & names <= {p.stem for p in out.glob("*.py")}


def test_a_folder_that_is_not_the_space_s_is_not_replaced(tmp_path):
    (tmp_path / "keep.txt").write_text("mine")
    with pytest.raises(SystemExit, match=r"keep\.txt"):
        release.build(DEMO, tmp_path, None)
    assert (tmp_path / "keep.txt").exists()


def test_nothing_is_uploaded_without_the_flag(tmp_path, monkeypatch):
    def refuse(*_, **__):
        raise AssertionError("read the token or uploaded")

    monkeypatch.setattr(release.hubpublish, "hub_token", refuse)
    monkeypatch.setattr(release, "_send", refuse)
    out = tmp_path / "space"
    assert release.main(["folder", str(out)]) == 0
    with pytest.raises(SystemExit, match="UPLOAD=true"):
        release.main(["upload", str(out)])


def test_an_upload_needs_the_media_and_a_token(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(release, "_send", lambda *a: sent.append(a) or "c0")
    monkeypatch.setattr(release.hubpublish, "hub_token", lambda: "")
    out = release.build(DEMO, tmp_path / "space", None)
    with pytest.raises(SystemExit, match=r"media/nowcast-demo\.mp4"):
        release.main(["upload", str(out), "--upload"])
    release.build(DEMO, out, recording(tmp_path))
    with pytest.raises(SystemExit, match="token"):
        release.main(["upload", str(out), "--upload"])
    assert not sent
    monkeypatch.setattr(release.hubpublish, "hub_token", lambda: "t")
    assert release.main(["upload", str(out), "--upload"]) == 0
    assert sent == [(out, "seabbs/chronos-3-nowcast", "t")]


def test_the_video_is_uploaded_where_the_site_and_the_cards_find_it():
    site = (ROOT / "docs/hooks/demo_video.py").read_text()
    cards = ROOT / "packages/nowcastfoundation/src/nowcastfoundation"
    assert f"spaces/{release.SPACE}/resolve/main/media/" in site
    for text in (site, (cards / "modelcard.py").read_text()):
        linked = set(re.findall(r"nowcast-demo\.(?:mp4|png)", text))
        assert linked
        assert linked <= {Path(name).name for name in release.MEDIA}
