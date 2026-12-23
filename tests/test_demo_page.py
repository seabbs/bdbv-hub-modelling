"""The site plays the demo's video from its own copy of the file."""

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "docs" / "hooks"))

import demo_video  # noqa: E402

SPACE = "https://huggingface.co/spaces/seabbs/chronos-3-nowcast"


@pytest.fixture
def site(tmp_path, monkeypatch):
    """Build with a stand-in for the download; return the player's maker."""
    monkeypatch.setattr(demo_video, "KEPT", tmp_path)

    def build(get):
        monkeypatch.setattr(demo_video, "_get", get)
        demo_video.on_pre_build(config=None)
        added = {}
        monkeypatch.setattr(
            demo_video, "_file", lambda _, uri, path: {uri: path}
        )
        files = SimpleNamespace(append=added.update)
        demo_video.on_files(files, config=None)

        def player(url):
            page = SimpleNamespace(url=url)
            text = "a\n\n<!-- demo-video -->\n\nb"
            return demo_video.on_page_markdown(text, page=page)

        return added, player

    return build


def test_the_file_is_the_published_one_served_by_the_site(site):
    asked = []

    def get(url):
        asked.append(url)
        return url.encode()

    added, player = site(get)
    assert asked == [
        f"{SPACE}/resolve/main/media/nowcast-demo.mp4",
        f"{SPACE}/resolve/main/media/nowcast-demo.png",
    ]
    assert set(added) == {
        "assets/demo/nowcast-demo.mp4",
        "assets/demo/nowcast-demo.png",
    }
    for path, url in zip(added.values(), asked, strict=True):
        assert Path(path).read_bytes() == url.encode()
    for url, up in (("", ""), ("demo/", "../"), ("foundation/", "../")):
        html = player(url)
        assert re.search(
            rf'src="{re.escape(up)}assets/demo/nowcast-demo\.mp4\?v=\w+"', html
        )
        assert re.search(
            rf'poster="{re.escape(up)}assets/demo/nowcast-demo\.png\?v=', html
        )
        assert "controls" in html
        assert "autoplay" not in html
        assert "huggingface" not in html


def test_a_new_video_has_a_new_address(site):
    first = site(lambda _: b"one")[1]("demo/")
    second = site(lambda _: b"two")[1]("demo/")
    assert first != second


def test_the_published_address_is_played_when_the_file_cannot_be_had(
    site, capsys
):
    def get(url):
        raise OSError(f"no route to {url}")

    added, player = site(get)
    assert not added
    assert f'src="{SPACE}/resolve/main/media/nowcast-demo.mp4"' in player("")
    assert "::warning::" in capsys.readouterr().out


def test_the_home_and_demo_pages_have_the_player_and_the_demo_is_in_the_nav():
    for page in ("index.md", "demo.md"):
        text = (ROOT / "docs" / page).read_text()
        assert text.count("<!-- demo-video -->") == 1
        assert SPACE in text
    assert "- Demo: demo.md" in (ROOT / "mkdocs.yml").read_text()


def test_the_demo_page_links_the_models_the_data_and_the_code():
    from nowcastfoundation import checkpoints

    text = (ROOT / "docs/demo.md").read_text()
    for pin in checkpoints.PUBLISHED.values():
        assert f"https://huggingface.co/{pin.repo})" in text
    assert "/datasets/seabbs/simulated-outbreak-reporting)" in text
    assert "https://github.com/seabbs/bdbv-hub-modelling)" in text


def test_the_demo_page_credits_the_music_under_the_video():
    text = (ROOT / "docs/demo.md").read_text()
    assert (
        '<!-- demo-video -->\n\nMusic: "Celtic Rhythm" by '
        "[Sascha Ende](https://ende.app), licensed under "
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), "
        "shortened and faded.\n"
    ) in text


def test_the_cards_player_does_not_start_by_itself():
    from nowcastfoundation import modelcard

    card = "\n".join(modelcard.demo_links())
    assert "<video controls" in card
    assert "autoplay" not in card
