"""The video's pace, and the music that can be laid under it."""

import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PIL import Image, ImageChops

sys.path.insert(0, str(Path(__file__).parents[1] / "video"))

import music
import record


class Clock:
    """Time that passes only when it is slept."""

    now = 0.0

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def film(monkeypatch, tmp_path):
    """Return the whole story, told of a page that answers at once."""
    monkeypatch.setattr(record, "time", Clock())
    monkeypatch.setattr(record.subprocess, "Popen", MagicMock())
    shot = Image.new("RGB", (record.FRAME[0], record.FRAME[1] - record.BAND))
    monkeypatch.setattr(record.Film, "shot", lambda _: shot)

    def count(film, *_):
        film.frames += 1

    monkeypatch.setattr(record.Film, "frame", count)
    monkeypatch.setattr(record.Film, "write", count)
    page = MagicMock()
    page.evaluate.return_value = False
    box = {"x": 0, "y": 0, "width": 10, "height": 10}
    for found in (
        page.locator(),
        page.locator().last,
        page.locator().first,
        page.get_by_role(),
        page.get_by_role().first,
        page.get_by_label(),
    ):
        found.bounding_box.return_value = box
    page.locator.return_value.inner_text.return_value = ""
    film = record.Film(page, tmp_path)
    record.story(film)
    return film


def test_the_time_is_for_a_slow_reader():
    assert record.needed("one two three four", False) == 1.5 + 4 * 0.5
    assert record.needed("one two three four", True) == 1.5 + 4 * 0.5 + 2.5


def test_every_caption_has_its_time(film):
    assert len(film.shown) == 16
    for shown in film.shown:
        words = len(shown.text.split())
        assert shown.seconds >= 1.5 + 0.5 * words + 2.5 * shown.look - 0.05
        if shown.look:
            assert shown.after >= 2.5 - 0.05


def test_only_the_cards_and_the_own_data_captions_have_no_plot(film):
    assert [s.text for s in film.shown if not s.look] == [
        " ".join(record.OPENING),
        "Try it with your own data",
        "Start from the template",
        " ".join(line for *_, line in record.CLOSING),
    ]


def test_the_cards_stay_and_the_video_is_not_too_long(film):
    assert film.shown[0].seconds >= 6
    assert film.shown[-1].seconds >= 10
    assert 100 < film.frames / record.FPS < record.LONGEST == 170


def test_the_last_card_says_what_we_are_doing():
    assert "We are still working on it." in [t for *_, t in record.CLOSING]


def test_the_music_is_credited_only_on_its_own_card():
    plain, credited = record.closing(), record.closing(music.CREDIT)
    left, top, right, bottom = ImageChops.difference(plain, credited).getbbox()
    assert bottom - top >= 20
    # Clear of a player's controls, and of the QR code beside it.
    assert bottom < 0.85 * record.FRAME[1]
    assert right < 1300
    assert left >= 100


def _ffmpeg(*args):
    command = [music.FFMPEG, "-hide_banner", "-y", *map(str, args)]
    done = subprocess.run(command, capture_output=True, text=True, check=True)
    return done.stderr


def _loudness(path, start, seconds):
    said = _ffmpeg(
        *("-ss", start, "-t", seconds, "-i", path),
        *("-af", "ebur128", "-f", "null", "-"),
    )
    return float(re.findall(r"I:\s+(-?[\d.]+) LUFS", said)[-1])


@pytest.mark.parametrize("seconds", [8, 40])
def test_the_music_fits_the_video(tmp_path, seconds):
    video, track = tmp_path / "v.mp4", tmp_path / "a.wav"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=d=20:s=64x64:r=30", video)
    _ffmpeg("-f", "lavfi", "-i", f"sine=f=440:d={seconds}", track)
    silent = video.read_bytes()
    out = tmp_path / "out.mp4"
    music.lay(video, track, out)
    assert video.read_bytes() == silent
    said = _ffmpeg("-i", out, "-f", "null", "-")
    assert "Audio: aac" in said
    assert re.search(r"Duration: 00:00:20\.0", said)
    whole = _loudness(out, 4, 10)
    assert abs(whole + 20) < 1.5
    assert _loudness(out, 0, 0.5) < whole - 6
    assert _loudness(out, 19.4, 0.5) < whole - 6
