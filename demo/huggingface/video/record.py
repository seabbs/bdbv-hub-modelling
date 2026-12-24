"""Record the demo's video, and make its loop and still.

    task demo:record OUT=<folder> [AUDIO=<track>]

Serves the page, drives it in Chromium and writes `nowcast-demo.mp4`,
`nowcast-demo-loop.gif` and `nowcast-demo-still.png`. Every frame is a
screenshot of the page: the pointer and captions are added after, and
waits for the models are cut. Every caption stays for the time `needed`
gives a slow reader. With a track, the video has it laid under and its
credit on the last card, and `nowcast-demo-silent.mp4` has neither. Read
the captions against the new scores, which it prints, before using a
recording: they say what the plots show.
"""

import io
import os
import subprocess
import sys
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import imageio_ffmpeg
import segno
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import Locator, Page, sync_playwright

sys.path.insert(0, str(Path(__file__).parents[1]))

import music

from score import NAMES

NAME = "nowcast-demo"
SUNG = f"{NAME}-credited"
PORT = "7893"
FPS = 30
SCALE = 1.25
WIDTH, HEIGHT = 1536, 796
FRAME = (1920, 1080)
BAND = 85
"""Height of the captions' band, above the page."""

SCREEN = 664
"""Height of the page's first screen, in its own pixels. It ends above the
bottom 15% of the frame, which a player's controls can cover."""

DARK = "#070708"
ARROW = ((0, 0), (0, 17), (4, 13.2), (6.6, 19.4), (9.4, 18.2), (6.8, 12.2))
OPENING = (
    "How do foundation time series models deal",
    "with infectious disease surveillance biases?",
)
LOW = "Recent counts look low (diamonds) because reports arrive late"
COMPLETE, TRIANGLE, OURS = NAMES.values()
FIRST = "1. Chronos-3, complete data only (purple)"
SECOND = "2. Chronos-3, with reporting delays (brown)"
DOTS = "Dots: how often final counts fall in each interval. Dashed: the target"
BARS = (
    "Bars: the score, lower is better. Hatched: forecasts too low or too high"
)
ASK = "3. What if we fine-tune it on simulated outbreaks?"
THIRD = "Fine-tuned, with reporting delays: nowcast (blue), forecast (orange)"
ALL = "All three on the same dates. Black: the final counts"
ADDRESS = "huggingface.co/spaces/seabbs/chronos-3-nowcast"
CLOSING = (
    (345, 58, "white", "Try the demo, or download"),
    (415, 58, "white", "the model and use it yourself"),
    (512, 46, "white", ADDRESS),
    (585, 40, "white", "We are still working on it."),
    (685, 34, "#c9ccd3", "Building general-purpose foundation models?"),
    (733, 34, "#c9ccd3", "We would love to hear from you."),
)
"""The last card's lines: height in the frame, size, colour and text."""

START, WORD, LOOK = 1.5, 0.5, 2.5
"""Seconds to find a caption, to read each of its words, and to look at a
new plot or the scores."""

FIRST_CARD, LAST_CARD, LONGEST = 6, 10, 170
"""Least seconds for the two cards, and the most for the video."""

BUSY = """() => document.querySelector("#results").innerText.includes("…")
  || !!document.querySelector(".busy, .stale, .said.bad")"""


class Shown(NamedTuple):
    """A caption that has been on screen."""

    text: str
    look: bool
    seconds: float
    after: float
    """Seconds from the last change of what it is about."""


def needed(text: str, look: bool) -> float:
    """Return the seconds a slow reader needs for a caption.

    `look` is whether there is also a new plot or the scores to read.
    """
    return START + WORD * len(text.split()) + LOOK * look


def font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Return Helvetica Neue where there is one, else Pillow's own font."""
    try:
        return ImageFont.truetype("HelveticaNeue.ttc", size)
    except OSError:
        return ImageFont.load_default(size)


def captioned(image: Image.Image, text: str) -> Image.Image:
    """Return a view of the page below a band with a caption."""
    full = Image.new("RGB", (image.width, image.height + BAND), DARK)
    full.paste(image, (0, BAND))
    at = (image.width / 2, BAND / 2)
    ImageDraw.Draw(full).text(
        at, text, font=font(40), fill="white", anchor="mm"
    )
    return full


class Film:
    """A page being recorded."""

    def __init__(self, page: Page, out: Path, *more: str) -> None:
        self.page = page
        self.out = out
        self.pointer = (640.0, 420.0)
        self.caption = ""
        self.look = False
        self.since = self.changed = 0
        self.shown: list[Shown] = []
        self.still: Image.Image
        self.owed = 0.0
        self.frames = 0
        self.cut = 0.0
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error"]
        command += ["-f", "rawvideo", "-pix_fmt", "rgb24"]
        command += ["-s", f"{FRAME[0]}x{FRAME[1]}", "-r", str(FPS), "-i", "-"]
        command += ["-c:v", "libx264", "-preset", "slow", "-crf", "17"]
        command += ["-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        command += ["-vf", "scale=out_color_matrix=bt709:out_range=tv"]
        command += ["-colorspace", "bt709"]
        self.takes = [
            subprocess.Popen(
                [*command, str(out / f"{name}.mp4")], stdin=subprocess.PIPE
            )
            for name in (NAME, *more)
        ]

    def write(self, *images: Image.Image) -> None:
        """Add one frame, the last image to every take left."""
        for k, take in enumerate(self.takes):
            assert take.stdin is not None
            take.stdin.write(images[min(k, len(images) - 1)].tobytes())
        self.frames += 1

    def close(self) -> None:
        """Finish every take."""
        for take in self.takes:
            assert take.stdin is not None
            take.stdin.close()
        ends = [take.wait() for take in self.takes]
        if any(ends):
            raise SystemExit("ffmpeg failed.")

    def shot(self) -> Image.Image:
        """Return the page as it is."""
        return Image.open(io.BytesIO(self.page.screenshot())).convert("RGB")

    def view(self) -> Image.Image:
        """Return the page's first screen, from its controls down."""
        box = self.page.locator("#bar").bounding_box()
        assert box is not None
        top, end = int(box["y"] * SCALE), int(SCREEN * SCALE)
        return self.shot().crop((0, top, FRAME[0], end))

    def frame(self, image: Image.Image, press: float = 0) -> None:
        """Add a frame of the page, with the caption and pointer."""
        full = captioned(image, self.caption)
        draw = ImageDraw.Draw(full, "RGBA")
        x, y = (v * SCALE for v in self.pointer)
        y += BAND
        if press:
            r = 14 + 26 * press
            faint = (45, 67, 171, int(130 * (1 - press)))
            draw.ellipse((x - r, y - r, x + r, y + r), fill=faint)
        points = [(x + a * 1.9, y + b * 1.9) for a, b in (*ARROW, (12, 12))]
        draw.polygon(points, fill="black", outline="white", width=3)
        self.write(full)

    def hold(self, seconds: float, image: Image.Image | None = None) -> None:
        """Show the page, or `image` of it, for this long."""
        image = image or self.shot()
        self.owed += seconds * FPS
        while self.owed >= 1:
            self.frame(image)
            self.owed -= 1

    def live(self, seconds: float) -> None:
        """Record the page as it changes, for this long."""
        last = time.time()
        end = last + seconds
        while last < end:
            image = self.shot()
            time.sleep(0.05)
            now = time.time()
            self.hold(now - last, image)
            last = now

    def settle(self, keep: float = 0) -> None:
        """Wait for the results, recording `keep` seconds of it."""
        start = time.time()
        if keep:
            self.live(keep)
        else:
            time.sleep(1.2)
        kept = time.time() - start
        while self.page.evaluate(BUSY):
            if time.time() - start > 120:
                raise TimeoutError(f"No results: {self.caption}")
            time.sleep(0.1)
        time.sleep(0.3 if keep else 1.2)
        self.cut += time.time() - start - kept if keep else 0
        self.changed = self.frames

    def move(self, x: float, y: float, seconds: float = 0.6) -> None:
        """Move the pointer there."""
        image = self.shot()
        (a, b), n = self.pointer, int(seconds * FPS)
        for k in range(1, n + 1):
            u = k / n
            ease = u * u * (3 - 2 * u)
            self.pointer = (a + (x - a) * ease, b + (y - b) * ease)
            self.frame(image)
        self.page.mouse.move(x, y)
        self.hold(0.15)

    def to(
        self, where: Locator, across: float = 0.5, down: float = 0.5
    ) -> None:
        """Move the pointer to part of an element."""
        box = where.bounding_box()
        assert box is not None
        self.move(
            box["x"] + box["width"] * across, box["y"] + box["height"] * down
        )

    def press(self, where: Locator, across: float = 0.5) -> None:
        """Move to an element and click it."""
        self.to(where, across)
        self.click()

    def click(self) -> None:
        """Click where the pointer is."""
        self.page.mouse.click(*self.pointer)
        image = self.shot()
        for k in range(1, 10):
            self.frame(image, k / 10)

    def button(self, name: str) -> None:
        """Click a button."""
        self.press(self.page.get_by_role("button", name=name))

    def pick(self, box: str, typed: str, option: str) -> None:
        """Type in a list and choose an option."""
        self.press(self.page.locator(f"{box} input").last, 0.35)
        for letter in typed:
            self.page.keyboard.type(letter)
            self.hold(0.09)
        self.live(0.4)
        found = self.page.get_by_role("option", name=option, exact=True)
        self.press(found.first, 0.25)

    def away(self) -> None:
        """Click beside the title, to close any list."""
        self.move(1100, 40)
        self.click()
        self.live(0.3)

    def say(self, caption: str, look: bool = True) -> None:
        """Change the caption, once the one before has had its time.

        `look` is whether there is also a new plot or the scores to read.
        """
        self.finish()
        self.caption, self.look = caption, look
        self.since = self.changed = self.frames

    def finish(self) -> None:
        """Hold until the caption has had its time."""
        if not self.caption:
            return
        end = self.since + needed(self.caption, self.look) * FPS
        if self.look:
            end = max(end, self.changed + LOOK * FPS)
        if end > self.frames:
            self.hold((end - self.frames) / FPS)
        self.note()
        self.caption = ""

    def note(self) -> None:
        """Keep and print how long the caption was on screen."""
        seconds = (self.frames - self.since) / FPS
        after = (self.frames - self.changed) / FPS
        self.shown.append(Shown(self.caption, self.look, seconds, after))
        print(f"{self.since / FPS:6.1f}s {seconds:5.1f}s  {self.caption}")

    def card(self, text: str, least: float, *images: Image.Image) -> None:
        """Show a card in place of the page, for its text's time.

        Each take has its own of the images, as `write` gives them.
        """
        self.finish()
        self.caption, self.look = text, False
        self.since = self.changed = self.frames
        for _ in range(round(max(least, needed(text, False)) * FPS)):
            self.write(*images)
        self.note()
        self.caption = ""

    def point(self, column: int, across: float) -> None:
        """Point under a column of the last model's forecast scores."""
        row = self.page.locator("#results tbody tr").last
        self.to(row.locator(f"td:nth-child({column})"), across, 0.95)
        self.changed = self.frames

    def scores(self) -> None:
        """Point at the score relative to the random walk nowcast."""
        self.point(4, 0.7)

    def show(self) -> None:
        """Print the scores on the page."""
        text = self.page.locator("#results").inner_text()
        print(text.replace("\t", "  "))


def opening() -> Image.Image:
    """Return the first card, the question."""
    image = Image.new("RGB", FRAME, DARK)
    draw = ImageDraw.Draw(image)
    for k, line in enumerate(OPENING):
        at = (960, 488 + 104 * k)
        draw.text(at, line, font=font(76), fill="white", anchor="mm")
    return image


def closing(credit: str = "") -> Image.Image:
    """Return the last card: where to try the demo, with its QR code.

    `credit` is a small line below, for the music.

    It is all in the middle half, clear of a phone player's controls.
    """
    image = Image.new("RGB", FRAME, DARK)
    draw = ImageDraw.Draw(image)
    for y, size, fill, line in CLOSING:
        draw.text((120, y), line, font=font(size), fill=fill, anchor="lm")
    if credit:
        draw.text(
            (120, 812), credit, font=font(28), fill="#c9ccd3", anchor="lm"
        )
    code = io.BytesIO()
    # Four light modules on each side, the whole quiet zone.
    made = segno.make(f"https://{ADDRESS}", error="m", micro=False)
    made.save(code, kind="png", scale=11, border=4, dark=DARK, light="white")
    shown = Image.open(code).convert("RGB")
    image.paste(shown, (1800 - shown.width, 540 - shown.height // 2))
    return image


def swap(film: Film, on: Sequence[str], off: Sequence[str]) -> None:
    """Tick and untick models under Options, and wait for the results."""
    film.button("Options")
    film.live(0.3)
    for name in (*on, *off):
        film.press(film.page.get_by_label(name, exact=True))
    film.settle(0.6)
    film.button("Options")
    film.live(0.8)


def story(film: Film) -> dict[str, Image.Image]:
    """Record the story; return the page with each model and with all."""
    page = film.page
    for date in ("12 Apr", "10 May"):
        token = page.locator("#dates .token", has_text=date)
        token.locator(".token-remove").click()
        time.sleep(0.4)
    page.mouse.click(1100, 40)
    film.settle()
    options = page.get_by_role("button", name="Options")
    options.click()
    page.get_by_label(COMPLETE, exact=True).check()
    page.get_by_label(OURS, exact=True).uncheck()
    film.settle()
    options.click()
    time.sleep(1.2)

    film.card(" ".join(OPENING), FIRST_CARD, opening())
    kept = {"complete": film.view()}
    film.say(LOW)
    film.say(FIRST)
    film.say(DOTS)
    film.point(2, 0.5)
    film.say(BARS)
    film.point(3, 0.5)
    film.say("Its scores against a random walk nowcast: below 1 is better")
    film.show()
    film.scores()
    film.say(SECOND)
    swap(film, [TRIANGLE], [COMPLETE])
    kept["triangle"] = film.view()
    film.show()
    film.hold(LOOK)
    film.scores()
    film.say(ASK)
    swap(film, [OURS], [TRIANGLE])
    kept["ours"] = film.view()
    film.say(THIRD)
    film.show()
    film.hold(LOOK)
    film.scores()
    film.say(ALL)
    swap(film, [COMPLETE, TRIANGLE], [])
    kept["all"] = film.view()
    film.still = captioned(film.shot(), ALL)
    film.show()
    film.hold(LOOK)
    film.scores()
    film.say("Add an earlier nowcast date")
    film.pick("#dates", "10 May", "10 May 2026")
    film.away()
    film.settle(1)
    film.show()
    film.say("Now real data: German COVID-19 hospitalisations by state")
    film.press(page.locator("#example input"))
    film.live(0.4)
    film.press(page.get_by_role("option", name="by state"))
    film.settle(1)
    film.show()
    film.hold(LOOK)
    film.scores()
    film.say(
        "A random walk nowcast still beats our nowcasts here, not our forecasts"
    )
    film.say("Try it with your own data", look=False)
    film.button("Use your own data")
    film.live(1.8)
    film.say("Start from the template", look=False)
    with page.expect_download():
        film.button("Download a template")
    film.live(1.8)
    cards = [closing()]
    if len(film.takes) > 1:
        cards.append(closing(music.CREDIT))
    cards[-1].save(film.out / f"{NAME}-closing.png")
    said = " ".join(line for *_, line in CLOSING)
    film.card(said, LAST_CARD, *cards)
    return kept


def stills(kept: dict[str, Image.Image], film: Film) -> None:
    """Make the loop from the views of the page, and write the still."""

    def panel(name: str, text: str) -> Image.Image:
        return captioned(kept[name], text)

    steps = [(panel("complete", LOW), 3000)]
    for name, text in (
        ("complete", FIRST),
        ("triangle", SECOND),
        ("ours", "3. Fine-tuned, with reporting delays (blue and orange)"),
        ("all", ALL),
    ):
        view = panel(name, text)
        if name != "complete":
            before = steps[-1][0]
            steps += [(Image.blend(before, view, a / 4), 80) for a in (1, 2, 3)]
        steps.append((view, 3500))
    last = steps[-1][0]
    size = (1280, round(1280 * last.height / last.width))
    small = [view.resize(size, Image.Resampling.LANCZOS) for view, _ in steps]
    # One palette for every frame, so colours do not shift between them.
    whole = [v for v, (_, ms) in zip(small, steps, strict=True) if ms > 80]
    every = Image.new("RGB", (size[0], len(whole) * size[1]))
    for k, view in enumerate(whole):
        every.paste(view, (0, k * size[1]))
    palette = every.quantize(192)
    flat = Image.Dither.NONE
    small = [v.quantize(palette=palette, dither=flat) for v in small]
    small[0].save(
        film.out / f"{NAME}-loop.gif",
        save_all=True,
        append_images=small[1:],
        duration=[ms for _, ms in steps],
        loop=0,
        optimize=False,
    )
    film.still.quantize(256, dither=flat).save(
        film.out / f"{NAME}-still.png", optimize=True
    )


def main(out: Path, track: Path | None = None) -> None:
    """Serve the page, record it and write the files."""
    out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).parents[1]
    settings = {"GRADIO_SERVER_NAME": "localhost", "GRADIO_SERVER_PORT": PORT}
    address = f"http://localhost:{PORT}"
    server = subprocess.Popen(
        [sys.executable, "app.py"], cwd=here, env={**os.environ, **settings}
    )
    try:
        for _ in range(180):
            if server.poll() is not None:
                raise SystemExit("The page did not start.")
            try:
                urllib.request.urlopen(address, timeout=2).close()
                break
            except OSError:
                time.sleep(1)
        with sync_playwright() as play:
            page = play.chromium.launch().new_page(
                viewport={"width": WIDTH, "height": HEIGHT},
                device_scale_factor=SCALE,
                accept_downloads=True,
            )
            page.goto(address)
            page.wait_for_selector(".js-plotly-plot .main-svg")
            page.evaluate(
                "h => document.documentElement.style.setProperty("
                "'--screen', h + 'px')",
                SCREEN,
            )
            time.sleep(4)
            film = Film(page, out, *([SUNG] if track else []))
            kept = story(film)
            film.close()
        stills(kept, film)
        length = film.frames / FPS
        print(f"{length:.1f}s, with {film.cut:.1f}s of waiting cut")
        if track:
            silent = (out / f"{NAME}.mp4").rename(out / f"{NAME}-silent.mp4")
            credited = out / f"{SUNG}.mp4"
            music.lay(credited, track, silent.with_name(f"{NAME}.mp4"))
            credited.unlink()
        if length > LONGEST:
            raise SystemExit(f"The video is over {LONGEST} s.")
    finally:
        server.terminate()
        server.wait()


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
