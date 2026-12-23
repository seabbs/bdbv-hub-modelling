"""Record the demo's video, and make its loop and still.

    task demo:record OUT=<folder>

Serves the page, drives it in Chromium and writes `nowcast-demo-story.mp4`,
`nowcast-demo-loop.gif` and `nowcast-demo-still.png`. Every frame is a
screenshot of the page: the pointer and captions are drawn on after, and
waits for the models are cut. Read the captions against the new scores,
which it prints, before using a recording: they say what the plots show.
"""

import io
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import Locator, Page, sync_playwright

NAME = "nowcast-demo"
PORT = "7893"
FPS = 30
SCALE = 1.5
WIDTH, HEIGHT = 1280, 664
FRAME = (1920, 1080)
DARK = "#070708"
ARROW = ((0, 0), (0, 17), (4, 13.2), (6.6, 19.4), (9.4, 18.2), (6.8, 12.2))
OPENING = (
    "How do foundation time series models deal",
    "with infectious disease surveillance biases?",
)
LOW = "Recent counts look low (diamonds) because reports arrive late"
ASK = "What if we fine-tune it on simulated outbreaks?"
BUSY = """() => document.querySelector("#results").innerText.includes("…")
  || !!document.querySelector(".busy, .stale, .said.bad")"""


def font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Return Helvetica Neue where there is one, else Pillow's own font."""
    try:
        return ImageFont.truetype("HelveticaNeue.ttc", size)
    except OSError:
        return ImageFont.load_default(size)


class Film:
    """A page being recorded."""

    def __init__(self, page: Page, out: Path) -> None:
        self.page = page
        self.out = out
        self.pointer = (640.0, 420.0)
        self.caption = ""
        self.owed = 0.0
        self.frames = 0
        self.cut = 0.0
        self.font = font(38)
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error"]
        command += ["-f", "rawvideo", "-pix_fmt", "rgb24"]
        command += ["-s", f"{FRAME[0]}x{FRAME[1]}", "-r", str(FPS), "-i", "-"]
        command += ["-c:v", "libx264", "-preset", "slow", "-crf", "17"]
        command += ["-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        command += ["-vf", "scale=out_color_matrix=bt709:out_range=tv"]
        command += ["-colorspace", "bt709", str(out / f"{NAME}-story.mp4")]
        self.ffmpeg = subprocess.Popen(command, stdin=subprocess.PIPE)

    def write(self, image: Image.Image) -> None:
        """Add one frame."""
        assert self.ffmpeg.stdin is not None
        self.ffmpeg.stdin.write(image.tobytes())
        self.frames += 1

    def shot(self) -> Image.Image:
        """Return the page as it is."""
        return Image.open(io.BytesIO(self.page.screenshot())).convert("RGB")

    def frame(self, image: Image.Image, press: float = 0) -> None:
        """Add a frame of the page, with the caption and pointer."""
        full = Image.new("RGB", FRAME, DARK)
        full.paste(image, (0, 0))
        draw = ImageDraw.Draw(full, "RGBA")
        draw.text(
            (960, 1038), self.caption, font=self.font, fill="white", anchor="mm"
        )
        x, y = (v * SCALE for v in self.pointer)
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

    def say(self, caption: str, seconds: float = 0) -> None:
        """Change the caption, and hold."""
        self.caption = caption
        print(f"{self.frames / FPS:5.1f}s  {caption}")
        self.hold(seconds)

    def scores(self, seconds: float) -> None:
        """Point at the scores."""
        row = self.page.locator("#results tbody tr").nth(1)
        self.to(row, 0.93, 0.95)
        self.hold(seconds)

    def show(self) -> None:
        """Print the scores on the page."""
        text = self.page.locator("#results").inner_text()
        print(text.replace("\t", "  "))


def card(film: Film, seconds: float) -> None:
    """Open on the question."""
    image = Image.new("RGB", FRAME, DARK)
    draw = ImageDraw.Draw(image)
    for k, line in enumerate(OPENING):
        at = (960, 488 + 104 * k)
        draw.text(at, line, font=font(76), fill="white", anchor="mm")
    for _ in range(int(seconds * FPS)):
        film.write(image)


def story(film: Film) -> dict[str, Image.Image]:
    """Record the story; return the page before and with our model."""
    page = film.page
    for date in ("12 Apr", "10 May"):
        token = page.locator("#dates .token", has_text=date)
        token.locator(".token-remove").click()
        time.sleep(0.4)
    page.mouse.click(1100, 40)
    film.settle()
    options = page.get_by_role("button", name="Options")
    options.click()
    page.get_by_label("Chronos-3 before fine-tuning", exact=True).check()
    film.settle()
    options.click()
    time.sleep(1.2)

    card(film, 3.8)
    kept = {"before": film.shot()}
    film.say(LOW, 4)
    film.say(
        "Brown is Chronos-3 before fine-tuning. Black is the final counts", 4.2
    )
    film.say("Its scores against a random walk nowcast: below 1 is better")
    film.show()
    film.scores(3.4)
    film.say(ASK)
    film.button("Options")
    film.live(0.5)
    film.press(page.get_by_label("Both", exact=True))
    film.settle(1)
    film.button("Options")
    film.live(1.2)
    kept["both"] = film.shot()
    film.say("Our model: blue is the nowcast, orange the forecast", 4.2)
    film.say("Same counts, same date, same scoring")
    film.show()
    film.scores(4)
    film.say("Add an earlier nowcast date")
    film.pick("#dates", "10 May", "10 May 2026")
    film.away()
    film.settle(1)
    film.show()
    film.hold(3)
    film.say("Now real data: German COVID-19 hospitalisations by state")
    film.press(page.locator("#example input"))
    film.live(0.4)
    film.press(page.get_by_role("option", name="by state"))
    film.settle(1)
    film.show()
    film.hold(3.4)
    film.say("Add more locations")
    for place in ("Berlin", "Hamburg"):
        film.pick("#locations", place, place)
        film.hold(0.3)
    film.away()
    film.settle(1)
    film.show()
    film.hold(1.8)
    film.say("Coverage: how often the intervals held the final count")
    film.to(page.locator("#results table"), 0.42)
    film.hold(2.6)
    film.say(
        "A random walk nowcast still beats our nowcasts here, not our forecasts"
    )
    film.scores(4.4)
    film.say("Try it with your own data")
    film.button("Use your own data")
    film.live(1.8)
    film.say("Start from the template")
    with page.expect_download():
        film.button("Download a template")
    film.live(1.8)
    return kept


def stills(kept: dict[str, Image.Image], out: Path) -> None:
    """Make the loop and the still from two views of the page."""

    def panel(name: str, text: str) -> Image.Image:
        view = kept[name].crop((0, 140, FRAME[0], kept[name].height))
        made = Image.new("RGB", (FRAME[0], view.height + 92), DARK)
        made.paste(view, (0, 92))
        draw = ImageDraw.Draw(made)
        draw.text((960, 46), text, font=font(40), fill="white", anchor="mm")
        return made

    brown = "Brown: Chronos-3 before fine-tuning. Black: the final counts"
    ours = "Fine-tuned: blue is the nowcast, orange the forecast"
    steps = [
        (panel("before", LOW), 3500),
        (panel("before", brown), 3500),
        (panel("before", ASK), 1800),
    ]
    last = panel("both", ours)
    steps += [(Image.blend(steps[2][0], last, a / 4), 80) for a in (1, 2, 3)]
    steps.append((last, 5000))
    size = (1280, round(1280 * last.height / last.width))
    small = [view.resize(size, Image.Resampling.LANCZOS) for view, _ in steps]
    # One palette for every frame, so colours do not shift between them.
    both = Image.new("RGB", (size[0], 2 * size[1]))
    both.paste(small[0], (0, 0))
    both.paste(small[-1], (0, size[1]))
    palette = both.quantize(192)
    flat = Image.Dither.NONE
    small = [v.quantize(palette=palette, dither=flat) for v in small]
    small[0].save(
        out / f"{NAME}-loop.gif",
        save_all=True,
        append_images=small[1:],
        duration=[ms for _, ms in steps],
        loop=0,
        optimize=False,
    )
    still = Image.new("RGB", (last.width, 2 * last.height))
    still.paste(panel("before", "Chronos-3 before fine-tuning"), (0, 0))
    ours = "With our model, fine-tuned on simulated outbreaks"
    still.paste(panel("both", ours), (0, last.height))
    still.quantize(256, dither=flat).save(
        out / f"{NAME}-still.png", optimize=True
    )


def main(out: Path) -> None:
    """Serve the page, record it and write the three files."""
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
            time.sleep(4)
            film = Film(page, out)
            kept = story(film)
            assert film.ffmpeg.stdin is not None
            film.ffmpeg.stdin.close()
            if film.ffmpeg.wait():
                raise SystemExit("ffmpeg failed.")
        stills(kept, out)
        print(f"{film.frames / FPS:.1f}s, with {film.cut:.1f}s of waiting cut")
    finally:
        server.terminate()
        server.wait()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
