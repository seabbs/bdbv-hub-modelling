"""Lay a music track under a finished video.

The video's picture is copied as it is. The track is trimmed to its
length, or repeated to fill it, and is quiet: `LOUDNESS`, with a fade at
each end.
"""

import re
import subprocess
from pathlib import Path

import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
CREDIT = "Music: Celtic Rhythm by Sascha Ende, CC BY 4.0"
"""The track's credit on the last card. Change it, and the full credit in
`docs/demo.md`, with the track."""

LOUDNESS = -20.0
"""The track's integrated loudness, in LUFS."""

FADE_IN, FADE_OUT = 2, 4


def lay(video: Path, track: Path, out: Path) -> None:
    """Write the video with the track under it to another file."""
    _, seconds = imageio_ffmpeg.count_frames_and_secs(str(video))
    source = ["-stream_loop", "-1", "-t", str(seconds), "-i", str(track)]
    start = [FFMPEG, "-hide_banner", "-nostdin", "-y"]
    heard = subprocess.run(
        [*start, *source, "-map", "0:a:0", "-af", "ebur128", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    loud = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", heard)[-1])
    # One gain for the whole track keeps its own quiet and loud parts.
    sound = (
        f"volume={LOUDNESS - loud:.2f}dB,alimiter=limit=0.9:level=false,"
        f"afade=t=in:d={FADE_IN},"
        f"afade=t=out:st={seconds - FADE_OUT:.3f}:d={FADE_OUT}"
    )
    command = [*start, "-loglevel", "error", "-i", str(video), *source]
    command += ["-map", "0:v", "-map", "1:a:0", "-c:v", "copy", "-af", sound]
    command += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    command += ["-t", str(seconds), "-movflags", "+faststart", str(out)]
    subprocess.run(command, check=True)
