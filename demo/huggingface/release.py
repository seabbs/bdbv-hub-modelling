"""Point the demo at the published models, and build or upload its Space.

    python demo/huggingface/release.py check
    python demo/huggingface/release.py pins COMMIT
    python demo/huggingface/release.py folder OUT [--media DIR]
    python demo/huggingface/release.py upload FOLDER --upload

Run from the repository's own environment, as the tasks do, so that the
models are those of this checkout's `nowcastfoundation.checkpoints.PUBLISHED`.
Only `upload` with `--upload` sends anything, and it never makes a Space.
"""

import argparse
import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from nowcastfoundation import hubpublish
from nowcastfoundation.backends.chronos3 import MODELS, REVISIONS
from nowcastfoundation.checkpoints import PUBLISHED

HERE: Final = Path(__file__).parent
CHECKPOINTS: Final = (
    "packages/nowcastfoundation/src/nowcastfoundation/checkpoints.py"
)
PACKAGES: Final = ("nowcastutils", "nowcastbaselines", "nowcastfoundation")
SPACE: Final = "seabbs/chronos-3-nowcast"
MEDIA: Final = {
    "media/nowcast-demo.mp4": "nowcast-demo.mp4",
    "media/nowcast-demo.png": "nowcast-demo-still.png",
}
"""The video and still in the Space, by their names as `video/record.py`
writes them. The site copies them from there, and the cards play the video."""
FILES: Final = (
    "README.md",
    "requirements.txt",
    "app.py",
    "baseline.py",
    "chart.py",
    "model.py",
    "panel.py",
    "score.py",
    "triangle.py",
    "opening.csv",
)
"""What the Space holds, with `examples/*.csv` and `MEDIA`."""

ZIP: Final = re.compile(r"/archive/(\w+)\.zip#subdirectory=packages/(\w+)")


def _wanted() -> dict[str, str]:
    """Return the revision of each Hub repository the demo reads."""
    tuned = {pin.repo: pin.revision for pin in PUBLISHED.values()}
    return tuned | {MODELS[size]: REVISIONS[size] for size in PUBLISHED}


def _preloaded(readme: str) -> dict[str, str]:
    """Return the revisions a README's `preload_from_hub` names."""
    return dict(re.findall(r"^  - (\S+/\S+) \S+ (\w{40})$", readme, re.M))


def problems(demo: Path) -> list[str]:
    """Return how the demo's files differ from the published models."""
    found = []
    have = _preloaded((demo / "README.md").read_text())
    if have != _wanted():
        found.append(
            "README.md: preload_from_hub is not at the published models"
        )
    pins = ZIP.findall((demo / "requirements.txt").read_text())
    if sorted(p for _, p in pins) != sorted(PACKAGES) or (
        len({c for c, _ in pins}) != 1
    ):
        found.append("requirements.txt: not our packages at one commit")
    tiny = PUBLISHED["tiny"]
    with (demo / "opening.csv").open() as file:
        if file.readline().strip() != f"# {tiny.repo} {tiny.revision}":
            found.append("opening.csv: not from the published tiny model")
    return found


def _git(*args: str) -> str:
    """Return a git command's output, empty if it fails."""
    done = subprocess.run(
        ["git", "-C", str(HERE), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.stdout if done.returncode == 0 else ""


def published_at(commit: str) -> None:
    """Refuse a commit the Space could not install these models from."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise SystemExit(f"COMMIT must be a full commit hash, not {commit!r}.")
    if not _git("branch", "-r", "--contains", commit).strip():
        raise SystemExit(f"{commit} is not on GitHub: push it, then fetch.")
    code = _git("show", f"{commit}:{CHECKPOINTS}")
    for pin in PUBLISHED.values():
        if pin.revision not in code or pin.hash not in code:
            raise SystemExit(
                f"{commit} does not publish {pin.repo} at {pin.revision}."
            )


def set_pins(demo: Path, commit: str) -> None:
    """Point the demo's files at the published models and `commit`."""
    published_at(commit)
    readme = demo / "README.md"
    text = readme.read_text()
    for repo, revision in _wanted().items():
        text, n = re.subn(
            rf"^(  - {re.escape(repo)} \S+) \w+$",
            rf"\g<1> {revision}",
            text,
            flags=re.M,
        )
        if n != 1:
            raise SystemExit(f"{readme} does not preload {repo}: add it.")
    readme.write_text(text)
    pins = demo / "requirements.txt"
    pins.write_text(
        ZIP.sub(
            rf"/archive/{commit}.zip#subdirectory=packages/\g<2>",
            pins.read_text(),
        )
    )


def build(demo: Path, out: Path, media: Path | None) -> Path:
    """Write the Space's files, and nothing else, into `out`.

    A folder holding a file that is not the Space's is refused.
    """
    given = [*FILES]
    given += [f"examples/{p.name}" for p in (demo / "examples").glob("*.csv")]
    if out.exists():
        held = {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()}
        extra = sorted(held - {*given, *MEDIA})
        if extra:
            raise SystemExit(f"{out} holds other files: {', '.join(extra)}")
        shutil.rmtree(out)
    (out / "examples").mkdir(parents=True)
    for name in given:
        shutil.copy2(demo / name, out / name)
    if media is not None:
        (out / "media").mkdir()
        for name, recorded in MEDIA.items():
            shutil.copy2(media / recorded, out / name)
    return out


def _send(folder: Path, repo: str, token: str) -> str:
    """Upload a folder to the Space, which must exist; return the commit."""
    from huggingface_hub import HfApi

    commit = HfApi(token=token).upload_folder(
        folder_path=str(folder),
        repo_id=repo,
        repo_type="space",
        commit_message="Update the demo",
        delete_patterns="*",
    )
    return str(commit.oid)


def upload(folder: Path, *, really: bool) -> str:
    """Upload a built folder to the Space, only if `really`."""
    if not really:
        raise SystemExit("Nothing uploaded: this needs UPLOAD=true.")
    missing = [n for n in (*FILES, *MEDIA) if not (folder / n).is_file()]
    if missing:
        raise SystemExit(
            f"{folder} lacks {', '.join(missing)}: build it with MEDIA."
        )
    if found := problems(folder):
        raise SystemExit("\n".join(found))
    token = hubpublish.hub_token()
    if not token:
        raise SystemExit(f"{hubpublish.NO_TOKEN} (no token found).")
    return _send(folder, SPACE, token)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one of the steps; return its exit code."""
    parser = argparse.ArgumentParser(prog="release.py")
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("check")
    steps.add_parser("pins").add_argument("commit")
    made = steps.add_parser("folder")
    made.add_argument("out", type=Path)
    made.add_argument("--media", type=Path)
    sent = steps.add_parser("upload")
    sent.add_argument("folder", type=Path)
    sent.add_argument("--upload", action="store_true")
    args = parser.parse_args(argv)
    if args.step == "pins":
        set_pins(HERE, args.commit)
    elif args.step == "folder":
        out = build(HERE, args.out, args.media)
        files = sorted(p for p in out.rglob("*") if p.is_file())
        for path in files:
            print(f"{path.stat().st_size:>10,}  {path.relative_to(out)}")
        print(f"{sum(p.stat().st_size for p in files):>10,}  in {out}")
        if args.media is None:
            print("No video or still: give MEDIA=<folder> before an upload.")
    elif args.step == "upload":
        print(upload(args.folder, really=args.upload))
    found = problems(HERE) if args.step in ("check", "pins") else []
    print("\n".join(found))
    return 1 if found and args.step == "check" else 0


if __name__ == "__main__":
    raise SystemExit(main())
