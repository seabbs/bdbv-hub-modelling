"""steps/pin_finetuned.sh, with the CLI standing in.

The round's fine-tuned forecast is the HPC's base forecast of the
round's own release when the fit store holds it, else the small
checkpoint's, which CI's fit store makes. The hub model id is the same.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "steps" / "pin_finetuned.sh"
AS_OF, ROUND = "2026-12-13", "2026-12-19"
TAG = f"foundation-hub-submission-{ROUND}"


def _run(
    tmp_path: Path,
    *,
    release: bool,
    stored: str,
    size: str = "",
    add_exit: int = 0,
) -> tuple[subprocess.CompletedProcess[str], dict[str, str], str]:
    """Run the step; return it, the env it set and its `size` output.

    `stored` is the size `fit-store round-size` prints.
    """
    calls = tmp_path / "calls"
    cli = tmp_path / "fake_cli.sh"
    cli.write_text(
        f'echo "$* ROUND=${{BDBV_CHRONOS_ROUND:-}}" >> {calls}\n'
        'case "$1 $2" in\n'
        "  'finetuned-checkpoint --round')\n"
        f"    {'echo ' + TAG if release else 'exit 1'} ;;\n"
        "  'finetuned-checkpoint ') echo small-$CHRONOS_SIZE ;;\n"
        f"  'fit-store round-size') echo {stored} ;;\n"
        "esac\n"
    )
    adds = tmp_path / "fake_add.sh"
    adds.write_text(f'echo "add $*" >> {calls}\nexit {add_exit}\n')
    env_file, out_file = tmp_path / "env", tmp_path / "out"
    env = {
        **os.environ,
        "WORK": str(tmp_path / "work"),
        "CI_DIR": str(SCRIPT.parents[1]),
        "FORECAST_CLI": f"bash {cli}",
        "ROUND_FORECAST_CLI": f"bash {adds}",
        "AS_OF": AS_OF,
        "REFERENCE_DATE": ROUND,
        "GITHUB_ENV": str(env_file),
        "GITHUB_OUTPUT": str(out_file),
        "SIZE": size,
    }
    env.pop("CHRONOS_SIZE", None)
    res = subprocess.run(
        ["bash", str(SCRIPT)], env=env, capture_output=True, text=True
    )
    pairs = env_file.read_text().splitlines() if env_file.exists() else []
    out = out_file.read_text() if out_file.exists() else ""
    calls.touch()
    (tmp_path / "log").write_text(calls.read_text())
    return res, dict(p.split("=", 1) for p in pairs), out


def test_the_hpc_s_base_forecast_is_used_when_stored(tmp_path: Path) -> None:
    res, env, out = _run(tmp_path, release=True, stored="base")
    assert res.returncode == 0, res.stderr
    assert env == {
        "CHRONOS_SIZE": "base",
        "BDBV_CHRONOS_FT": TAG,
        "BDBV_CHRONOS_ROUND": f"{AS_OF}={TAG}",
    }
    assert out == "size=base\n"
    # The store is asked for the base forecast of the round's release.
    log = (tmp_path / "log").read_text()
    asked = f"fit-store round-size --store output/fit-store --origin {AS_OF} "
    assert asked in log
    assert f"ROUND={AS_OF}={TAG}" in log


@pytest.mark.parametrize("release", [True, False])
def test_the_small_checkpoint_is_used_without_the_base_forecast(
    tmp_path: Path, release: bool
) -> None:
    res, env, out = _run(tmp_path, release=release, stored="tiny")
    assert res.returncode == 0, res.stderr
    # The small run's checkpoint, never the round's base release.
    assert env == {
        "CHRONOS_SIZE": "tiny",
        "BDBV_CHRONOS_FT": "small-tiny",
        "BDBV_CHRONOS_ROUND": "",
    }
    assert out == "size=tiny\n"
    assert "::warning::" in res.stdout


def test_a_size_chosen_before_is_kept(tmp_path: Path) -> None:
    # The chronos job reads the size await-fits chose: the store is not
    # asked again.
    res, env, _ = _run(tmp_path, release=True, stored="base", size="tiny")
    assert res.returncode == 0, res.stderr
    assert env["CHRONOS_SIZE"] == "tiny"
    assert "round-size" not in (tmp_path / "log").read_text()


def test_base_without_the_round_s_release_fails(tmp_path: Path) -> None:
    res, _, _ = _run(tmp_path, release=False, stored="base", size="base")
    assert res.returncode == 1
    assert TAG.removesuffix(ROUND) in res.stdout + res.stderr


def test_the_release_s_forecast_is_added_before_the_size_is_chosen(
    tmp_path: Path,
) -> None:
    _run(tmp_path, release=True, stored="base")
    log = (tmp_path / "log").read_text().splitlines()
    add = f"add --store output/fit-store --pin {AS_OF}={TAG}"
    size = next(i for i, x in enumerate(log) if "round-size" in x)
    assert log.index(add) < size


def test_no_release_has_no_forecast_to_add(tmp_path: Path) -> None:
    _run(tmp_path, release=False, stored="tiny")
    assert "add " not in (tmp_path / "log").read_text()


def test_a_failed_look_for_the_forecast_falls_back(tmp_path: Path) -> None:
    res, env, _ = _run(tmp_path, release=True, stored="tiny", add_exit=1)
    assert res.returncode == 0, res.stderr
    assert env["CHRONOS_SIZE"] == "tiny"
