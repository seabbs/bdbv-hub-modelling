"""The this-round page shows the round's own fine-tuned forecast."""

import base64
import gzip
import importlib.util
import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
AS_OF, REF = "2026-12-20", "2026-12-26"
TAG = f"foundation-hub-submission-{REF}"


@pytest.fixture
def report():
    pytest.importorskip("bdbvhub")
    path = ROOT / "workflow" / "scripts" / "this_round_report.py"
    spec = importlib.util.spec_from_file_location("this_round_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _candidates(root: Path, size: str, tag: str, current: bool = True):
    """Store a fine-tuned forecast; return the candidates table of it."""
    import pandas as pd

    from bdbvhub.store import store

    checkpoint = {"tag": tag, "hash": "slots-abc", "size": size}
    body = base64.b64encode(json.dumps(checkpoint).encode()).decode()
    meta = {"model": "foundation", "origin": AS_OF, "key": "k1",
            "status": "ok", "fitted_at": "2026-12-22",
            "commit": "c"}  # fmt: skip
    empty = pd.DataFrame()
    store.write_fit(
        root,
        store.StoredFit(
            meta, empty, empty, empty, {store.CHECKPOINT_FILE: body}
        ),
    )
    return pd.DataFrame(
        [{"model": "foundation", "key": "k1", "current": current}]
    )


def test_the_page_names_the_size_and_checkpoint_shown(report, tmp_path):
    table = _candidates(tmp_path, "base", TAG)
    label, note = report.fine_tuned(tmp_path, table, AS_OF)
    assert label == "foundation (base)"
    assert "Chronos-3 base" in note
    assert TAG in note
    assert "slots-abc" in note
    assert "older" not in note
    assert "not built yet" not in note


def test_a_later_round_s_forecast_shows_by_itself(report, tmp_path):
    # Whatever size and release the round's forecast is of.
    table = _candidates(tmp_path, "large", "foundation-hub-submission-later")
    label, note = report.fine_tuned(tmp_path, table, AS_OF)
    assert label == "foundation (large)"
    assert "foundation-hub-submission-later" in note
    assert "not built yet" not in note


def test_the_fallback_is_labelled_plainly(report, tmp_path):
    from bdbvhub.store.store import FALLBACK_SIZE

    table = _candidates(tmp_path, FALLBACK_SIZE, "small-run", current=False)
    label, note = report.fine_tuned(tmp_path, table, AS_OF)
    assert label == f"foundation ({FALLBACK_SIZE}, fallback)"
    assert "The round's own fine-tuned forecast is not built yet" in note
    assert "would submit" in note
    assert "older code" in note


def test_a_forecast_not_built_yet_is_said_so(report, tmp_path):
    table = _candidates(tmp_path, "base", TAG)
    table["model"] = "randomwalk"
    label, note = report.fine_tuned(tmp_path, table, AS_OF)
    assert label == ""
    assert "The round's own fine-tuned forecast is not built yet" in note
    assert "added by the first build after it lands" in note


def test_weeks_still_filling_in_are_marked_by_the_backtest_s_rule(report):
    from nowcasteval.backtest import load_config

    weeks = load_config(
        ROOT / "packages/nowcastbdbv/config/backtest.toml"
    ).complete_after_weeks
    assert report.complete_after() == weeks
    done, filling = report.point_key(weeks)
    assert f"{weeks} or more weeks before the release" in done
    assert "still filling in" in filling


def _national(rows):
    import pandas as pd

    return pd.DataFrame(
        [("CD", w, n) for w, n in rows] + [("CD-IT", "2026-12-19", 7)],
        columns=["location", "target_end_date", "total"],
    )


def test_the_page_says_how_recent_the_data_are(report):
    asof = _national([("2026-12-19", 1234), ("2026-12-12", 317)])
    text = report.recency(asof, AS_OF)
    assert "the hub's release of 2026-12-20" in text
    assert "The last week reported is the week ending 2026-12-19" in text
    assert "still filling in" in text
    assert "1,234 cases so far for the week ending 2026-12-19" in text
    assert "317 for the week before" in text


def test_the_rt_chart_does_not_say_the_release_has_no_data(report):
    assert "no data" not in report.RT_LABEL
    assert "estimate" in report.RT_LABEL
    text = (ROOT / "workflow/scripts/this_round_report.py").read_text()
    assert "data_label=RT_LABEL" in text


@pytest.mark.parametrize("name", ["this_round_report", "hub_rounds_report"])
def test_both_reports_draw_the_zones_reported_counts(name):
    text = (ROOT / "workflow" / "scripts" / f"{name}.py").read_text()
    assert "reported_counts(data_dir" in text


def _stub(folder: Path, name: str, body: str) -> None:
    path = folder / name
    path.write_text(f"#!/usr/bin/env bash\n{body}\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _inputs(tmp_path: Path, size: str) -> tuple[str, list[str]]:
    """Run this_round_inputs.sh with gh and uv standing in."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    calls = tmp_path / "calls"
    context = json.dumps({"as_of": AS_OF, "reference_date": REF})
    _stub(
        bin_,
        "gh",
        'while [ $# -gt 0 ]; do [ "$1" = -D ] && dir=$2; shift; done\n'
        f'[ -z "${{dir:-}}" ] || {{ mkdir -p "$dir/inputs"; '
        f"echo '{context}' > \"$dir/inputs/context.json\"; }}",
    )
    _stub(
        bin_,
        "uv",
        f'echo "$* | ${{CHRONOS_SIZE:-}} ${{BDBV_CHRONOS_FT:-}} '
        f'${{BDBV_CHRONOS_ROUND:-}}" >> {calls}\n'
        'case "$*" in\n'
        f"  *'finetuned-checkpoint --round'*) echo {TAG} ;;\n"
        "  *finetuned-checkpoint*) echo small ;;\n"
        f"  *round-size*) echo {size} ;;\n"
        "  *' archive '*)\n"
        '    while [ $# -gt 0 ]; do case "$1" in\n'
        "      --models) model=$2 ;; --out) file=$2 ;; esac; shift; done\n"
        '    printf "model,value\\n$model,1\\n" | gzip > "$file" ;;\n'
        "esac",
    )
    run = tmp_path / "run.txt"
    run.write_text("7 completed success\n")
    out = tmp_path / "round"
    pins = ("CHRONOS_SIZE", "BDBV_CHRONOS_FT", "BDBV_CHRONOS_ROUND")
    env = {k: v for k, v in os.environ.items() if k not in pins}
    subprocess.run(
        ["bash", "workflow/scripts/this_round_inputs.sh", str(out),
         str(tmp_path / "data"), str(run)],
        cwd=ROOT,
        env={**env, "PATH": f"{bin_}:{os.environ['PATH']}"},
        check=True,
        capture_output=True,
    )  # fmt: skip
    table = gzip.decompress((out / "candidates.csv.gz").read_bytes()).decode()
    return table, calls.read_text().splitlines()


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
@pytest.mark.parametrize(
    ("size", "pins"),
    [
        ("base", f"base {TAG} {AS_OF}={TAG}"),
        ("tiny", "tiny small "),
    ],
)
def test_foundation_is_archived_as_the_submission_picks_it(
    tmp_path, size, pins
):
    table, calls = _inputs(tmp_path, size)
    assert table == "model,value\nrenewalbvd,1\nfoundation,1\n"
    # The round's base forecast is looked for in its release first.
    looked = [c for c in calls if "bdbvhub.store.round_forecast" in c]
    assert len(looked) == 1
    assert f"--pin {AS_OF}={TAG}" in looked[0]
    others, foundation = (c for c in calls if " archive " in c)
    # The other models keep the store's own size.
    assert "foundation " not in others
    assert others.endswith("|   ")
    assert "--models foundation" in foundation
    assert foundation.endswith(f"| {pins}")
