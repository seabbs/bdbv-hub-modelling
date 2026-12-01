"""The `seabbs-bvdrt` track: BVDOutbreakSize's Rt as `wk R_t` rows."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bdbvhub.submission.validate import Hub, validate_submission

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).resolve().parent / "hub_validation" / "fixtures"
RT_ALL = FIXTURES / "hub-snapshot-rt-all"
TASKS = RT_ALL / "hub-config" / "tasks.json"
RELEASE = (
    Path(__file__).resolve().parent / "fixtures" / "bvdrt" / "results-3584"
)
"""An excerpt of the `results-3584` release (data to 2026-11-24)."""
METADATA = ROOT / "packages" / "bdbvsubmission" / "model-metadata"
FORECAST_DATE = "2026-11-30"
LEVELS = (
    0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
    0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99,
)  # fmt: skip


def _long(
    dates: tuple[str, ...],
    locations: tuple[str, ...] = ("CD", "CD-IT"),
    levels: tuple[float, ...] = LEVELS,
) -> pd.DataFrame:
    """Daily Rt quantiles in the track's long form."""
    return pd.DataFrame(
        [
            {"location": loc, "date": d, "output_type_id": q,
             "value": 0.5 + q}
            for loc in locations
            for d in dates
            for q in levels
        ]
    )  # fmt: skip


def test_release_rt_reads_the_release_quantiles() -> None:
    """The release's daily Rt rows become hub locations and quantile
    levels; other series are left out."""
    from bdbvhub.submission.bvdrt import release_rt

    rt = release_rt(RELEASE)
    assert set(rt["location"]) == {"CD", "CD-IT"}
    assert sorted(set(rt["output_type_id"])) == [0.05, 0.25, 0.5, 0.75, 0.95]
    row = rt.loc[
        (rt["location"] == "CD-IT")
        & (rt["date"] == "2026-11-14")
        & (rt["output_type_id"] == 0.5)
    ]
    assert row["value"].tolist() == [0.912]
    assert rt["date"].max() == "2026-11-24"


def test_rt_needs_every_hub_level() -> None:
    """With the release's 5 levels nothing is written, and the note says
    which levels are missing."""
    from bdbvhub.submission.bvdrt import bvd_rt_table

    rows, notes = bvd_rt_table(
        _long(("2026-11-21",), levels=(0.05, 0.25, 0.5, 0.75, 0.95)),
        TASKS,
        "2026-11-28",
        FORECAST_DATE,
    )
    assert rows.empty
    assert any("0.01" in n and "0.99" in n for n in notes)


def test_rt_rows_are_the_saturdays_the_round_takes() -> None:
    """Each task week takes Rt on its Saturday. Other days, weeks after
    the reference week and places outside the task are left out."""
    from bdbvhub.submission.bvdrt import bvd_rt_table

    dates = ("2026-11-13", "2026-11-14", "2026-11-21", "2026-11-28",
             "2026-12-05")  # fmt: skip
    rt = _long(dates, locations=("CD", "CD-IT", "XX"))
    rows, _ = bvd_rt_table(rt, TASKS, "2026-11-28", FORECAST_DATE)
    assert set(rows["location"]) == {"CD", "CD-IT"}
    assert sorted(set(rows["target_end_date"])) == [
        "2026-11-14",
        "2026-11-21",
        "2026-11-28",
    ]
    assert len(rows) == 2 * 3 * 23
    assert set(rows["target"]) == {"wk R_t"}
    assert set(rows["forecast_date"]) == {FORECAST_DATE}


def test_rt_rows_must_not_decrease_with_the_level() -> None:
    from bdbvhub.submission.bvdrt import bvd_rt_table

    rt = _long(("2026-11-21",))
    rt.loc[rt["output_type_id"] == 0.99, "value"] = 0.0
    with pytest.raises(ValueError, match="decrease"):
        bvd_rt_table(rt, TASKS, "2026-11-28", FORECAST_DATE)


def test_an_rt_only_file_passes_the_hub_checks(tmp_path: Path) -> None:
    """A `seabbs-bvdrt` file holds only `wk R_t` rows, and the hub takes
    it with the committed metadata."""
    from bdbvhub.submission.bvdrt import MODEL_ID, bvd_rt_table
    from bdbvhub.submission.hub import write_submission

    rows, _ = bvd_rt_table(
        _long(("2026-11-14", "2026-11-21", "2026-11-28")),
        TASKS,
        "2026-12-05",
        FORECAST_DATE,
    )
    path = write_submission(rows, tmp_path, MODEL_ID)
    rep = validate_submission(
        path, Hub.load(RT_ALL), metadata_dirs=[METADATA], skip_window=True
    )
    assert [c.check for c in rep.failed] == []


def test_cli_reports_why_a_release_gives_no_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The real release has 5 levels, so the CLI writes nothing and
    fails with the reason."""
    from bdbvhub.cli import main

    code = main([
        "bvd-rt", "--release-dir", str(RELEASE), "--tasks", str(TASKS),
        "--reference-date", "2026-11-28", "--forecast-date", FORECAST_DATE,
        "--out", str(tmp_path),
    ])  # fmt: skip
    assert code == 1
    err = capsys.readouterr().err
    assert "results-3584" in err
    assert "0.01" in err
    assert not (tmp_path / "model-output").exists()


def test_cli_writes_the_rt_file(tmp_path: Path) -> None:
    """An Rt table with every hub level is written under `seabbs-bvdrt`."""
    from bdbvhub.cli import main

    rt_file = tmp_path / "rt.csv"
    _long(("2026-11-21", "2026-11-28")).to_csv(rt_file, index=False)
    out = tmp_path / "out"
    code = main([
        "bvd-rt", "--rt-file", str(rt_file), "--tasks", str(TASKS),
        "--reference-date", "2026-11-28", "--forecast-date", FORECAST_DATE,
        "--out", str(out),
    ])  # fmt: skip
    assert code == 0
    path = out / "model-output" / "seabbs-bvdrt" / "2026-11-28-seabbs-bvdrt.csv"
    table = pd.read_csv(path)
    assert len(table) == 2 * 2 * 23
    assert set(table["target"]) == {"wk R_t"}
    assert set(table["target_end_date"]) == {"2026-11-21", "2026-11-28"}
    median = table.loc[
        (table["location"] == "CD-IT")
        & (table["target_end_date"] == "2026-11-21")
        & (table["output_type_id"] == 0.5)
    ]
    assert median["value"].tolist() == [1.0]


@pytest.fixture
def in_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)


@pytest.mark.usefixtures("in_root")
def test_committed_bvdrt_metadata_is_rendered(tmp_path: Path) -> None:
    from bdbvhub.cli import main

    assert main(["metadata", "--model", "bvdrt", "--out", str(tmp_path)]) == 0
    rendered = (tmp_path / "seabbs-bvdrt.yml").read_text()
    assert rendered == (METADATA / "seabbs-bvdrt.yml").read_text()
    assert "10.5281/zenodo.20312758" in rendered
    assert "Sebastian Funk" in rendered


def test_a_round_with_no_rt_task_is_an_error() -> None:
    from bdbvhub.submission.bvdrt import bvd_rt_table

    with pytest.raises(ValueError, match="no wk R_t task"):
        bvd_rt_table(_long(("2026-10-17",)), TASKS, "2026-10-24")


def test_the_hub_checks_fail_an_rt_file_short_of_a_level(
    tmp_path: Path,
) -> None:
    """A negative control: the checks read the Rt rows."""
    from bdbvhub.submission.bvdrt import MODEL_ID, bvd_rt_table
    from bdbvhub.submission.hub import write_submission

    rows, _ = bvd_rt_table(
        _long(("2026-11-21",)), TASKS, "2026-12-05", FORECAST_DATE
    )
    rows = rows.loc[rows["output_type_id"] != 0.99]
    path = write_submission(rows, tmp_path, MODEL_ID)
    rep = validate_submission(
        path, Hub.load(RT_ALL), metadata_dirs=[METADATA], skip_window=True
    )
    assert rep.failed


def test_cli_fails_on_decreasing_quantiles(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from bdbvhub.cli import main

    rt = _long(("2026-11-21",))
    rt.loc[rt["output_type_id"] == 0.99, "value"] = 0.0
    rt_file = tmp_path / "rt.csv"
    rt.to_csv(rt_file, index=False)
    code = main([
        "bvd-rt", "--rt-file", str(rt_file), "--tasks", str(TASKS),
        "--reference-date", "2026-11-28", "--forecast-date", FORECAST_DATE,
        "--out", str(tmp_path / "out"),
    ])  # fmt: skip
    assert code == 1
    assert "decrease" in capsys.readouterr().err
