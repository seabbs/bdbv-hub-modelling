"""The deterministic sim-QC check of a round (`sim-qc`)."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).parents[3]
from sim_rounds import sim_dir  # noqa: E402

# The grid sets no sim QC thresholds: the round's QC records each
# simulation's summaries and excludes none.
GRID_FILE = yaml.safe_load((ROOT / "workflow" / "config.yaml").read_text())[
    "simulate"
]["grid_file"]
GRID = yaml.safe_load((ROOT / GRID_FILE).read_text())


def test_the_grid_sets_no_thresholds():
    assert "qc" not in GRID


def test_the_round_s_check_is_recorded(tmp_path):
    sims = tmp_path / "r1" / "sims"
    sims.mkdir(parents=True)
    sim_dir(sims)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "nowcastfoundation.finetune.qc",
            str(tmp_path / "r1"),
        ],
        cwd=ROOT,
        check=True,
    )
    qc = tmp_path / "r1" / "qc"
    assert sorted(p.name for p in qc.iterdir()) == ["input.csv", "summary.txt"]
    table = pd.read_csv(qc / "input.csv")
    assert len(table) == 4
    assert (table["withdrawn_share"] >= 0).all()
    assert "summarised 4 simulations" in (qc / "summary.txt").read_text()


def test_the_qc_lists_every_structure_factor():
    from nowcastfoundation.finetune.qc import CELL

    for factor in (
        "delay_strata_noise",
        "delay_change_strata",
        "delay_change_switch",
        "delay_counts",
        "bursts",
        "ascertainment_change_strata",
        "ascertainment_change_switch",
        "ascertainment_counts",
        "incubation_change_strata",
        "incubation_change_switch",
    ):
        assert factor in CELL
        assert factor in GRID["factors"]
    # Each process's combination from the shared menu (`temporal`).
    for factor in (
        "rt_change",
        "ascertainment_change",
        "incubation_change",
        "delay_change",
    ):
        assert factor in CELL


def test_withdrawals_do_not_count_as_negative_delays(tmp_path):
    # Each day 100 cases on the day and 10 at 3 days, 60 withdrawn at 40
    # days: the delays are the reported cases', the withdrawals apart.
    from nowcastfoundation.finetune.qc import summaries

    rows = []
    for i in range(14):
        ref = pd.Timestamp("2026-01-01") + pd.Timedelta(days=i)
        for delay, count in ((0, 100), (3, 10), (40, -60)):
            rep = ref + pd.Timedelta(days=delay)
            rows.append(
                {
                    "outbreak": "1-0001-1",
                    "timestep": "day",
                    "location": "P01",
                    "reference_date": ref.strftime("%Y-%m-%d"),
                    "report_date": rep.strftime("%Y-%m-%d"),
                    "count": count,
                }
            )
    pd.DataFrame(rows).to_csv(tmp_path / "counts-1.csv.gz", index=False)
    pd.DataFrame({"outbreak": ["1-0001"], "revisions": ["yes"]}).to_csv(
        tmp_path / "settings-1.csv", index=False
    )
    row = summaries(tmp_path).iloc[0]
    assert abs(row["delay_mean_days"] - 30 / 110) < 1e-9
    assert row["reported_within_7d"] == 1.0
    assert row["delay_q99_days"] == 3
    assert abs(row["withdrawn_share"] - 60 / 50) < 1e-9
