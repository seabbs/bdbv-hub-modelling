"""Record one round of simulations' summaries.

Summarises each simulation of `ROUND_DIR/sims` (`summaries`): cases,
strata with cases, the largest week-on-week rise in weekly cases by
reference date, the reporting delay and the share of reported cases
later withdrawn (revisions and over-reporting bursts). The delay
summaries are of the net count at each delay, net withdrawals dropped
(as `flowlib.delay_structure`), so a withdrawal is not a case reported
at a long delay; the withdrawals are `withdrawn_share`. The grid sets no
thresholds, so no simulation is excluded.

Records the table and a one-line summary in `ROUND_DIR/qc/`.
Simulations are never deleted. The workflow's `sim_qc` rule runs it:

    uv run sim-qc ROUND_DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nowcastfoundation.finetune import delay_quantile, simulations

CELL = [
    "strata",
    "n_places",
    "n_ages",
    "spread",
    "trajectory",
    "rt_change",
    "delay_family",
    "delay_form",
    "delay_change",
    "report_days",
    "shocks",
    "mixing",
    "imports",
    "seeding",
    "observation",
    "obs_strata",
    "delay_places",
    "strata_link",
    "delay_jitter",
    "delay_strata_noise",
    "delay_change_strata",
    "delay_change_switch",
    "delay_counts",
    "bursts",
    "revisions",
    "withdrawals",
    "correction_release",
    "one_offs",
    "problem_spread",
    "quality_change",
    "quality_change_strata",
    "ascertainment_change",
    "ascertainment_change_strata",
    "ascertainment_change_switch",
    "ascertainment_counts",
    "incubation_change",
    "incubation_change_strata",
    "incubation_change_switch",
]


def summaries(sim_dir: Path) -> pd.DataFrame:
    """Return one row per simulation: its cell and count summaries."""
    settings = pd.concat(
        pd.read_csv(p) for p in sorted(sim_dir.glob("settings-*.csv"))
    ).set_index("outbreak")
    rows = []
    for path in sorted(sim_dir.glob("counts-*.csv.gz")):
        counts = pd.read_csv(path)
        counts["simulation"] = simulations(counts["outbreak"])
        for simulation, c in counts.groupby("simulation"):
            ref = pd.to_datetime(c["reference_date"])
            delay = (pd.to_datetime(c["report_date"]) - ref).dt.days
            w = c["count"].to_numpy(float)
            # Net count by delay, net withdrawals dropped.
            by_delay = c["count"].groupby(delay).sum().clip(lower=0)
            reported = float(by_delay.sum())
            at = by_delay.index.to_numpy()
            per_draw = c.groupby("outbreak")["count"].sum()
            week = ref.dt.to_period("W")
            weekly = (
                c.assign(week=week).groupby(["outbreak", "week"])["count"].sum()
            )
            first = weekly.loc[per_draw.index[0]]
            growth = np.diff(np.log(first.to_numpy(float) + 1))
            s: Any = (
                settings.loc[simulation] if simulation in settings.index else {}
            )
            rows.append(
                {
                    "simulation": simulation,
                    **{
                        k: s.get(k) for k in CELL if k in getattr(s, "index", s)
                    },
                    "draws": per_draw.size,
                    "cases_median": float(per_draw.median()),
                    "cases_min": float(per_draw.min()),
                    "cases_max": float(per_draw.max()),
                    "strata_with_cases": c["location"].nunique(),
                    "weeks": int(first.size),
                    "peak_weekly": float(first.max()),
                    "max_weekly_log_growth": float(growth.max())
                    if growth.size
                    else np.nan,
                    "delay_mean_days": float((at * by_delay).sum() / reported)
                    if reported > 0
                    else np.nan,
                    "delay_q99_days": delay_quantile(by_delay, 0.99),
                    "reported_within_7d": float(
                        by_delay[at <= 7].sum() / reported
                    )
                    if reported > 0
                    else np.nan,
                    "withdrawn_share": float(-w[w < 0].sum() / w.sum()),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    """Check the round and record everything in its qc/ directory."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("round_dir", type=Path)
    args = parser.parse_args()
    qc = args.round_dir / "qc"
    qc.mkdir(parents=True, exist_ok=True)
    table = summaries(args.round_dir / "sims")
    table.to_csv(qc / "input.csv", index=False)
    (qc / "summary.txt").write_text(
        f"sim QC summarised {len(table)} simulations"
    )
    print((qc / "summary.txt").read_text())


if __name__ == "__main__":
    main()
