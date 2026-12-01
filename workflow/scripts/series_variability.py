"""How variable series are, and how much that differs between series.

Reads reporting triangles as increments (`location`, `reference_date`,
`report_date`, `count`) and compares sources, simulated or real, on one
set of statistics per series (a place or stratum) of final daily counts:

- change: at every third day whose trailing 7-day sum is at least `FLOOR`
  after 8 weeks of positive weekly sums, the ratio of the 7-day sum 14
  and 28 days later to it, with the sd of the 8 weekly log changes before
  it (how smooth the history was);
- the per-series IQR of the 14-day log change, and its 10%, 50% and 90%
  points across series: the spread between series a model trained on
  them has to cover;
- the same within and between outbreaks (a simulation, or a real
  source): the sd of the log IQR across an outbreak's series, and the
  10%, 50% and 90% points of the outbreaks' median IQRs, as the series of
  one real epidemic share its waves and so differ less than the series
  of many simulated ones;
- the 95% and 50% ranges of the 14- and 28-day ratios after a smooth
  history (sd of weekly log change at most `smooth`, the reference
  source's lowest third);
- weekly noise: a week's squared deviation from its neighbours' mean
  over the 1.5 times its level a Poisson count gives, whose median is
  0.45 for Poisson noise around a locally linear trend;
- phases: the share of windows rising or falling by more than
  `GROWING` a day over the next 14 days;
- completeness of the latest 7-day sum as known on its last day, and the
  delay's 50%, 90% and 99% points.

    uv run python workflow/scripts/series_variability.py sims <sims> <out.csv>
    uv run python workflow/scripts/series_variability.py germany \
        <triangle.csv> <split> <out.csv>
    uv run python workflow/scripts/series_variability.py triangle \
        <triangle.csv> <out.csv>
    uv run python workflow/scripts/series_variability.py compare <out.csv> \
        <reference>=<series.csv> [<name>=<series.csv> ...]

`sims` reads a round's `sims/` folder (daily-reporting simulations only
for completeness); `germany` the hub's triangle before `split` (states,
age groups and the country); `triangle` any long triangle as one
outbreak named after its file, as
`bdbvhub.sierra_leone_blocks.triangle` returns for the Sierra Leone line
list. Each writes one row per series; `compare` writes one row per
statistic and one column per source, smooth histories set by the first.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HISTORY = 56
"""Days of history a window needs, all with positive weekly sums."""

STEP = 3
"""Days between windows."""

FLOOR = 21
"""The smallest 7-day sum a window starts from."""

HORIZONS = (14, 28)
"""Days ahead the ratios are read."""

MIN_WINDOWS = 20
"""Windows a series needs for its IQR."""

GROWING = 0.01
"""Daily log growth over 14 days above which a window is rising."""

MIN_SERIES = 5
"""Series with an IQR an outbreak needs for their spread within it."""

MAX_LAG = 130
"""Delays beyond this many days count at it."""

SIM_TRIM = 21
"""Last days of a simulation left out, as their counts are incomplete."""

DEV_FIRST = "2021-04-06"
"""The first German reference date used, as the simulation report."""

WINDOWS = ["series", "t", "level", "history_sd", "ratio_14", "ratio_28"]
SERIES = [
    "outbreak",
    "series",
    "windows",
    "iqr_14",
    "level",
    "noise",
    "noise_weeks",
    "completeness",
    "completeness_sd",
    "delay_q50",
    "delay_q90",
    "delay_q99",
    "cases",
]


def change_windows(final: np.ndarray) -> pd.DataFrame:
    """Return the windows of a series of final daily counts.

    One row per window: its day `t`, 7-day sum `level`, the sd of the 8
    weekly log changes before it and the ratios 14 and 28 days later
    (NaN past the series' end).
    """
    y = np.asarray(final, dtype=float)
    s = np.convolve(y, np.ones(7), "valid")
    rows = []
    for t in range(HISTORY, len(s), STEP):
        past = s[t - HISTORY : t + 1 : 7]
        if past.min() <= 0 or s[t] < FLOOR:
            continue
        ahead = [
            s[t + h] / s[t] if t + h < len(s) else np.nan for h in HORIZONS
        ]
        rows.append((t, s[t], np.diff(np.log(past)).std(), *ahead))
    return pd.DataFrame(rows, columns=WINDOWS[1:], dtype=float)


def weekly_noise(final: np.ndarray) -> pd.DataFrame:
    """Return each week's level and noise index.

    The level is the mean of the week and its neighbours; the index the
    squared deviation of the week from its neighbours' mean over 1.5
    times the level, its variance for Poisson counts on a linear trend.
    """
    y = np.asarray(final, dtype=float)
    n = len(y) // 7 * 7
    w = y[len(y) - n :].reshape(-1, 7).sum(1)
    level = (w[:-2] + w[1:-1] + w[2:]) / 3
    dev = w[1:-1] - (w[:-2] + w[2:]) / 2
    keep = level > 0
    return pd.DataFrame(
        {"level": level[keep], "noise": dev[keep] ** 2 / (1.5 * level[keep])}
    )


def completeness(triangle: np.ndarray) -> np.ndarray:
    """Return the latest 7-day sum as known on its last day over its final.

    `triangle` is days by delays, increments. Every third day whose final
    7-day sum is at least `FLOOR`, 28 days from the end left out.
    """
    days, lags = triangle.shape
    cum = np.cumsum(triangle, axis=1)
    final = cum[:, -1]
    out = []
    for t in range(7, days - 28, STEP):
        known = sum(cum[t - k, min(k, lags - 1)] for k in range(7))
        total = final[t - 6 : t + 1].sum()
        if total >= FLOOR and known > 0:
            out.append(known / total)
    return np.asarray(out, dtype=float)


def _triangles(long: pd.DataFrame, trim: int) -> dict[str, np.ndarray]:
    """Return each location's days-by-delays array of a long triangle."""
    ref = pd.to_datetime(long["reference_date"])
    lag = (pd.to_datetime(long["report_date"]) - ref).dt.days
    first, days = ref.min(), (ref.max() - ref.min()).days + 1
    at = (ref - first).dt.days.to_numpy()
    lag = lag.clip(0, MAX_LAG).to_numpy()
    count = long["count"].to_numpy(dtype=float)
    out = {}
    for loc, rows in long.groupby("location").indices.items():
        tri = np.zeros((days, int(lag[rows].max()) + 1))
        np.add.at(tri, (at[rows], lag[rows]), count[rows])
        out[str(loc)] = tri[: days - trim] if trim else tri
    return out


def _quantile(by_delay: np.ndarray, p: float) -> float:
    """Return the first delay by which a share `p` is reported."""
    total = by_delay.sum()
    if total <= 0:
        return np.nan
    return float(np.argmax(np.cumsum(by_delay) / total >= p))


def series_rows(
    long: pd.DataFrame,
    outbreak: str = "",
    trim: int = 0,
    delays: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a long triangle's series statistics and windows.

    Parameters
    ----------
    long : pandas.DataFrame
        `location`, `reference_date`, `report_date` and `count`.
    outbreak : str
        The outbreak the locations belong to; a series is named
        `<outbreak>/<location>`.
    trim : int
        Last days left out.
    delays : bool
        Whether its reports are daily, so completeness and delays count.

    Returns
    -------
    tuple of pandas.DataFrame
        One row per series (`SERIES`) and one per window (`WINDOWS`).
    """
    stats, windows = [], []
    for loc, tri in _triangles(long, trim).items():
        final = tri.sum(1)
        if len(final) < HISTORY + 7:
            continue
        name = f"{outbreak}/{loc}"
        win = change_windows(final).assign(series=name)
        windows.append(win[WINDOWS])
        ratio = win["ratio_14"].to_numpy(dtype=float)
        change = np.log(ratio[ratio > 0])
        iqr = np.nan
        if len(change) >= MIN_WINDOWS:
            iqr = float(np.subtract(*np.quantile(change, [0.75, 0.25])))
        noise = weekly_noise(final)
        low = noise.loc[noise["level"].between(FLOOR, 100), "noise"]
        row = {
            "outbreak": outbreak,
            "series": name,
            "windows": len(change),
            "iqr_14": iqr,
            "level": float(win["level"].median()) if len(win) else np.nan,
            "noise": float(low.median()) if len(low) else np.nan,
            "noise_weeks": len(low),
            "cases": float(final.sum()),
        }
        if delays:
            share = np.log(completeness(tri))
            by_delay = tri.sum(0).clip(min=0)
            row |= {
                "completeness": float(np.exp(np.median(share)))
                if len(share)
                else np.nan,
                "completeness_sd": float(share.std())
                if len(share) >= MIN_WINDOWS
                else np.nan,
                "delay_q50": _quantile(by_delay, 0.5),
                "delay_q90": _quantile(by_delay, 0.9),
                "delay_q99": _quantile(by_delay, 0.99),
            }
        stats.append(row)
    return (
        pd.DataFrame(stats, columns=SERIES),
        pd.concat(windows, ignore_index=True)
        if windows
        else pd.DataFrame(columns=WINDOWS),
    )


def sims(folder: Path, every: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the series statistics and windows of a `sims/` folder.

    Each stratum of each simulation is a series, its last `SIM_TRIM` days
    left out; `every` reads every n-th batch.
    """
    stats, windows = [], []
    for path in sorted(folder.glob("counts-*.csv.gz"))[::every]:
        seed = path.name.removeprefix("counts-").removesuffix(".csv.gz")
        settings = pd.read_csv(
            folder / f"settings-{seed}.csv", low_memory=False
        )
        settings = settings.loc[:, ~settings.columns.duplicated()]
        daily = set(
            settings.loc[settings["report_days"] == "daily", "outbreak"]
        )
        counts = pd.read_csv(path)
        counts = counts.loc[counts["timestep"] == "day"]
        for outbreak, rows in counts.groupby("outbreak"):
            s, w = series_rows(
                rows,
                outbreak=str(outbreak),
                trim=SIM_TRIM,
                delays=str(outbreak).rsplit("-", 1)[0] in daily,
            )
            stats.append(s)
            windows.append(w)
    return (
        pd.concat(stats, ignore_index=True),
        pd.concat(windows, ignore_index=True),
    )


def germany(triangle: Path, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the German development half's series statistics and windows.

    Reference dates from `DEV_FIRST` to the day before `split`: the
    country, each state and each age group.
    """
    from nowcastgermany.data import hub_changes

    wide = pd.read_csv(triangle)
    wide = wide.loc[(wide["date"] >= DEV_FIRST) & (wide["date"] < split)]
    wide = wide.loc[(wide["location"] == "DE") | (wide["age_group"] == "00+")]
    long = hub_changes(wide).rename(columns={"change": "count"})
    ref = pd.to_datetime(long["date"])
    long = long.assign(
        location=long["location"] + "/" + long["age_group"],
        reference_date=ref,
        report_date=ref + pd.to_timedelta(long["delay"], unit="D"),
    )
    return series_rows(long, outbreak="germany")


def _range(x: pd.Series, lower: float, upper: float) -> float:
    """Return the width between two quantiles, NaN with no values."""
    x = x.dropna()
    if not len(x):
        return np.nan
    return float(np.subtract(*np.quantile(x, [upper, lower])))


def smooth_edge(windows: pd.DataFrame) -> float:
    """Return the sd of weekly log change a third of windows are below."""
    return float(
        windows.dropna(subset=["ratio_14"])["history_sd"].quantile(1 / 3)
    )


def summary(stats: pd.DataFrame, windows: pd.DataFrame, smooth: float) -> dict:
    """Return one source's statistics, smooth histories at most `smooth`."""
    iqr = stats["iqr_14"].dropna()
    noise = stats.loc[stats["noise_weeks"] >= 5, "noise"].dropna()
    win = windows.dropna(subset=["ratio_14"])
    calm = win.loc[win["history_sd"] <= smooth]
    calm_28 = windows.loc[windows["history_sd"] <= smooth, "ratio_28"]
    change = np.log(win.loc[win["ratio_14"] > 0, "ratio_14"])
    out = {"series": len(stats), "series_with_iqr": len(iqr)}
    for p in (10, 50, 90):
        out[f"iqr_14_q{p}"] = (
            float(iqr.quantile(p / 100)) if len(iqr) else np.nan
        )
    by = np.log(iqr).groupby(stats.loc[iqr.index, "outbreak"].fillna(""))
    several = by.size() >= MIN_SERIES
    out["outbreaks"] = int(by.ngroups)
    out["within_outbreak_sd_log_iqr"] = (
        float(by.std()[several].median()) if several.any() else np.nan
    )
    middle = np.exp(by.median())
    for p in (10, 50, 90):
        out[f"outbreak_iqr_14_q{p}"] = (
            float(middle.quantile(p / 100)) if len(middle) else np.nan
        )
    for p in (10, 50, 90):
        out[f"noise_q{p}"] = (
            float(noise.quantile(p / 100)) if len(noise) else np.nan
        )
    out |= {
        "windows": len(win),
        "smooth_share": float((win["history_sd"] <= smooth).mean()),
        "smooth_ratio_14_range_95": _range(calm["ratio_14"], 0.025, 0.975),
        "smooth_ratio_14_range_50": _range(calm["ratio_14"], 0.25, 0.75),
        "smooth_ratio_28_range_95": _range(calm_28, 0.025, 0.975),
        "ratio_14_range_95": _range(win["ratio_14"], 0.025, 0.975),
        "ratio_14_range_50": _range(win["ratio_14"], 0.25, 0.75),
        "rising": float((change > 14 * GROWING).mean()),
        "falling": float((change < -14 * GROWING).mean()),
        "level_q50": float(win["level"].median()),
        "level_q90": float(win["level"].quantile(0.9)),
    }
    for col in ("completeness", "completeness_sd", "delay_q50", "delay_q90"):
        x = stats[col].dropna()
        out[f"{col}_median"] = float(x.median()) if len(x) else np.nan
    x = stats["delay_q99"].dropna()
    out["delay_q99_median"] = float(x.median()) if len(x) else np.nan
    return out


def compare(
    sources: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
) -> pd.DataFrame:
    """Return the sources' statistics side by side.

    One row per statistic and one column per source; smooth histories
    are the first source's lowest third (`smooth_edge`).
    """
    smooth = smooth_edge(next(iter(sources.values()))[1])
    table = pd.DataFrame(
        {name: summary(s, w, smooth) for name, (s, w) in sources.items()}
    )
    return table.rename_axis("statistic").reset_index()


def _windows_path(out: str) -> Path:
    """Return where the windows of the series file `out` go."""
    path = Path(out)
    return path.with_name(path.name.replace(".csv", ".windows.csv"))


def _write(rows: tuple[pd.DataFrame, pd.DataFrame], out: str) -> None:
    """Write the series file `out` and its windows beside it."""
    rows[0].to_csv(out, index=False, float_format="%.5g")
    rows[1].to_csv(_windows_path(out), index=False, float_format="%.5g")
    print(f"{len(rows[0])} series, {len(rows[1])} windows -> {out}")


def main(argv: list[str]) -> None:
    """Run a command from the command line."""
    match argv:
        case ["sims", folder, out, *every]:
            _write(sims(Path(folder), int(every[0]) if every else 1), out)
        case ["germany", triangle, split, out]:
            _write(germany(Path(triangle), split), out)
        case ["triangle", triangle, out]:
            rows = series_rows(pd.read_csv(triangle), Path(triangle).stem)
            _write(rows, out)
        case ["compare", out, *named]:
            sources = {}
            for arg in named:
                name, path = arg.split("=", 1)
                sources[name] = (
                    pd.read_csv(path),
                    pd.read_csv(_windows_path(path)),
                )
            compare(sources).to_csv(out, index=False, float_format="%.4g")
            print(f"comparison -> {out}")
        case _:
            raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
