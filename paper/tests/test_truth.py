import numpy as np
import pandas as pd
import pytest

from paperfigs.truth import attach_truth, rolling_truth


def _obs() -> pd.DataFrame:
    # Two vintages a week apart; the count for 1 Jan grows between them.
    d = pd.Timestamp
    return pd.DataFrame(
        {
            "study": "ebola",
            "location": "loc01",
            "target_date": [d("2024-01-01"), d("2024-01-01"), d("2024-01-08")],
            "as_of_date": [d("2024-01-05"), d("2024-01-12"), d("2024-01-12")],
            "value": [3.0, 5.0, 2.0],
        }
    )


def test_truth_is_latest_release_within_d_days() -> None:
    t = rolling_truth(_obs(), delay_days=6).set_index("target_date")
    # 1 Jan + 6 days = 7 Jan: the 5 Jan release is the latest by then.
    assert t.loc[pd.Timestamp("2024-01-01"), "truth"] == 3.0
    t = rolling_truth(_obs(), delay_days=11).set_index("target_date")
    assert t.loc[pd.Timestamp("2024-01-01"), "truth"] == 5.0


def test_truth_is_missing_until_d_days_have_passed() -> None:
    t = rolling_truth(_obs(), delay_days=6).set_index("target_date")
    # 8 Jan + 6 = 14 Jan is after the last release (12 Jan).
    assert np.isnan(t.loc[pd.Timestamp("2024-01-08"), "truth"])


def test_attach_truth_replaces_the_truth_column() -> None:
    fc = pd.DataFrame(
        {
            "study": "ebola",
            "model": "m",
            "location": "loc01",
            "origin_date": pd.Timestamp("2024-01-08"),
            "target_date": [
                pd.Timestamp("2024-01-01"),
                pd.Timestamp("2024-01-08"),
            ],
            "horizon": [-1, 0],
            "quantile_level": np.nan,
            "sample_id": [0, 0],
            "value": [1.0, 1.0],
            "truth": np.nan,
        }
    )
    out = attach_truth(fc, rolling_truth(_obs(), delay_days=11))
    assert out["truth"].iloc[0] == 5.0
    assert np.isnan(out["truth"].iloc[1])
    assert list(out.columns) == list(fc.columns)


def test_negative_delay_fails() -> None:
    with pytest.raises(ValueError, match="delay_days"):
        rolling_truth(_obs(), delay_days=-1)


def test_truth_keeps_strata_apart() -> None:
    obs = pd.concat(
        [
            _obs().assign(stratum="a"),
            _obs().assign(stratum="b", value=[1.0, 1.0, 1.0]),
        ]
    )
    t = rolling_truth(obs, delay_days=11)
    assert set(t["stratum"]) == {"a", "b"}
    one = t.loc[
        (t["stratum"] == "b") & (t["target_date"] == pd.Timestamp("2024-01-01"))
    ]
    assert one["truth"].item() == 1.0


def test_delay_can_differ_by_location() -> None:
    obs = pd.concat([_obs(), _obs().assign(location="loc02")])
    delays = pd.Series({"loc01": 6, "loc02": 11})
    t = rolling_truth(obs, delay_days=delays)
    jan1 = t.loc[t["target_date"] == pd.Timestamp("2024-01-01")]
    got = jan1.set_index("location")["truth"]
    assert got["loc01"] == 3.0
    assert got["loc02"] == 5.0


def test_per_location_delay_needs_every_location() -> None:
    with pytest.raises(ValueError, match="loc01"):
        rolling_truth(_obs(), delay_days=pd.Series({"loc02": 6}))


def _releases() -> pd.DataFrame:
    # Week 2026-01-03 as reported by releases 10 and 30 days later, and a
    # second place whose releases stop early.
    return pd.DataFrame(
        {
            "study": "ebola",
            "location": ["A", "A", "B"],
            "target_date": pd.to_datetime(["2026-01-03"] * 3),
            "as_of_date": pd.to_datetime(
                ["2026-01-13", "2026-02-02", "2026-01-13"]
            ),
            "value": [5.0, 9.0, 4.0],
        }
    )


def test_first_after_takes_the_first_release_past_d() -> None:
    before = rolling_truth(_releases(), 20).set_index("location")["truth"]
    after = rolling_truth(_releases(), 20, first_after=True)
    assert before["A"] == 5.0
    assert after.set_index("location").loc["A", "truth"] == 9.0


def test_a_location_whose_releases_stop_early_has_no_truth() -> None:
    truth = rolling_truth(_releases(), 20).set_index("location")["truth"]
    assert pd.isna(truth["B"])


def _old_rolling_truth(
    observations: pd.DataFrame,
    delay_days: int | pd.Series,
    first_after: bool = False,
) -> pd.DataFrame:
    """`rolling_truth` as it was before the shared rule, frozen."""
    keys = ["study", "location", "stratum", "target_date"]
    obs = observations.copy()
    if "stratum" not in obs.columns:
        obs["stratum"] = "all"
    if isinstance(delay_days, pd.Series):
        days = obs["location"].map(delay_days).astype(int)
    else:
        days = pd.Series(delay_days, index=obs.index)
    obs["cutoff"] = obs["target_date"] + pd.to_timedelta(days, unit="D")
    latest = obs.groupby(["study", "location"])["as_of_date"].transform("max")
    if first_after:
        known = obs.loc[obs["as_of_date"] >= obs["cutoff"]]
        known = known.sort_values("as_of_date").drop_duplicates(keys)
    else:
        known = obs.loc[obs["as_of_date"] <= obs["cutoff"]]
        known = known.sort_values("as_of_date").drop_duplicates(
            keys, keep="last"
        )
    targets = obs.assign(final=latest).drop_duplicates(keys)
    out = targets.loc[:, [*keys, "cutoff", "final"]].merge(
        known.loc[:, [*keys, "value"]], on=keys, how="left"
    )
    out["truth"] = out["value"].where(out["final"] >= out["cutoff"])
    return out.loc[:, [*keys, "truth"]].sort_values(keys, ignore_index=True)


def _random_obs(seed: int) -> pd.DataFrame:
    """Weekly releases of three places whose releases end on different days.

    Place `c` has rows only for some releases, and the strata split `a`.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for loc, last in (("a", 20), ("b", 14), ("c", 17)):
        for stratum in ("all",) if loc != "a" else ("s1", "s2"):
            for r in range(last):
                as_of = pd.Timestamp("2026-01-02") + pd.Timedelta(weeks=r)
                if loc == "c" and rng.random() < 0.3:
                    continue
                for w in range(r + 1):
                    target = pd.Timestamp("2025-12-27") + pd.Timedelta(weeks=w)
                    rows.append(
                        (loc, stratum, target, as_of, float(rng.integers(50)))
                    )
    return pd.DataFrame(
        rows,
        columns=["location", "stratum", "target_date", "as_of_date", "value"],
    ).assign(study="synthetic")


@pytest.mark.parametrize("first_after", [False, True])
@pytest.mark.parametrize(
    "delay", [0, 9, 21, pd.Series({"a": 13, "b": 30, "c": 4})]
)
def test_the_scoring_truth_is_unchanged_by_the_shared_rule(
    first_after, delay
) -> None:
    for seed in range(3):
        obs = _random_obs(seed)
        # One target, so the frozen rule's keys less `target`.
        got = rolling_truth(obs, delay, first_after=first_after).drop(
            columns="target"
        )
        want = _old_rolling_truth(obs, delay, first_after=first_after)
        pd.testing.assert_frame_equal(got, want)


def test_the_scoring_truth_takes_the_shared_rule(monkeypatch) -> None:
    import nowcastutils.truth as shared

    calls = []
    real = shared.truth_release

    def spy(*args, **kwargs):
        calls.append(kwargs.get("first_after", False))
        return real(*args, **kwargs)

    monkeypatch.setattr(shared, "truth_release", spy)
    rolling_truth(_obs(), delay_days=6)
    rolling_truth(_obs(), delay_days=6, first_after=True)
    assert calls == [False, True]


def test_whole_counts_keep_their_type_when_nothing_is_masked() -> None:
    obs = _obs().assign(value=[3, 5, 2])
    # By 4 days on each date has a release, and the last is on time.
    got = rolling_truth(obs, delay_days=4).drop(columns="target")
    want = _old_rolling_truth(obs, delay_days=4)
    assert got["truth"].notna().all()
    pd.testing.assert_frame_equal(got, want)
