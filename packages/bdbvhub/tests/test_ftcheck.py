"""The BDBV foundation-model check runs Chronos-3 with the active-zone rule."""

import pytest

pytest.importorskip("jax")


def test_chronos_models_take_the_active_zone_rule_and_others_do_not():
    from bdbvhub.ftcheck import check_model
    from nowcastfoundation.forecaster import active_zone_rule

    cases, weeks, recent = active_zone_rule()
    zero = check_model("foundation_zeroshot")
    assert (
        zero.active_zone_cases,
        zero.active_zone_weeks,
        zero.active_zone_recent_weeks,
    ) == (cases, weeks, recent)
    walk = check_model("randomwalknowcast")
    assert not hasattr(walk, "active_zone_cases")


def test_the_check_key_moves_with_the_active_zone_rule(tmp_path):
    import sys
    from pathlib import Path

    root = Path(__file__).parents[3]
    sys.path.insert(0, str(root / "workflow"))
    from flowlib import scoring

    conf = (
        tmp_path / "packages" / "nowcastfoundation" / "config" / "finetune.toml"
    )
    conf.parent.mkdir(parents=True, exist_ok=True)
    conf.write_text('hash = "a"\nactive_zone_cases = 20\n')
    one = scoring.ft_check_key(tmp_path)
    conf.write_text('hash = "b"\nactive_zone_cases = 20\n')
    assert scoring.ft_check_key(tmp_path) == one
    conf.write_text('hash = "b"\nactive_zone_cases = 10\n')
    assert scoring.ft_check_key(tmp_path) != one
    # The check's code is what bdbvhub.ftcheck imports, with the config.
    files = scoring.ft_check_code()
    assert "packages/nowcastbdbv/config/backtest.toml" in files
    assert any(f.endswith("nowcastfoundation/forecaster.py") for f in files)


def _quantiles():
    import pandas as pd

    rows = []
    for model, med in (("a", 10.0), ("b", 20.0)):
        for loc in ("CD", "CD-IT"):
            for wb in (-1, 0):
                for k, week in enumerate(("2026-11-01", "2026-11-08")):
                    rows.append(
                        {
                            "model": model,
                            "target": "complete",
                            "origin": "2026-11-15",
                            "location": loc,
                            "target_end_date": week,
                            "weeks_back": wb,
                            "q5": med / 2,
                            "q25": med * 0.8,
                            "q50": med + k,
                            "q75": med * 1.2,
                            "q95": med * 2,
                            "reported": 5.0,
                            "truth": 10.0 + 2 * k,
                        }
                    )
    return pd.DataFrame(rows)


def test_calibration_gives_median_over_truth_and_reported_and_coverage():
    from bdbvhub.reporting.ftcheck_report import calibration

    got = calibration(_quantiles()).set_index(["model", "level", "weeks_back"])
    a = got.loc[("a", "national", 0)]
    # Medians 10 and 11 against truth 10 and 12, reported 5 each week.
    assert a["median_over_truth"] == pytest.approx(21 / 22)
    assert a["median_over_reported"] == pytest.approx(21 / 10)
    assert a["coverage_90"] == 1.0
    b = got.loc[("b", "province", -1)]
    # The 90% interval, 10 to 40, covers truth 10 and 12.
    assert b["coverage_90"] == 1.0
    assert b["median_over_truth"] == pytest.approx(41 / 22)
    assert set(got.index.get_level_values("level")) == {"national", "province"}


def test_roughness_compares_week_to_week_changes_with_the_truth_s():
    import numpy as np

    from bdbvhub.reporting.ftcheck_report import roughness

    got = roughness(_quantiles()).set_index(["model", "level"])
    # log1p(11) - log1p(10) for the medians, log1p(12) - log1p(10) for truth.
    med = np.log1p(11) - np.log1p(10)
    truth = np.log1p(12) - np.log1p(10)
    assert got.loc[("a", "national"), "median"] == pytest.approx(med)
    assert got.loc[("a", "national"), "truth"] == pytest.approx(truth)


def test_weeks_with_nothing_reported_have_no_ratio_to_it():
    import numpy as np

    from bdbvhub.reporting.ftcheck_report import calibration

    q = _quantiles().assign(reported=0.0)
    got = calibration(q)
    assert got["median_over_reported"].isna().all()
    assert np.isfinite(got["median_over_truth"]).all()


def test_the_page_carries_the_explorer_s_styles_and_data(tmp_path):
    # The explorer needs the docs stylesheet (legend swatches, the shaded
    # incomplete weeks) and its data in the shape it reads.
    import json
    from pathlib import Path

    import pandas as pd

    from bdbvhub.reporting.ftcheck_report import write_report
    from bdbvhub.reporting.ftcheck_scores import final_quantiles
    from nowcasteval.explorer import QUANTILE_COLUMNS

    root = Path(__file__).parents[3]
    ids = {"a": "randomwalknowcast", "b": "foundation"}
    q = _quantiles().replace({"model": ids})
    target = pd.DataFrame(
        {
            "kind": "real",
            "vintage": "2026-11-22",
            "location": ["CD", "CD-IT"] * 2,
            "target_end_date": ["2026-11-01"] * 2 + ["2026-11-08"] * 2,
            "total": [10, 5, 12, 6],
            "location_name": ["DRC", "Ituri"] * 2,
        }
    )
    skill = {
        "relative_crps": [1.0, 0.9],
        "relative_log_crps": [1.0, 0.9],
        "n": [8, 8],
        "rounds": [1, 1],
    }
    tables = {
        "overall": pd.DataFrame({"model": list(ids.values()), **skill}),
        "by_weeks_back": pd.DataFrame(
            {"model": list(ids.values()), "weeks_back": [0, 0], **skill}
        ),
        "quantiles": q,
        "forecasts": final_quantiles(_samples()),
        "blocks": pd.DataFrame(),
        "target": target,
    }
    out = write_report(
        tables, tmp_path / "p.html", "randomwalknowcast", "slots-abcdef", root
    )
    page = out.read_text()
    css = (root / "docs" / "stylesheets" / "extra.css").read_text()
    assert ".explorer" in css
    assert css in page
    assert "data-md-color-scheme" in page
    assert "bdbvExplorer" in page or "explorer" in page
    data = json.loads((tmp_path / "p-data" / "explorer.json").read_text())
    assert len(data["models"]) == 2
    row = data["rows"][0] if "rows" in data else data["q"][0]
    assert len(row) == 4 + len(QUANTILE_COLUMNS)
    # The overall skill, for the run's progress figure.
    overall = pd.read_csv(tmp_path / "p-data" / "overall.csv")
    assert list(overall["model"]) == list(ids.values())
    assert list(overall["relative_crps"]) == [1.0, 0.9]


def _samples():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(1)
    rows = []
    for model in ("randomwalknowcast", "foundation"):
        for week in ("2026-11-08", "2026-11-15", "2026-11-22"):
            for k, v in enumerate(rng.poisson(100, 200)):
                rows.append(
                    {
                        "model": model,
                        "origin": "2026-11-15",
                        "location": "CD",
                        "target_end_date": week,
                        "sample": k + 1,
                        "value": float(v),
                    }
                )
    return pd.DataFrame(rows)


def test_the_explorer_shows_each_model_s_final_count_forecast():
    # Every forecast week, complete or not, once, with the quantiles of
    # the model's own final-count draws (as the this-round page).
    import numpy as np

    from bdbvhub.reporting.ftcheck_report import explorer_quantiles
    from bdbvhub.reporting.ftcheck_scores import final_quantiles
    from nowcasteval.explorer import QUANTILE_COLUMNS

    s = _samples()
    got = explorer_quantiles(
        final_quantiles(s), {"randomwalknowcast": "Random walk nowcast"}
    )
    keys = ["model", "reference_date", "location", "target_end_date"]
    assert not got.duplicated(keys).any()
    assert set(got["target_end_date"]) == {
        "2026-11-08",
        "2026-11-15",
        "2026-11-22",
    }
    one = got.loc[
        (got["model"] == "Random walk nowcast")
        & (got["target_end_date"] == "2026-11-22")
    ].iloc[0]
    own = s.loc[
        (s["model"] == "randomwalknowcast")
        & (s["target_end_date"] == "2026-11-22"),
        "value",
    ]
    assert one["q50"] == np.quantile(own, 0.5)
    assert set(QUANTILE_COLUMNS) <= set(got.columns)
    assert bool(one["ours"])
    assert one["reference_date"] == "2026-11-15"


def _target(tasks, later=("2026-12-31",)):
    """A target table with each task's release and the releases `later`."""
    import pandas as pd

    vintages = [t.vintage for t in tasks] + list(later)
    return pd.DataFrame({"kind": "real", "vintage": vintages})


def test_the_forecast_reads_the_backtest_config_it_is_given(monkeypatch):
    from bdbvhub import cli, ftcheck

    seen = {}

    def stop(_data, config):
        seen["config"] = config
        raise RuntimeError("stop")

    monkeypatch.setattr(ftcheck, "release_tasks", stop)
    with pytest.raises(RuntimeError, match="stop"):
        cli.main(
            [
                "ft-check",
                "forecast",
                "--model",
                "randomwalknowcast",
                "--config",
                "ablation.toml",
                "--out",
                "out",
            ]
        )
    assert seen["config"] == "ablation.toml"


def test_a_check_forecast_resumes_from_the_releases_it_wrote(
    tmp_path, monkeypatch
):
    # A restart loses at most the release in hand.
    from types import SimpleNamespace

    import pandas as pd

    from bdbvhub import ftcheck
    from nowcasteval.nowcast import ReleaseForecasts

    tasks = [
        SimpleNamespace(vintage=v, kind="real")
        for v in ("2026-10-01", "2026-10-08", "2026-10-15")
    ]
    monkeypatch.setattr(
        ftcheck, "release_tasks", lambda *_: (tasks, _target(tasks), None, None)
    )
    monkeypatch.setattr(ftcheck, "check_model", lambda *_: object())
    done = []

    def forecast_releases(some, _target, _models):
        (task,) = some
        if task.vintage == "2026-10-08" and "killed" not in done:
            done.append("killed")
            raise KeyboardInterrupt
        done.append(task.vintage)
        row = {"model": "m", "origin": task.vintage}
        return ReleaseForecasts(
            pd.DataFrame([{**row, "status": "forecast", "reason": ""}]),
            pd.DataFrame([{**row, "value": 1.0}]),
            pd.DataFrame(columns=["model", "origin"]),
            pd.DataFrame(columns=["model", "origin"]),
        )

    monkeypatch.setattr(ftcheck, "forecast_releases", forecast_releases)
    out = tmp_path / "m@key"
    with pytest.raises(KeyboardInterrupt):
        ftcheck.forecast("m", tmp_path, out)
    got = ftcheck.forecast("m", tmp_path, out)
    # The first release was kept; the run went on from the second.
    assert done == ["2026-10-01", "killed", "2026-10-08", "2026-10-15"]
    assert list(got.runs["origin"]) == [
        "2026-10-01",
        "2026-10-08",
        "2026-10-15",
    ]
    back = ftcheck.read([out])
    assert list(back.samples["origin"]) == list(got.samples["origin"])


def test_a_check_forecast_s_shards_then_the_whole_write_what_one_does(
    tmp_path, monkeypatch
):
    # Each shard forecasts its share of the releases into the release
    # folders; the whole forecast after them forecasts nothing more.
    from types import SimpleNamespace

    import pandas as pd

    from bdbvhub import ftcheck
    from nowcasteval.nowcast import ReleaseForecasts

    vintages = ("2026-10-01", "2026-10-08", "2026-10-15", "2026-10-22")
    tasks = [SimpleNamespace(vintage=v, kind="real") for v in vintages]
    monkeypatch.setattr(
        ftcheck, "release_tasks", lambda *_: (tasks, _target(tasks), None, None)
    )
    monkeypatch.setattr(ftcheck, "check_model", lambda *_: object())
    done = []

    def forecast_releases(some, _target, _models):
        (task,) = some
        done.append(task.vintage)
        row = {"model": "m", "origin": task.vintage}
        return ReleaseForecasts(
            pd.DataFrame([{**row, "status": "forecast", "reason": ""}]),
            pd.DataFrame([{**row, "value": 1.0}]),
            pd.DataFrame(columns=["model", "origin"]),
            pd.DataFrame(columns=["model", "origin"]),
        )

    monkeypatch.setattr(ftcheck, "forecast_releases", forecast_releases)
    whole = ftcheck.forecast("m", tmp_path, tmp_path / "one")
    done.clear()
    out = tmp_path / "sharded"
    for k in range(3):
        ftcheck.forecast("m", tmp_path, out, shard=(k, 3))
    assert sorted(done) == list(vintages)
    done.clear()
    got = ftcheck.forecast("m", tmp_path, out)
    assert done == []
    pd.testing.assert_frame_equal(got.samples, whole.samples)
    pd.testing.assert_frame_equal(got.runs, whole.runs)


def test_the_cli_passes_a_check_forecast_s_shard(monkeypatch):
    from bdbvhub import cli, ftcheck

    seen = {}
    monkeypatch.setattr(ftcheck, "forecast", lambda *_a, **k: seen.update(k))
    shard = ["--shard", "1/4"]
    cli.main(["ft-check", "forecast", "--model", "m", "--out", "o", *shard])
    assert seen["shard"] == (1, 4)


@pytest.mark.parametrize("given", ["1/", "x", "4/4"])
def test_a_bad_check_forecast_shard_is_an_error(given):
    from bdbvhub import cli

    args = ["ft-check", "forecast", "--model", "m", "--out", "o"]
    with pytest.raises(SystemExit):
        cli.main([*args, "--shard", given])


def _stub_releases(monkeypatch, vintages, samples):
    """Stub the check's tasks and model: `samples(vintage)` per release."""
    from types import SimpleNamespace

    import pandas as pd

    from bdbvhub import ftcheck
    from nowcasteval.nowcast import ReleaseForecasts

    tasks = [SimpleNamespace(vintage=v, kind="real") for v in vintages]
    monkeypatch.setattr(
        ftcheck, "release_tasks", lambda *_: (tasks, _target(tasks), None, None)
    )
    monkeypatch.setattr(ftcheck, "check_model", lambda *_: object())

    def forecast_releases(some, _target, _models):
        (task,) = some
        row = {"model": "m", "origin": task.vintage}
        return ReleaseForecasts(
            pd.DataFrame([{**row, "status": "forecast", "reason": ""}]),
            samples(task.vintage).assign(**row),
            pd.DataFrame(columns=["model", "origin"]),
            pd.DataFrame(columns=["model", "origin"]),
        )

    monkeypatch.setattr(ftcheck, "forecast_releases", forecast_releases)


def test_a_check_forecast_keeps_one_copy_of_each_release(tmp_path, monkeypatch):
    # The release folders are the forecasts: nothing is written twice.
    import pandas as pd

    from bdbvhub import ftcheck

    vintages = ("2026-10-01", "2026-10-08", "2026-10-15")
    _stub_releases(
        monkeypatch,
        vintages,
        lambda _: pd.DataFrame([{"location": "CD", "value": 1.0}]),
    )
    out = tmp_path / "m@key"
    for k in range(2):
        ftcheck.forecast("m", tmp_path, out, shard=(k, 2))
    got = ftcheck.forecast("m", tmp_path, out)
    assert not list(out.glob("release-*.csv.gz"))
    assert sorted(p.name for p in (out / ftcheck.RELEASES).iterdir()) == list(
        vintages
    )
    back = ftcheck.read([out])
    pd.testing.assert_frame_equal(back.samples, got.samples)
    assert list(back.runs["origin"]) == list(vintages)


def test_the_check_reads_a_folder_of_stacked_forecasts_too(tmp_path):
    # Folders written before the release folders were the forecasts.
    import pandas as pd

    from bdbvhub import ftcheck
    from nowcasteval.nowcast import ReleaseForecasts

    row = {"model": "m", "origin": "2026-10-01"}
    run = ReleaseForecasts(
        pd.DataFrame([{**row, "status": "forecast", "reason": ""}]),
        pd.DataFrame([{**row, "location": "CD", "value": 1.0}]),
        pd.DataFrame(columns=["model", "origin"]),
        pd.DataFrame(columns=["model", "origin"]),
    )
    run.write(tmp_path / "old")
    back = ftcheck.read([tmp_path / "old"])
    pd.testing.assert_frame_equal(back.samples, run.samples)


def test_a_hub_check_forecast_keeps_only_the_hub_s_places_and_weeks(
    tmp_path, monkeypatch
):
    # The Ebola unit and skill read the country and provinces on the
    # hub's horizons (`devunit.hub_weeks`), so the zones and other weeks
    # are not kept.
    import pandas as pd

    from bdbvhub import ftcheck
    from bdbvhub.devunit import hub_weeks, round_of

    def samples(vintage):
        ref = pd.Timestamp(round_of(vintage))
        return pd.DataFrame(
            [
                {
                    "location": loc,
                    "target_end_date": f"{ref + pd.Timedelta(weeks=h):%F}",
                    "sample": s,
                    "value": float(s),
                }
                for loc in ("CD", "CD-IT", "CD-IT-01")
                for h in range(-8, 6)
                for s in (1, 2)
            ]
        )

    vintages = ("2026-10-01", "2026-10-08")
    _stub_releases(monkeypatch, vintages, samples)
    full = ftcheck.forecast("m", tmp_path, tmp_path / "full")
    hub_dir = tmp_path / "hub"
    ftcheck.forecast("m", tmp_path, hub_dir, shard=(0, 2), hub_only=True)
    hub = ftcheck.forecast("m", tmp_path, hub_dir, hub_only=True)
    back = ftcheck.read([hub_dir]).samples
    assert set(back["location"]) == {"CD", "CD-IT"}
    want = hub_weeks(full.samples).reset_index(drop=True)
    pd.testing.assert_frame_equal(back, want, check_dtype=False)
    pd.testing.assert_frame_equal(
        hub.samples.reset_index(drop=True), want, check_dtype=False
    )


def test_the_cli_passes_a_hub_check_forecast(monkeypatch):
    from bdbvhub import cli, ftcheck

    seen = {}
    monkeypatch.setattr(ftcheck, "forecast", lambda *_a, **k: seen.update(k))
    args = ["ft-check", "forecast", "--model", "m", "--out", "o"]
    cli.main(args)
    assert seen["hub_only"] is False
    cli.main([*args, "--hub-only"])
    assert seen["hub_only"] is True


def _one_release(task):
    """A model's forecast of one release, as `forecast_releases` gives."""
    import pandas as pd

    from nowcasteval.nowcast import ReleaseForecasts

    row = {"model": "m", "origin": task.vintage}
    return ReleaseForecasts(
        pd.DataFrame([{**row, "status": "forecast", "reason": ""}]),
        pd.DataFrame([{**row, "value": 1.0}]),
        pd.DataFrame(columns=["model", "origin"]),
        pd.DataFrame(columns=["model", "origin"]),
    )


def test_the_latest_release_is_forecast_once_a_later_one_comes(
    tmp_path, monkeypatch
):
    # The latest release has nothing to score against, so it has no
    # folder; once the data gain a later release, it is forecast.
    from types import SimpleNamespace

    from bdbvhub import ftcheck

    vintages = ["2026-10-01", "2026-10-08", "2026-10-15"]
    tasks = [SimpleNamespace(vintage=v, kind="real") for v in vintages]
    data = {"target": _target(tasks, later=())}
    monkeypatch.setattr(
        ftcheck, "release_tasks", lambda *_: (tasks, data["target"], None, None)
    )
    monkeypatch.setattr(ftcheck, "check_model", lambda *_: object())
    done = []

    def forecast_releases(some, _target, _models):
        (task,) = some
        done.append(task.vintage)
        return _one_release(task)

    monkeypatch.setattr(ftcheck, "forecast_releases", forecast_releases)
    out = tmp_path / "m@key"
    got = ftcheck.forecast("m", tmp_path, out)
    assert done == vintages[:2]
    assert list(got.runs["origin"]) == vintages[:2]
    assert (
        sorted(p.name for p in (out / ftcheck.RELEASES).iterdir())
        == (vintages[:2])
    )
    tasks.append(SimpleNamespace(vintage="2026-10-22", kind="real"))
    data["target"] = _target(tasks, later=())
    done.clear()
    got = ftcheck.forecast("m", tmp_path, out)
    assert done == ["2026-10-15"]
    assert list(got.runs["origin"]) == vintages


def test_an_empty_release_folder_is_forecast_again(tmp_path, monkeypatch):
    # A folder written for a release when it had no later one holds no
    # forecasts, so it is made again.
    from types import SimpleNamespace

    import pandas as pd

    from bdbvhub import ftcheck
    from nowcasteval.nowcast import ReleaseForecasts

    vintages = ["2026-10-01", "2026-10-08"]
    tasks = [SimpleNamespace(vintage=v, kind="real") for v in vintages]
    monkeypatch.setattr(
        ftcheck, "release_tasks", lambda *_: (tasks, _target(tasks), None, None)
    )
    monkeypatch.setattr(ftcheck, "check_model", lambda *_: object())
    done = []

    def forecast_releases(some, _target, _models):
        (task,) = some
        done.append(task.vintage)
        return _one_release(task)

    monkeypatch.setattr(ftcheck, "forecast_releases", forecast_releases)
    out = tmp_path / "m@key"
    _one_release(tasks[0]).write(out / ftcheck.RELEASES / vintages[0])
    empty = pd.DataFrame(columns=["model", "origin"])
    ReleaseForecasts(
        pd.DataFrame(columns=["origin", "model", "status", "reason"]),
        empty,
        empty,
        empty,
    ).write(out / ftcheck.RELEASES / vintages[1])
    got = ftcheck.forecast("m", tmp_path, out)
    assert done == [vintages[1]]
    assert list(got.runs["origin"]) == vintages
