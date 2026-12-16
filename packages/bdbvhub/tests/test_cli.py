from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import pandas as pd
import pytest

from bdbvhub.cli import main
from nowcasteval import plots

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
DATA = ROOT / "tests" / "fixtures" / "data"


@pytest.fixture
def in_root(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    # The vintages used here are in the past, and a forecast date cannot
    # follow its reference date.
    monkeypatch.setattr(
        "bdbvhub.submission.hub.run_date",
        lambda *_: dt.date(2026, 8, 1),
    )
    old = Path.cwd()
    os.chdir(ROOT)
    yield
    os.chdir(old)


def _written(out: Path) -> pd.DataFrame:
    files = list(out.rglob("*.csv"))
    assert len(files) == 1
    return pd.read_csv(files[0])


@pytest.mark.slow
@pytest.mark.usefixtures("in_root")
def test_cli_nowcast_writes_a_walk_s_stored_zones(tmp_path: Path) -> None:
    # The submission forecasts a walk from its unpacked stored fit, whose
    # zone run gives the file's zones.
    from bdbvhub.store import store as st
    from nowcastbdbv.data.tidy import load_daily, load_delays, load_target
    from nowcastbdbv.data.zones import load_zone_data
    from nowcasteval.backtest import load_config

    config = load_config("packages/nowcastbdbv/config/backtest.toml")
    origin = "2026-10-17"
    tasks = st.origin_tasks(
        load_target(DATA), load_delays(DATA), config, load_daily(DATA),
        load_zone_data(DATA),
    )  # fmt: skip
    root = tmp_path / "store"
    stored = st.fit("randomwalk", tasks[origin], {}, "c")
    st.write_fit(root, stored)
    keys = st.current_keys({origin: tasks[origin]}, ["randomwalk"], {}, "c")
    fit = tmp_path / "fit"
    assert st.unpack(root, keys, "randomwalk", origin, fit)[0] == "ok"
    out = tmp_path / "sub"
    args = ["--data", str(DATA), "--vintage", origin, "--out", str(out)]
    assert main(["nowcast", "--config", "randomwalk", "--fit", str(fit),
                 *args]) == 0  # fmt: skip
    table = _written(out)
    level = table["location"].str.count("-")
    zones = table.loc[level == 2]
    side = json.loads((out / "zones.json").read_text())
    assert side["zones"] is True
    assert side["n_zones"] == zones["location"].nunique()
    assert side["note"] == ""
    keys = ["location", "target_end_date", "output_type_id"]
    got = zones.set_index(keys)["value"].sort_index()
    want = stored.zones.loc[
        stored.zones["target_end_date"].isin(set(zones["target_end_date"]))
    ].rename(columns={"sample": "output_type_id"})
    want = want.set_index(keys)["value"].sort_index()
    assert got.index.equals(want.index)
    assert (got.to_numpy() == want.round().clip(lower=0).to_numpy()).all()
    # Zones need not sum to their provinces; national is their sum.
    provs = table.loc[level == 1]
    keys = ["output_type_id", "target_end_date"]
    nat = table.loc[level == 0].set_index(keys)["value"]
    assert (nat == provs.groupby(keys)["value"].sum().reindex(nat.index)).all()


@pytest.mark.usefixtures("in_root")
def test_cli_nowcast_says_when_a_fit_s_own_zones_are_stale(
    tmp_path: Path,
) -> None:
    fit = tmp_path / "fit"
    args = ["--data", str(DATA), "--vintage", "2026-10-17"]
    assert (
        main(["fit", "--config", "randomwalk", *args, "--out", str(fit)]) == 0
    )
    # Zone samples of another week: none for the task's target dates.
    pd.DataFrame(
        {
            "location": ["CD-NK-BE"],
            "target_end_date": ["2020-01-04"],
            "sample": [0],
            "value": [1.0],
        }
    ).to_csv(fit / "zones.csv.gz", index=False)
    out = tmp_path / "sub"
    nowcast = ["nowcast", "--config", "randomwalk", "--fit", str(fit), *args]
    assert main([*nowcast, "--out", str(out)]) == 0
    assert (_written(out)["location"].str.count("-") < 2).all()
    assert "zone" in (out / "handled.json").read_text()
    side = json.loads((out / "zones.json").read_text())
    assert side["zones"] is False
    assert side["n_zones"] == 0
    assert "zone" in side["note"]


@pytest.mark.usefixtures("in_root")
def test_cli_nowcast_without_zone_data_skips_zones(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    for f in DATA.iterdir():
        if f.name != "daily_zones.csv.gz":
            (data / f.name).symlink_to(f)
    out = tmp_path / "sub"
    assert main(["nowcast", "--data", str(data), "--out", str(out)]) == 0
    assert (_written(out)["location"].str.count("-") < 2).all()
    assert "zone" in (out / "handled.json").read_text()
    side = json.loads((out / "zones.json").read_text())
    assert side["zones"] is False
    assert side["n_zones"] == 0
    assert "zone" in side["note"]


def test_forecast_draws_trajectories_ribbons_and_median() -> None:
    import matplotlib.pyplot as plt

    weeks = ["2026-10-03", "2026-10-10", "2026-10-17"]
    samples = pd.DataFrame(
        {
            "target_end_date": weeks * 100,
            "sample": [s for s in range(1, 101) for _ in weeks],
            "value": [float(s + i) for s in range(100) for i in range(3)],
        }
    )
    fig, ax = plt.subplots()
    plots.draw_forecast(ax, samples, "C0", "", "randomwalk")
    # One faint line per sample, plus the median.
    faint = [ln for ln in ax.lines if (ln.get_alpha() or 1) < 0.5]
    assert len(faint) == 100
    assert sum(ln.get_label() == "randomwalk" for ln in ax.lines) == 1
    # 50% and 90% ribbons.
    assert len(ax.collections) == 2
    plt.close(fig)


def test_plot_scores_by_truth() -> None:
    scores = pd.read_csv(FIXTURES / "nowcast-scores.csv")
    scores = scores.rename(columns={"origin": "vintage"})
    fig = plots.plot_scores_by_truth(scores, models=["randomwalk"])
    assert len(fig.axes) == 1
    own = scores.loc[scores["model"] == "randomwalk"]
    assert len(fig.axes[0].lines) == own["vintage"].nunique()


@pytest.mark.slow
@pytest.mark.usefixtures("in_root", "flat_model")
def test_cli_lopo_writes_scores_for_mask_aware_models(tmp_path: Path) -> None:
    from test_backtest import _MaskAware

    from nowcastutils.base import _REGISTRY, register_model

    register_model("mask_aware", _MaskAware, "Test model.", replace=True)
    try:
        args = [
            "backtest",
            "--data",
            str(DATA),
            "--lopo",
            "--results",
            str(tmp_path / "res"),
            "--output",
            str(tmp_path / "out"),
        ]
        assert main([*args, "--models", "randomwalk", "mask_aware"]) == 0
    finally:
        _REGISTRY.pop("mask_aware")
    scores = pd.read_csv(tmp_path / "res" / "lopo-scores.csv")
    assert set(scores["model"]) == {"mask_aware"}
    # LOPO runs its models here, on `[samples] backtest` draws.
    from nowcasteval.backtest import load_config

    cfg = load_config(
        ROOT / "packages" / "nowcastbdbv" / "config" / "backtest.toml"
    )
    assert set(scores["n_samples"]) == {cfg.score_samples}
    assert (tmp_path / "out" / "lopo-forecasts.csv.gz").exists()
    # The development backtest is not rerun.
    assert not (tmp_path / "res" / "nowcast-scores.csv").exists()


def test_host_devices_cover_the_chains(monkeypatch: pytest.MonkeyPatch) -> None:
    from bdbvhub.cli import host_devices

    monkeypatch.setenv("XLA_FLAGS", "--xla_foo=1")
    host_devices(4)
    flags = os.environ["XLA_FLAGS"]
    assert "--xla_foo=1" in flags
    assert "--xla_force_host_platform_device_count=4" in flags
    # A larger count already set is kept.
    monkeypatch.setenv("XLA_FLAGS", "--xla_force_host_platform_device_count=8")
    host_devices(4)
    assert os.environ["XLA_FLAGS"] == "--xla_force_host_platform_device_count=8"


def test_host_devices_takes_effect_after_importing_the_package() -> None:
    # Importing the package must not start JAX, or the device count set
    # by `host_devices` before a fit comes too late and chains run one
    # after another.
    code = (
        "from bdbvhub.cli import host_devices\n"
        "host_devices(3)\n"
        "import jax\n"
        "print(jax.local_device_count())\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "XLA_FLAGS"}
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert out.stdout.strip().splitlines()[-1] == "3"


@pytest.mark.usefixtures("in_root")
def test_cli_fit_task_carries_the_delay_files_for_the_lag() -> None:
    # A live fit sees every earlier delay file, so it uses the empirical
    # publication lag, not the prior.
    import argparse

    from bdbvhub.cli import _task
    from nowcastrenewal.forecaster import vintage_inputs
    from nowcastrenewal.model import MAIN

    args = argparse.Namespace(
        vintage="latest",
        reference_date=None,
        data=str(DATA),
        backtest_config="packages/nowcastbdbv/config/backtest.toml",
    )
    task, _ = _task(args)
    assert task.delay_history is not None
    assert task.delay_history["vintage"].nunique() >= 2
    assert task.target_history is not None
    assert task.target_history["vintage"].nunique() >= 3
    assert vintage_inputs(task, MAIN).release_pairs is not None


@pytest.mark.usefixtures("in_root")
def test_stored_samples_keep_numeric_values_without_our_forecasts(
    tmp_path: Path,
) -> None:
    # Guards the dtypes of a backtest with no development forecasts.
    import argparse

    import numpy as np

    from bdbvhub.cli import _stored
    from nowcastbdbv.data.tidy import load_target
    from nowcasteval.backtest import run_forecasts
    from nowcasteval.scoring import energy_scores
    from nowcastrenewal.forecaster import DELAY_SUMMARY_FILE

    args = argparse.Namespace(
        data=str(DATA), results=str(tmp_path), store=str(tmp_path / "none")
    )
    # With no fits loaded and no hub files there are no stored samples or
    # delays, and the empty samples are still numeric.
    empty, none = _stored(args, load_target(DATA), run_forecasts([], []))
    assert none.empty
    assert empty.empty
    assert empty["value"].dtype == np.float64
    # Hub files in the data directory: our 2026-11-07 submission.
    data = tmp_path / "data"
    data.mkdir()
    for f in DATA.iterdir():
        (data / f.name).symlink_to(f)
    sub = FIXTURES / "hub-submissions" / "model-output" / "seabbs-renewal"
    hub = data / "hub-submissions" / "model-output" / "seabbs-renewal"
    hub.mkdir(parents=True)
    for f in sub.iterdir():
        (hub / f.name).symlink_to(f)
    args.data = str(data)
    learnt = pd.DataFrame(
        {"model": ["renewal", "randomwalknowcast"], "vintage": "2026-10-24"}
    )
    learnt.to_csv(tmp_path / DELAY_SUMMARY_FILE, index=False)
    stored, delays = _stored(args, load_target(DATA), run_forecasts([], []))
    # Only the fitted models' delays are stored ones.
    assert set(delays["model"]) == {"renewal"}
    assert not stored.empty
    assert stored["value"].dtype == np.float64
    one = stored.loc[stored["vintage"] == stored["vintage"].max()]
    truth = one[["location", "target_end_date"]].drop_duplicates()
    energy = energy_scores(
        one.assign(origin="o"), truth.assign(truth=1.0), unit=["origin"]
    )
    assert np.isfinite(energy["log_energy"]).all()


@pytest.mark.usefixtures("in_root")
def test_backtest_of_fitted_models_only_points_to_the_fit_store(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["backtest", "--data", str(DATA), "--models", "renewal"]
    out = ["--results", str(tmp_path), "--output", str(tmp_path)]
    assert main([*args, *out]) == 1
    assert "task bdbvhub:fit-store" in capsys.readouterr().err


@pytest.mark.usefixtures("in_root")
def test_cli_fit_store_plans_fits_and_loads(
    flat_model: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from nowcastutils import base

    factory = base._REGISTRY[flat_model].factory

    class Broken:
        name = "broken"

        def forecast(self, task: object) -> pd.DataFrame:
            del task
            raise RuntimeError("no fit")

    monkeypatch.setattr(
        base,
        "_REGISTRY",
        {
            "flat": base.ModelSpec("flat", factory, "Fitted.", fitted=True),
            "broken": base.ModelSpec("broken", Broken, "Fails.", fitted=True),
        },
    )
    store, matrix = tmp_path / "store", tmp_path / "matrix.json"
    plan = ["fit-store", "plan", "--store", str(store), "--out", str(matrix)]
    assert main(plan) == 0
    missing = json.loads(matrix.read_text())["include"]
    assert {m["model"] for m in missing} == {"flat", "broken"}
    fit = ["fit-store", "fit", "--store", str(store), "--origin", "2026-10-24"]
    assert main([*fit, "--model", "flat"]) == 0
    assert main([*fit, "--model", "broken"]) == 1
    assert main([*fit, "--model", "renewal"]) == 1
    assert main(plan) == 0
    assert len(json.loads(matrix.read_text())["include"]) == len(missing) - 2
    res = tmp_path / "res"
    load = ["fit-store", "load", "--store", str(store), "--results", str(res)]
    assert main(load) == 0
    # 2026-10-24 is a development origin.
    dev = pd.read_csv(res / "forecasts.csv.gz")
    assert set(dev["vintage"]) == {"2026-10-24"}
    status = json.loads((res / "fit-store.json").read_text())
    assert [s["failed"] for s in status if s["model"] == "broken"].count(
        True
    ) == 1


@pytest.mark.slow
@pytest.mark.usefixtures("in_root")
def test_cli_nowcast_forecasts_a_later_round_from_an_older_vintage(
    tmp_path: Path,
) -> None:
    out = tmp_path / "sub"
    args = ["nowcast", "--vintage", "2026-10-24", "--out", str(out)]
    assert main([*args, "--reference-date", "2026-11-07"]) == 0
    table = _written(out)
    assert set(table["reference_date"]) == {"2026-11-07"}
    assert table["target_end_date"].max() == "2026-11-28"
    handled = json.loads((out / "handled.json").read_text())
    assert "round 2026-11-07 forecast from the 2026-10-24 release" in handled


def test_concat_results_keeps_every_partial(tmp_path: Path) -> None:
    from nowcastutils.files import write_csv

    parts = [tmp_path / "block-0", tmp_path / "block-1"]
    for part in parts:
        part.mkdir()
        write_csv(
            pd.DataFrame({"model": ["randomwalk", "randomwalknowcast"]}).assign(
                part=part.name
            ),
            part / "scores.csv.gz",
        )
    write_csv(pd.DataFrame({"truth": [1]}), parts[0] / "only.csv")
    out = tmp_path / "results"
    assert main(["concat-results", "--out", str(out), *map(str, parts)]) == 0
    scores = pd.read_csv(out / "scores.csv.gz")
    assert list(scores["part"]) == ["block-0"] * 2 + ["block-1"] * 2
    assert len(pd.read_csv(out / "only.csv")) == 1


def test_digest_prints_the_backtest_digest(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from bdbvhub.store.digest import backtest_digest

    args = ["digest", "--root", str(ROOT), "--text", "cell"]
    assert main([*args, "--with", "results"]) == 0
    key = capsys.readouterr().out.strip()
    assert key == backtest_digest(ROOT, extra=["results"], text="cell")


def test_chunk_splits_in_order_into_contiguous_blocks() -> None:
    from bdbvhub.cli import chunk

    items = list("abcdefg")
    parts = [chunk(items, f"{k}/3") for k in range(3)]
    assert parts == [list("abc"), list("de"), list("fg")]
    assert chunk(items, "0/1") == items
    assert chunk(items[:2], "2/3") == []
    for bad in ("3/3", "x", "1/0"):
        with pytest.raises(ValueError, match="chunk"):
            chunk(items, bad)


def chunk_of(items: tuple[str, ...], k: int, n: int) -> list[str]:
    from bdbvhub.cli import chunk

    return chunk(items, f"{k}/{n}")


@pytest.mark.usefixtures("in_root")
def test_backtest_scores_the_complete_target_on_the_truth_delay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from bdbvhub import cli
    from nowcastbdbv import backtest as bdbv_bt
    from nowcasteval import backtest as bt
    from nowcasteval.nowcast import resolve_truth_delay

    def development(*args: object, **kwargs: object) -> pd.DataFrame:
        del args, kwargs
        return pd.DataFrame({"model": []})

    seen: dict[str, object] = {}

    def release(*args: object, **kwargs: object) -> None:
        del args
        seen.update(kwargs)
        raise SystemExit(0)

    monkeypatch.setattr(bdbv_bt, "run_development", development)
    monkeypatch.setattr(
        cli, "_stored", lambda *_: (pd.DataFrame(), pd.DataFrame())
    )
    monkeypatch.setattr(cli, "release_backtest", release)
    out = ["--results", str(tmp_path), "--output", str(tmp_path)]
    args = ["backtest", "--data", str(DATA)]
    with pytest.raises(SystemExit):
        main([*args, "--models", "randomwalk", *out])
    config = bt.load_config("packages/nowcastbdbv/config/backtest.toml")
    target = pd.read_csv(DATA / "target.csv")
    assert seen["truth_delay"] == resolve_truth_delay(config, target)


@pytest.mark.usefixtures("in_root")
def test_score_scores_the_complete_target_on_the_truth_delay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import argparse

    from bdbvhub import cli
    from nowcastbdbv.data.tidy import load_delays
    from nowcasteval import backtest as bt
    from nowcasteval.nowcast import (
        ReleaseBacktest,
        ReleaseForecasts,
        resolve_truth_delay,
    )

    seen: dict[str, object] = {}

    def scored(*args: object, **kwargs: object) -> ReleaseBacktest:
        del args
        seen.update(kwargs)
        empty = pd.DataFrame()
        return ReleaseBacktest(empty, empty, empty, empty, empty)

    monkeypatch.setattr(
        cli, "_stored", lambda *_: (pd.DataFrame(), pd.DataFrame())
    )
    monkeypatch.setattr(cli, "score_releases", scored)
    config = bt.load_config("packages/nowcastbdbv/config/backtest.toml")
    target = pd.read_csv(DATA / "target.csv")
    args = argparse.Namespace(data=str(DATA), results=str(tmp_path))
    empty = ReleaseForecasts(*(pd.DataFrame() for _ in range(4)))
    delays = load_delays(DATA)
    cli._release_scores(
        args, config, target, delays, tmp_path, pd.DataFrame(), empty
    )
    delay = resolve_truth_delay(config, target)
    assert seen["truth_delay"] == delay
    written = json.loads((tmp_path / "nowcast-truth.json").read_text())
    assert written == {"truth_delay": delay}


def test_concat_results_keeps_one_copy_of_shared_tables(
    tmp_path: Path,
) -> None:
    from nowcastutils.files import write_csv

    parts = [tmp_path / "a", tmp_path / "b"]
    for part in parts:
        part.mkdir()
        write_csv(pd.DataFrame({"truth": [1, 2]}), part / "truth.csv")
        write_csv(pd.DataFrame({"x": [1]}), part / "scores.csv")
    out = tmp_path / "results"
    args = ["concat-results", "--out", str(out), "--dedupe", "truth.csv"]
    assert main([*args, "--", *map(str, parts)]) == 0
    assert len(pd.read_csv(out / "truth.csv")) == 2
    assert len(pd.read_csv(out / "scores.csv")) == 2


def test_zone_backtest_with_no_stored_zone_run_writes_empty_files(
    tmp_path: Path,
) -> None:
    # The zone backtest scores the stored zone runs; with none
    # loaded, as for a block of origins with none, its files are empty.
    names = ["zone-scores.csv", "zone-energy.csv", "zone-quantiles.csv"]
    outs = [
        "--data", str(DATA),
        "--store", str(tmp_path / "store"),
        "--results", str(tmp_path / "results"),
        "--out", str(tmp_path / names[0]),
        "--energy-out", str(tmp_path / names[1]),
        "--quantiles-out", str(tmp_path / names[2]),
        "--draws-out", str(tmp_path / "zone-draws.csv.gz"),
    ]  # fmt: skip
    assert main(["zone-backtest", "--chunk", "0/3", *outs]) == 0
    assert all((tmp_path / n).exists() for n in names)


def test_concat_results_skips_empty_parts(tmp_path: Path) -> None:
    from nowcastutils.files import write_csv

    parts = [tmp_path / "a", tmp_path / "b"]
    for part in parts:
        part.mkdir()
    write_csv(pd.DataFrame(), parts[0] / "zone-scores.csv")
    write_csv(pd.DataFrame({"x": [1]}), parts[1] / "zone-scores.csv")
    out = tmp_path / "results"
    assert main(["concat-results", "--out", str(out), *map(str, parts)]) == 0
    assert len(pd.read_csv(out / "zone-scores.csv")) == 1


def test_digest_of_one_model(capsys: pytest.CaptureFixture[str]) -> None:
    from bdbvhub.store.digest import model_digest

    assert main(["digest", "--root", str(ROOT), "--model", "randomwalk"]) == 0
    key = capsys.readouterr().out.strip()
    assert key == model_digest("randomwalk", ROOT)
    assert key != model_digest("renewal", ROOT)


def test_fit_store_plan_takes_origins(tmp_path: Path) -> None:
    from bdbvhub.cli import main

    out, keys = tmp_path / "matrix.json", tmp_path / "keys.json"
    rc = main(
        [
            "fit-store",
            "plan",
            "--store",
            str(tmp_path / "store"),
            "--models",
            "renewal",
            "--origins",
            "2026-11-08",
            "--out",
            str(out),
            "--keys",
            str(keys),
        ]
    )
    assert rc == 0
    planned = json.loads(out.read_text())["include"]
    assert [(p["model"], p["origin"]) for p in planned] == [
        ("renewal", "2026-11-08")
    ]
    assert [k.rsplit("/", 1)[0] for k in json.loads(keys.read_text())] == [
        "renewal/2026-11-08"
    ]


def test_fit_store_plan_refuses_an_origin_it_does_not_fit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 2026-08-18 and 2026-10-09 come before the first origin. Planning
    # one silently gave "0 of 0 fits to make", which `await_fits` read as
    # all present.
    from bdbvhub.cli import main

    args = ["fit-store", "plan", "--store", str(tmp_path / "store")]
    args += ["--models", "renewal", "--origins", "2026-10-09"]
    assert main(args) == 1
    assert "2026-10-09" in capsys.readouterr().err


def test_fit_store_unpack_says_when_the_store_has_no_fit(
    tmp_path: Path,
) -> None:
    from bdbvhub.cli import main

    args = ["fit-store", "unpack", "--store", str(tmp_path / "store")]
    args += ["--model", "renewal", "--origin", "2026-11-08"]
    assert main([*args, "--out", str(tmp_path / "fit")]) == 3
    assert not (tmp_path / "fit").exists()


def _outside_repo(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Return a working directory with the config and no `data/`."""
    import shutil

    for config in (
        "config",
        "packages/bdbvhub/config",
        "packages/nowcastbdbv/config",
        "packages/nowcastgermany/config",
    ):
        shutil.copytree(ROOT / config, tmp_path / config)
    env = {**os.environ, "BDBV_DATA_DIR": str(ROOT / "tests/fixtures/data")}
    return tmp_path, env


def test_loaders_follow_bdbv_data_dir_after_the_cli_starts(
    tmp_path: Path,
) -> None:
    # A new process: the conftest sets this one's loader default itself.
    cwd, env = _outside_repo(tmp_path)
    code = (
        "from bdbvhub.cli import main\n"
        "from nowcastbdbv.data.tidy import load_locations\n"
        "main(['--version'])\n"
        "print(len(load_locations()))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert int(out.stdout.split()[-1]) > 0


@pytest.mark.slow
def test_the_smoke_fit_runs_with_no_data_dir(tmp_path: Path) -> None:
    cwd, env = _outside_repo(tmp_path)
    sampler = '{"num_chains": 1, "num_warmup": 5, "num_samples": 5}'
    out = subprocess.run(
        [
            sys.executable, "-m", "bdbvhub.cli", "fit",
            "--model", "renewal", "--config", "main",
            "--sampler-json", sampler, "--out", str(tmp_path / "fit"),
        ],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )  # fmt: skip
    assert out.returncode == 0, out.stderr[-2000:]
    assert (tmp_path / "fit").is_dir()


@pytest.mark.parametrize(
    ("argv", "attr", "path"),
    [
        (["backtest"], "data", ""),
        (["compare-hub"], "data", ""),
        (["compare-hub"], "hub_dir", "/hub-submissions"),
    ],
)
def test_data_defaults_follow_bdbv_data_dir(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], attr: str, path: str
) -> None:
    from bdbvhub.cli import build_parser

    monkeypatch.setenv("BDBV_DATA_DIR", "elsewhere")
    args = build_parser().parse_args(argv)
    assert getattr(args, attr) == f"elsewhere{path}"


@pytest.mark.slow
@pytest.mark.usefixtures("in_root")
def test_cli_fit_store_archives_what_each_model_submits(
    flat_model: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from bdbvhub.store import store
    from nowcastutils import base
    from nowcastutils.hierarchy import province_of

    flat = base._REGISTRY[flat_model].factory

    class Zoned(flat):  # type: ignore[misc, valid-type]
        """A model with zone samples of its own: each province's first."""

        reads_zones = True

        def forecast(self, task):  # type: ignore[no-untyped-def]
            out = super().forecast(task)
            final = out
            if "as_of" in final:
                final = final.loc[final["as_of"].isna()]
            first: dict[str, str] = {}
            rows = [out]
            for zone in task.zone_codes:
                prov = final.loc[final["location"] == province_of(zone)]
                if prov.empty:
                    continue
                keep = first.setdefault(province_of(zone), zone) == zone
                rows.append(
                    prov.assign(location=zone, value=prov["value"] * keep)
                )
            return pd.concat(rows, ignore_index=True)

    monkeypatch.setitem(
        base._REGISTRY,
        "flat",
        base.ModelSpec("flat", Zoned, "Fitted.", fitted=True),
    )
    monkeypatch.setattr(store, "code_digest", lambda *_: "c")
    origin, ref = "2026-10-24", "2026-10-31"
    root = tmp_path / "store"
    fit = ["fit-store", "fit", "--store", str(root), "--origin", origin]
    # The store holds the random walk as it holds a fitted model.
    for model in ("flat", "randomwalknowcast"):
        assert main([*fit, "--model", model]) == 0
    out = tmp_path / "archive" / "candidates.csv.gz"
    args = ["fit-store", "archive", "--store", str(root), "--out", str(out)]
    when = ["--origin", origin, "--reference-date", ref]
    models = ["--models", "flat", "randomwalknowcast"]
    assert main([*args, *when, *models]) == 0
    table = pd.read_csv(out)
    assert set(table["model"]) == {"flat", "randomwalknowcast"}
    assert set(table["vintage"]) == {origin}
    assert set(table["reference_date"]) == {ref}
    assert table["current"].all()
    # Health zones, as each model would submit them.
    zones = table.loc[table["location"].str.count("-") == 2]
    assert set(zones["model"]) == {"flat", "randomwalknowcast"}
    # The random walk on a nowcast is the file the submission writes from
    # its stored forecast, as `candidate.sh` does.
    walk = ["--model", "randomwalknowcast", "--origin", origin]
    fit_dir = tmp_path / "fit"
    unpack = ["fit-store", "unpack", "--store", str(root), *walk]
    assert main([*unpack, "--out", str(fit_dir)]) == 0
    sub = tmp_path / "sub"
    nowcast = [
        "nowcast", "--model", "randomwalknowcast",
        "--config", "randomwalknowcast", "--fit", str(fit_dir),
        "--vintage", origin, "--reference-date", ref,
    ]  # fmt: skip
    assert main([*nowcast, "--out", str(sub)]) == 0
    submitted = _written(sub)
    archived = table.loc[table["model"] == "randomwalknowcast"]
    pd.testing.assert_frame_equal(
        archived[list(submitted.columns)].reset_index(drop=True),
        submitted,
        check_dtype=False,
    )
    # An origin that is not a real one, or none, is an error.
    assert main([*args, "--origin", "2020-01-04"]) == 1
    assert main(args) == 1
    # A candidate that is not archived fails the command, but the others
    # are written.
    out.unlink()
    broken = ["--models", "flat", "renewal"]
    assert main([*args, *when, *broken]) == 1
    assert set(pd.read_csv(out)["model"]) == {"flat"}


def _stored_fit(
    store: Path, weeks: list[str], locations: Sequence[str] = ("CD",)
) -> None:
    from bdbvhub.store import store as st

    rows = pd.concat(
        pd.DataFrame(
            {
                "model": "renewal",
                "kind": "real",
                "vintage": "2026-10-17",
                "reference_date": "2026-10-24",
                "location": loc,
                "target_end_date": weeks,
                "sample": 1,
                "value": 5.0,
                "as_of": None,
                "horizon": range(len(weeks)),
            }
        )
        for loc in locations
    )
    meta = {"model": "renewal", "origin": "2026-10-17", "key": "k1"}
    st.write_fit(
        store,
        st.StoredFit(
            {**meta, "commit": "c", "status": "ok"},
            rows,
            pd.DataFrame(),
            pd.DataFrame(),
        ),
    )


def test_stored_samples_take_every_week_of_the_stored_fit(
    tmp_path: Path,
) -> None:
    # The fit store fits the whole origin task (six weeks back and the next
    # round), and `fit-store load` cuts forecasts.csv.gz to the backtest's
    # weeks. The release backtest runs the baselines on the whole task, so
    # it must score the fitted models on their whole fit too.
    import argparse
    import json

    from bdbvhub.cli import _stored
    from nowcastbdbv.data.tidy import load_target

    weeks = ["2026-09-12", "2026-09-19", "2026-09-26", "2026-10-03"]
    store = tmp_path / "store"
    _stored_fit(store, weeks)
    results = tmp_path / "results"
    results.mkdir()
    (results / "fit-store.json").write_text(
        json.dumps(
            [
                {
                    "model": "renewal",
                    "origin": "2026-10-17",
                    "key": "k1",
                    "used": "k1",
                    "commit": "c",
                    "current": True,
                    "failed": [],
                }
            ]
        )
    )
    trimmed = pd.DataFrame(
        {
            "model": "renewal",
            "kind": "real",
            "vintage": "2026-10-17",
            "location": "CD",
            "target_end_date": weeks[2:],
            "sample": 1,
            "value": 5.0,
            "as_of": None,
        }
    )
    args = argparse.Namespace(
        data=str(DATA), results=str(results), store=str(store)
    )
    stored, _ = _stored(args, load_target(DATA), trimmed)
    assert sorted(stored["target_end_date"].astype(str)) == weeks
    # With no store checked out, the backtest forecasts are used.
    args.store = str(tmp_path / "missing")
    stored, _ = _stored(args, load_target(DATA), trimmed)
    assert sorted(stored["target_end_date"].astype(str)) == weeks[2:]


def test_stored_samples_leave_out_the_stored_fits_zones(
    tmp_path: Path,
) -> None:
    # A stored fit holds its zones too, as many rows as every province
    # over. The release backtest scores the provinces and the nation only,
    # so the zones are left out as the fits are read.
    import argparse
    import json

    from bdbvhub.cli import _stored
    from nowcastbdbv.data.tidy import load_target

    store = tmp_path / "store"
    _stored_fit(store, ["2026-10-03"], ["CD", "CD-BC", "CD-BC-01"])
    results = tmp_path / "results"
    results.mkdir()
    (results / "fit-store.json").write_text(
        json.dumps([{"model": "renewal", "origin": "2026-10-17", "used": "k1"}])
    )
    args = argparse.Namespace(
        data=str(DATA), results=str(results), store=str(store)
    )
    cols = ["model", "kind", "vintage", "location", "target_end_date"]
    empty = pd.DataFrame(columns=[*cols, "sample", "value", "as_of"])
    stored, _ = _stored(args, load_target(DATA), empty)
    ours = stored.loc[stored["model"] == "renewal"]
    assert sorted(ours["location"]) == ["CD", "CD-BC"]


def test_hub_comparison_takes_the_whole_fits_of_its_rounds() -> None:
    # compare-hub keeps the whole fits of the hub rounds only, in its
    # sample columns, and they replace the stored rows of the same model
    # and round.
    from bdbvhub.cli import _comparison_stored

    whole = pd.DataFrame(
        {
            "model": ["renewal", "renewal", "randomwalk"],
            "kind": "real",
            "vintage": "2026-10-17",
            "reference_date": pd.to_datetime(
                ["2026-10-24", "2026-10-31", "2026-10-24"]
            ),
            "location": "CD",
            "target_end_date": "2026-09-12",
            "sample": 1,
            "value": 5.0,
            "as_of": None,
            "horizon": -6,
        }
    )
    stored = pd.DataFrame(
        {
            "model": ["renewal", "renewalsp"],
            "source": "real",
            "reference_date": "2026-10-24",
            "location": "CD",
            "target_end_date": "2026-09-26",
            "sample": 1,
            "value": 1.0,
        }
    )
    out = _comparison_stored(stored, whole, ["2026-10-24"])
    assert list(out.columns) == list(stored.columns)
    assert set(out["source"]) == {"real"}
    assert set(out["reference_date"]) == {"2026-10-24"}
    renewal = out.loc[out["model"] == "renewal"]
    assert list(renewal["target_end_date"]) == ["2026-09-12"]
    assert set(out["model"]) == {"renewal", "renewalsp", "randomwalk"}


def test_hub_comparison_reads_only_its_rounds_of_the_fits(
    tmp_path: Path,
) -> None:
    # The fits' other rounds and columns are dropped as each is read, and
    # the text kept as categories, so the store fits a CI runner's memory.
    import argparse
    import json

    from bdbvhub.cli import _comparison_stored, _fit_store_forecasts
    from bdbvhub.compare import SAMPLE_COLUMNS

    store = tmp_path / "store"
    _stored_fit(store, ["2026-10-03"], ["CD", "CD-BC"])
    results = tmp_path / "results"
    results.mkdir()
    (results / "fit-store.json").write_text(
        json.dumps([{"model": "renewal", "origin": "2026-10-17", "used": "k1"}])
    )
    args = argparse.Namespace(results=str(results), store=str(store))
    assert _fit_store_forecasts(args, rounds=["2026-10-31"]).empty
    whole = _fit_store_forecasts(args, rounds=["2026-10-24"])
    assert isinstance(whole["location"].dtype, pd.CategoricalDtype)
    assert "horizon" not in whole
    assert sorted(whole["location"].astype(str)) == ["CD", "CD-BC"]
    out = _comparison_stored(
        pd.DataFrame(columns=list(SAMPLE_COLUMNS)), whole, ["2026-10-24"]
    )
    assert list(out.columns) == list(SAMPLE_COLUMNS)
    assert set(out["source"].astype(str)) == {"real"}
    assert set(out["reference_date"].astype(str)) == {"2026-10-24"}


@pytest.mark.slow
@pytest.mark.usefixtures("in_root")
def test_cli_nowcast_records_a_walk_models_copula(tmp_path: Path) -> None:
    out = tmp_path / "sub"
    assert main(["nowcast", "--model", "randomwalknowcast", "--out",
                 str(out)]) == 0  # fmt: skip
    record = json.loads((out / "copula.json").read_text())
    assert record["model"] == "randomwalknowcast"
    assert isinstance(record["n_scores"], int)
    assert 0.0 <= record["rho_provinces"] <= 0.95
    assert isinstance(record["n_pairs"], int)
    assert isinstance(record["fallback"], bool)
    assert set(record) == {
        "model", "origin", "n_scores", "rho_provinces", "n_pairs", "fallback"
    }  # fmt: skip


def test_a_stored_forecast_takes_the_zones_of_its_fit_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The candidate archive passes a stored zone fit's samples with its
    # zones file. The table takes those zones, as the submission does from
    # the fit directory.
    from bdbvhub import cli
    from nowcastrenewal.zones import ZONES_FILE
    from nowcastutils.forecast import Forecast

    zones = pd.DataFrame(
        {
            "location": ["CD-IT-01"],
            "target_end_date": ["2026-10-24"],
            "sample": [1],
            "value": [3],
        }
    )
    zones.to_csv(tmp_path / ZONES_FILE, index=False)
    seen: dict[str, object] = {}

    class StopError(Exception):
        pass

    def record(*args: object) -> None:
        seen["own"] = args[-1]
        raise StopError

    monkeypatch.setattr(cli, "_zones", record)
    samples = zones.assign(location="CD-IT")
    with pytest.raises(StopError):
        cli._hub_forecast(
            None,  # type: ignore[arg-type]
            data=str(tmp_path),
            model="renewal",
            forecast=Forecast(samples),
            fit=tmp_path,
        )
    pd.testing.assert_frame_equal(seen["own"], zones)  # type: ignore[arg-type]


def test_compare_hub_runs_no_model_and_takes_a_given_table() -> None:
    """Every model of ours comes from the fit store, so no model
    is run live, and the hub rounds report gives the ledger's table."""
    from bdbvhub.cli import build_parser

    args = build_parser().parse_args(
        ["compare-hub", "--submissions-table", "t.csv"]
    )
    assert args.submissions_table == "t.csv"
    assert not hasattr(args, "models")


def test_the_hub_comparison_takes_the_walks_zones_from_the_store(
    tmp_path: Path,
) -> None:
    # A walk's whole fit is its fit file and its zone run beside it. The
    # release backtest leaves the zones out.
    import argparse

    from bdbvhub.cli import _fit_store_forecasts
    from bdbvhub.store import store as st

    root = tmp_path / "store"
    rows = pd.DataFrame(
        {
            "model": "randomwalk",
            "kind": "real",
            "vintage": "2026-10-17",
            "reference_date": "2026-10-24",
            "location": ["CD", "CD-BC"],
            "target_end_date": "2026-10-24",
            "sample": 1,
            "value": 5.0,
            "as_of": None,
            "horizon": 0,
        }
    )
    meta = {"model": "randomwalk", "origin": "2026-10-17", "key": "k1"}
    st.write_fit(
        root,
        st.StoredFit(
            {**meta, "commit": "c", "status": "ok"},
            rows,
            pd.DataFrame(),
            pd.DataFrame(),
            zones=rows.iloc[[1]]
            .drop(columns="as_of")
            .assign(location="CD-BC-01"),
        ),
    )
    results = tmp_path / "results"
    results.mkdir()
    (results / st.STATUS_FILE).write_text(json.dumps([{**meta, "used": "k1"}]))
    args = argparse.Namespace(results=str(results), store=str(root))
    whole = _fit_store_forecasts(args)
    assert sorted(whole["location"].astype(str)) == ["CD", "CD-BC", "CD-BC-01"]
    bare = _fit_store_forecasts(args, zones=False)
    assert sorted(bare["location"].astype(str)) == ["CD", "CD-BC"]


def test_the_release_origins_name_the_stored_fit_scored(tmp_path: Path) -> None:
    # `nowcast-origins.csv` says which fit each stored model was scored
    # from, and lists a failed fit once, with no forecast.
    from bdbvhub.cli import _write_release
    from bdbvhub.store import store
    from nowcasteval.nowcast import ReleaseBacktest

    origins = pd.DataFrame(
        {
            "origin": ["2026-10-17", "2026-10-17"],
            "model": ["renewal", "randomwalk"],
            "status": ["scored", "scored"],
            "reason": ["", ""],
            "n_reported": [3, 3],
            "n_complete": [2, 2],
        }
    )
    base = {"origin": "2026-10-17", "key": "k1", "current": False}
    (tmp_path / store.STATUS_FILE).write_text(
        json.dumps(
            [
                {
                    **base,
                    "model": "renewal",
                    "used": "k0",
                    "commit": "c0",
                    "failed": False,
                    "pending": True,
                },
                {
                    **base,
                    "model": "renewalsp",
                    "used": None,
                    "commit": None,
                    "failed": True,
                    "pending": False,
                },
            ]
        )
    )
    empty = pd.DataFrame()
    _write_release(
        ReleaseBacktest(empty, empty, empty, origins, empty), tmp_path, 7
    )
    got = pd.read_csv(tmp_path / "nowcast-origins.csv").set_index("model")
    assert got.loc["renewal", "fit"] == "pending"
    assert got.loc["renewal", "fit_commit"] == "c0"
    assert got.loc["renewalsp", "status"] == "no forecast"
    assert got.loc["renewalsp", "n_reported"] == 0
    assert pd.isna(got.loc["randomwalk", "fit"])


@pytest.mark.usefixtures("in_root")
def test_the_paper_backtest_runs_stored_models_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The paper's own release backtest runs the fine-tuned model from its
    # final checkpoint, though `bdbvhub backtest` leaves it to the store.
    from bdbvhub import cli
    from bdbvhub.store.store import stored_models

    assert "foundation" in stored_models()
    ran: list[str] = []

    class RanError(Exception):
        pass

    def run(origins, *_args, **_kwargs):
        ran.extend(m.name for m in origins)
        raise RanError

    monkeypatch.setattr(cli.bdbv_bt, "run_development", run)
    monkeypatch.setattr(cli, "get_model", lambda n: type("M", (), {"name": n}))
    args = ["--data", str(DATA), "--models", "randomwalk", "foundation"]
    out = ["--results", str(tmp_path), "--output", str(tmp_path)]
    with pytest.raises(RanError):
        cli.paper_backtest([*args, *out])
    # The walks still forecast each release's snapshots alone.
    assert ran == ["foundation"]
    # The submission's command line still leaves it to the store.
    ran.clear()
    with pytest.raises(RanError):
        main(["backtest", *args, *out])
    assert ran == []


def test_a_model_forecast_logs_its_checkpoint_and_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The live log says which checkpoint loaded and how long it took.
    from types import SimpleNamespace

    from bdbvhub import cli

    class StopError(Exception):
        pass

    checkpoint = SimpleNamespace(
        tag="foundation-hub-submission-2026-11-28",
        sha256=(
            ("adapter_config.json", "1" * 64),
            ("adapter_model.safetensors", "abcdef0123456789" + "0" * 48),
        ),
    )
    samples = pd.DataFrame(
        {"location": ["CD"], "target_end_date": ["2026-11-28"],
         "sample": [1], "value": [3]}
    )  # fmt: skip
    model = SimpleNamespace(
        checkpoint=checkpoint, forecast=lambda _task: samples
    )
    monkeypatch.setattr(cli, "get_model", lambda _name: model)
    monkeypatch.setattr(cli, "check_samples", lambda *_: None)

    def stop(*_args: object) -> None:
        raise StopError

    monkeypatch.setattr(cli, "_zones", stop)
    task = SimpleNamespace(
        vintage="2026-11-27", reference_date="2026-11-28",
        locations=("CD-IT", "CD-KS"), n_samples=100,
    )  # fmt: skip
    with (
        caplog.at_level(logging.INFO, logger="bdbvhub.cli"),
        pytest.raises(StopError),
    ):
        cli._hub_forecast(
            task,  # type: ignore[arg-type]
            data=str(tmp_path),
            model="foundation",
        )
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "foundation: vintage 2026-11-27, reference date 2026-11-28" in text
    assert "2 locations, 100 samples" in text
    assert (
        "checkpoint foundation-hub-submission-2026-11-28, "
        "adapter SHA-256 abcdef012345"
    ) in text
    assert re.search(r"foundation: forecast done in \d+\.\d s", text)


@pytest.mark.usefixtures("in_root")
def test_the_paper_backtest_forecasts_only_rounds_before_a_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `--before` keeps the releases of later rounds out of every forecast,
    # the stored models' origins and the walks' releases alike.
    from bdbvhub import cli
    from nowcastutils.dates import reference_date_for_vintage

    seen: dict[str, object] = {}

    class RanError(Exception):
        pass

    def run(*_args, before=None, **_kwargs):
        seen["development"] = before
        return pd.DataFrame()

    def release(tasks, *_args, **_kwargs):
        seen["releases"] = sorted({t.vintage for t in tasks})
        raise RanError

    monkeypatch.setattr(cli.bdbv_bt, "run_development", run)
    monkeypatch.setattr(cli, "release_backtest", release)
    monkeypatch.setattr(cli, "get_model", lambda n: type("M", (), {"name": n}))
    args = ["--data", str(DATA), "--models", "randomwalk", "foundation"]
    out = ["--results", str(tmp_path), "--output", str(tmp_path)]
    cut = "2026-11-08"
    with pytest.raises(RanError):
        cli.paper_backtest([*args, *out, "--before", cut])
    assert seen["development"] == cut
    assert seen["releases"]
    assert "2026-11-08" not in seen["releases"]
    assert all(
        str(reference_date_for_vintage(v)) < cut for v in seen["releases"]
    )
