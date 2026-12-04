from __future__ import annotations

import datetime as dt
import json
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bdbvhub.cli import main
from bdbvhub.reporting.data_plots import plot_submission
from bdbvhub.submission.fitting import (
    get_config,
    randomwalk_config,
    register_config,
)
from nowcastbdbv.data.tidy import coherence_summary, national_coherence

ROOT = Path(__file__).resolve().parents[3]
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


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The default nowcast at 2026-10-17, run once for the module."""
    out = tmp_path_factory.mktemp("plain")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "bdbvhub.submission.hub.run_date",
            lambda *_: dt.date(2026, 8, 1),
        )
        mp.chdir(ROOT)
        args = ["nowcast", "--vintage", "2026-10-17", "--out", str(out)]
        assert main(args) == 0
    return out


def test_main_runs_the_renewal_model() -> None:
    for name in ("main", "renewalsp", "randomwalk"):
        assert get_config(name).name == name
    with pytest.raises(KeyError):
        get_config("fallback")


def test_register_config_refuses_a_taken_name() -> None:
    with pytest.raises(ValueError, match="already registered"):
        register_config(randomwalk_config("main"))


@pytest.mark.slow
@pytest.mark.usefixtures("in_root")
def test_fit_then_nowcast_from_the_fit(tmp_path: Path, plain: Path) -> None:
    fit = tmp_path / "fit"
    sampler = '{"num_chains": 4, "seed": 1}'
    args = ["--model", "randomwalk", "--config", "randomwalk", "--vintage"]
    assert main(["fit", *args, "2026-10-17", "--sampler-json", sampler,
                 "--out", str(fit)]) == 0  # fmt: skip
    diag = json.loads((fit / "diagnostics.json").read_text())
    assert diag["sampler"] == "none"
    assert diag["status"] == "not-applicable"
    assert diag["config"] == "randomwalk"
    assert json.loads((fit / "ppc.json").read_text())["available"] is False
    assert json.loads((fit / "fit.json").read_text())["sampler"]["seed"] == 1
    assert (fit / "progress.log").read_text()

    out = tmp_path / "sub"
    assert main(["nowcast", *args, "2026-10-17", "--fit", str(fit),
                 "--out", str(out)]) == 0  # fmt: skip
    (csv,) = out.rglob("*.csv")
    assert csv.parent.name == "seabbs-randomwalk"
    table = pd.read_csv(csv)
    # Seven weeks up to the reference date and three after.
    assert table["target_end_date"].nunique() == 10
    assert set(table["output_type_id"]) == set(range(1, 101))
    wide = table.pivot_table(
        index=["output_type_id", "target_end_date"],
        columns="location",
        values="value",
    )
    # Provinces are `CD-XX`; health zones (`CD-XX-NN`) are not in the sum.
    provinces = [c for c in wide.columns if c.count("-") == 1]
    assert (wide["CD"] == wide[provinces].sum(axis=1)).all()
    side = json.loads((out / "national.json").read_text())
    assert sorted(side["modelled_provinces"]) == sorted(provinces)
    assert side["unassigned"] == []
    # The random walk's national rows are its provinces' sum.
    assert side["national_source"] == "sum"

    # The plain random walk nowcast gives the same samples.
    (csv2,) = plain.rglob("*.csv")
    pd.testing.assert_frame_equal(table, pd.read_csv(csv2))


@pytest.mark.usefixtures("in_root")
def test_nowcast_refuses_a_fit_of_another_config(tmp_path: Path) -> None:
    fit = tmp_path / "fit"
    assert main(["fit", "--config", "randomwalk", "--out", str(fit)]) == 0
    code = main(
        ["nowcast", "--config", "main", "--fit", str(fit), "--out",
         str(tmp_path / "s")]
    )  # fmt: skip
    assert code == 1


@pytest.mark.usefixtures("in_root")
def test_fit_fails_on_unknown_config_or_vintage(tmp_path: Path) -> None:
    out = str(tmp_path / "fit")
    assert main(["fit", "--config", "nope", "--out", out]) == 1
    bad = ["fit", "--config", "main", "--vintage", "1999-01-02"]
    assert main([*bad, "--out", out]) == 1


@pytest.mark.slow
@pytest.mark.usefixtures("in_root")
def test_plot_submission_and_validate(tmp_path: Path) -> None:
    out = tmp_path / "sub"
    # baseline: the committed metadata covers the hub models only.
    args = ["--model", "randomwalknowcast", "--out", str(out)]
    assert main(["nowcast", *args]) == 0
    (csv,) = out.rglob("*.csv")
    png = tmp_path / "plot.png"
    assert main(["plot-submission", "--submission", str(csv), "--out",
                 str(png)]) == 0  # fmt: skip
    assert 0 < png.stat().st_size < 1_000_000
    # Zones have no data bars, so only national and provinces are shown.
    fig = plot_submission(csv, "2026-10-24")
    shown = [ax.get_title().split("(")[1].split(")")[0] for ax in fig.axes]
    assert all(loc.count("-") <= 1 for loc in shown)
    # The committed hub config follows the hub, so it lists the round.
    code = main(["validate", "--hub", str(DATA), "--skip-window",
                 "--metadata-dir", "packages/bdbvsubmission/model-metadata",
                 str(csv)])  # fmt: skip
    assert code == 0


def _with_gap(target: pd.DataFrame, vintage: str) -> pd.DataFrame:
    gap = target.copy()
    mask = (
        (gap["vintage"] == vintage)
        & (gap["location"] == "CD")
        & (gap["target_end_date"] == "2026-10-03")
    )
    gap.loc[mask, ["observed", "total"]] += 3
    return gap


def test_national_coherence(target: pd.DataFrame) -> None:
    table = national_coherence(target)
    assert set(table["stream"]) == {"observed", "imputed", "total"}
    assert (table["gap"] == 0).all()
    summary = coherence_summary(target, "2026-10-24")
    assert summary["coherent"] is True
    assert summary["rows"] == []


def test_national_coherence_reports_a_gap(target: pd.DataFrame) -> None:
    summary = coherence_summary(_with_gap(target, "2026-10-24"), "2026-10-24")
    assert summary["coherent"] is False
    assert summary["streams"]["observed"]["weeks_with_gap"] == 1
    assert summary["streams"]["imputed"]["weeks_with_gap"] == 0
    assert summary["streams"]["total"]["max_abs_gap"] == 3
    assert {r["stream"] for r in summary["rows"]} == {"observed", "total"}
    assert "unassigned" not in summary["handling"]
    assert "stop" in summary["handling"]


def test_cli_plot_ppc(tmp_path: Path) -> None:
    import numpy as np

    from nowcasteval.ppc import not_available, summarise_draws, write_ppc

    weeks = pd.date_range("2026-08-01", periods=10, freq="7D").strftime(
        "%Y-%m-%d"
    )
    obs = pd.DataFrame(
        {
            "location": "CD-IT",
            "stream": "total",
            "target_end_date": weeks,
            "observed": np.arange(10) + 5,
        }
    )
    draws = np.random.default_rng(1).poisson(obs["observed"], (200, 10))
    ppc = write_ppc(
        summarise_draws(obs, draws, as_of="2026-10-24"), tmp_path / "p.json"
    )
    png = tmp_path / "ppc.png"
    assert main(["plot-ppc", "--ppc", str(ppc), "--out", str(png)]) == 0
    assert 0 < png.stat().st_size < 1_000_000
    na = write_ppc(
        not_available("no posterior", model="randomwalk", config="main"),
        tmp_path / "na.json",
    )
    assert main(["plot-ppc", "--ppc", str(na), "--out", str(png)]) == 1


def test_delays_for_vintage_uses_the_latest_available(
    delays: pd.DataFrame,
) -> None:
    from nowcastbdbv.data.tidy import delays_for_vintage

    have = str(delays["vintage"].max())
    same, note = delays_for_vintage(delays, have)
    assert note == ""
    assert same is delays
    later, note = delays_for_vintage(delays, "2099-01-03")
    assert f"so used the {have} delays" in note
    n = (delays["vintage"] == have).sum()
    assert (later["vintage"] == "2099-01-03").sum() == n
    _, note = delays_for_vintage(delays, "2000-01-01")
    assert "default completeness lag" in note


@pytest.mark.usefixtures("in_root")
def test_nowcast_notes_what_it_handled(tmp_path: Path, plain: Path) -> None:
    # A walk run here has no zones: they are its stored fit's.
    handled = json.loads((plain / "handled.json").read_text())
    assert len(handled) == 1
    assert "no health zones" in handled[0]
    # The first release has no pair of releases, so the model raises.
    old = tmp_path / "old"
    assert main(["nowcast", "--vintage", "2026-08-18", "--out", str(old)]) == 1
    assert not old.exists()


@pytest.mark.usefixtures("in_root")
def test_submission_id_is_one_config_value(tmp_path: Path) -> None:
    from bdbvhub.submission.hub import model_abbr_for

    hub_toml = ROOT / "packages" / "bdbvhub" / "config" / "hub.toml"
    assert model_abbr_for("renewalbvd", hub_toml) == "renewal"
    cfg = tmp_path / "hub.toml"
    cfg.write_text('[submission]\nmodel_abbr = "other"\n')
    assert model_abbr_for("renewalsp", cfg) == "other"


@pytest.mark.usefixtures("in_root")
def test_cli_hub_id(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["hub-id"]) == 0
    assert capsys.readouterr().out.strip() == "seabbs-renewal"


@pytest.mark.usefixtures("in_root")
def test_renewal_metadata_uses_the_submission_abbr(tmp_path: Path) -> None:
    assert main(["metadata", "--model", "renewal", "--out",
                 str(tmp_path)]) == 0  # fmt: skip
    text = (tmp_path / "seabbs-renewal.yml").read_text()
    assert "model_abbr: renewal" in text
    # Any model can be written under the submission id explicitly.
    out = str(tmp_path / "p")
    args = ["--model", "randomwalk", "--abbr", "renewal"]
    assert main(["metadata", *args, "--out", out]) == 0
    assert (tmp_path / "p" / "seabbs-renewal.yml").exists()


@pytest.mark.usefixtures("in_root")
def test_randomwalknowcast_has_its_own_hub_id(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A second hub model, submitted under its own id every round. The
    # hub's abbreviations allow no hyphen and fewer than 16 characters.
    from bdbvhub.submission.hub import model_abbr_for

    abbr = model_abbr_for(
        "randomwalknowcast",
        ROOT / "packages" / "bdbvhub" / "config" / "hub.toml",
    )
    assert abbr == "rwnowcast"
    assert abbr.isalnum()
    assert len(abbr) < 16
    # Models without their own id submit under the renewal id.
    assert model_abbr_for(
        "renewalsp", ROOT / "packages" / "bdbvhub" / "config" / "hub.toml"
    ) == ("renewal")
    assert main(["hub-id", "--model", "randomwalknowcast"]) == 0
    assert capsys.readouterr().out.strip() == "seabbs-rwnowcast"
    assert main(["metadata", "--model", "randomwalknowcast", "--out",
                 str(tmp_path)]) == 0  # fmt: skip
    text = (tmp_path / "seabbs-rwnowcast.yml").read_text()
    assert "model_abbr: rwnowcast" in text
    assert (
        "https://samabbott.co.uk/bdbv-hub-modelling/methods/baselines/" in text
    )
    assert "10.12688/wellcomeopenres.25027.2" in text
    assert "language model" not in text


@pytest.mark.slow
@pytest.mark.usefixtures("in_root")
def test_randomwalknowcast_config_runs_the_nowcast_model(
    tmp_path: Path, plain: Path
) -> None:
    fit = tmp_path / "fit"
    args = ["--config", "randomwalknowcast", "--vintage", "2026-10-17"]
    assert main(["fit", *args, "--out", str(fit)]) == 0
    diag = json.loads((fit / "diagnostics.json").read_text())
    assert diag["model"] == "randomwalknowcast"
    assert diag["status"] == "not-applicable"
    out = tmp_path / "sub"
    assert main(["nowcast", *args, "--fit", str(fit), "--out", str(out)]) == 0
    (csv,) = out.rglob("*.csv")
    (csv2,) = plain.rglob("*.csv")
    now, base = pd.read_csv(csv), pd.read_csv(csv2)
    assert len(now) == len(base)
    # The nowcast lifts a recent week above its published total (314), where
    # random walk carries an older week forward.
    week = now["target_end_date"] == "2026-10-10"
    nat = (now["location"] == "CD") & week
    assert now.loc[nat, "value"].median() > 314
    assert now.loc[nat, "value"].std() > 0


def test_committed_metadata_is_only_for_hub_models() -> None:
    # One file per hub model in packages/bdbvhub/config/hub.toml, written as
    # the CLI does.
    names = sorted(
        p.stem
        for p in (ROOT / "packages" / "bdbvsubmission" / "model-metadata").glob(
            "*"
        )
    )
    assert names == [
        "seabbs-foundation",
        "seabbs-renewal",
        "seabbs-rwnowcast",
    ]
    for name in names:
        text = (
            ROOT
            / "packages"
            / "bdbvsubmission"
            / "model-metadata"
            / f"{name}.yml"
        ).read_text()
        assert "language model" not in text
        assert "NIHR207404" in text
        # Team seabbs, by name and abbreviation.
        assert "team_name: seabbs\n" in text
        assert "team_abbr: seabbs\n" in text


@pytest.mark.usefixtures("in_root")
def test_committed_renewal_metadata_is_one_of_the_variants(
    tmp_path: Path,
) -> None:
    # seabbs-renewal.yml is the metadata of the variant chosen for
    # submission. After a choice, regenerate it (see
    # bdbvhub.submission.metadata).
    path = (
        ROOT
        / "packages"
        / "bdbvsubmission"
        / "model-metadata"
        / "seabbs-renewal.yml"
    )
    rendered = {}
    for variant in ("renewal", "renewalsp", "renewalbvd"):
        out = tmp_path / variant
        assert main(["metadata", "--model", variant, "--out", str(out)]) == 0
        rendered[variant] = (out / "seabbs-renewal.yml").read_text()
    assert path.read_text() in rendered.values()
    assert len(set(rendered.values())) == 3


@pytest.mark.usefixtures("in_root")
def test_committed_rwnowcast_metadata_is_the_rendered_text(
    tmp_path: Path,
) -> None:
    out = tmp_path / "meta"
    args = ["metadata", "--model", "randomwalknowcast", "--out", str(out)]
    assert main(args) == 0
    text = (out / "seabbs-rwnowcast.yml").read_text()
    assert (
        ROOT
        / "packages"
        / "bdbvsubmission"
        / "model-metadata"
        / "seabbs-rwnowcast.yml"
    ).read_text() == text


@pytest.mark.usefixtures("in_root")
def test_chronos_track_metadata_is_the_committed_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["hub-id", "--model", "foundation"]) == 0
    assert capsys.readouterr().out.strip() == "seabbs-foundation"
    for model in ("foundation",):
        out = tmp_path / model
        args = ["--model", model, "--abbr", "foundation", "--out", str(out)]
        assert main(["metadata", *args]) == 0
        text = (out / "seabbs-foundation.yml").read_text()
        assert "model_abbr: foundation" in text
        assert "checkpoint-" not in text


@pytest.mark.slow
@pytest.mark.usefixtures("in_root")
def test_nowcast_records_the_checkpoint_it_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_checkpoint: str
) -> None:
    from nowcastfoundation import forecaster as foundation

    def zeros(groups, horizon, n, _seed, checkpoint=None, **_):  # type: ignore[no-untyped-def]
        assert checkpoint.hash == fake_checkpoint
        return [
            np.zeros((n, np.atleast_2d(g["target"]).shape[0], horizon))
            for g in groups
        ]

    monkeypatch.setattr(foundation, "chronos_sampler", zeros)

    # The online coupling's choice runs Chronos-2 on earlier releases;
    # independence keeps the test off the model and its adapter.
    def independent(self, *_):  # type: ignore[no-untyped-def]
        self.copula_fit = {"method": "independent", "chosen_by": "test"}
        return foundation.fit_coupling(np.empty((0, 0, 0)), "independent")

    monkeypatch.setattr(
        foundation.FoundationModel, "_coupling_fit", independent
    )
    out = tmp_path / "ft"
    args = ["--model", "foundation", "--out", str(out)]
    assert main(["nowcast", *args]) == 0
    record = json.loads((out / "checkpoint.json").read_text())
    assert record["tag"] == "checkpoint-finetuned"
    assert set(record["sha256"]) == set(foundation.ADAPTER_FILES)
    # The coupling the draws were joined by is written beside them.
    copula = json.loads((out / "copula.json").read_text())
    assert copula == {"method": "independent", "chosen_by": "test"}
    # Zones split from the provinces, and the national sidecar.
    assert json.loads((out / "zones.json").read_text())["zones"]
    assert (out / "national.json").exists()

    # With no checkpoint release, the nowcast fails.
    def unreleased() -> dict:
        raise LookupError("no main run checkpoint")

    monkeypatch.setattr(foundation, "_latest_settings", unreleased)
    foundation.resolve_checkpoint.cache_clear()
    assert main(["nowcast", *args[:2], "--out", str(tmp_path / "x")]) == 1
    # A model with no checkpoint writes none.
    plain = tmp_path / "rw"
    assert main(["nowcast", "--model", "randomwalk", "--out", str(plain)]) == 0
    assert not (plain / "checkpoint.json").exists()


@pytest.mark.usefixtures("in_root")
def test_the_foundation_metadata_is_the_committed_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_release,
    point_main,
) -> None:
    from nowcastfoundation import forecaster as foundation

    # The committed file names the release that was latest when written.
    root = tmp_path / "releases"
    tag = "2c2b22a03107"
    adapter = {"adapter_config.json": b"{}", "adapter_model.safetensors": b"w"}
    write_release(root, tag, adapter, tag)
    monkeypatch.setattr(foundation, "FINETUNED_URL", root.as_uri())
    point_main(root, tag)
    foundation.resolve_checkpoint.cache_clear()
    out = tmp_path / "meta"
    args = ["--model", "foundation", "--out", str(out)]
    assert main(["metadata", *args]) == 0
    text = (out / "seabbs-foundation.yml").read_text()
    # The record names no checkpoint: each round's is in its release.
    assert tag not in text
    assert "checkpoint-" not in text
    assert "<" not in text
    committed = (
        ROOT
        / "packages"
        / "bdbvsubmission"
        / "model-metadata"
        / "seabbs-foundation.yml"
    )
    assert committed.read_text() == text


def test_cli_prints_the_checkpoint_a_run_resolves(
    capsys: pytest.CaptureFixture[str], fake_checkpoint: str
) -> None:
    assert main(["finetuned-checkpoint"]) == 0
    assert capsys.readouterr().out.strip() == fake_checkpoint


def test_cli_prints_a_round_s_checkpoint_release(
    capsys: pytest.CaptureFixture[str], fake_checkpoint: str
) -> None:
    # The round's own release, which the submission pins.
    import shutil
    from urllib.parse import urlparse

    from nowcastfoundation import forecaster as foundation

    root = Path(urlparse(foundation.FINETUNED_URL).path)
    tag = "foundation-hub-submission-2026-11-28"
    if not (root / tag).exists():
        shutil.copytree(root / f"checkpoint-{fake_checkpoint}", root / tag)
    assert main(["finetuned-checkpoint", "--round", "2026-11-28"]) == 0
    assert capsys.readouterr().out.strip() == tag


def test_cli_fails_for_a_round_with_no_checkpoint_release(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # No other checkpoint is printed in its place.
    assert main(["finetuned-checkpoint", "--round", "2026-12-12"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "foundation-hub-submission-2026-12-12" in captured.err


def test_zone_coherence(
    target: pd.DataFrame, health_zones: pd.DataFrame
) -> None:
    from nowcastbdbv.data.tidy import zone_coherence

    table = zone_coherence(target, health_zones)
    assert set(table["level"]) == {"province", "national"}
    assert (table["gap"] == 0).all()
    summary = coherence_summary(target, "2026-10-24", zones=health_zones)
    assert summary["zones"]["coherent"] is True
    assert summary["zones"]["unassigned_share"] == 0.0


def test_zone_coherence_reports_cases_in_no_zone(
    target: pd.DataFrame, health_zones: pd.DataFrame
) -> None:
    from nowcastbdbv.data.tidy import zone_coherence

    zones = health_zones.copy()
    row = zones.index[
        (zones["vintage"] == "2026-10-24") & (zones["total"] >= 2)
    ][0]
    zones.loc[row, "total"] -= 2
    table = zone_coherence(target, zones)
    gaps = table.loc[(table["gap"] != 0) & (table["vintage"] == "2026-10-24")]
    # The province and the country each have 2 cases in no zone.
    assert set(gaps["level"]) == {"province", "national"}
    assert (gaps["gap"] == 2).all()
    summary = coherence_summary(target, "2026-10-24", zones=zones)
    assert summary["zones"]["coherent"] is False
    assert summary["zones"]["unassigned_cases"] == 2
