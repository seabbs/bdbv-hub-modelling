"""Ebola hub scores for the fine-tuning dashboard (bdbvhub.devunit).

The fine-tuning workflow shows every Ebola hub round beside the German
development half: each model's forecasts as the dashboard's quantile
files, on the hub's targets with the 42-day truth, and the pairwise
relative scores on shared forecasts. `--before` leaves out a round and
later.
"""

import gzip
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _samples(models=("randomwalknowcast", "foundation_zeroshot")):
    """Samples of two releases: 2026-10-24 (round 2026-10-31) and 2026-11-01
    (round 2026-11-07), for the country and one province, ten draws."""
    rows = []
    for model in models:
        for origin, ref in (
            ("2026-10-24", "2026-10-31"),
            ("2026-11-01", "2026-11-07"),
        ):
            ref = pd.Timestamp(ref)
            # One week before the hub's horizons, its eight, one after.
            weeks = [ref + pd.Timedelta(weeks=h) for h in range(-5, 5)]
            for loc in ("CD", "CD-IT"):
                for week in weeks:
                    for s in range(10):
                        rows.append(
                            {
                                "location": loc,
                                "target_end_date": f"{week:%Y-%m-%d}",
                                "sample": s + 1,
                                "value": float(s),
                                "model": model,
                                "origin": origin,
                            }
                        )
    return pd.DataFrame(rows)


def _truth():
    weeks = pd.date_range("2026-09-01", "2026-12-31", freq="W-SAT")
    return pd.DataFrame(
        [
            {
                "location": loc,
                "target_end_date": f"{w:%Y-%m-%d}",
                "truth": 4.0,
                "truth_vintage": f"{w + pd.Timedelta(days=42):%Y-%m-%d}",
            }
            for loc in ("CD", "CD-IT")
            for w in weeks
            if w <= pd.Timestamp("2026-10-24")
        ]
    )


def test_every_release_is_development_until_the_test_part_is_set():
    from bdbvhub.devunit import development

    releases = ["2026-10-17", "2026-10-24", "2026-11-01", "2026-11-08"]
    assert development(releases, None) == releases
    # 2026-11-01 feeds the round of 2026-11-07, the test part's first.
    assert development(releases, "2026-11-07") == ["2026-10-17", "2026-10-24"]


def test_a_release_s_round_is_the_hub_s():
    from bdbvhub.devunit import round_of

    # A Saturday release feeds the round a week later; a Friday one the
    # round eight days later, its own having closed on the Tuesday.
    assert round_of("2026-10-24") == "2026-10-31"
    assert round_of("2026-10-23") == "2026-10-31"
    assert round_of("2026-10-27") == "2026-10-31"
    assert round_of("2026-10-28") == "2026-11-07"


def test_the_unit_rows_are_the_hub_s_targets_as_dashboard_quantiles():
    from bdbvhub.devunit import QUANTILES, TARGET, unit_rows

    rows = unit_rows(_samples(), _truth())
    assert set(rows.columns) >= {
        "model",
        "target",
        "origin",
        "location",
        "target_end_date",
        "horizon",
        "quantile",
        "value",
        "truth",
        "truth_vintage",
    }
    assert (rows["target"] == TARGET).all()
    # Nine levels, the dashboard's seven and the 90% interval's ends.
    assert sorted(rows["quantile"].unique(), key=float) == [
        str(q) for q in QUANTILES
    ]
    assert {"0.025", "0.1", "0.5", "0.9", "0.975", "0.05", "0.95"} <= set(
        rows["quantile"]
    )
    # Weeks -4 to +3 from each release's round, so eight a place.
    one = rows.loc[
        (rows["model"] == "randomwalknowcast")
        & (rows["origin"] == "2026-10-24")
        & (rows["location"] == "CD")
        & (rows["quantile"] == "0.5")
    ]
    weeks = pd.to_datetime(one["target_end_date"])
    ref = pd.Timestamp("2026-10-31")
    assert len(one) == 8
    assert weeks.min() == ref - pd.Timedelta(weeks=4)
    assert weeks.max() == ref + pd.Timedelta(weeks=3)
    # Horizons are days from the release, as the dashboard's are.
    assert (
        one["horizon"]
        == (weeks - pd.Timestamp("2026-10-24")).dt.days.to_numpy()
    ).all()
    # The median of draws 0..9.
    assert one["value"].iloc[0] == pytest.approx(4.5)


def test_a_week_has_the_42_day_truth_or_none_yet():
    from bdbvhub.devunit import unit_rows

    rows = unit_rows(_samples(), _truth())
    known = rows.loc[rows["target_end_date"] <= "2026-10-24"]
    later = rows.loc[rows["target_end_date"] > "2026-10-24"]
    assert (known["truth"] == 4.0).all()
    assert known["truth_vintage"].notna().all()
    assert later["truth"].isna().all()


def test_no_row_of_the_test_part_is_written():
    from bdbvhub.devunit import unit_rows

    rows = unit_rows(_samples(), _truth(), before="2026-11-07")
    assert set(rows["origin"]) == {"2026-10-24"}


def test_the_unit_is_one_file_a_release_and_the_truth_beside_it(tmp_path):
    from bdbvhub.devunit import TRUTH_FILE, unit_rows, write_unit

    out = tmp_path / "ebola-hub" / "reference"
    written = write_unit(unit_rows(_samples(), _truth()), _truth(), out)
    assert sorted(p.name for p in written) == [
        "2026-10-24.csv.gz",
        "2026-11-01.csv.gz",
    ]
    with gzip.open(out / "2026-10-24.csv.gz", "rt") as f:
        first = pd.read_csv(f)
    assert set(first["origin"]) == {"2026-10-24"}
    truth = pd.read_csv(tmp_path / "ebola-hub" / TRUTH_FILE)
    assert set(truth.columns) >= {
        "location",
        "target",
        "target_end_date",
        "truth",
        "truth_vintage",
    }


def test_a_rerun_drops_releases_no_longer_written(tmp_path):
    # A test part set later removes its releases' files.
    from bdbvhub.devunit import unit_rows, write_unit

    out = tmp_path / "unit"
    write_unit(unit_rows(_samples(), _truth()), _truth(), out)
    write_unit(
        unit_rows(_samples(), _truth(), before="2026-11-07"), _truth(), out
    )
    assert sorted(p.name for p in out.glob("*.csv.gz")) == ["2026-10-24.csv.gz"]


def _scores():
    """CRPS of the walk, zero-shot and two checkpoints on shared weeks."""
    rows = []
    crps = {"randomwalknowcast": 2.0, "foundation_zeroshot": 1.0, "n100": 4.0}
    for model, value in crps.items():
        for origin in ("2026-10-24", "2026-11-01"):
            for loc in ("CD", "CD-IT"):
                for week in ("2026-10-10", "2026-10-17"):
                    rows.append(
                        {
                            "model": model,
                            "origin": origin,
                            "target": "complete",
                            "truth_vintage": "2026-11-28",
                            "location": loc,
                            "target_end_date": week,
                            "crps": value,
                            "log_crps": value / 2,
                        }
                    )
    # A checkpoint with one shared forecast only.
    rows.append({**rows[0], "model": "n200", "crps": 1.0, "log_crps": 0.5})
    return pd.DataFrame(rows)


def test_the_skill_is_pairwise_on_shared_forecasts_scaled_to_the_walk():
    from bdbvhub.devunit import skill_rows

    got = skill_rows(_scores(), "randomwalknowcast")
    got = got.set_index(["level", "model"])
    assert set(got.index.get_level_values("level")) == {
        "all",
        "national",
        "provinces",
    }
    assert got.loc[("all", "randomwalknowcast"), "rel_crps"] == pytest.approx(1)
    assert got.loc[("all", "foundation_zeroshot"), "rel_crps"] == pytest.approx(
        0.5
    )
    assert got.loc[("all", "n100"), "rel_crps"] == pytest.approx(2.0)
    assert got.loc[("all", "n100"), "rel_log_crps"] == pytest.approx(2.0)
    # Each model's own forecasts and the releases they span.
    assert got.loc[("all", "n100"), "n"] == 8
    assert got.loc[("national", "n100"), "n"] == 4
    assert got.loc[("all", "n200"), "n"] == 1
    assert np.isfinite(got.loc[("all", "n200"), "rel_crps"])


def test_the_skill_leaves_out_the_test_part():
    from bdbvhub.devunit import skill_rows

    got = skill_rows(_scores(), "randomwalknowcast", before="2026-11-07")
    assert (got["last_origin"] == "2026-10-24").all()


def test_a_checkpoint_folder_s_model_takes_its_label():
    from bdbvhub.devunit import relabel
    from nowcasteval.nowcast import ReleaseForecasts

    run = ReleaseForecasts(
        runs=pd.DataFrame(
            {"origin": ["2026-10-24"], "model": ["foundation"], "status": ["x"]}
        ),
        samples=_samples(models=("foundation",)),
        delays=pd.DataFrame(),
        fits=pd.DataFrame(),
    )
    got = relabel(run, "nodelays n100")
    assert set(got.samples["model"]) == {"nodelays n100"}
    assert set(got.runs["model"]) == {"nodelays n100"}


def test_the_check_s_cli_writes_units_and_skill_with_a_test_cut():
    from bdbvhub.cli import build_parser

    args = build_parser().parse_args(
        ["ft-check", "unit", "--out", "o", "--before", "2026-11-07", "a", "b"]
    )
    assert (args.action, args.before, args.parts) == (
        "unit",
        "2026-11-07",
        ["a", "b"],
    )
    args = build_parser().parse_args(
        ["ft-check", "skill", "--out", "o.csv", "--label", "n100=x", "a"]
    )
    assert args.label == ["n100=x"]
    args = build_parser().parse_args(
        ["ft-check", "forecast", "--model", "m", "--out", "o"]
    )
    assert args.before is None


@pytest.mark.parametrize("first", ["2026-12-05", "2026-11-28", "2027-01-02"])
def test_the_first_release_of_the_test_part_feeds_its_first_round(first):
    from bdbvhub.devunit import first_release, round_of

    day = pd.Timestamp(first_release(first))
    assert round_of(f"{day:%Y-%m-%d}") == first
    assert round_of(f"{day - pd.Timedelta(days=1):%Y-%m-%d}") < first


def _target(tmp_path):
    """A tidy target with one release that gives every week's truth."""
    weeks = pd.date_range("2026-09-05", "2026-10-24", freq="W-SAT")
    rows = [
        {
            "kind": "real",
            "vintage": "2026-12-12",
            "location": loc,
            "location_name": loc,
            "target_end_date": f"{w:%Y-%m-%d}",
            "observed": 4,
            "imputed": 0,
            "total": 4,
            "cutoff": "2026-12-12",
        }
        for loc in ("CD", "CD-IT")
        for w in weeks
    ]
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame(rows).to_csv(data / "target.csv", index=False)
    return data


def _folder(tmp_path, name, models):
    from nowcasteval.nowcast import ReleaseForecasts

    samples = _samples(models=models)
    runs = (
        samples[["origin", "model"]]
        .drop_duplicates()
        .assign(status="forecast", reason="")
    )
    out = tmp_path / name
    ReleaseForecasts(
        runs=runs,
        samples=samples,
        delays=pd.DataFrame(columns=["model", "origin"]),
        fits=pd.DataFrame(columns=["model", "origin"]),
    ).write(out)
    return out


def test_unit_reads_the_folders_and_writes_the_releases(tmp_path):
    from bdbvhub.devunit import unit

    data = _target(tmp_path)
    ref = _folder(tmp_path, "ref", ("randomwalknowcast", "foundation_zeroshot"))
    out = tmp_path / "cache" / "ebola-hub" / "reference"
    written = unit([ref], data, out, before="2026-11-07")
    assert [p.name for p in written] == ["2026-10-24.csv.gz"]
    rows = pd.read_csv(written[0])
    assert set(rows["model"]) == {"randomwalknowcast", "foundation_zeroshot"}
    # Weeks up to 2026-10-24 end 49 days or more before the release.
    assert (
        rows.loc[rows["target_end_date"] <= "2026-10-24", "truth"].eq(4).all()
    )


def test_skill_stacks_each_checkpoint_under_its_label(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from bdbvhub import devunit, ftcheck
    from nowcasteval import nowcast

    ref = _folder(tmp_path, "ref", ("randomwalknowcast",))
    ckpt = _folder(tmp_path, "ck", ("foundation",))
    tasks = [SimpleNamespace(vintage=v) for v in ("2026-10-24", "2026-11-01")]
    monkeypatch.setattr(
        ftcheck, "release_tasks", lambda *_: (tasks, None, None, None)
    )
    monkeypatch.setattr(nowcast, "resolve_truth_delay", lambda *_: 42)
    seen = {}

    def score(tasks_, _daily, _target, run, **_):
        seen["tasks"] = [t.vintage for t in tasks_]
        seen["models"] = set(run.samples["model"])
        rows = [
            {
                "model": m,
                "origin": "2026-10-24",
                "target": "complete",
                "truth_vintage": "2026-12-12",
                "location": "CD",
                "target_end_date": "2026-10-10",
                "crps": c,
                "log_crps": c,
            }
            for m, c in (("randomwalknowcast", 2.0), ("n100", 1.0))
        ]
        return SimpleNamespace(scores=pd.DataFrame(rows))

    monkeypatch.setattr(nowcast, "score_releases", score)
    got = devunit.skill([ref], {"n100": ckpt}, "data", before="2026-11-07")
    assert seen["tasks"] == ["2026-10-24"]
    assert seen["models"] == {"randomwalknowcast", "n100"}
    got = got.set_index(["level", "model"])
    assert got.loc[("all", "randomwalknowcast"), "rel_crps"] == 1
    assert got.loc[("all", "n100"), "rel_crps"] == pytest.approx(0.5)


def test_skill_with_nothing_scored_is_empty(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from bdbvhub import devunit, ftcheck
    from nowcasteval import nowcast

    ref = _folder(tmp_path, "ref", ("randomwalknowcast",))
    monkeypatch.setattr(
        ftcheck, "release_tasks", lambda *_: ([], None, None, None)
    )
    monkeypatch.setattr(nowcast, "resolve_truth_delay", lambda *_: 42)
    monkeypatch.setattr(
        nowcast,
        "score_releases",
        lambda *_, **__: SimpleNamespace(scores=pd.DataFrame()),
    )
    got = devunit.skill([ref], {}, "data")
    assert got.empty
    assert "rel_crps" in got.columns


def test_the_check_forecasts_no_release_of_the_test_part(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from bdbvhub import ftcheck

    vintages = ("2026-10-24", "2026-11-01", "2026-11-08")
    tasks = [SimpleNamespace(vintage=v, kind="real") for v in vintages]
    target = pd.DataFrame({"vintage": vintages, "kind": "real"})
    monkeypatch.setattr(
        ftcheck, "release_tasks", lambda *_: (tasks, target, None, None)
    )
    monkeypatch.setattr(ftcheck, "check_model", lambda *_: object())
    made = []
    monkeypatch.setattr(
        ftcheck,
        "_release_part",
        lambda where, task, *_: made.append(task.vintage) or where,
    )
    monkeypatch.setattr(
        ftcheck.ReleaseForecasts,
        "read",
        classmethod(lambda *_: SimpleNamespace(write=lambda *_: None)),
    )
    ftcheck.forecast("m", "data", tmp_path / "out", before="2026-11-07")
    assert made == ["2026-10-24"]


def test_the_unit_keeps_only_the_hub_s_places():
    # The check also forecasts health zones; the hub's targets are the
    # country and its provinces.
    from bdbvhub.devunit import unit_rows

    samples = _samples()
    zone = samples.loc[samples["location"] == "CD-IT"].assign(
        location="CD-IT-01"
    )
    rows = unit_rows(pd.concat([samples, zone]), _truth())
    assert set(rows["location"]) == {"CD", "CD-IT"}


FIXTURE_DATA = (
    Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "data"
)
CONFIG = (
    Path(__file__).resolve().parents[3]
    / "packages"
    / "nowcastbdbv"
    / "config"
    / "backtest.toml"
)


def _fixture_folder(tmp_path, name, models, seed):
    """Draws of `models` from each of the fixture's releases, on the
    country and two provinces, for every week the hub forecasts."""
    from bdbvhub.devunit import round_of
    from nowcasteval.nowcast import ReleaseForecasts

    rng = np.random.default_rng(seed)
    rows = []
    for model in models:
        for origin in ("2026-10-17", "2026-10-24", "2026-11-01", "2026-11-08"):
            ref = pd.Timestamp(round_of(origin))
            for h in range(-5, 5):
                week = f"{ref + pd.Timedelta(weeks=h):%Y-%m-%d}"
                for loc in ("CD", "CD-IT", "CD-NK"):
                    values = rng.poisson(rng.uniform(1, 30), size=20)
                    rows += [
                        {
                            "location": loc,
                            "target_end_date": week,
                            "sample": s + 1,
                            "value": float(v),
                            "model": model,
                            "origin": origin,
                        }
                        for s, v in enumerate(values)
                    ]
    samples = pd.DataFrame(rows)
    out = tmp_path / name
    ReleaseForecasts(
        runs=samples[["origin", "model"]]
        .drop_duplicates()
        .assign(status="forecast", reason=""),
        samples=samples,
        delays=pd.DataFrame(columns=["model", "origin"]),
        fits=pd.DataFrame(columns=["model", "origin"]),
    ).write(out)
    return out


@pytest.fixture
def scored(tmp_path, monkeypatch):
    """The fixture data, a backtest config whose truth is 14 days on (so
    most of the fixture's weeks are scored), two reference folders and
    two checkpoints."""
    monkeypatch.setenv("BDBV_DATA_DIR", str(FIXTURE_DATA))
    text = CONFIG.read_text().replace("truth_delay = 42", "truth_delay = 14")
    assert "truth_delay = 14" in text
    config = tmp_path / "backtest.toml"
    config.write_text(text)
    refs = [
        _fixture_folder(tmp_path, "walk", ("randomwalknowcast",), 1),
        _fixture_folder(
            tmp_path,
            "zeroshot",
            ("foundation_zeroshot", "foundation_zeroshot_complete"),
            2,
        ),
    ]
    checkpoints = {
        "n100": _fixture_folder(tmp_path, "n100", ("foundation",), 3),
        "n200": _fixture_folder(tmp_path, "n200", ("foundation",), 4),
    }
    return refs, checkpoints, config


@pytest.mark.parametrize("before", [None, "2026-11-07"])
def test_cached_reference_scores_give_the_same_skill_row_for_row(
    scored, tmp_path, before
):
    # A checkpoint's skill from the references' cached scores is the one
    # scoring them all together gives.
    from bdbvhub import devskill, devunit

    refs, checkpoints, config = scored
    path = tmp_path / "reference-scores.csv.gz"
    stored = devskill.reference_scores(refs, FIXTURE_DATA, path, config=config)
    assert path.exists()
    assert set(stored["model"]) == {
        "randomwalknowcast",
        "foundation_zeroshot",
        "foundation_zeroshot_complete",
    }
    for name, folder in checkpoints.items():
        old = devunit.skill(
            refs,
            {name: folder},
            FIXTURE_DATA,
            before=before,
            config=config,
        )
        new = devskill.skill(
            path, {name: folder}, FIXTURE_DATA, before=before, config=config
        )
        assert set(old["model"]) == {*stored["model"], name}
        assert old.loc[old["model"] == name, "rel_crps"].notna().all()
        assert set(old["level"]) == {"all", "national", "provinces"}
        pd.testing.assert_frame_equal(new, old, check_exact=True)


def test_checkpoints_scored_alone_give_the_skill_of_scoring_them_together(
    scored, tmp_path
):
    from bdbvhub import devskill, devunit

    refs, checkpoints, config = scored
    old = devunit.skill(refs, checkpoints, FIXTURE_DATA, config=config)
    stored = devskill.reference_scores(
        refs, FIXTURE_DATA, tmp_path / "s.csv.gz", config=config
    )
    new = devskill.skill(stored, checkpoints, FIXTURE_DATA, config=config)
    assert set(checkpoints) < set(new["model"])
    pd.testing.assert_frame_equal(new, old, check_exact=True)


def test_the_references_skill_is_unchanged_by_saving_their_scores(
    scored, tmp_path
):
    from bdbvhub import devskill, devunit

    refs, _, config = scored
    old = devunit.skill(refs, {}, FIXTURE_DATA, config=config)
    stored = devskill.reference_scores(
        refs, FIXTURE_DATA, tmp_path / "s.csv.gz", config=config
    )
    new = devskill.skill(stored, {}, FIXTURE_DATA, config=config)
    pd.testing.assert_frame_equal(new, old, check_exact=True)


def test_saved_scores_read_back_bit_for_bit(tmp_path):
    from bdbvhub.devskill import SCORED, read_scores, write_scores

    rng = np.random.default_rng(5)
    n = 1000
    scores = pd.DataFrame(
        {
            "model": "randomwalknowcast",
            "origin": "2026-10-24",
            "target": "complete",
            "truth_vintage": "2026-12-12",
            "location": "CD-IT",
            "target_end_date": "2026-10-10",
            "crps": rng.lognormal(0, 3, n),
            "log_crps": rng.uniform(0, 1, n) / 3,
        }
    )
    got = read_scores(write_scores(scores, tmp_path / "s.csv.gz"))
    assert list(got.columns) == list(SCORED)
    pd.testing.assert_frame_equal(got, scores[list(SCORED)], check_exact=True)


def test_the_check_s_cli_saves_and_reads_reference_scores():
    from bdbvhub.cli import build_parser

    args = build_parser().parse_args(
        [
            "ft-check",
            "skill",
            "--out",
            "o.csv",
            "--save-scores",
            "s.csv.gz",
            "a",
            "b",
        ]
    )
    assert (args.save_scores, args.scores) == ("s.csv.gz", None)
    args = build_parser().parse_args(
        [
            "ft-check",
            "skill",
            "--out",
            "o.csv",
            "--scores",
            "s.csv.gz",
            "--label",
            "n100=x",
        ]
    )
    assert (args.scores, args.parts, args.label) == ("s.csv.gz", [], ["n100=x"])


def _together(folders, config):
    """The check page's tables with every folder read and scored at once."""
    from bdbvhub.ftcheck import read, release_tasks
    from bdbvhub.reporting.ftcheck_report import MATCH, METRICS
    from nowcasteval.nowcast import resolve_truth_delay, score_releases
    from nowcasteval.scoring import pairwise_skill

    tasks, target, daily, conf = release_tasks(FIXTURE_DATA, config)
    run = read(folders)
    got = score_releases(
        tasks, daily, target, run, truth_delay=resolve_truth_delay(conf, target)
    )
    scores = got.scores.loc[got.scores["target"] == "complete"]
    kw = {"metrics": METRICS, "match_on": MATCH, "rounds": "origin"}
    return {
        "overall": pairwise_skill(scores, "randomwalknowcast", **kw),
        "by_weeks_back": pairwise_skill(
            scores, "randomwalknowcast", by=("weeks_back",), **kw
        ),
        "scores": scores,
        "quantiles": got.quantiles,
        "samples": run.samples,
    }


@pytest.mark.parametrize("split", [False, True])
def test_the_check_page_s_tables_from_stored_scores_are_unchanged(
    scored, tmp_path, split
):
    # Each folder scored once, a release at a time, gives the page the
    # tables that scoring every folder together gives.
    from bdbvhub.reporting import ftcheck_report as page
    from bdbvhub.reporting import ftcheck_scores as fs
    from nowcasteval.nowcast import ReleaseForecasts

    refs, checkpoints, config = scored
    folders = [*refs, checkpoints["n100"]]
    old = _together(folders, config)
    if split:
        # As a check forecast writes it, each release in its own folder.
        whole = ReleaseForecasts.read([folders[-1]])
        folders[-1] = tmp_path / "by-release"
        for origin in sorted(set(whole.runs["origin"].astype(str))):
            ReleaseForecasts(
                whole.runs.loc[whole.runs["origin"].astype(str) == origin],
                whole.samples.loc[
                    whole.samples["origin"].astype(str) == origin
                ],
                whole.delays,
                whole.fits,
            ).write(folders[-1] / "releases" / origin)
    files = [
        fs.store(f, FIXTURE_DATA, tmp_path / f"{f.name}.pkl.gz", config)
        for f in folders
    ]
    new = page.skill_tables(files, FIXTURE_DATA, "randomwalknowcast")
    assert old["overall"]["n"].min() > 0
    for name in ("overall", "by_weeks_back"):
        pd.testing.assert_frame_equal(new[name], old[name], check_exact=True)
    for made in (page.calibration, page.roughness):
        pd.testing.assert_frame_equal(
            made(new["quantiles"]), made(old["quantiles"]), check_exact=True
        )
    pd.testing.assert_frame_equal(
        new["forecasts"],
        fs.final_quantiles(old["samples"]),
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        new["scores"],
        old["scores"].reset_index(drop=True),
        check_exact=True,
    )
    # A folder given in place of its stored tables is scored then.
    direct = page.skill_tables(
        [files[0], files[1], folders[2]],
        FIXTURE_DATA,
        "randomwalknowcast",
        config,
    )
    pd.testing.assert_frame_equal(
        direct["overall"], new["overall"], check_exact=True
    )


def test_a_release_with_no_truth_yet_stores_its_forecasts_alone(
    scored, tmp_path
):
    # The newest release's weeks have no truth: it is on the explorer and
    # adds no score.
    from bdbvhub.reporting import ftcheck_scores as fs

    _, checkpoints, config = scored
    late = tmp_path / "late.toml"
    late.write_text(
        config.read_text().replace("truth_delay = 14", "truth_delay = 400")
    )
    got = fs.score_folder(checkpoints["n100"], FIXTURE_DATA, late)
    assert not len(got["scores"])
    assert len(got["forecasts"])


@pytest.mark.parametrize("origins", [None, ["2026-10-24"]])
def test_the_check_page_stops_where_two_models_gave_the_same_draws(
    scored, tmp_path, origins
):
    # A checkpoint that loaded another model's weights gives its draws, at
    # every release or at one. The page reads the stored scores alone.
    from bdbvhub.reporting import ftcheck_report as page
    from bdbvhub.reporting import ftcheck_scores as fs
    from nowcasteval.nowcast import ReleaseForecasts

    refs, checkpoints, config = scored
    walk = ReleaseForecasts.read([refs[0]])
    own = ReleaseForecasts.read([checkpoints["n100"]])
    here = own.samples["origin"].isin(origins or set(own.samples["origin"]))
    own.samples.loc[here, "value"] = walk.samples.loc[here, "value"]
    twin = tmp_path / "twin"
    own.write(twin)
    files = [
        fs.store(f, FIXTURE_DATA, tmp_path / f"{f.name}.pkl.gz", config)
        for f in (*refs, twin)
    ]
    shutil.rmtree(twin)
    first = origins[0] if origins else "2026-10-17"
    with pytest.raises(
        ValueError,
        match=f"randomwalknowcast and foundation gave identical .*{first}",
    ):
        page.skill_tables(files, FIXTURE_DATA, "randomwalknowcast")


def test_a_model_s_draws_digest_is_of_their_values_in_order(scored):
    from bdbvhub.reporting import ftcheck_scores as fs
    from nowcasteval.nowcast import ReleaseForecasts

    samples = ReleaseForecasts.read([scored[1]["n100"]]).samples
    one = fs.draw_digests(samples)
    assert list(one.columns) == ["model", "origin", "draws"]
    assert len(one) == samples["origin"].nunique() == one["draws"].nunique()
    # Not of the model's name, nor of whole counts kept as integers.
    other = fs.draw_digests(
        samples.assign(model="b", value=samples["value"].astype(int))
    )
    assert list(other["draws"]) == list(one["draws"])
    moved = samples.copy()
    moved.loc[0, "value"] += 1
    assert (fs.draw_digests(moved)["draws"] != one["draws"]).sum() == 1
