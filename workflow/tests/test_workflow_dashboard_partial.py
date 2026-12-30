"""Partial scores from a checkpoint's finished shard jobs, before the join.

Fake shard files stand for the shard jobs' outputs; the readers only
read them.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from flowlib.dashboard import partial


def test_progress_says_the_share_done_until_joined():
    assert partial.Progress((0, 2, 5), 8).label() == "partial: 3/8 shards"
    assert partial.Progress((0, 2, 5), 8).partial
    joined = partial.Progress(tuple(range(8)), 8, gathered=True)
    assert joined.label() == ""
    assert not joined.partial


def test_checkpoint_folders_are_n_digit_folders_in_order(tmp_path):
    for name in ("n1600", "n200", "nfoo", "n"):
        (tmp_path / name).mkdir()
    (tmp_path / "n1600.done").touch()
    (tmp_path / "n50").touch()
    got = partial.checkpoint_folders(tmp_path)
    assert [p.name for p in got] == ["n200", "n1600"]


def test_shard_counts_are_the_workflows():
    config = {
        "score": {
            "germany_shards": 8,
            "eval_shards": 8,
            "validation": {"shards": 8, "outbreaks": 5},
        },
        "ebola_dev": {"shards": 6},
    }
    got = partial.shard_counts(config, {"GERMANY_SHARDS": "4"})
    assert got == {
        "germany-days": 4,
        "loss": 8,
        "validation": 5,
        "ebola-hub": 6,
    }


def test_a_units_progress_reads_its_shard_stamps(tmp_path):
    scores = tmp_path / "scores"
    shards = scores / "germany-days" / "shards"
    shards.mkdir(parents=True)
    for k in (0, 3):
        (shards / f"n200-{k}.done").touch()
    # Another checkpoint's stamp is not this one's.
    (shards / "n400-1.done").touch()
    got = partial.unit_progress(scores, "germany-days", "n200", 8)
    assert got.done == (0, 3)
    assert got.partial
    (scores / "germany-days" / "n200.done").touch()
    assert not partial.unit_progress(scores, "germany-days", "n200", 8).partial


def test_an_ebola_units_shards_are_its_forecasts(tmp_path):
    scores = tmp_path / "scores"
    shards = scores / "ebola-forecasts" / "shards"
    shards.mkdir(parents=True)
    (shards / "n200-1.done").touch()
    got = partial.unit_progress(scores, "ebola-hub", "n200", 6)
    assert got.done == (1,)
    assert got.label() == "partial: 1/6 shards"


def test_only_finished_release_folders_are_read(tmp_path):
    releases = tmp_path / "n200" / "releases"
    (releases / "2025-10-01").mkdir(parents=True)
    (releases / "2025-10-08").mkdir()
    (releases / ".2025-10-15.tmp").mkdir()
    got = partial.release_folders(tmp_path / "n200")
    assert [p.name for p in got] == ["2025-10-01", "2025-10-08"]
    assert partial.release_folders(tmp_path / "none") == []


def _entry(loss, nowcast, forecast, n=2):
    return {
        "n": n,
        "loss": np.array(loss, dtype=float),
        "nowcast": np.array(nowcast, dtype=float),
        "forecast": np.array(forecast, dtype=float),
    }


def _write(path, shard, shards, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        pickle.dumps({"entries": entries, "shard": shard, "shards": shards})
    )


def test_a_partial_validation_loss_sums_the_finished_shards(tmp_path):
    train = tmp_path / "train"
    folder = train / "n200" / "held-out-shards"
    _write(folder / "0.pkl", 0, 4, {0: _entry([1, 3], [1, 1], [0, 2])})
    _write(folder / "2.pkl", 2, 4, {5: _entry([2, 2], [1, 1], [1, 1])})
    # A shard being written is not read.
    (folder / "1.pkl.tmp").write_bytes(b"half")
    # Step 0's shards hold every block, here twice the loss.
    base = train / "evals" / "step-0000000-shards"
    _write(
        base / "0.pkl",
        0,
        4,
        {
            0: _entry([2, 6], [2, 2], [0, 4]),
            5: _entry([4, 4], [2, 2], [2, 2]),
            7: _entry([9, 9], [9, 9], [0, 0]),
        },
    )
    got = partial.validation_loss(train, "n200", 8)
    # Rows' summed loss over their count, as the join sums them.
    assert got["loss"] == pytest.approx(8 / 4)
    assert got["nowcast"] == pytest.approx(4 / 4)
    assert got["forecast"] == pytest.approx(4 / 4)
    # Step 0 on the same blocks, not its block 7.
    assert got["start"]["loss"] == pytest.approx(16 / 4)
    assert got["blocks"] == 2
    assert got["progress"].done == (0, 2)
    assert got["progress"].total == 4
    assert got["progress"].label() == "partial: 2/4 shards"


def test_no_start_loss_unless_step_0_has_every_block(tmp_path):
    train = tmp_path / "train"
    folder = train / "n200" / "held-out-shards"
    _write(folder / "0.pkl", 0, 4, {0: _entry([1, 3], [1, 1], [0, 2])})
    # Step 0 taken from the cache: its shards are empty.
    _write(train / "evals" / "step-0000000-shards" / "0.pkl", 0, 4, {})
    assert partial.validation_loss(train, "n200", 4)["start"] is None


def test_the_joined_sidecar_replaces_the_partial_loss(tmp_path):
    train = tmp_path / "train"
    folder = train / "n200" / "held-out-shards"
    _write(folder / "0.pkl", 0, 4, {0: _entry([1, 3], [1, 1], [0, 2])})
    (train / "n200" / partial.SIDECAR).write_text("{}")
    assert partial.validation_loss(train, "n200", 4) is None
    assert partial.validation_loss(train, "n400", 4) is None


def _scores(model: str, wis: float, outbreak: int) -> pd.DataFrame:
    rows = [
        {
            "study": "synthetic",
            "model": model,
            "metric": "wis",
            "location": f"{outbreak}_CD",
            "stratum": "all",
            "origin_date": "2026-01-03",
            "target_date": "2026-01-03",
            "horizon": horizon,
            "score": wis,
            "log_score": 0.1,
            "bias": 0.0,
            "coverage_50": 1.0,
            "coverage_90": 0.5,
        }
        for horizon in (-7, 0, 7)
    ]
    return pd.DataFrame(rows)


def _shard_files(folder: Path, k: int, obs: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{k}.csv.gz"
    path.write_text(f"forecasts {k}")
    partial.observations(path).write_text(obs)
    return path


def test_partial_validation_is_relative_to_zero_shot_on_its_shards(tmp_path):
    root = tmp_path / "root"
    run = root / "runs" / "r"
    mine = run / "train" / "n200" / "validation-synthetic-shards"
    zs = root / "validation-synthetic" / "zero-shot-abc" / "shards"
    other = root / "validation-synthetic" / "zero-shot-def" / "shards"
    for k in (0, 3):
        _shard_files(mine, k, f"obs {k}")
        _shard_files(zs, k, f"obs {k}")
    # A shard zero-shot has not finished is not scored yet.
    _shard_files(mine, 5, "obs 5")
    # Another run's zero-shot, of other simulations, is not matched.
    _shard_files(other, 5, "other obs 5")
    # Each shard's scores: the checkpoint half zero-shot's WIS on
    # shard 0, the same on shard 3.
    wis = {
        str(mine / "0.csv.gz"): _scores("foundation", 1.0, 0),
        str(zs / "0.csv.gz"): _scores("foundation_zeroshot", 2.0, 0),
        str(mine / "3.csv.gz"): _scores("foundation", 4.0, 3),
        str(zs / "3.csv.gz"): _scores("foundation_zeroshot", 4.0, 3),
    }
    got = partial.validation(run, "r", 8, score=lambda p: wis[str(p)])
    assert len(got) == 1
    name, progress, rows = got[0]
    assert name == "n200"
    assert progress.done == (0, 3)
    assert progress.label() == "partial: 2/8 shards"
    one = next(
        r for r in rows if r["horizons"] == "all" and r["level"] == "all"
    )
    assert one["checkpoint"] == "n200"
    assert one["outbreaks"] == 200
    assert one["wis"] == pytest.approx(2.5)
    assert one["rel_wis"] == pytest.approx(5 / 6)
    assert one["n"] == 6
    assert all(r["checkpoint"] == "n200" for r in rows)


def test_zero_shot_is_scored_before_a_run_s_first_checkpoint(tmp_path):
    root = tmp_path / "root"
    run = root / "runs" / "r"
    (run / "train" / "n100").mkdir(parents=True)
    where = root / "validation-synthetic"
    zs = _shard_files(where / "zero-shot-abc" / "shards", 0, "obs 0")
    other = _shard_files(where / "zero-shot-def" / "shards", 0, "obs 0")
    wis = {
        str(zs): _scores("foundation_zeroshot", 3.0, 0),
        str(other): _scores("foundation_zeroshot", 9.0, 0),
    }

    def rows(key="abc"):
        return partial.validation(
            run, "r", 1, score=lambda p: wis[str(p)], key=key
        )

    # Nothing to compare with until the random walk nowcast is there.
    assert rows() == []
    walk = _shard_files(where / "randomwalk-nowcast-x" / "shards", 0, "obs 0")
    wis[str(walk)] = _scores("randomwalknowcast", 2.0, 0)
    [(name, progress, got)] = rows()
    assert name == "zero-shot"
    assert progress.gathered
    assert {r["checkpoint"] for r in got} == {"zero-shot"}
    by = {
        r["model"]: r["rel_wis_walk"]
        for r in got
        if r["horizons"] == "all" and r["level"] == "all"
    }
    assert by == {
        "foundation_zeroshot": pytest.approx(1.5),
        "randomwalknowcast": pytest.approx(1.0),
    }
    # A run whose own zero-shot is not known has none.
    assert rows(key="") == []


def test_a_checkpoint_in_the_joined_table_is_not_partial(tmp_path):
    root = tmp_path / "root"
    run = root / "runs" / "r"
    mine = run / "train" / "n200" / "validation-synthetic-shards"
    zs = root / "validation-synthetic" / "zero-shot-abc" / "shards"
    _shard_files(mine, 0, "obs 0")
    _shard_files(zs, 0, "obs 0")
    (run / "reports").mkdir(parents=True)
    (run / partial.VALIDATION_SCORES).write_text(
        "run,checkpoint,outbreaks\nr,n200,200\n"
    )
    assert partial.validation(run, "r", 8, score=lambda _: None) == []


def _release(folder: Path, release: str, model: str = "foundation") -> None:
    from bdbvhub.devunit import round_of
    from nowcasteval.nowcast import ReleaseForecasts

    samples = pd.DataFrame(
        {
            "model": model,
            "origin": release,
            "location": "CD",
            "target_end_date": round_of(release),
            "sample": range(20),
            "value": np.arange(20, dtype=float),
        }
    )
    empty = pd.DataFrame({"model": [], "origin": []})
    ran = pd.DataFrame(
        {"model": [model], "origin": [release], "status": ["forecast"]}
    )
    ReleaseForecasts(runs=ran, samples=samples, delays=empty, fits=empty).write(
        folder
    )


def _truth(path: Path, release: str, value: float = 12.0) -> None:
    from bdbvhub.devunit import round_of

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "location": ["CD"],
            "target": ["weekly"],
            "target_end_date": [round_of(release)],
            "truth": [value],
            "truth_vintage": ["2025-11-20"],
        }
    ).to_csv(path, index=False)


def test_an_ebola_release_gives_the_units_rows(tmp_path):
    from bdbvhub.devunit import unit_rows
    from nowcasteval.nowcast import ReleaseForecasts

    release = tmp_path / "releases" / "2025-10-01"
    _release(release, "2025-10-01")
    truth = tmp_path / "truth.csv.gz"
    _truth(truth, "2025-10-01")
    got = list(partial.ebola_rows(release, truth))
    want = unit_rows(
        ReleaseForecasts.read([release]).samples, pd.read_csv(truth)
    )
    assert len(got) == len(want) > 0
    assert {r["quantile"] for r in got} >= {"0.025", "0.5", "0.975"}
    assert {float(r["truth"]) for r in got} == {12.0}
    assert {r["model"] for r in got} == {"foundation"}
    # No truth file, no rows: nothing is scored without the truth.
    assert list(partial.ebola_rows(release, tmp_path / "none.csv.gz")) == []


def test_validation_skips_files_named_like_checkpoints(tmp_path):
    # A run's train folder holds n<N>.log beside the n<N>/ folders.
    train = tmp_path / "train"
    (train / "n100").mkdir(parents=True)
    (train / "n800.log").write_text("")
    assert partial.validation(tmp_path, "finetuned", 8) == []


def test_partial_validation_never_takes_another_zero_shot_model(tmp_path):
    # Zero-shot on the random walk nowcast forecasts the same
    # outbreaks, in a folder of its own; it is never the reference.
    root = tmp_path / "root"
    run = root / "runs" / "r"
    mine = run / "train" / "n200" / "validation-synthetic-shards"
    walk = (
        root / "validation-synthetic" / "baselinenowcast-zero-shot-abc"
    ) / "shards"
    _shard_files(mine, 0, "obs 0")
    _shard_files(walk, 0, "obs 0")
    assert partial.zero_shot_shard(run, mine / "0.csv.gz") is None


def test_the_validation_table_names_a_further_zero_shot_model():
    import dataclasses

    from flowlib.dashboard import page, runs

    def row(model, checkpoint):
        return {"model": model, "checkpoint": checkpoint}

    assert page._validation_checkpoint(row("foundation", "n200")) == "n200"
    assert (
        page._validation_checkpoint(row("foundation_zeroshot", "zero-shot"))
        == "zero-shot"
    )
    walk = page._validation_checkpoint(
        row("foundation_zeroshot_baselinenowcast", "zero-shot")
    )
    assert walk.startswith("zero-shot (")
    assert walk != "zero-shot"
    # With its run, zero-shot names the run's size, whatever the sizes.
    tiny = dataclasses.replace(runs.make_run("t", None), size="tiny")
    assert (
        page._validation_checkpoint(
            row("foundation_zeroshot", "zero-shot"), tiny
        )
        == "zero-shot (tiny)"
    )
    unsized = runs.make_run("b", None)
    assert (
        page._validation_checkpoint(
            row("foundation_zeroshot", "zero-shot"), unsized
        )
        == "zero-shot (base)"
    )


def test_german_rows_come_from_the_finished_units(tmp_path, monkeypatch):
    import pandas as pd

    from nowcastgermany import checkpoint as ck

    run, cache = tmp_path / "r", tmp_path / "cache"
    units = run / "scores" / "germany-days"
    for n in (100, 400, 800):
        (units / f"n{n}").mkdir(parents=True)
    # n800 is still being scored.
    for n in (100, 400):
        (units / f"n{n}.done").touch()

    def scores(label, model, wis, dates):
        return pd.DataFrame(
            {
                "level": "national",
                "origin": dates,
                "location": "DE",
                "target_end_date": "2022-01-09",
                "horizon": 3,
                "model": model,
                "checkpoint": label,
                "wis": wis,
                "log_wis": wis,
            }
        )

    days = ["2022-01-01", "2022-01-02"]
    reference = pd.concat(
        [
            scores("zero-shot", ck.BASELINE, 2.0, days),
            # Zero-shot has forecast one date so far.
            scores("zero-shot", "foundation_zeroshot", 1.0, days[:1]),
        ]
    )
    got = {
        "reference-mini": reference,
        "n100": scores("n100", "foundation_zeroshot", 3.0, days),
        "n400": scores("n400", "foundation_zeroshot", 1.0, days),
    }
    monkeypatch.setattr(
        partial,
        "_german_scores",
        lambda _, lb, __, target: got.get(lb) if target == "7day" else None,
    )
    rows = partial.german(run, cache, "mini")
    # Forecasts alone here: a part of the horizons, and over them all.
    assert {r["horizons"] for r in rows} == {"all", "forecast"}
    rows = [r for r in rows if r["horizons"] == "all"]
    by = {(r["model"], r["checkpoint"]): r for r in rows}
    assert set(by) == {
        (ck.BASELINE, "zero-shot"),
        ("foundation_zeroshot", "n100"),
        ("foundation_zeroshot", "n400"),
    }
    assert by["foundation_zeroshot", "n100"]["rel_log_wis"] == 1.5
    assert by["foundation_zeroshot", "n400"]["rel_log_wis"] == 0.5
    assert by["foundation_zeroshot", "n400"]["outbreaks"] == 400
    assert {r["n"] for r in rows} == {2}
    # Before the first checkpoint is scored, the reference models alone.
    for n in (100, 400):
        (units / f"n{n}.done").unlink()
    alone = partial.german(run, cache, "mini")
    assert {(r["model"], r["checkpoint"]) for r in alone} == {
        (ck.BASELINE, "zero-shot")
    }
    # Nothing to compare with yet.
    got["reference-mini"] = None
    assert partial.german(run, cache, "mini") == []


def test_german_rows_are_of_each_target_with_its_own_cells(
    tmp_path, monkeypatch
):
    import pandas as pd

    from nowcastgermany import checkpoint as ck

    run, cache = tmp_path / "r", tmp_path / "cache"
    units = run / "scores" / "germany-days"
    (units / "n100").mkdir(parents=True)
    (units / "n100.done").touch()
    ends = {"7day": ["2022-01-09"], "daily": ["2022-01-08", "2022-01-09"]}
    wis = {"7day": 1.0, "daily": 6.0}

    def scores(_folder, label, _on_disk, target):
        tuned = label == "n100"
        return pd.DataFrame(
            {
                "level": "national",
                "origin": "2022-01-01",
                "location": "DE",
                "target_end_date": ends[target],
                "horizon": 3,
                "model": "foundation_zeroshot" if tuned else ck.BASELINE,
                "checkpoint": label if tuned else "zero-shot",
                "wis": wis[target] if tuned else 2.0,
                "log_wis": wis[target] if tuned else 2.0,
            }
        )

    monkeypatch.setattr(partial, "_german_scores", scores)
    got = {
        r["target"]: (r["rel_log_wis"], r["n"])
        for r in partial.german(run, cache, "mini")
        if r["checkpoint"] == "n100" and r["horizons"] == "all"
    }
    assert got == {"7day": (0.5, 1), "daily": (3.0, 2)}


def test_a_german_unit_s_scores_are_kept_across_builds(tmp_path):
    import pandas as pd

    made = []

    def score():
        made.append(1)
        return pd.DataFrame({"wis": [1.0]})

    kept = tmp_path / "kept" / "a.pkl"
    for _ in range(2):
        assert partial._kept(kept, score)["wis"].tolist() == [1.0]
    assert len(made) == 1
    # One that cannot be read is made again.
    kept.write_bytes(b"cut short")
    partial._kept(kept, score)
    assert len(made) == 2
    # A unit with no scores yet is asked again next time.
    assert partial._kept(tmp_path / "none.pkl", lambda: None) is None
    assert not (tmp_path / "none.pkl").exists()


def test_a_german_unit_is_scored_on_both_scales(tmp_path, monkeypatch):
    # `wis` is of the counts and `log_wis` of log(x + 1), each by cell.
    import numpy as np
    import pandas as pd

    from nowcastgermany import checkpoint as ck
    from nowcastgermany import evaluation as de

    cell = {c: "x" for c in ck.GERMANY_CELL if c != "origin"}
    row = {**cell, "origin": "2021-12-01", "horizon": 0, "model": "m"}
    fc = pd.DataFrame([{**row, "value": 20.0, "truth": 10.0}])

    def score(frame, _):
        wis = (frame["value"] - frame["truth"]).abs()
        return frame.assign(wis=wis, pool="national")

    monkeypatch.setattr(ck, "unit_cached", lambda *_: fc)
    monkeypatch.setattr(ck, "tag", lambda f, lb: f.assign(checkpoint=lb))
    monkeypatch.setattr(ck, "HORIZON_PARTS", {"nowcast": lambda h: h <= 0})
    monkeypatch.setattr(de, "score_germany", score)
    got = partial._german_scores(tmp_path, "n1", None)
    assert got["wis"].iloc[0] == 10.0
    assert np.isclose(got["log_wis"].iloc[0], np.log(21 / 11))


def _unit_rows(target, value):
    """Return one day's forecast of view `target`: `value` for a truth of 10."""
    import pandas as pd

    from nowcastgermany import evaluation as de

    levels = sorted({*de.QUANTILE_LEVELS, *de.OUTER_LEVELS})
    return pd.DataFrame(
        {
            "model": "foundation",
            "target": target,
            "origin": "2021-12-01",
            "location": "DE",
            "target_end_date": "2021-12-01",
            "horizon": 0,
            "quantile": levels,
            "value": value,
            "truth": 10.0,
            "truth_vintage": "2022-01-10",
        }
    )


def test_a_german_unit_s_two_views_are_scored_and_kept_apart(tmp_path):
    # Read from the unit's own file, scored, then read back as kept.
    import pandas as pd

    unit, kept = tmp_path / "n1", tmp_path / "kept"
    unit.mkdir()
    pd.concat([_unit_rows("7day", 70.0), _unit_rows("daily", 13.0)]).to_csv(
        unit / "2021-12-01.csv.gz", index=False
    )
    for _ in range(2):
        partial._GERMAN.clear()
        got = {
            t: partial._german_scores(unit, "n1", kept, t)["wis"].iloc[0]
            for t in ("7day", "daily")
        }
        assert got == pytest.approx({"7day": 60.0, "daily": 3.0})
    assert len(list(kept.iterdir())) == 2
