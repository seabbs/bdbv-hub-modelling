"""The panels show partial scores, marked so, until the join writes them."""

import json
import os
import pickle

import numpy as np
from flowlib.dashboard import nowcasts, page, runs, training
from test_workflow_dashboard_nowcasts import PAGE, _quantiles, _setup
from test_workflow_dashboard_partial import _release, _truth

HASH = "abc123def456"


def _run(tmp_path, n=100):
    run = tmp_path / "root" / "runs" / "finetuned"
    (run / "train" / f"n{n}").mkdir(parents=True)
    (run / "train" / f"n{n}" / "settings.json").write_text(
        json.dumps({"hash": HASH, "n_outbreaks": n})
    )
    return run


def test_a_german_checkpoint_scoring_now_is_marked_partial(tmp_path):
    cache = tmp_path / "cache" / "germany-days"
    _quantiles(cache / "reference" / "2022-02-09.csv.gz", "randomwalknowcast")
    run = _run(tmp_path)
    unit = run / "scores" / "germany-days"
    # The dates its first shard has forecast so far, one file a date.
    _quantiles(unit / "n100" / "2022-02-09.csv.gz", "foundation")
    (unit / "shards").mkdir()
    (unit / "shards" / "n100-0.done").touch()
    _, refs = _setup()
    rs = [runs.make_run("finetuned", str(run), live=True)]
    built = nowcasts.build(
        cache, rs, refs, levels=PAGE, unit="germany-days", shards=8
    )
    assert HASH in built["sets"]
    assert built["partial"] == {HASH: "partial: 1/8 shards"}
    meta = nowcasts.meta(built, rs, refs, {HASH: 100})
    label = next(m["label"] for m in meta if m["id"] == HASH)
    assert label.endswith("partial: 1/8 shards")
    # Joined: the same files, no longer partial.
    (unit / "n100.done").touch()
    built = nowcasts.build(
        cache, rs, refs, levels=PAGE, unit="germany-days", shards=8
    )
    assert built["partial"] == {}
    meta = nowcasts.meta(built, rs, refs, {HASH: 100})
    assert "partial" not in next(m["label"] for m in meta if m["id"] == HASH)


def test_an_ebola_checkpoint_is_shown_from_its_finished_releases(tmp_path):
    cache = tmp_path / "cache" / "ebola-hub"
    _truth(cache / nowcasts.TRUTH_FILE, "2025-10-01")
    run = _run(tmp_path)
    forecasts = run / "scores" / "ebola-forecasts"
    _release(forecasts / "n100" / "releases" / "2025-10-01", "2025-10-01")
    (forecasts / "shards").mkdir()
    (forecasts / "shards" / "n100-2.done").touch()
    _, refs = _setup()
    rs = [runs.make_run("finetuned", str(run), live=True)]
    built = nowcasts.build(
        cache, rs, refs, levels=PAGE, unit="ebola-hub", shards=6
    )
    assert HASH in built["sets"]
    assert "2025-10-01" in built["origins"]
    assert built["partial"] == {HASH: "partial: 1/6 shards"}
    scores = built["score"]["CD"][HASH]["weekly"]["daily"]
    assert list(scores) == ["2025-10-01"]
    # A new release folder is read on the next build.
    sig = nowcasts._signature(cache, rs, "ebola-hub")
    _release(forecasts / "n100" / "releases" / "2025-10-08", "2025-10-08")
    assert nowcasts._signature(cache, rs, "ebola-hub") != sig


def test_an_ebola_unit_once_written_replaces_its_releases(tmp_path):
    cache = tmp_path / "cache" / "ebola-hub"
    _truth(cache / nowcasts.TRUTH_FILE, "2025-10-01")
    run = _run(tmp_path)
    forecasts = run / "scores" / "ebola-forecasts"
    _release(forecasts / "n100" / "releases" / "2025-10-01", "2025-10-01")
    _quantiles(
        run / "scores" / "ebola-hub" / "n100" / "2025-10-08.csv.gz",
        "foundation",
        location="CD",
        target="weekly",
    )
    (run / "scores" / "ebola-hub" / "n100.done").touch()
    _, refs = _setup()
    rs = [runs.make_run("finetuned", str(run), live=True)]
    built = nowcasts.build(
        cache, rs, refs, levels=PAGE, unit="ebola-hub", shards=6
    )
    scores = built["score"]["CD"][HASH]["weekly"]["daily"]
    assert list(scores) == ["2025-10-08"]
    assert built["partial"] == {}


def _entry(loss):
    a = np.array(loss, dtype=float)
    return {"n": len(a), "loss": a, "nowcast": a / 2, "forecast": a / 2}


def _shard(path, k, shards, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        pickle.dumps({"entries": entries, "shard": k, "shards": shards})
    )


def test_a_partial_validation_loss_is_drawn_apart_with_its_share(tmp_path):
    run = _run(tmp_path, n=200)
    train = run / "train"
    (train / "history.json").write_text(
        json.dumps([{"step": 0, "held_out_loss": 0.5}])
    )
    _shard(
        train / "n200" / "held-out-shards" / "1.pkl", 1, 8, {3: _entry([1, 1])}
    )
    _shard(
        train / "evals" / "step-0000000-shards" / "1.pkl",
        1,
        8,
        {3: _entry([2, 2])},
    )
    r = runs.make_run("finetuned", str(run), live=True)
    cks = [("n200", {"n_outbreaks": 200, "hash": HASH}, None)]
    got = training.loss_run(r, [], cks, lambda s: s, None, "#000", shards=8)
    # No joined loss: the checkpoint is not on the line.
    assert got["ck"] == []
    (point,) = got["ck_partial"]
    assert point["x"] == 200
    assert point["loss"] == 1.0
    assert point["start"]["loss"] == 2.0
    assert point["label"] == "partial: 1/8 shards, 1 blocks"
    # Joined: on the line, no partial point.
    cks = [("n200", {"n_outbreaks": 200, "held_out_loss": 0.9}, None)]
    (train / "n200" / "held-out.json").write_text("{}")
    got = training.loss_run(r, [], cks, lambda s: s, None, "#000", shards=8)
    assert got["ck"] == [[200, 0.9]]
    assert got["ck_partial"] == []


def test_a_loss_with_every_shard_done_is_on_the_line_before_the_join(tmp_path):
    run = _run(tmp_path, n=200)
    train = run / "train"
    (train / "history.json").write_text(json.dumps([{"step": 0}]))
    shards = train / "n200" / "held-out-shards"
    _shard(shards / "0.pkl", 0, 1, {3: _entry([1, 1])})
    start = train / "evals" / "step-0000000-shards" / "0.pkl"
    _shard(start, 0, 1, {3: _entry([2, 2])})
    r = runs.make_run("finetuned", str(run), live=True)
    cks = [("n200", {"n_outbreaks": 200, "hash": HASH}, None)]
    got = training.loss_run(r, [], cks, lambda s: s, None, "#000", shards=1)
    assert got["ck"] == [[200, 1.0]]
    assert got["full0"] == 2.0
    assert got["ck_parts"]["nowcast"] == [[200, 0.5]]
    assert got["parts0"] == {"nowcast": 1.0, "forecast": 1.0}
    assert got["ck_partial"] == []
    html = page.checkpoint_table(r, got | {"ck": cks}, "raw")
    assert "<td>1.0000" in html


def test_the_checkpoint_table_shows_a_partial_loss_as_partial(tmp_path):
    run = _run(tmp_path, n=200)
    train = run / "train"
    _shard(
        train / "n200" / "held-out-shards" / "0.pkl", 0, 8, {0: _entry([3, 3])}
    )
    r = runs.make_run("finetuned", str(run), live=True)
    cks = [("n200", {"n_outbreaks": 200, "hash": HASH}, None)]
    info = training.loss_run(r, [], cks, lambda s: s, None, "#000", shards=8)
    info |= {"ck": cks, "bfull": None}
    html = page.checkpoint_table(r, info, "raw")
    assert "3.0000 (partial: 1/8 shards, 1 blocks)" in html


def test_the_validation_table_lists_partial_checkpoints(tmp_path, monkeypatch):
    run = _run(tmp_path, n=200)
    rows = [
        {
            "run": "finetuned",
            "checkpoint": "n200",
            "outbreaks": 200,
            "model": "foundation",
            "horizons": "all",
            "level": "all",
            "n": 6,
            "wis": 2.5,
            "rel_wis": 0.8,
            "coverage_50": 1.0,
            "coverage_90": 0.5,
        }
    ]
    progress = page.partial.Progress((0, 3), 8)
    monkeypatch.setattr(
        page.partial,
        "validation",
        lambda *_, **__: [("n200", progress, rows)],
    )
    r = runs.make_run("finetuned", str(run), live=True)
    html = page.validation_table([r], {"validation": 8})
    assert "Validation WIS" in html
    assert "partial: 2/8 shards" in html
    assert "0.80" in html


def test_the_ebola_table_lists_checkpoints_still_forecasting(tmp_path):
    run = _run(tmp_path, n=200)
    forecasts = run / "scores" / "ebola-forecasts"
    for release in ("2025-10-01", "2025-10-08"):
        (forecasts / "n200" / "releases" / release).mkdir(parents=True)
    (forecasts / "shards").mkdir()
    (forecasts / "shards" / "n200-0.done").touch()
    r = runs.make_run("finetuned", str(run), live=True)
    html = page.ebola_table([r], tmp_path / "cache", {"ebola-hub": 6})
    assert "Ebola development" in html
    assert "partial: 1/6 shards, 2 releases forecast" in html


def test_the_ebola_table_skips_a_joined_units_marker(tmp_path):
    run = _run(tmp_path, n=200)
    forecasts = run / "scores" / "ebola-forecasts"
    (forecasts / "n200" / "releases" / "2025-10-01").mkdir(parents=True)
    (forecasts / "n100").mkdir()
    (forecasts / "n100.done").touch()
    r = runs.make_run("finetuned", str(run), live=True)
    html = page.ebola_table([r], tmp_path / "cache", {"ebola-hub": 6})
    assert "n200" in html
    assert "n100" in html
    assert "n100.done" not in html


def test_finished_ebola_forecasts_are_scored_before_their_table(
    tmp_path, monkeypatch
):
    import pandas as pd
    from flowlib.dashboard import overview

    from bdbvhub import devskill, devunit

    run = _run(tmp_path, n=200)
    forecasts = run / "scores" / "ebola-forecasts"
    (forecasts / "n200" / "releases" / "2025-10-01").mkdir(parents=True)
    cache = tmp_path / "root" / "scores"
    r = runs.make_run("finetuned", str(run), live=True)
    stored = cache / "ebola-scores" / "reference.csv.gz"
    target = tmp_path / "root" / "hub" / "data" / "target.csv"
    calls = []

    def complete(parts, checkpoints, data):
        # Its places are read from the hub data there.
        assert os.environ["BDBV_DATA_DIR"] == str(data)
        calls.append((parts, dict(checkpoints), data))
        # A nowcast week and a forecast one.
        return pd.DataFrame(
            {
                "model": list(checkpoints) * 2,
                "origin": "2025-10-01",
                "target_end_date": ["2025-09-27", "2025-10-04"],
            }
        )

    def rows(scores, reference):
        [name] = scores["model"].unique()
        return pd.DataFrame(
            [
                {
                    "level": level,
                    "model": model,
                    "rel_crps": 2 * v,
                    "rel_log_crps": v,
                    "crps": 1.0,
                    "n": 21 * len(scores),
                }
                for level in ("all", "national", "provinces")
                for model, v in ((reference, 1.0), (name, 0.71234))
            ]
        )

    monkeypatch.setattr(devskill, "complete_scores", complete)
    monkeypatch.setattr(devskill, "read_scores", lambda _: pd.DataFrame())
    monkeypatch.setattr(devunit, "skill_rows", rows)
    kept = tmp_path / "kept"

    def values():
        got = overview.payload([r], [], cache, [], "R", on_disk=kept)
        return [
            part["values"].get("ebola:national", {}).get("finetuned#200")
            for part in (got, *got["horizons"].values())
        ]

    # Not before the forecasts are joined and the references scored.
    assert values() == [None] * 3
    (forecasts / "n200.done").touch()
    assert values() == [None] * 3
    for path in (stored, target):
        path.parent.mkdir(parents=True)
        path.touch()
    assert values() == [[0.7123, 42], [0.7123, 21], [0.7123, 21]]
    assert calls == [([], {"n200": forecasts / "n200"}, target.parent)]
    html = page.ebola_table([r], cache, {"ebola-hub": 6}, kept)
    assert "<td>n200<td>1.42<td>0.71<td>1.000<td>42" in html
    assert "skill being scored" not in html
    # Kept across builds, and the checkpoint's own table is read instead.
    page.partial._EBOLA.clear()
    assert values() == [[0.7123, 42], [0.7123, 21], [0.7123, 21]]
    assert len(calls) == 1
    table = run / "scores" / "ebola-skill" / "n200.csv"
    table.parent.mkdir()
    table.write_text(
        "level,model,rel_crps,rel_log_crps,crps,n\nnational,n200,3,0.5,1,9\n"
    )
    assert values() == [[0.5, 9], [0.7123, 21], [0.7123, 21]]
