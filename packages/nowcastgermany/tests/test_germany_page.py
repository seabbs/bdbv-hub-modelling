"""The German nowcast benchmark page."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from nowcastgermany.evaluation import (
    SCORE_COLUMNS,
    load_germany_config,
)
from nowcastgermany.reporting import germany_page

ROOT = Path(__file__).resolve().parents[3]
CONFIG = load_germany_config(
    ROOT / "packages" / "nowcastgermany" / "config" / "germany.toml"
)


def _rows(models: tuple[tuple[str, float], ...]) -> pd.DataFrame:
    rows = []
    for model, wis in models:
        for place, pool in (
            ("DE", "national"),
            ("DE-BY", "states"),
            ("80+", "age"),
        ):
            for h in (0, -7):
                end = pd.Timestamp("2021-12-01") + pd.Timedelta(days=h)
                rows.append(
                    {
                        "model": model,
                        "target": "40-day",
                        "origin": "2021-12-01",
                        "truth_vintage": str(end + pd.Timedelta(days=40))[:10],
                        "location": place,
                        "target_end_date": str(end)[:10],
                        "horizon": h,
                        "truth": 100.0,
                        **dict.fromkeys(SCORE_COLUMNS, 0.5),
                        "wis": wis,
                        "pool": pool,
                    }
                )
    return pd.DataFrame(rows)


LEVELS = (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)


def _forecasts(models: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    for model in models:
        for origin in ("2021-11-22", "2021-11-23", "2022-02-14"):
            for place in ("DE", "DE-BY", "80+"):
                for h in (0, -7):
                    end = pd.Timestamp(origin) + pd.Timedelta(days=h)
                    for i, q in enumerate(LEVELS):
                        rows.append(
                            {
                                "model": model,
                                "origin": origin,
                                "location": place,
                                "target_end_date": str(end)[:10],
                                "horizon": h,
                                "quantile": q,
                                "value": 10.0 * (i + 1),
                                "truth": 42.0,
                                "truth_vintage": "2022-03-01",
                            }
                        )
    return pd.DataFrame(rows)


def _scores(path: Path) -> None:
    path.mkdir(parents=True)
    ours = ("foundation_zeroshot", "randomwalknowcast")
    _forecasts(ours).to_csv(path / "forecasts.csv.gz", index=False)
    teams = ("KIT", "KIT-frozen_baseline")
    _forecasts(teams).to_csv(path / "teams-forecasts.csv.gz", index=False)
    pd.DataFrame(
        {
            "origin": "2021-11-22",
            "location": "DE",
            "target_end_date": ["2021-11-21", "2021-11-22"],
            "total": [30, 20],
        }
    ).to_csv(path / "asof.csv.gz", index=False)
    ours = _rows((("foundation_zeroshot", 10.0), ("randomwalknowcast", 5.0)))
    held = ours.assign(origin="2022-03-01")
    pd.concat([ours, held]).to_csv(path / "scores.csv.gz", index=False)
    _rows((("KIT", 4.0),)).to_csv(path / "teams.csv.gz", index=False)


def test_page_tables_and_summaries(tmp_path: Path) -> None:
    res = tmp_path / "germany"
    _scores(res)
    fig, gen = tmp_path / "figures", tmp_path / "generated"
    germany_page(fig, gen, res, CONFIG, list)
    table = (gen / "germany-scores.md").read_text()
    assert CONFIG.split_date in table
    assert "randomwalknowcast" in table
    assert "| KIT " in table
    assert "rel_wis" in table
    assert "| wis " not in table
    assert "0.8" in table
    assert '<div class="tablesort" markdown="1">' in table
    data = json.loads((fig / "scoresummary-germany-latest.json").read_text())
    assert [p["id"] for p in data["pools"]] == ["national", "states", "age"]
    names = {p["id"]: p["name"] for p in data["places"]}
    assert names["DE-BY"] == "Bavaria"
    assert names["80+"] == "Age 80+"
    assert data["models"][data["baseline"]]["name"] == "randomwalknowcast"
    assert data["origins"] == ["2021-12-01"]
    assert [m["name"] for m in data["models"]][-1] == "KIT"
    keys = [m["key"] for m in data["metrics"]]
    assert keys == ["wis", "ae_median", "coverage_50", "coverage_95"]
    assert CONFIG.commit[:7] in (gen / "germany-sources.md").read_text()


def test_hidden_models_start_switched_off(tmp_path: Path) -> None:
    res = tmp_path / "germany"
    _scores(res)
    fig, gen = tmp_path / "figures", tmp_path / "generated"
    germany_page(fig, gen, res, CONFIG, list)
    assert CONFIG.hidden == ("KIT-frozen_baseline",)
    data = json.loads((fig / "scoresummary-germany-latest.json").read_text())
    on = {m["name"]: m["on"] for m in data["models"]}
    assert on["randomwalknowcast"]
    assert on["KIT"]


def test_nowcast_explorer_shows_development_plot_dates(tmp_path: Path) -> None:
    res = tmp_path / "germany"
    _scores(res)
    fig, gen = tmp_path / "figures", tmp_path / "generated"
    # The site hides the zero-shot ragged model (docs/site.toml).
    germany_page(
        fig,
        gen,
        res,
        CONFIG,
        lambda ms: [m for m in ms if m != "foundation_zeroshot"],
    )
    assert "explorer-germany.json" in (gen / "germany-nowcasts.md").read_text()
    data = json.loads((fig / "explorer-germany.json").read_text())
    # Every 7th development date from the first; later dates are held out.
    assert data["rounds"] == ["2021-11-22"]
    on = {m["name"]: m["on"] for m in data["models"]}
    assert on == {
        "randomwalknowcast": True,
        "KIT": True,
        "KIT-frozen_baseline": False,
    }
    assert data["levels"] == ["National", "States", "Age groups"]
    assert data["outer"] == "95%"
    # q05 and q95 carry the 2.5% and 97.5% quantiles.
    assert {(r[4], r[8]) for r in data["q"]} == {(10.0, 70.0)}
    assert data["data"]["DE"][0][1] == 42
    assert data["asof"] == [
        [0, "DE", "2021-11-21", 30],
        [0, "DE", "2021-11-22", 20],
    ]


def test_page_says_when_not_run(tmp_path: Path) -> None:
    fig, gen = tmp_path / "figures", tmp_path / "generated"
    germany_page(fig, gen, tmp_path / "missing", CONFIG, list)
    from nowcastgermany.reporting import NOT_RUN

    for name in ("germany-scores.md", "germany-nowcasts.md"):
        assert (gen / name).read_text() == NOT_RUN
    assert "Not yet available" in NOT_RUN


def test_every_model_has_its_own_colour_and_dash() -> None:
    from nowcastgermany.evaluation import TEAM_NAMES
    from nowcastgermany.reporting import model_styles

    models = [*CONFIG.models, *TEAM_NAMES.values()]
    styles = model_styles(models, CONFIG.models)
    assert set(styles) == set(models)
    pairs = [(light, dash) for light, _, dash in styles.values()]
    assert len(set(pairs)) == len(models)


FT = "foundation"


def _with_ft(
    res: Path,
    release: str | None = "paper-germany-0123456789ab",
    checkpoint: str | None = "checkpoint-finetuned",
) -> None:
    """Add the fine-tuned model, as `nowcastgermany stored-load` does."""
    fc = pd.read_csv(res / "forecasts.csv.gz", dtype=str)
    ft = _forecasts((FT,))
    ft = ft.loc[ft["origin"] < CONFIG.split_date]
    pd.concat([fc, ft.astype(str)]).to_csv(
        res / "forecasts.csv.gz", index=False
    )
    sc = pd.read_csv(res / "scores.csv.gz", dtype=str)
    pd.concat([sc, _rows(((FT, 2.5),)).astype(str)]).to_csv(
        res / "scores.csv.gz", index=False
    )
    meta = {
        "release": release,
        "checkpoint": checkpoint,
        "models": [FT, "randomwalknowcast"],
    }
    (res / "units.json").write_text(json.dumps(meta))


def test_the_stored_ft_model_is_scored_on_the_baselines_cells(
    tmp_path: Path,
) -> None:
    res = tmp_path / "germany"
    _scores(res)
    _with_ft(res)
    # A team missing one national cell narrows every national row.
    teams = pd.read_csv(res / "teams.csv.gz", dtype=str)
    gap = _rows((("SU", 3.0),)).astype(str)
    gap = gap.loc[~((gap["pool"] == "national") & (gap["horizon"] == "-7"))]
    pd.concat([teams, gap]).to_csv(res / "teams.csv.gz", index=False)
    fig, gen = tmp_path / "figures", tmp_path / "generated"
    germany_page(fig, gen, res, CONFIG, list)
    table = (gen / "germany-scores.md").read_text()
    rows = [
        [c.strip() for c in line.strip("|").split("|")]
        for line in table.splitlines()
        if line.startswith("|") and "---" not in line
    ]
    head, body = rows[0], rows[1:]
    got = pd.DataFrame(body, columns=head)
    ns = got.pivot(index="pool", columns="model", values="n").astype(int)
    assert FT in ns.columns
    # Every row of a level scores the cells all its models share.
    assert (ns.nunique(axis=1) == 1).all(), ns
    rel = got.loc[got["model"] == FT].set_index("pool")["rel_wis"]
    assert set(rel.astype(float)) == {0.5}
    data = json.loads((fig / "explorer-germany.json").read_text())
    assert FT in {m["name"] for m in data["models"]}


def test_the_page_names_the_release_and_checkpoint(tmp_path: Path) -> None:
    res = tmp_path / "germany"
    _scores(res)
    _with_ft(res)
    fig, gen = tmp_path / "figures", tmp_path / "generated"
    germany_page(fig, gen, res, CONFIG, list)
    note = (gen / "germany-ft.md").read_text()
    # The paper's release the forecasts come from, and the checkpoint.
    assert "releases/tag/paper-germany-0123456789ab" in note
    assert "releases/tag/checkpoint-finetuned" in note
    assert "paper" in note


def test_a_checkpoint_only_staged_is_not_linked(tmp_path: Path) -> None:
    # A staged copy's name is never a release: the page links none.
    for staged in ("checkpoint-slots-66a7a630d729", None):
        res = tmp_path / str(staged) / "germany"
        _scores(res)
        _with_ft(res, checkpoint=staged)
        fig, gen = tmp_path / "figures", tmp_path / str(staged) / "gen"
        germany_page(fig, gen, res, CONFIG, list)
        note = (gen / "germany-ft.md").read_text()
        assert "releases/tag/paper-germany-0123456789ab" in note
        assert "releases/tag/checkpoint" not in note


def test_the_page_says_when_nothing_is_published(tmp_path: Path) -> None:
    gen = tmp_path / "generated"
    res = tmp_path / "germany"
    res.mkdir()
    (res / "units.json").write_text(json.dumps({"release": None}))
    germany_page(tmp_path / "figures", gen, res, CONFIG, list)
    assert "paper-germany" in (gen / "germany-ft.md").read_text()


def test_the_page_writes_no_held_out_date(tmp_path: Path) -> None:
    from nowcastgermany.reporting import held_out_leaks

    res = tmp_path / "germany"
    _scores(res)
    _with_ft(res)
    fig, gen = tmp_path / "figures", tmp_path / "generated"
    germany_page(fig, gen, res, CONFIG, list)
    files = [*fig.glob("*germany*.json"), *gen.glob("germany-*.md")]
    assert len(files) >= 7
    assert held_out_leaks(files, CONFIG.split_date) == []


def test_the_leak_check_finds_held_out_dates(tmp_path: Path) -> None:
    from nowcastgermany.reporting import held_out_leaks

    split = CONFIG.split_date
    ok = tmp_path / "ok.json"
    ok.write_text(
        json.dumps({"origins": ["2022-02-09"], "releases": ["40-day truth"]})
    )
    bad = tmp_path / "scoresummary-germany-latest.json"
    bad.write_text(json.dumps({"origins": ["2022-02-09", split]}))
    page = tmp_path / "index.html"
    # The split date itself is named in the page's prose.
    page.write_text(f"<p>Nowcast dates before {split} only.</p>")
    leaky = tmp_path / "leaky.html"
    leaky.write_text("<td>2022-02-11</td>")
    assert held_out_leaks([ok, page], split) == []
    found = held_out_leaks([ok, bad, page, leaky], split)
    assert len(found) == 2
    assert any("2022-02-11" in f for f in found)
    assert any(split in f and "origins" in f for f in found)


def test_the_page_refuses_to_write_a_held_out_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nowcastgermany import reporting as page

    res = tmp_path / "germany"
    _scores(res)
    # Were the development filter to fail, the guard stops the page.
    monkeypatch.setattr(
        page, "_development", lambda frame, _config: frame, raising=True
    )
    with pytest.raises(ValueError, match="held-out"):
        page.germany_page(
            tmp_path / "figures", tmp_path / "generated", res, CONFIG, list
        )


def test_every_row_scores_the_cells_all_its_models_share(
    tmp_path: Path,
) -> None:
    res = tmp_path / "germany"
    _scores(res)
    _with_ft(res)
    # A team missing one national cell: every model's national row drops
    # it, so each row of a level has the same n.
    teams = pd.read_csv(res / "teams.csv.gz", dtype=str)
    gap = _rows((("SU", 3.0),)).astype(str)
    gap = gap.loc[~((gap["pool"] == "national") & (gap["horizon"] == "-7"))]
    pd.concat([teams, gap]).to_csv(res / "teams.csv.gz", index=False)
    fig, gen = tmp_path / "figures", tmp_path / "generated"
    germany_page(fig, gen, res, CONFIG, list)
    table = (gen / "germany-scores.md").read_text()
    rows = [
        [c.strip() for c in line.strip("|").split("|")]
        for line in table.splitlines()
        if line.startswith("|") and "---" not in line
    ]
    got = pd.DataFrame(rows[1:], columns=rows[0])
    n = got.pivot(index="pool", columns="model", values="n").astype(int)
    assert "SU" in n.columns
    assert (n.nunique(axis=1) == 1).all(), n
    assert n.loc["national"].iloc[0] == 1
    assert n.loc["states"].iloc[0] == 2
    data = json.loads((fig / "scoresummary-germany-latest.json").read_text())
    pool = [p["pool"] for p in data["places"]]
    # The summary's national rows hold the shared cell only (horizon 0).
    national = {
        h
        for r, h in zip(data["rows"], data["horizons"], strict=True)
        if pool[r[3]] == "national"
    }
    assert national == {0}


def test_the_summary_names_no_truth_vintage(tmp_path: Path) -> None:
    res = tmp_path / "germany"
    _scores(res)
    fig, gen = tmp_path / "figures", tmp_path / "generated"
    germany_page(fig, gen, res, CONFIG, list)
    data = json.loads((fig / "scoresummary-germany-latest.json").read_text())
    # The truth's report dates fall up to 40 days after the last nowcast
    # date, in the held-out half, so the page names the truth instead.
    assert data["releases"] == ["40-day truth"]


def test_the_leak_check_covers_truth_vintages(tmp_path: Path) -> None:
    from nowcastgermany.reporting import held_out_leaks

    path = tmp_path / "scoresummary-germany-latest.json"
    path.write_text(json.dumps({"releases": ["2022-03-21"]}))
    assert held_out_leaks([path], CONFIG.split_date)
