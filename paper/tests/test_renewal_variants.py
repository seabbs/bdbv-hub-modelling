"""The renewal model variants compared on the Ebola hub rounds."""

import gzip
import zipfile

import pandas as pd
import pytest
import yaml

from paperdata import ebola
from paperfigs.schema import validate_forecasts
from paperfigs.scores import score_forecasts
from paperpipe.evidence import write_evidence

ROUND = "2026-11-14"
"""The fixture's one hub round."""


def _round_rows(value: float) -> pd.DataFrame:
    """One national forecast of `ROUND` in the hub's format, all `value`."""
    return pd.DataFrame(
        {
            "reference_date": ROUND,
            "forecast_date": "2026-11-10",
            "target": ebola.TARGET,
            "target_end_date": ROUND,
            "location": "CD",
            "output_type": "sample",
            "output_type_id": range(1, 101),
            "value": value,
        }
    )


def _round(tmp_path):
    """A round as submitted: its release, the hub's copy and the ledger.

    The release's `hub.zip` holds every variant; the hub holds what went
    out under `seabbs-renewal`, `renewalbvd` by the ledger, with another
    value than the release's copy, so the test sees which is read.
    """
    release = tmp_path / "releases" / f"round-{ROUND}"
    release.mkdir(parents=True)
    with zipfile.ZipFile(release / "hub.zip", "w") as z:
        for model, value in (
            ("renewal", 4.0),
            ("renewalsp", 8.0),
            ("renewalbvd", 99.0),
        ):
            z.writestr(
                f"hub/2026-11-10/{model}-samples.csv.gz",
                gzip.compress(_round_rows(value).to_csv(index=False).encode()),
            )
    sent = tmp_path / "hub" / "model-output" / "seabbs-renewal"
    sent.mkdir(parents=True)
    _round_rows(2.0).to_csv(sent / f"{ROUND}-seabbs-renewal.csv", index=False)
    ledger = tmp_path / "submissions.csv"
    pd.DataFrame(
        [[ROUND, "seabbs-renewal", "submitted", "renewalbvd"]],
        columns=["reference_date", "hub_id", "status", "model"],
    ).to_csv(ledger, index=False)
    releases = {f"round-{ROUND}": release / "hub.zip"}
    return releases, tmp_path / "hub", ledger


def _round_scores(tmp_path):
    """Score the round's forecasts as the paper's Ebola study reads them.

    Our models as issued (`ebola.as_issued`), with the hub's forecasts,
    our submission under its hub id among them.
    """
    releases, hub, ledger = _round(tmp_path)
    path = tmp_path / "round-releases.csv.gz"
    ebola.write_release_samples(releases, ledger, path)
    issued = ebola.as_issued(
        ebola.hub_samples(hub), ebola.round_samples(path), ledger
    )
    table = pd.concat(
        [ebola.as_table(issued.drop(columns="source")), ebola.load(hub)],
        ignore_index=True,
    ).assign(truth=0.0)
    return score_forecasts(validate_forecasts(table)), ledger


def test_the_variants_are_scored_on_the_rounds_as_submitted(tmp_path) -> None:
    from paperpipe.renewal import renewal_variants

    scores, ledger = _round_scores(tmp_path)
    # A release-backtest forecast of a variant, not of a round, is left out.
    backtest = scores.loc[scores["model"] == "renewal"].assign(
        model="renewalbvd",
        origin_date=pd.Timestamp("2026-10-03"),
        score=1000.0,
    )
    scores = pd.concat([scores, backtest], ignore_index=True)
    out = renewal_variants(scores, ledger).set_index(["comparison", "level"])
    # renewalbvd is the hub's copy (2), not the release's (99).
    assert out.loc[("bvd", "national"), "rel_score"] == pytest.approx(0.5)
    assert out.loc[("bvd", "national"), "n"] == 1
    assert out.loc[("pooling", "national"), "rel_score"] == pytest.approx(0.5)


def test_the_renewal_step_reads_the_ledger(tmp_path) -> None:
    from paperpipe.__main__ import main

    scores, ledger = _round_scores(tmp_path)
    path = tmp_path / "ebola.csv.gz"
    scores.to_csv(path, index=False)
    out = tmp_path / "renewal-variants.csv"
    main(
        [
            "renewal-variants",
            "--scores",
            str(path),
            "--ledger",
            str(ledger),
            "--out",
            str(out),
        ]
    )
    got = pd.read_csv(out).set_index("comparison")
    assert got.loc["bvd", "rel_score"] == pytest.approx(0.5)


def _scores() -> pd.DataFrame:
    """Ebola WIS rows: renewalbvd halves renewal, renewalsp doubles it.

    `renewalsp` misses one zone, so its pair is scored on the rest.
    """
    rows = []
    places = ("CD", "CD-KS", "CD-KS-BU", "CD-KS-MW")
    for model, scale in (
        ("renewal", 2.0),
        ("renewalbvd", 1.0),
        ("renewalsp", 4.0),
        ("randomwalknowcast", 3.0),
    ):
        for place in places:
            if model == "renewalsp" and place == "CD-KS-MW":
                continue
            for origin in ("2026-07-04", "2026-07-11"):
                rows.append(
                    {
                        "study": "ebola",
                        "model": model,
                        "location": place,
                        "stratum": "all",
                        "origin_date": pd.Timestamp(origin),
                        "target_date": pd.Timestamp(origin),
                        "horizon": 0,
                        "truth": 5.0,
                        "metric": "wis",
                        "score": scale,
                        "log_score": scale / 10,
                        "bias": 0.0,
                    }
                )
    return pd.DataFrame(rows)


def _ledger(path):
    """The ledger of `_scores`' rounds, where only the walk went out."""
    pd.DataFrame(
        [
            [origin, "seabbs-rwnowcast", "submitted", "randomwalknowcast"]
            for origin in ("2026-07-04", "2026-07-11")
        ],
        columns=["reference_date", "hub_id", "status", "model"],
    ).to_csv(path, index=False)
    return path


def test_each_pair_is_compared_by_level_on_the_forecasts_both_made(
    tmp_path,
) -> None:
    from paperpipe.renewal import renewal_variants

    ledger = _ledger(tmp_path / "submissions.csv")
    out = renewal_variants(_scores(), ledger).set_index(["comparison", "level"])
    assert set(out.index.get_level_values("level")) == {
        "national",
        "provinces",
        "zones",
    }
    assert out.loc[("bvd", "national"), "rel_score"] == pytest.approx(0.5)
    assert out.loc[("bvd", "zones"), "n"] == 4
    assert out.loc[("pooling", "zones"), "rel_score"] == pytest.approx(0.5)
    # renewalsp has one zone fewer, so the pair shares two of them.
    assert out.loc[("pooling", "zones"), "n"] == 2
    assert out.loc[("pooling", "national"), "rel_log_score"] == pytest.approx(
        0.5
    )


def test_the_comparison_is_quoted_and_tabled(tmp_path) -> None:
    from paperpipe.renewal import renewal_variants

    out = write_evidence(
        {}, tmp_path / "si", tmp_path / "f", tmp_path / "e.yml"
    )
    assert out["evidence"]["renewal"]["bvd"]["national"] == (
        "(not yet available)"
    )
    assert "waits on" in (tmp_path / "si" / "renewal-variants.md").read_text()
    rows = tmp_path / "renewal-variants.csv"
    ledger = _ledger(tmp_path / "submissions.csv")
    renewal_variants(_scores(), ledger).to_csv(rows, index=False)
    write_evidence(
        {"renewal_variants": rows},
        tmp_path / "si",
        tmp_path / "f",
        tmp_path / "e.yml",
    )
    doc = yaml.safe_load((tmp_path / "e.yml").read_text())["evidence"]
    assert doc["renewal"]["bvd"]["national"] == 0.5
    assert doc["renewal"]["bvd"]["national_change"] == "-50.0%"
    assert doc["renewal"]["pooling"]["zones"] == 0.5
    table = (tmp_path / "si" / "renewal-variants.md").read_text()
    assert "Zones" in table


def test_a_development_renewal_step_keeps_the_rounds_before_the_cut(
    tmp_path,
) -> None:
    from paperpipe.__main__ import main

    scores, ledger = _round_scores(tmp_path)
    path = tmp_path / "ebola.csv.gz"
    scores.to_csv(path, index=False)
    out = tmp_path / "renewal-variants.csv"
    args = ["renewal-variants", "--scores", str(path), "--ledger", str(ledger)]
    main([*args, "--out", str(out), "--before", ROUND])
    assert pd.read_csv(out).empty
    main([*args, "--out", str(out), "--before", "2026-11-21"])
    assert not pd.read_csv(out).empty
