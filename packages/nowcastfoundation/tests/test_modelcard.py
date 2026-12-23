"""The Hugging Face model card of a fine-tuned checkpoint."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from nowcastfoundation import modelcard as mc

ROOT = Path(__file__).resolve().parents[3]

SETTINGS = {
    "hash": "08f3982239a3",
    "chronos_revision": "29ec3766d36d6f73f0696f85560a422f50e8498c",
    "code_sha256": {
        "packages/nowcastfoundation/config/finetune/grid.yaml": "d907d9e5bb58"
        + "0" * 52
    },
    "lags": "one lag count a block: the largest 99% delay",
    "lora": {"r": 8, "alpha": 16, "modules_to_save": ["series_bias"]},
    "series_bias": {
        "pairs": "a place's count and lag series; child to parent",
        "per": "encoder layer, shared by the heads",
        "relations": ["delays", "up"],
    },
    "sources": ["daily", "weekly", "3day"],
    "context": 364,
    "loss_horizon_days": 7,
    "learning_rate": 1e-05,
    "batch_size": 256,
    "n_outbreaks": 3100,
    "steps": 71844,
    "code_commit": "014a2bac52a0a1f6af77b2c64ac548d0fda0245c",
    "release_layer": {
        "start": {"share": 0.15, "delay_days": {"dist": "beta"}},
        "no_lags": {"share": 0.05},
        "lag_jitter": {"share": 0.1, "sd": 0.05},
        "cadences": {"daily": {"daily": 0.4667, "daily_gaps": 0.1}},
    },
}
SUMS = (
    ("adapter_config.json", "a" * 64),
    ("adapter_model.safetensors", "b" * 64),
)
VALIDATION_LOSS = {
    "held_out_loss_start": 0.74,
    "held_out_loss": 0.27,
    "held_out_loss_by_level": {"national": 0.15, "leaf": 0.30},
}
SEVEN_DAY = {"ratio": 1.02, "inside90": 0.91, "rough_ratio": 1.1, "n": 500}


def _scores(**kw: object) -> pd.DataFrame:
    """One nowcast and one forecast of this checkpoint, by reference."""
    row = {
        "hash": "08f3982239a3",
        "study": "Germany",
        "description": "80 dates of German hospitalisations.",
        "level": "National",
        "origins": 80,
        **kw,
    }
    return pd.DataFrame(
        [
            {
                **row,
                "part": part,
                "reference": ref,
                "scale": scale,
                "relative": v,
            }
            for part, ref, scale, v in (
                ("nowcast", mc.RANDOM_WALK, "count", 1.58),
                ("nowcast", mc.RANDOM_WALK, "log", 1.56),
                ("nowcast", mc.RAW, "count", 0.45),
                ("nowcast", mc.RAW, "log", 0.43),
                ("forecast", mc.RANDOM_WALK, "count", 0.95),
                ("forecast", mc.RANDOM_WALK, "log", 1.03),
                ("forecast", mc.RAW, "count", 0.73),
                ("forecast", mc.RAW, "log", 1.2),
            )
        ]
    )


SCORES = _scores()


def _front(card: str) -> dict:
    head, sep, _ = card.removeprefix("---\n").partition("\n---\n")
    assert sep, "the card starts with a YAML front matter block"
    return yaml.safe_load(head)


def _card(**kw: object) -> str:
    evaluation = mc.CardEvaluation(VALIDATION_LOSS, SEVEN_DAY, SCORES)
    args = {
        "settings": SETTINGS,
        "sha256": SUMS,
        "evaluation": evaluation,
        "citation": "@software{x, doi = {10.5281/zenodo.1}}",
        **kw,
    }
    return mc.model_card(**args)  # type: ignore[arg-type]


def test_the_card_carries_the_hub_metadata() -> None:
    front = _front(_card())
    assert front["base_model"] == "amazon/chronos-3-base"
    assert front["library_name"] == "peft"
    assert front["pipeline_tag"] == "time-series-forecasting"
    assert front["license"] == mc.LICENSE
    assert {"nowcasting", "lora"} <= set(front["tags"])


def test_the_card_describes_the_checkpoint() -> None:
    card = _card()
    for text in (
        "amazon/chronos-3-base",
        "29ec3766d36d6f73f0696f85560a422f50e8498c",
        "Apache-2.0",
        "rank 8",
        "alpha 16",
        "biases on Chronos-3's group attention",
        "3,100 simulated outbreaks",
        "d907d9e5bb58",
        "one lag count a block",
        "a place's count and lag series; child to parent",
        "one set per encoder layer, shared by the heads",
        "15% of blocks start their releases late",
        "5% have no lag series and 10% have a lag count moved from the rule",
        "daily (47%), daily with gaps (10%)",
        "`daily`, `weekly`, `3day`",
        "08f3982239a3",
        "a" * 64,
        "014a2bac52a0",
    ):
        assert text in card, text


def test_the_card_says_what_the_run_trained() -> None:
    lora = {"r": 8, "alpha": 16, "feed_forward": True}
    card = _card(settings=SETTINGS | {"lora": lora})
    assert "rank 8, alpha 16, on the feed-forward layers too." in card
    card = _card(settings=SETTINGS | {"lora": {"all_weights": True}})
    assert "Every weight trained, with no LoRA." in card
    assert "rank None" not in card


def test_the_card_has_one_target_row_a_place() -> None:
    card = _card()
    assert "a target row per place" in card
    assert "second target row" not in card
    assert "aggregation head, not from target rows" in card


def test_the_card_states_the_loss_horizon() -> None:
    # Unset, the loss covers each block's whole horizon.
    whole = {k: v for k, v in SETTINGS.items() if k != "loss_horizon_days"}
    card = _card(settings=whole)
    assert "None" not in card
    assert "the loss covers the whole horizon." in card
    assert "the loss covers 7 days after the cut-off" in _card()


def test_the_card_reports_the_evaluation() -> None:
    card = _card()
    assert "0.74" in card
    assert "0.27" in card
    assert "national" in card
    assert "1.02" in card
    assert "91%" in card
    assert "zenodo.1" in card


def test_a_missing_evaluation_says_so() -> None:
    card = mc.model_card(
        settings=SETTINGS,
        sha256=SUMS,
        evaluation=mc.CardEvaluation(),
        citation="",
    )
    # The validation loss and the 7-day check; the scores say so themselves.
    assert card.count(mc.NOT_EVALUATED) == 2
    assert "This checkpoint has no scores on real data." in card
    assert "## Citation" not in card


def test_the_card_states_its_intended_use_and_limits() -> None:
    card = _card()
    assert "## Intended use" in card
    assert "## Limitations" in card


def test_a_card_cites_the_paper_then_the_repository(tmp_path: Path) -> None:
    paper, software = mc.citations(ROOT).split("\n\n")
    assert paper.startswith("@unpublished{holt_finetuning,")
    assert "Fine-tuning a time series foundation model" in paper
    assert "note = {In preparation}" in paper
    assert software == mc.citation_bibtex(ROOT / "CITATION.cff")
    assert mc.citations(tmp_path) == ""


def test_the_paper_s_citation_has_its_title() -> None:
    title = yaml.safe_load((ROOT / "paper/CITATION.cff").read_text())["title"]
    assert f'title: "{title}"' in (ROOT / "paper/main.qmd").read_text()


def test_the_citation_is_the_repository_s() -> None:
    bib = mc.citation_bibtex(ROOT / "CITATION.cff")
    assert bib.startswith("@software{")
    assert "10.5281/zenodo.23942616" in bib
    assert "Abbott, Sam" in bib


def _section(card: str) -> str:
    return card.split("### Scores on real data", 1)[1].split("\n## ", 1)[0]


def test_the_card_gives_nowcasts_and_forecasts_apart() -> None:
    section = _section(_card())
    nowcasts, forecasts = section.split("#### Nowcasts")[1].split(
        "#### Forecasts"
    )
    assert "| Germany | National | 80 | 1.58 | 1.56 | 0.45 | 0.43 |" in nowcasts
    assert "| Germany | National | 80 | 0.95 | 1.03 | 0.73 | 1.20 |" in (
        forecasts
    )
    assert "80 dates of German hospitalisations." in section


def test_the_card_says_where_the_checkpoint_does_worse() -> None:
    assert (
        "This model scores worse than the random walk nowcast in 2 of 2 "
        "nowcast comparisons and 1 of 2 forecast comparisons, and worse than "
        "raw Chronos-3 base in 0 of 2 and 1 of 2."
    ) in _section(_card())


def test_the_card_says_raw_chronos_was_not_compared() -> None:
    scores = SCORES[SCORES["reference"] == mc.RANDOM_WALK]
    section = _section(
        _card(evaluation=mc.CardEvaluation(scores=scores)),
    )
    assert "| Germany | National | 80 | 1.58 | 1.56 |\n" in section
    assert "nan" not in section
    assert (
        "The tables do not compare it with raw Chronos-3 base, whose "
        "forecasts of these data were not to hand when they were made."
    ) in section


def test_the_card_warns_of_scores_on_few_dates() -> None:
    few = "forecast scores rest on only 2 nowcast dates"
    assert "rest on only" not in _section(_card())
    scores = SCORES.assign(
        origins=SCORES["part"].map({"nowcast": 80, "forecast": 2})
    )
    section = _section(_card(evaluation=mc.CardEvaluation(scores=scores)))
    assert f"Its Germany {few}, so read them with care." in section


def test_the_limits_agree_with_what_was_scored() -> None:
    limits = _card().split("## Limitations", 1)[1]
    assert "Scored on real data from Germany only" in limits
    none = _card(evaluation=mc.CardEvaluation())
    assert "This checkpoint has no scores on real data." in none
    assert "case studies" not in none


def test_scores_need_their_columns() -> None:
    with pytest.raises(ValueError, match="relative"):
        mc.CardEvaluation(scores=SCORES.drop(columns="relative"))


def test_the_grid_version_is_read_from_a_code_key_s_variant():
    from nowcastfoundation.modelcard import _training

    settings = {
        "code_sha256": "0123456789ab",
        "code_variant": "bias-grid-abcdef012345",
        "n_outbreaks": 10,
    }
    assert any("`abcdef012345`" in line for line in _training(settings))


def test_the_card_links_the_zenodo_checkpoints_record() -> None:
    card = _card(checkpoints_doi="10.5281/zenodo.99")
    assert "## Checkpoints archive" in card
    assert "https://doi.org/10.5281/zenodo.99" in card


def test_the_card_has_no_archive_link_before_one_is_published() -> None:
    assert "## Checkpoints archive" not in _card()


def test_the_card_opens_with_what_the_model_is_for() -> None:
    body = _card().partition("\n---\n")[2]
    title, heading, *text = [line for line in body.split("\n") if line]
    assert title.startswith("# ")
    assert heading == (
        "**Surveillance expertise, built into a forecasting model**"
    )
    # One sentence a line.
    assert text[0].startswith("The most recent counts in an outbreak are")
    assert text[2].startswith("We simulated thousands of outbreaks")
    assert text[3].endswith("with no model to configure.")
    assert "This model nowcasts and forecasts" not in body


def test_the_card_links_the_demo_before_its_first_section() -> None:
    opening = _card().partition("\n## ")[0]
    assert "https://huggingface.co/spaces/seabbs/chronos-3-nowcast" in opening


def test_the_card_plays_the_demo_s_video() -> None:
    opening = _card().partition("\n## ")[0]
    assert mc.VIDEO.startswith(f"{mc.DEMO}/resolve/main/")
    assert f'<source src="{mc.VIDEO}" type="video/mp4">' in opening
    assert "https://samabbott.co.uk/bdbv-hub-modelling/demo/)" in opening
    # HTML needs a blank line around it to stay apart from the text.
    assert '\n\n<video controls width="100%">\n' in opening
    assert "\n</video>\n\n" in opening


def test_the_technical_detail_is_folded_after_the_citation() -> None:
    card = _card(checkpoints_doi="10.5281/zenodo.99")
    order = [
        "<video",
        "## Use",
        "## Results",
        "## Intended use",
        "## Limitations",
        "## Licence",
        "## Citation",
        "<details>",
        "## Base model and adapter",
        "## Training data",
        "## Expected input",
        "## Checks in training",
        "## Files",
        "## Checkpoints archive",
        "</details>",
        "**Support this project.**",
    ]
    places = [card.index(text) for text in order]
    assert places == sorted(places)


@pytest.mark.parametrize("citation", ["", "@software{x}"])
def test_the_card_ends_with_how_to_support_the_work(citation: str) -> None:
    footer = _card(citation=citation).rpartition("\n---\n")[2].strip()
    assert footer.startswith("**Support this project.**")
    assert footer.endswith("[Get in touch](mailto:contact@samabbott.co.uk)")


def test_the_card_links_the_simulations_dataset() -> None:
    card = _card(dataset="org/sims")
    assert _front(card)["datasets"] == ["org/sims"]
    training = card.split("## Training data", 1)[1].split("##", 1)[0]
    assert "https://huggingface.co/datasets/org/sims" in training
    assert "datasets" not in _front(_card())


@pytest.mark.parametrize("size", ["tiny", "base"])
def test_the_card_shows_the_tested_example_at_its_size(size: str) -> None:
    settings = {"hash": "abc", "size": size}
    card = mc.model_card(settings, (), mc.CardEvaluation(), "")
    path = Path(__file__).parents[3] / "docs" / "examples" / "chronos_ft.py"
    example = path.read_text().partition('"""\n\n')[2]
    code = mc.EXAMPLE.format(size=size)
    assert f"```python\n{code}```" in card
    assert mc.EXAMPLE.format(size="tiny") == example
    # PEFT alone loads it and forecasts wrongly.
    assert "PEFT" in card.partition("## Use")[2]
