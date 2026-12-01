"""Every figure and table the paper reads has a producer."""

import re
from pathlib import Path

from paperpipe.outputs import FAIR_STUDIES, FIGURES, JOINT_STUDIES

PAPER = Path(__file__).parents[1]
TEXT = "\n".join((PAPER / n).read_text() for n in ("main.qmd", "si.qmd"))
STUDY_FIGURE = re.compile(
    r"build/figures/(main|si)/(synthetic|germany|ebola)-([\w-]+)\.png"
)


def test_every_study_figure_the_paper_reads_is_made() -> None:
    read = set(STUDY_FIGURE.findall(TEXT))
    made = {
        (part, study, name)
        for study, parts in FIGURES.items()
        for part, names in parts.items()
        for name in names
    }
    assert read <= made, sorted(read - made)


def test_every_study_figure_made_is_read() -> None:
    read = set(STUDY_FIGURE.findall(TEXT))
    made = {
        (part, study, name)
        for study, parts in FIGURES.items()
        for part, names in parts.items()
        for name in names
    }
    assert made <= read, sorted(made - read)


def test_the_joint_tables_the_paper_reads_are_the_joint_studies() -> None:
    read = set(re.findall(r"build/tables/main/(\w+)-joint\.md", TEXT))
    assert read == set(JOINT_STUDIES)


def test_only_the_ebola_study_has_fair_scores() -> None:
    # Fair sample scores compare our models with the hub's submitted
    # trajectories, in the SI, so only the Ebola study has them.
    assert JOINT_STUDIES == ("ebola",)
    assert FAIR_STUDIES == ("ebola",)
    fair = {
        s for s, parts in FIGURES.items() if "si-results-crps" in parts["si"]
    }
    assert fair == set(FAIR_STUDIES)


def test_the_si_includes_the_coupling_and_renewal_variant_tables() -> None:
    for name in ("coupling", "renewal-variants"):
        include = f"{{{{< include build/tables/si/{name}.md >}}}}"
        assert TEXT.count(include) == 1, name
    assert "Held out until the paper run" not in TEXT


META = re.compile(r"\{\{< meta ([\w.]+) >\}\}")
FENCE = re.compile(r"^(:{3,})\s*(\{.*\})?\s*$")
HIDDEN = re.compile(r'\.content-visible\s+when-meta="results\.(\w+)\.shown"')


def _quoted_keys(text: str) -> dict[str | None, set[str]]:
    """Return each meta key the text quotes, by the study hiding it.

    A key inside a `content-visible when-meta="results.<study>.shown"`
    div is under that study, which a run without it hides; every other
    key is under None.
    """
    stack: list[str | None] = []
    keys: dict[str | None, set[str]] = {}
    for line in text.splitlines():
        fence = FENCE.match(line)
        if fence and fence.group(2):
            hides = HIDDEN.search(fence.group(2))
            stack.append(hides.group(1) if hides else None)
        elif fence:
            stack.pop()
        study = next((s for s in reversed(stack) if s), None)
        for key in META.findall(line):
            keys.setdefault(study, set()).add(key)
    assert not stack, "a div is left open"
    return keys


def _written(tmp_path: Path, studies: tuple[str, ...]) -> dict:
    """Return the metadata a run of `studies` writes, results and evidence."""
    import pandas as pd
    import yaml

    from paperpipe.evidence import write_evidence
    from paperpipe.summary import study_summary, write_summary

    scores = pd.DataFrame(
        {
            "model": ["randomwalknowcast", "foundation"],
            "rel_score": [1.0, 0.8],
            "rel_log_score": [1.0, 0.9],
            "pair_score": [1.0, 0.8],
        }
    )
    results = tmp_path / "results.yml"
    write_summary(
        results,
        "development",
        {
            s: study_summary({"study": s, "source": "dummy"}, scores)
            for s in studies
        },
        prefixes=[100, 200],
        validation=yaml.safe_load(
            (PAPER.parent / "workflow" / "config.yaml").read_text()
        )["finetune"]["holdout"],
    )
    evidence = tmp_path / "evidence.yml"
    write_evidence({}, tmp_path / "si", tmp_path / "fig", evidence)
    return {
        **yaml.safe_load(results.read_text()),
        **yaml.safe_load(evidence.read_text()),
    }


def _unresolved(doc: dict, keys: set[str]) -> list[str]:
    missing = []
    for key in sorted(keys):
        node = doc
        for part in key.split("."):
            node = node.get(part) if isinstance(node, dict) else None
        if node is None:
            missing.append(key)
    return missing


def test_every_meta_key_the_paper_shows_is_written(tmp_path) -> None:
    # A development render resolves every key it shows; a held-out
    # study's keys are only in the sections it hides, and resolve once
    # a run has that study.
    keys = _quoted_keys(TEXT)
    shown = _written(tmp_path / "dev", ("synthetic", "germany"))
    assert not _unresolved(shown, keys.pop(None, set()))
    for study, hidden in keys.items():
        assert study not in shown["results"], study
        run = _written(tmp_path / study, ("synthetic", "germany", study))
        assert not _unresolved(run, hidden), study


def test_quoted_keys_are_sorted_by_the_study_hiding_them() -> None:
    text = "\n".join(
        [
            "{{< meta results.a >}}",
            '::::: {.content-visible when-meta="results.ebola.shown"}',
            "::: {#fig-x}",
            "{{< meta results.ebola.b >}}",
            ":::",
            ":::::",
            "{{< meta evidence.c >}}",
        ]
    )
    assert _quoted_keys(text) == {
        None: {"results.a", "evidence.c"},
        "ebola": {"results.ebola.b"},
    }


def test_the_pdf_builds_swap_figures_for_their_vector_copies() -> None:
    import yaml

    paper = Path(__file__).parents[1]
    assert (paper / "vector-figures.lua").is_file()
    for name in ("main.qmd", "si.qmd"):
        head = (paper / name).read_text().split("---")[1]
        formats = yaml.safe_load(head)["format"]
        assert formats["pdf"]["filters"] == ["vector-figures.lua"]
        # The HTML keeps the 300 dpi PNGs.
        assert "filters" not in formats["html"]
