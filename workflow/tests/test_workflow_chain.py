"""Every run of a chain trains on the same code and precision."""

from flowlib import chain

BIAS = "packages/nowcastfoundation/src/nowcastfoundation/series_bias.py"


def _settings(code, precision="fp16 autocast, fp32 weights"):
    return {"code_sha256": code, "training_precision": precision}


def test_runs_on_the_same_code_agree():
    ref = _settings({"a.py": "1", BIAS: "b"})
    assert chain.problems(ref, _settings({"a.py": "1"})) == []
    assert chain.problems(ref, _settings({"a.py": "1", BIAS: "c"})) == []


def test_a_run_on_other_code_is_named():
    ref = _settings({"a.py": "1", "b.py": "2"})
    got = chain.problems(ref, _settings({"a.py": "9", "b.py": "2"}))
    assert got == ["code differs: a.py"]


def test_a_run_at_another_precision_is_named():
    ref = _settings({"a.py": "1"})
    got = chain.problems(ref, _settings({"a.py": "1"}, "fp32"))
    assert got == [
        "training precision differs: fp32, not fp16 autocast, fp32 weights"
    ]


def test_selection_checks_the_run_against_the_chain_s_first():
    from pathlib import Path

    text = (
        Path(__file__).parents[2] / "workflow/rules/finetune.smk"
    ).read_text()
    block = text.split("rule select_checkpoint:", 1)[1].split("\nrule ", 1)[0]
    assert "check_chain.py" in block


def test_a_run_at_another_block_limit_is_named():
    ref = {**_settings({"a.py": "1"}), "block_limit": 1650}
    run = {**_settings({"a.py": "1"}), "block_limit": 5700}
    assert chain.problems(ref, run) == ["block limit differs: 5700, not 1650"]
