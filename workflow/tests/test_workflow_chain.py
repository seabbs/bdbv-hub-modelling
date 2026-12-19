"""Every run of a chain trains on the same code and precision."""

from pathlib import Path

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
    block = text.split("checkpoint select_checkpoint:", 1)[1].split(
        "\nrule ", 1
    )[0]
    assert "check_chain.py" in block


def test_a_run_at_another_block_limit_is_named():
    ref = {**_settings({"a.py": "1"}), "block_limit": 1650}
    run = {**_settings({"a.py": "1"}), "block_limit": 5700}
    assert chain.problems(ref, run) == ["block limit differs: 5700, not 1650"]


def _keyed(key, shared, size="base", limit=3000):
    return {
        "code_sha256": key,
        "trainer_code": shared,
        "training_precision": "bf16 autocast, fp32 weights",
        "size": size,
        "block_limit": limit,
    }


def test_runs_keyed_by_one_code_key_agree_with_or_without_biases():
    # Each run's key holds its own variant (biases or not); the shared
    # key is the trainer's code alone.
    ref = _keyed("aaa111", "k1")
    assert chain.problems(ref, _keyed("bbb222", "k1")) == []


def test_a_run_keyed_on_other_code_is_named():
    got = chain.problems(_keyed("aaa111", "k1"), _keyed("aaa111", "k2"))
    assert got == ["code differs: trainer"]


def test_each_size_keeps_the_block_limit_its_memory_gives():
    # The limit is what each size fits on the card, so sizes differ.
    ref = _keyed("a", "k1", "tiny", 7050)
    assert chain.problems(ref, _keyed("a", "k1", "base", 2950)) == []
    got = chain.problems(ref, _keyed("a", "k1", "tiny", 6000))
    assert got == ["block limit differs: 6000, not 7050"]


def test_the_trainer_records_its_shared_code_key_outside_the_hash():
    from nowcastfoundation.finetune import stream, verify

    assert "trainer_code" in verify.NOT_HASHED
    # The key a run without biases takes, whichever this run is.
    grid = Path(__file__)
    assert stream.shared_code(grid) == stream.code_value(False, grid)
