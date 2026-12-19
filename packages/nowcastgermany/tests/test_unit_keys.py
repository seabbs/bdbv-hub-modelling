"""The key a German unit's rows of each model are written with."""

from nowcastgermany import checkpoint

TASKS = "tasks-0123456789ab"


def test_checkpoint_baselinenowcast_rows_carry_a_revision(monkeypatch):
    # A model's revision redoes its rows alone, past its code key.
    monkeypatch.setattr(checkpoint, "model_key", lambda _m: "")
    keys = checkpoint.unit_keys(
        ("foundation", "foundation_baselinenowcast"), TASKS
    )
    assert keys["foundation"] == TASKS
    assert keys["foundation_baselinenowcast"] != TASKS
    assert keys["foundation_baselinenowcast"].startswith(TASKS)


def test_rows_carry_the_model_code_key(monkeypatch):
    monkeypatch.setattr(checkpoint, "model_key", lambda m: f"code-{m}")
    keys = checkpoint.unit_keys(
        (
            "randomwalknowcast",
            "foundation",
            "foundation_zeroshot_baselinenowcast",
        ),
        TASKS,
    )
    assert keys["randomwalknowcast"] == f"{TASKS}-code-randomwalknowcast"
    assert keys["foundation"] == f"{TASKS}-code-foundation"
    bnc = keys["foundation_zeroshot_baselinenowcast"]
    assert bnc.startswith(f"{TASKS}-code-foundation_zeroshot_baselinenowcast")
    assert bnc != f"{TASKS}-code-foundation_zeroshot_baselinenowcast"


def test_a_unit_s_code_value_moves_with_one_of_its_models(monkeypatch):
    keys = {"randomwalknowcast": "a", "foundation_zeroshot": "b"}
    monkeypatch.setattr(checkpoint, "model_key", lambda m: keys.get(m, "c"))
    before = checkpoint.unit_code_value(checkpoint.REFERENCE)
    keys["foundation_zeroshot"] = "d"
    assert checkpoint.unit_code_value(checkpoint.REFERENCE) != before
    # Another label's model leaves it.
    keys["foundation"] = "e"
    keys["foundation_zeroshot"] = "b"
    assert checkpoint.unit_code_value(checkpoint.REFERENCE) == before


def test_rows_carry_no_precision(monkeypatch):
    # The keys are the same on any device and precision.
    monkeypatch.setattr(checkpoint, "model_key", lambda m: f"code-{m}")
    keys = {}
    for device, precision in (("cpu", "fp32"), ("cuda", "bf16")):
        monkeypatch.setenv("DEVICE", device)
        monkeypatch.setenv("PRECISION", precision)
        keys[device] = checkpoint.unit_keys(("foundation",), TASKS)
    assert (
        keys["cpu"]
        == keys["cuda"]
        == {"foundation": f"{TASKS}-code-foundation"}
    )
