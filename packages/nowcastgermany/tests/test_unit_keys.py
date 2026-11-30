"""The key a German unit's rows of each model are written with."""

from nowcastgermany import checkpoint

TASKS = "tasks-0123456789ab"


def test_checkpoint_baselinenowcast_rows_carry_a_revision():
    # A checkpoint's rows are keyed on the task store, so a fix to how a
    # model forecasts would keep its stale rows; a model's revision redoes
    # its rows alone.
    keys = checkpoint.unit_keys(
        "n3200", ("foundation", "foundation_baselinenowcast"), TASKS
    )
    assert keys["foundation"] == TASKS
    assert keys["foundation_baselinenowcast"] != TASKS
    assert keys["foundation_baselinenowcast"].startswith(TASKS)


def test_reference_rows_carry_the_model_code_key(monkeypatch):
    monkeypatch.setattr(checkpoint, "model_key", lambda m: f"code-{m}")
    keys = checkpoint.unit_keys(
        checkpoint.REFERENCE,
        ("randomwalknowcast", "foundation_zeroshot_baselinenowcast"),
        TASKS,
    )
    assert keys["randomwalknowcast"] == f"{TASKS}-code-randomwalknowcast"
    bnc = keys["foundation_zeroshot_baselinenowcast"]
    assert bnc.startswith(f"{TASKS}-code-foundation_zeroshot_baselinenowcast")
    assert bnc != f"{TASKS}-code-foundation_zeroshot_baselinenowcast"
