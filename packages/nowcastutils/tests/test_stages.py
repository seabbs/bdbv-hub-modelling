"""Each cached stage's code key covers what shapes its outputs
(`nowcastutils.stages`)."""

import ast
import hashlib
import json
from pathlib import Path

import pytest

from nowcastutils import codekey, stages

REPO = codekey.PACKAGES.parent

FINETUNE = "nowcastfoundation.finetune"
FORECASTER = "nowcastfoundation.forecaster"

BLOCK_SHAPING = (
    f"{FORECASTER}:lag_count",
    f"{FORECASTER}:LAG_QUANTILE",
    f"{FORECASTER}:LAG_GUARD",
    f"{FORECASTER}:rolling_totals",
    f"{FORECASTER}:HubTriangle",
    f"{FORECASTER}:hub_triangle",
    f"{FORECASTER}:layout_block",
    "nowcastutils.releases:TRUTH_LEVEL",
    f"{FINETUNE}:training_block",
    f"{FINETUNE}.stream:cut",
    f"{FINETUNE}.stream:snapshots",
)
"""Parts that shape every cut block: the lag rule, the rolling totals, the
truth level that sets T, the triangle and the layout."""


def names(stage: str, variant: str = "") -> set[str]:
    if not variant and stages.STAGES[stage].variants:
        variant = "foundation_zeroshot"
    return set(stages.stage_parts(stage, variant=variant))


def test_every_stage_has_roots_that_exist():
    for name in stages.STAGES:
        assert names(name), name


@pytest.mark.parametrize("stage", ["blocks", "trainer"])
def test_the_block_shaping_code_is_in_the_block_and_trainer_keys(stage):
    missing = set(BLOCK_SHAPING) - names(stage)
    assert not missing


@pytest.mark.parametrize("stage", ["blocks", "trainer", "evaluator"])
def test_the_simulator_is_in_no_key_of_blocks_cut_from_saved_sims(stage):
    found = names(stage)
    assert not [n for n in found if ".simulator" in n]
    assert not [n for n in found if "nowcastrenewal.components" in n]


def test_the_simulation_key_holds_the_simulator_and_its_pmfs():
    found = names("simulation")
    assert any(n.startswith("nowcastrenewal.components.pmfs:") for n in found)
    assert any(n.startswith("nowcastfoundation.simulator") for n in found)
    assert not [n for n in found if n.startswith(f"{FINETUNE}")]


def test_the_trainer_key_holds_the_training_loop_and_the_series_bias():
    found = names("trainer")
    assert f"{FINETUNE}.stream:main" in found
    assert any(n.startswith("nowcastfoundation.series_bias:") for n in found)


def test_a_variant_moves_the_key():
    assert stages.stage_key("trainer", variant="bias") != stages.stage_key(
        "trainer", variant="plain"
    )


def test_a_german_model_key_holds_its_own_model_not_the_others():
    zeroshot = names("german-model", variant="foundation_zeroshot")
    assert f"{FORECASTER}:_zeroshot" in zeroshot
    assert any(n.startswith("nowcastgermany.checkpoint:") for n in zeroshot)
    assert not [n for n in zeroshot if n.startswith(f"{FINETUNE}.stream")]
    walk = names("german-model", variant="randomwalknowcast")
    assert f"{FORECASTER}:_zeroshot" not in walk


def test_the_key_machinery_is_in_no_key():
    for name in stages.STAGES:
        assert not [
            n for n in names(name) if n.startswith("nowcastutils.codekey")
        ]


def test_an_unknown_german_model_is_an_error():
    with pytest.raises(KeyError):
        stages.stage_parts("german-model", variant="no_such_model")


def test_the_value_is_the_key_unless_a_legacy_entry_names_it(monkeypatch):
    assert stages.stage_value("evaluator") in {
        stages.stage_key("evaluator"),
        *stages.legacy_values(),
    }
    # With no equivalence, the key is the digest of the parts alone.
    key = codekey.parts_digest(stages.stage_parts("evaluator"))
    monkeypatch.setattr(
        stages,
        "record",
        lambda root=None: {  # noqa: ARG005
            "equivalence": [],
            "legacy": [
                {"stage": "evaluator", "key": key, "value": json.dumps("old")}
            ],
        },
    )
    assert stages.stage_value("evaluator") == "old"


def test_every_equivalence_names_a_test_that_exists():
    for entry in stages.record()["equivalence"]:
        path, _, func = entry["test"].partition("::")
        source = REPO / path
        assert source.is_file(), entry["test"]
        tree = ast.parse(source.read_text())
        defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        assert func in defined, entry["test"]
        assert entry["parts"], entry["test"]
        assert any(old != new for old, new in entry["parts"].values())
        for old, new in entry["parts"].values():
            # A part at one digest limits the entry; it must exist.
            assert old or new, entry["test"]


def test_an_entry_that_drops_a_part_reaches_only_the_stages_it_names():
    # The simulator never imported the dropped module, so no entry adds it.
    for name in ("simulation", "dashboard-sims"):
        found = stages.stage_parts(name)
        mapped = codekey.equivalent(found, stages.record()["equivalence"])
        assert mapped == found, name


def test_a_module_that_runs_nothing_on_import_has_the_empty_part(
    tmp_path: Path,
) -> None:
    # A module of imports, constants and definitions runs no statement on
    # import: its import part digests no code, so a stage that stops
    # importing it computes what it did.
    src = tmp_path / "packages" / "demo" / "src" / "demo"
    src.mkdir(parents=True)
    (src / "__init__.py").write_text("")
    (src / "defs.py").write_text(
        'import json\n\nX = 1\n"""Doc."""\n\n\ndef f():\n'
        "    return json.dumps(X)\n"
    )
    (src / "use.py").write_text(
        "from demo import defs\n\n\ndef g():\n    return 1\n"
    )
    empty = hashlib.sha256(b"").hexdigest()[:16]
    assert (
        codekey.parts(["demo.use:g"], tmp_path)["demo.defs:<module>"] == empty
    )
    dropped = [
        e["parts"]["nowcastutils.pointers:<module>"]
        for e in stages.record()["equivalence"]
        if "nowcastutils.pointers:<module>" in e["parts"]
    ]
    assert dropped == [[empty, ""]]


def test_every_legacy_value_is_json():
    for entry in stages.record()["legacy"]:
        name = entry["stage"].split(":")[0]
        assert name in stages.STAGES or name in stages.COMBINED
        json.loads(entry["value"])


def test_the_record_lives_beside_the_stages():
    assert Path(stages.RECORD).is_file()


def test_a_combined_value_moves_with_any_part():
    one = stages.combined_value("german-unit", {"a": "1", "b": "2"})
    assert one == stages.combined_value("german-unit", {"b": "2", "a": "1"})
    assert one != stages.combined_value("german-unit", {"a": "1", "b": "3"})
    with pytest.raises(KeyError):
        stages.combined_value("no-such-stage", {})
