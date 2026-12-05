"""A restarted trainer reuses its validation blocks when nothing changed."""

import numpy as np

from nowcastfoundation.finetune import stream as fs


def _blocks(tag):
    return [
        {
            "context": np.zeros((1, 2)),
            "n_targets": 1,
            "prediction_length": 1,
            "levels": ("national",),
            "tag": tag,
        }
    ]


def test_validation_blocks_are_cut_once_per_key(tmp_path):
    cuts = []

    def cut(tag):
        def go():
            cuts.append(tag)
            return _blocks(tag)

        return go

    key = {"outbreaks": ["a", "b"], "seed": 1}
    first = fs.validation_blocks(tmp_path, key, cut("first"))
    # A restart with the same outbreaks and settings cuts nothing.
    again = fs.validation_blocks(tmp_path, key, cut("again"))
    assert cuts == ["first"]
    assert first[0]["tag"] == again[0]["tag"] == "first"
    # Any change to what the cut depends on cuts afresh.
    other = fs.validation_blocks(tmp_path, {**key, "seed": 2}, cut("other"))
    assert cuts == ["first", "other"]
    assert other[0]["tag"] == "other"


def test_the_saved_blocks_are_keyed_on_the_sims_not_the_simulator(tmp_path):
    # A change to the simulator's source alone must not recut the
    # validation blocks at a restart. The blocks depend on the sims' files,
    # which the key hashes instead.
    from nowcastfoundation.finetune import stream as fs
    from nowcastutils import stages

    assert not [n for n in stages.stage_parts("blocks") if ".simulator" in n]
    for seed in (7001, 7002):
        (tmp_path / f"counts-{seed}.csv.gz").write_bytes(b"c%d" % seed)
        (tmp_path / f"settings-{seed}.csv").write_bytes(b"s%d" % seed)
    ids = ["7001-0001", "7001-0002", "7002-0001"]
    first = fs.sims_sha256(tmp_path, ids)
    assert set(first) == {
        "counts-7001.csv.gz",
        "settings-7001.csv",
        "counts-7002.csv.gz",
        "settings-7002.csv",
    }
    assert fs.sims_sha256(tmp_path, ids[:2]).keys() < first.keys()
    (tmp_path / "counts-7002.csv.gz").write_bytes(b"other")
    assert fs.sims_sha256(tmp_path, ids) != first


def test_each_trainer_constant_has_its_own_docstring():
    # Each module-level constant is followed by its string.
    import ast
    import inspect

    from nowcastfoundation.finetune import stream as fs

    body = ast.parse(inspect.getsource(fs)).body
    names = (
        "VALIDATION_SET",
        "VALIDATION_SET_KEY",
        "CHUNK_SLOTS",
    )
    for i, node in enumerate(body):
        if isinstance(node, ast.Assign) and node.targets[0].id in names:
            doc = body[i + 1]
            assert isinstance(doc, ast.Expr), node.targets[0].id
            assert isinstance(doc.value, ast.Constant), node.targets[0].id


def test_the_validation_key_is_the_cut_s_stage_value_not_the_trainer_s():
    # A trainer edit outside the cut must not re-key the saved validation
    # blocks: the key is the code the cut reaches (stage "blocks").
    from nowcastfoundation.finetune import stream as fs
    from nowcastutils import stages

    assert fs.cut_code_value() == stages.stage_value("blocks", fs.ft.ROOT)
    assert f"{fs.__name__}:main" not in stages.stage_parts("blocks")
