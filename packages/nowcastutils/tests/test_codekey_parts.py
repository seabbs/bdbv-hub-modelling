"""Code keys over the functions a stage reaches (`nowcastutils.codekey`)."""

import textwrap
from pathlib import Path

import pytest

from nowcastutils import codekey


def write(root: Path, files: dict[str, str]) -> Path:
    """Write a fake repository of `packages/<pkg>/src/<module>` files."""
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))
    return root


SRC = "packages/demo/src/demo"

BASE = {
    f"{SRC}/__init__.py": "",
    f"{SRC}/rules.py": '''
        """Rules."""

        LIMIT = 3
        """How many."""

        UNUSED = 9


        def rule(x):
            """Apply the rule."""
            return min(x, LIMIT) + helper(x)


        def helper(x):
            return x * 2


        def unrelated(x):
            return x - 1
        ''',
    f"{SRC}/cut.py": """
        from demo import rules
        from demo.rules import helper


        def cut(x):
            return rules.rule(x) + helper(1)


        def status(x):
            return str(x)
        """,
}


def key(root: Path, roots: list[str]) -> str:
    return codekey.parts_digest(codekey.parts(roots, root))


def edit(root: Path, name: str, old: str, new: str) -> None:
    path = root / name
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


def test_the_parts_are_the_functions_and_constants_a_root_reaches(tmp_path):
    root = write(tmp_path, BASE)
    found = codekey.parts(["demo.cut:cut"], root)
    assert {
        "demo.cut:cut",
        "demo.rules:rule",
        "demo.rules:helper",
        "demo.rules:LIMIT",
    } <= set(found)
    assert "demo.rules:unrelated" not in found
    assert "demo.rules:UNUSED" not in found
    assert "demo.cut:status" not in found


def test_an_edit_to_a_function_the_root_does_not_reach_keeps_the_key(
    tmp_path,
):
    root = write(tmp_path, BASE)
    before = key(root, ["demo.cut:cut"])
    edit(root, f"{SRC}/rules.py", "return x - 1", "return x - 2")
    edit(root, f"{SRC}/cut.py", "return str(x)", "return repr(x)")
    assert key(root, ["demo.cut:cut"]) == before


def test_docstrings_comments_and_layout_keep_the_key(tmp_path):
    root = write(tmp_path, BASE)
    before = key(root, ["demo.cut:cut"])
    edit(root, f"{SRC}/rules.py", '"""Apply the rule."""', '"""Rule it."""')
    edit(root, f"{SRC}/rules.py", "return x * 2", "return x * 2  # double")
    edit(
        root,
        f"{SRC}/rules.py",
        "min(x, LIMIT)",
        "min(\n        x, LIMIT\n    )",
    )
    assert key(root, ["demo.cut:cut"]) == before


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("LIMIT = 3", "LIMIT = 4"),
        ("return x * 2", "return x * 3"),
        ("min(x, LIMIT)", "max(x, LIMIT)"),
    ],
)
def test_an_edit_to_a_reached_function_or_constant_moves_the_key(
    tmp_path, old, new
):
    root = write(tmp_path, BASE)
    before = key(root, ["demo.cut:cut"])
    edit(root, f"{SRC}/rules.py", old, new)
    assert key(root, ["demo.cut:cut"]) != before


def test_a_module_used_as_a_value_is_reached_whole(tmp_path):
    root = write(
        tmp_path,
        {
            **BASE,
            f"{SRC}/cut.py": """
                from demo import rules


                def cut(x):
                    return getattr(rules, "rule")(x)
                """,
        },
    )
    found = codekey.parts(["demo.cut:cut"], root)
    assert "demo.rules:unrelated" in found
    assert "demo.rules:UNUSED" in found


def test_what_a_reached_module_runs_on_import_is_in(tmp_path):
    root = write(
        tmp_path,
        {
            **BASE,
            f"{SRC}/registry.py": """
                MODELS = {}


                def register(f):
                    MODELS[f.__name__] = f
                    return f


                @register
                def model(x):
                    return x + 1


                def run(name, x):
                    return MODELS[name](x)
                """,
        },
    )
    before = key(root, ["demo.registry:run"])
    assert "demo.registry:model" in codekey.parts(["demo.registry:run"], root)
    edit(root, f"{SRC}/registry.py", "return x + 1", "return x + 2")
    assert key(root, ["demo.registry:run"]) != before


def test_a_function_s_own_imports_are_followed(tmp_path):
    root = write(
        tmp_path,
        {
            **BASE,
            f"{SRC}/cut.py": """
                def cut(x):
                    from demo.rules import rule

                    return rule(x)
                """,
        },
    )
    assert "demo.rules:rule" in codekey.parts(["demo.cut:cut"], root)


def test_a_class_is_reached_whole_through_an_attribute(tmp_path):
    root = write(
        tmp_path,
        {
            **BASE,
            f"{SRC}/tri.py": """
                class Tri:
                    def n_context(self):
                        return 4
                """,
            f"{SRC}/cut.py": """
                from demo.tri import Tri


                def cut(x):
                    return Tri.n_context(x)
                """,
        },
    )
    before = key(root, ["demo.cut:cut"])
    edit(root, f"{SRC}/tri.py", "return 4", "return 5")
    assert key(root, ["demo.cut:cut"]) != before


def test_a_name_another_module_re_exports_is_followed(tmp_path):
    root = write(
        tmp_path,
        {
            **BASE,
            f"{SRC}/api.py": "from demo.rules import helper\n",
            f"{SRC}/cut.py": """
                from demo import api


                def cut(x):
                    return api.helper(x)
                """,
        },
    )
    assert "demo.rules:helper" in codekey.parts(["demo.cut:cut"], root)


def test_a_whole_module_root_takes_every_part(tmp_path):
    root = write(tmp_path, BASE)
    found = codekey.parts(["demo.rules"], root)
    assert {"demo.rules:unrelated", "demo.rules:UNUSED"} <= set(found)


def test_an_unknown_root_is_an_error(tmp_path):
    root = write(tmp_path, BASE)
    with pytest.raises(KeyError):
        codekey.parts(["demo.cut:nothing"], root)


def test_an_equivalence_maps_a_proven_change_back_to_the_old_parts(tmp_path):
    root = write(tmp_path, BASE)
    old = codekey.parts(["demo.cut:cut"], root)
    edit(root, f"{SRC}/rules.py", "return x * 2", "return x + x")
    new = codekey.parts(["demo.cut:cut"], root)
    name = "demo.rules:helper"
    record = [{"parts": {name: [old[name], new[name]]}, "test": "t::t"}]
    assert codekey.equivalent(new, record) == old
    # A further edit is not covered.
    edit(root, f"{SRC}/rules.py", "return x + x", "return x + x + 0")
    newer = codekey.parts(["demo.cut:cut"], root)
    assert codekey.equivalent(newer, record) != old


def test_an_equivalence_may_add_and_drop_parts():
    old = {"m:a": "1", "m:b": "2", "m:keep": "9"}
    new = {"m:a": "3", "m:c": "4", "m:keep": "9"}
    record = [
        {
            "parts": {"m:a": ["1", "3"], "m:b": ["2", ""], "m:c": ["", "4"]},
            "test": "t::t",
        }
    ]
    assert codekey.equivalent(new, record) == old
    # Only when every part of the entry matches.
    assert codekey.equivalent({**new, "m:c": "5"}, record) != old


REGISTRY = {
    **BASE,
    f"{SRC}/base.py": """
        MODELS = {}


        def register_model(name, factory):
            MODELS[name] = factory


        def list_models():
            return list(MODELS.values())
        """,
    f"{SRC}/models.py": """
        from demo.base import register_model


        def zeroshot():
            return 1


        def realdata():
            return 2


        def register_more():
            register_model("real", realdata)


        register_model("zeroshot", zeroshot)
        register_more()


        def lag(x):
            return x + 1
        """,
    f"{SRC}/run.py": """
        from demo import models
        from demo.base import list_models


        def run():
            return [m() for m in list_models()]


        def cut(x):
            return models.lag(x)
        """,
}


def test_registered_models_wait_for_a_reader_of_their_registry(tmp_path):
    root = write(tmp_path, REGISTRY)
    cut = codekey.parts(["demo.run:cut"], root)
    assert "demo.models:lag" in cut
    assert "demo.models:zeroshot" not in cut
    assert "demo.models:realdata" not in cut
    run = codekey.parts(["demo.run:run"], root)
    assert {"demo.models:zeroshot", "demo.models:realdata"} <= set(run)


def test_a_factory_passed_to_a_call_whose_result_is_used_is_reached(
    tmp_path,
):
    root = write(
        tmp_path,
        {
            **BASE,
            f"{SRC}/memo.py": """
                CACHE = {}


                def get(key, factory):
                    if key not in CACHE:
                        CACHE[key] = factory()
                    return CACHE[key]


                def make():
                    return 3


                def use():
                    return get("k", make)
                """,
        },
    )
    assert "demo.memo:make" in codekey.parts(["demo.memo:use"], root)


def test_the_main_block_runs_only_for_a_module_root(tmp_path):
    root = write(
        tmp_path,
        {
            **BASE,
            f"{SRC}/cli.py": """
                def main():
                    return helper()


                def helper():
                    return 1


                def other():
                    return 2


                if __name__ == "__main__":
                    main()
                """,
        },
    )
    assert "demo.cli:main" not in codekey.parts(["demo.cli:other"], root)
    assert "demo.cli:helper" in codekey.parts(["demo.cli"], root)
