from __future__ import annotations

import base64
import dataclasses
import json
import shutil
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bdbvhub.models import get_model
from bdbvhub.store import store
from nowcastbdbv.backtest import make_tasks, vintage_task
from nowcastbdbv.data.zones import ZoneData, load_zone_data
from nowcasteval.backtest import BacktestConfig, real_vintages
from nowcastutils.base import NATIONAL, SAMPLE_COLUMNS, ForecastTask
from nowcastutils.forecast import Forecast

ROOT = Path(__file__).resolve().parents[3]

DATA = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "data"


@pytest.fixture
def fitted_flat(flat_model: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """Register the test stand-in as a fitted model, the only one stored."""
    from nowcastutils import base

    factory = base._REGISTRY[flat_model].factory

    def make() -> object:
        model = factory()
        model.name = "flatfit"
        return model

    monkeypatch.setattr(
        base,
        "_REGISTRY",
        {"flatfit": base.ModelSpec("flatfit", make, "Fitted.", fitted=True)},
    )
    return "flatfit"


@pytest.fixture
def tasks(
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
    config: BacktestConfig,
) -> dict[str, ForecastTask]:
    # With the zone tables: the zone fits read them from the task.
    return store.origin_tasks(
        target, delays, config, daily, load_zone_data(DATA)
    )


def _copy_repo(tmp_path: Path) -> Path:
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copy(ROOT / name, tmp_path / name)
    for folder in ("packages",):
        shutil.copytree(
            ROOT / folder,
            tmp_path / folder,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    return tmp_path


def test_code_digest_keeps_its_key_when_modules_move(tmp_path: Path) -> None:
    # Moving modules between packages renames them and rewrites import lines
    # without changing what a fit runs, so no stored fit refits.
    root = _copy_repo(tmp_path)
    src = root / "packages/nowcastbaselines/src/nowcastbaselines"
    before = store.code_digest("randomwalk", root)
    (src / "walk.py").rename(src / "steps.py")
    for name in (
        "baselinenowcast/nowcast.py",
        "introductions.py",
        "randomwalk.py",
    ):
        path = src / name
        path.write_text(
            path.read_text().replace(
                "nowcastbaselines.walk import",
                "nowcastbaselines.steps import",
            )
        )
    moved = store.code_digest("randomwalk", root)
    assert moved == before
    steps = src / "steps.py"
    steps.write_text(steps.read_text() + "\n\ndef _f():\n    return 2\n")
    assert store.code_digest("randomwalk", root) != moved


def _cut_defs(path: Path, names: set[str]) -> str:
    """Remove top-level functions from a module; return their source."""
    import ast

    text = path.read_text()
    lines = text.splitlines(keepends=True)
    spans = [
        (min([n.lineno, *(d.lineno for d in n.decorator_list)]), n.end_lineno)
        for n in ast.parse(text).body
        if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    cut = "".join("".join(lines[a - 1 : b]) + "\n\n" for a, b in spans)
    for a, b in sorted(spans, reverse=True):
        del lines[a - 1 : b]
    path.write_text("".join(lines))
    return cut


def test_code_digest_keeps_its_key_when_a_function_moves(
    tmp_path: Path,
) -> None:
    # Splitting a module moves functions between files, with the
    # third-party imports they use, so no stored fit refits.
    root = _copy_repo(tmp_path)
    src = root / "packages/nowcastbaselines/src/nowcastbaselines"
    before = store.code_digest("randomwalknowcast", root)
    names = {"walk_noise", "walk_variance"}
    cut = _cut_defs(src / "walk.py", names)
    (src / "noise.py").write_text(
        '"""Walk noise."""\n\nimport numpy as np\n\n'
        '__all__ = ["walk_noise", "walk_variance"]\n\n\n' + cut
    )
    _replace(
        src / "walk.py",
        '    "walk_noise",\n    "walk_variance",\n',
        "",
    )
    _replace(
        src / "walk.py",
        "from jax import Array\n",
        "from jax import Array\n\nfrom nowcastbaselines.noise import "
        "walk_noise, walk_variance\n",
    )
    _replace(
        src / "baselinenowcast" / "nowcast.py",
        "from nowcastbaselines.walk import log_changes, walk_noise, "
        "walk_variance\n",
        "from nowcastbaselines.noise import walk_noise, walk_variance\n"
        "from nowcastbaselines.walk import log_changes\n",
    )
    assert store.code_digest("randomwalknowcast", root) == before


def _replace(path: Path, old: str, new: str) -> None:
    """Replace text the module holds, so the move is the one made."""
    text = path.read_text()
    assert old in text, f"{old!r} not in {path.name}"
    path.write_text(text.replace(old, new))


def test_code_digest_keeps_its_key_when_a_module_moves_package(
    tmp_path: Path,
) -> None:
    # Modules in workspace packages are re-exported
    # them from `__init__.py`. The target's own `__init__.py` holds only
    # a docstring, as every workspace package's does.
    root = _copy_repo(tmp_path)
    pkg = root / "packages/nowcastutils/src/nowcastutils"
    base = root / "packages/nowcastbaselines/src/nowcastbaselines"
    before = store.code_digest("randomwalknowcast", root)
    (pkg / "walks").mkdir()
    (base / "walk.py").rename(pkg / "walks/steps.py")
    names = ["random_walk", "random_walks", "walk_noise", "walk_variance"]
    (pkg / "walks/__init__.py").write_text(
        '"""Random walks."""\n\n'
        f"from nowcastutils.walks.steps import {', '.join(names)}\n\n"
        f"__all__ = {names!r}\n"
    )
    for name in (
        "baselinenowcast/nowcast.py",
        "introductions.py",
        "randomwalk.py",
    ):
        path = base / name
        path.write_text(
            path.read_text().replace(
                "nowcastbaselines.walk import",
                "nowcastutils.walks import",
            )
        )
    assert store.code_digest("randomwalknowcast", root) == before


def test_code_digest_follows_third_party_imports(tmp_path: Path) -> None:
    # Only the package's own import lines leave the key: the same names
    # from another library are other code.
    root = _copy_repo(tmp_path)
    walk = root / "packages/nowcastbaselines/src/nowcastbaselines/walk.py"
    before = store.code_digest("randomwalknowcast", root)
    walk.write_text(
        walk.read_text().replace(
            "import numpy as np\n", "import jax.numpy as np\n"
        )
    )
    assert store.code_digest("randomwalknowcast", root) != before


def test_code_digest_ignores_docstrings_and_comments(tmp_path: Path) -> None:
    root = _copy_repo(tmp_path)
    code = root / "packages/nowcastrenewal/src/nowcastrenewal/model/delays.py"
    text = code.read_text()
    before = store.code_digest("renewal", root)
    code.write_text(text + '\n\ndef _f():\n    """Doc."""\n    return 1\n')
    after = store.code_digest("renewal", root)
    code.write_text(text + "\n\ndef _f():\n    # A note.\n    return 1\n")
    assert store.code_digest("renewal", root) == after != before
    code.write_text(text + "\n\ndef _f():\n    return 2\n")
    assert store.code_digest("renewal", root) != after


@pytest.mark.slow
def test_code_digest_follows_each_models_own_code(tmp_path: Path) -> None:
    root = _copy_repo(tmp_path)
    models = ("renewal", "renewalbvd", "renewalsp", "randomwalknowcast")

    def digests() -> dict[str, str]:
        return {m: store.code_digest(m, root) for m in models}

    def edit(rel: str) -> None:
        path = root / rel
        path.write_text(path.read_text() + "\n_EDITED = 1\n")

    hub = "packages/bdbvhub/src/bdbvhub"
    renewal = "packages/nowcastrenewal/src/nowcastrenewal"
    before = digests()
    # Every renewal variant is built in the zone module, so they share a
    # code digest. Their fit keys differ by their built model (`fit_key`).
    assert before["renewal"] == before["renewalbvd"] == before["renewalsp"]
    assert before["renewal"] != before["randomwalknowcast"]
    edit(f"{renewal}/forecaster.py")
    after = digests()
    assert after["randomwalknowcast"] == before["randomwalknowcast"]
    assert after["renewal"] != before["renewal"]
    assert after["renewalsp"] != before["renewalsp"]
    before = after
    edit(f"{renewal}/model/observation.py")
    after = digests()
    assert after["renewal"] != before["renewal"]
    before = after
    # The CLI is not fit code.
    edit(f"{hub}/cli.py")
    assert digests() == before
    # The store's loader and IO code do not key a fit: editing them never
    # refits.
    edit(f"{hub}/store/store.py")
    edit("packages/nowcasteval/src/nowcasteval/backtest.py")
    assert digests() == before
    # The functions a fit runs do, for every model.
    for rel, func in (
        (f"{hub}/store/store.py", "def fit("),
        (
            "packages/nowcasteval/src/nowcasteval/backtest.py",
            "def run_forecasts(",
        ),
    ):
        path = root / rel
        text = path.read_text()
        head, body = text.split(func, 1)
        sig, rest = body.split('"""', 1)
        doc, rest = rest.split('"""', 1)
        path.write_text(
            head + func + sig + '"""' + doc + '"""\n    _EDITED = 1' + rest
        )
        after = digests()
        assert all(after[m] != before[m] for m in models), rel
        before = after


def test_the_zone_module_keys_the_zone_fits(tmp_path: Path) -> None:
    # The zone fits of renewal and renewalbvd call its zone_task, so the
    # zone module is fit code. The zone backtest is not.
    root = _copy_repo(tmp_path)
    models = ("renewal",)

    def digests() -> dict[str, str]:
        return {m: store.code_digest(m, root) for m in models}

    def edit(rel: str) -> None:
        path = root / rel
        path.write_text(path.read_text() + "\n_EDITED = 1\n")

    before = digests()
    own = store.code_digest("foundation_zeroshot", root)
    edit("packages/nowcastbdbv/src/nowcastbdbv/zones.py")
    assert digests() == before
    assert store.code_digest("foundation_zeroshot", root) == own
    edit("packages/nowcastbaselines/src/nowcastbaselines/zones.py")
    zoned = digests()
    assert all(zoned[m] != before[m] for m in models)
    # Chronos-3 takes its zones straight from its block, so the zone
    # module is not its fit code.
    assert store.code_digest("foundation_zeroshot", root) == own
    before = zoned
    # Introductions are drawn in the fit, for provinces with no recent case.
    edit("packages/nowcastbaselines/src/nowcastbaselines/introductions.py")
    after = digests()
    assert all(after[m] != before[m] for m in models)


def test_zone_data_keys_the_zone_fits(
    tasks: dict[str, ForecastTask],
) -> None:
    sampler = store.samplers()
    models = ["renewal", "renewalsp"]
    keys = store.current_keys(tasks, models, sampler, "c")
    more = {
        origin: dataclasses.replace(
            task,
            zone_daily_history=task.zone_daily_history.assign(
                observed=task.zone_daily_history["observed"] + 1
            ),
        )
        for origin, task in tasks.items()
    }
    moved = store.current_keys(more, models, sampler, "c")
    # Both read the task's zone tables (`reads_zones`), so both move.
    assert all(moved[k] != key for k, key in keys.items())


def test_fit_code_is_the_models_code_not_the_store() -> None:
    renewal = set(store.fit_code("renewal", ROOT))
    assert (
        "packages/nowcastrenewal/src/nowcastrenewal/model/observation.py"
        in renewal
    )
    walk = set(store.fit_code("randomwalknowcast", ROOT))
    assert (
        "packages/nowcastrenewal/src/nowcastrenewal/forecaster.py" not in walk
    )
    # The store and the backtest module are loader and IO code; the
    # functions of theirs a fit runs are keyed by source (`FIT_FUNCTIONS`).
    for files in (renewal, walk):
        assert "packages/bdbvhub/src/bdbvhub/store/store.py" not in files
        assert "packages/nowcasteval/src/nowcasteval/backtest.py" not in files


def test_stacked_forecasts_keep_their_values_in_less_memory() -> None:
    rng = np.random.default_rng(0)
    frames = [
        pd.DataFrame(
            {
                "model": m,
                "location": rng.choice(["CD", "CD-IT", "CD-IT-10"], 500),
                "target_end_date": rng.choice(
                    ["2026-11-07", "2026-11-14"], 500
                ),
                "sample": np.arange(500),
                "value": rng.poisson(5, 500).astype(float),
            }
        )
        for m in ("renewal", "randomwalk")
    ]
    got = store.stack_forecasts(frames)
    want = pd.concat(frames, ignore_index=True)
    for col in ("model", "location", "target_end_date"):
        assert isinstance(got[col].dtype, pd.CategoricalDtype), col
    pd.testing.assert_frame_equal(got.astype(want.dtypes.to_dict()), want)
    assert (
        got.memory_usage(deep=True).sum() < want.memory_usage(deep=True).sum()
    )


def test_fit_time_data_files_key_a_fit(tmp_path: Path) -> None:
    # The gravity kernel reads the province centres at fit time.
    root = _copy_repo(tmp_path)
    before = store.code_digest("renewal", root)
    path = (
        root / "packages/nowcastbdbv/src/nowcastbdbv/data/province_centres.csv"
    )
    path.write_text(path.read_text() + "CD-XX,0.0,0.0\n")
    assert store.code_digest("renewal", root) != before


def test_report_code_does_not_key_a_fit(tmp_path: Path) -> None:
    # Report code is not in any model's import closure.
    root = _copy_repo(tmp_path)
    models = ("renewal",)

    def digests() -> dict[str, str]:
        return {m: store.code_digest(m, root) for m in models}

    before = digests()
    for rel in (
        "packages/bdbvhub/src/bdbvhub/store/digest.py",
        "packages/nowcasteval/src/nowcasteval/plots.py",
    ):
        path = root / rel
        path.write_text(path.read_text() + "\n_EDITED = 1\n")
        assert digests() == before, rel


def _workflow_paths(event: str) -> list[str]:
    import yaml

    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/fit-store.yml").read_text()
    )
    # PyYAML reads the `on` key as True.
    return list(workflow[True][event]["paths"])


def _key_files(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """List the repository files a fit key depends on."""
    import inspect

    from bdbvhub import cli
    from bdbvhub.store import digest

    read: set[Path] = set()
    open_ = Path.open

    def record_open(self: Path, *args: object, **kwargs: object) -> object:
        read.add(self.resolve())
        return open_(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "open", record_open)
        for model in store.stored_models():
            store.code_digest(model, ROOT)
    # The key hashes the Python version. `fit-store plan` reads the config
    # and policy by default, and the CLI picks the BVD release a model is
    # keyed on. `digest.py` decides what `fit_code` lists.
    plan = cli.build_parser().parse_args(["fit-store", "plan"])
    read |= {
        (ROOT / f).resolve()
        for f in (plan.config, plan.policy, ".python-version")
    }
    for module in (cli, digest):
        src = inspect.getsourcefile(module)
        assert src is not None
        read.add(Path(src).resolve())
    root = ROOT.resolve()
    return {
        p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p)
        for p in read
    }


@pytest.mark.parametrize("event", ["push", "pull_request"])
def test_fit_store_runs_on_every_file_in_a_key(
    event: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fnmatch

    patterns = _workflow_paths(event)
    files = _key_files(monkeypatch)
    # Fails if the spies stop recording reads.
    required = {
        "pyproject.toml",
        "uv.lock",
        "packages/nowcasteval/src/nowcasteval/backtest.py",
    }
    assert required <= files
    missed = sorted(
        f
        for f in files
        if not any(fnmatch.fnmatch(f, p.replace("**", "*")) for p in patterns)
    )
    assert not missed, f"fit-store.yml {event} paths miss {missed}"


def test_samplers_refuse_two_candidates_for_one_model(
    tmp_path: Path,
) -> None:
    policy = tmp_path / "policy.toml"
    policy.write_text(
        "\n".join(
            f'[[candidates]]\nid = "{i}"\nmodel = "renewal"\n'
            f"[candidates.sampler]\nnum_samples = {n}\n"
            for i, n in (("a", 10), ("b", 20))
        )
    )
    with pytest.raises(ValueError, match="renewal"):
        store.samplers(policy)


@pytest.mark.parametrize("name", ["renewal", "renewalsp", "renewalbvd"])
def test_renewal_key_has_every_model_module(name: str) -> None:
    # `fit_code` does not follow a package's `__init__` imports. Every
    # renewal model builds through `model.zones` (renewalsp one place a
    # patch), so each key holds every model module.
    renewal = set(store.fit_code(name, ROOT))
    model = {
        p.relative_to(ROOT).as_posix()
        for p in (
            ROOT / "packages/nowcastrenewal/src/nowcastrenewal/model"
        ).glob("*.py")
    }
    assert model <= renewal, sorted(model - renewal)


def test_samplers_come_from_the_policy() -> None:
    table = store.samplers(ROOT / "packages" / "bdbvsubmission" / "policy.toml")
    assert set(table) == {
        "renewal",
        "renewalbvd",
        "renewalsp",
    }
    assert table["renewalbvd"]["num_samples"] == 1500
    assert table["renewalbvd"]["thinning"] == 2


@pytest.fixture
def offline_bvd(monkeypatch: pytest.MonkeyPatch) -> None:
    """Choose no BVDOutbreakSize release, rather than list them online.

    The fixture data hold no release cache, so the choice would list the
    releases from GitHub.
    """
    monkeypatch.setattr(
        "nowcastrenewal.forecaster.bvd_release", lambda *_: None
    )


@pytest.mark.usefixtures("in_root", "offline_bvd")
def test_keys_follow_the_task_settings_and_bvd_release(
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
    config: BacktestConfig,
    tasks: dict[str, ForecastTask],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sampler = store.samplers()
    models = ["renewal", "renewalbvd"]
    keys = store.current_keys(tasks, models, sampler, "c")
    # A new release leaves the older origins' keys alone.
    latest = real_vintages(target)[-1]
    older = store.origin_tasks(
        target.loc[target["vintage"] != latest],
        delays.loc[delays["vintage"] != latest],
        config,
        daily.loc[daily["vintage"] != latest],
        load_zone_data(DATA),
    )
    assert store.current_keys(older, models, sampler, "c") == {
        k: v for k, v in keys.items() if k[1] != latest
    }
    # Code, sampler settings and the BVD release each change the key.
    assert store.current_keys(tasks, models, sampler, "d") != keys
    faster = {**sampler, "renewal": {**sampler["renewal"], "num_samples": 9}}
    changed = store.current_keys(tasks, models, faster, "c")
    assert changed[("renewal", latest)] != keys[("renewal", latest)]
    assert changed[("renewalbvd", latest)] == keys[("renewalbvd", latest)]
    monkeypatch.setattr(
        "nowcastrenewal.forecaster.bvd_record",
        lambda _: {"tag": "other"},
    )
    moved = store.current_keys(tasks, models, sampler, "c")
    assert moved[("renewal", latest)] == keys[("renewal", latest)]
    assert moved[("renewalbvd", latest)] != keys[("renewalbvd", latest)]


def test_the_store_fits_from_the_first_origin(
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
    config: BacktestConfig,
    tasks: dict[str, ForecastTask],
    vintages: list[str],
) -> None:
    # The first release has no earlier one, so it is not an origin.
    assert list(tasks) == vintages[1:]
    # With D, 2026-08-18 is a cumulative first release, so the store
    # starts a release later.
    later = dataclasses.replace(config, max_delay=42)
    kept = store.origin_tasks(
        target, delays, later, daily, load_zone_data(DATA)
    )
    assert list(kept) == vintages[2:]


@pytest.fixture
def in_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)


@pytest.mark.usefixtures("in_root", "offline_bvd")
def test_the_stored_task_covers_the_submissions_rounds(
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
    tasks_json: Path,
) -> None:
    """The submission forecasts from the stored fit at its vintage.

    Its task, for the vintage's own round or the next one (a round with
    no new release), is the stored task but for the weeks, which the
    stored task covers. So the stored fit of the same code and data is
    the submission's fit.
    """
    import argparse
    import dataclasses
    import datetime as dt

    from bdbvhub import cli
    from nowcasteval.backtest import load_config

    config = load_config("packages/nowcastbdbv/config/backtest.toml")
    # With the zone data, as the store's fits read it (`cli._zone_data`).
    zones = cli._zone_data(tasks_json.parents[1])
    tasks = store.origin_tasks(target, delays, config, daily, zones)
    sampler = store.samplers()
    models = {m: store.build_model(m, sampler) for m in sampler}
    assert tasks
    for vintage, stored in tasks.items():
        for later in (0, 1):
            ref = stored.reference_date + dt.timedelta(weeks=later)
            args = argparse.Namespace(
                vintage=vintage,
                reference_date=ref.isoformat(),
                data=str(tasks_json.parents[1]),
                backtest_config="packages/nowcastbdbv/config/backtest.toml",
            )
            task, _ = cli._task(args)
            assert set(task.target_end_dates) <= set(stored.target_end_dates)
            same = dataclasses.replace(
                task,
                reference_date=stored.reference_date,
                target_end_dates=stored.target_end_dates,
            )
            for name, model in models.items():
                assert store.fit_key(model, same, "c") == store.fit_key(
                    model, stored, "c"
                ), (name, vintage, later)


def test_plan_fit_and_load(
    fitted_flat: str,
    tasks: dict[str, ForecastTask],
    config: BacktestConfig,
    tmp_path: Path,
) -> None:
    root = tmp_path / "store"
    keys = store.current_keys(tasks, [fitted_flat], {}, "c")
    to_fit = store.plan(keys, root)
    assert [m["origin"] for m in to_fit] == sorted(tasks, reverse=True)
    # The newest and oldest origins are fitted at the current key; one
    # origin only has a fit of older code, and one failed.
    origins = sorted(tasks)
    oldest, stale, broken, newest = (
        origins[0],
        origins[1],
        origins[2],
        origins[-1],
    )
    for origin in (newest, oldest):
        stored = store.fit(fitted_flat, tasks[origin], {}, "c")
        assert stored.meta["status"] == "ok"
        assert stored.meta["key"] == keys[(fitted_flat, origin)]
        path = store.write_fit(root, stored)
        back = store.read_fit(path)
        assert back.meta == stored.meta
        pd.testing.assert_frame_equal(
            back.forecasts, stored.forecasts, check_dtype=False
        )
    old = store.fit(fitted_flat, tasks[stale], {}, "old")
    store.write_fit(root, old)
    store.write_fit(root, store.fit(fitted_flat, tasks[broken], {}, "old"))
    meta = {**old.meta, "origin": broken, "key": keys[(fitted_flat, broken)]}
    store.write_fit(root, store.failed(meta, RuntimeError("x")))
    left = {m["origin"] for m in store.plan(keys, root)}
    assert left == set(origins) - {newest, oldest, broken}
    # The submission's view: an older fit of the pair is not lacking.
    usable = {m["origin"] for m in store.plan(keys, root, usable=True)}
    assert usable == left - {stale}
    again = {m["origin"] for m in store.plan(keys, root, retry_failed=True)}
    assert again == left | {broken}

    results = tmp_path / "results"
    status = store.load(
        root, keys, results, config.min_horizon, config.max_horizon
    )
    by_origin = {s.origin: s for s in status}
    assert by_origin[newest].current
    assert by_origin[oldest].current
    assert not by_origin[stale].current
    assert by_origin[stale].used == old.meta["key"]
    assert by_origin[broken].failed
    # A failed fit is not replaced by the older fit at its origin.
    assert by_origin[broken].used is None
    assert by_origin[origins[3]].used is None
    dev = pd.read_csv(results / "forecasts.csv.gz")
    # Every loaded origin is backtested, from the backtest's first week.
    assert set(dev["vintage"]) == {oldest, stale, newest}
    assert stored.forecasts["horizon"].min() < config.min_horizon
    assert stored.forecasts["horizon"].max() > config.max_horizon
    assert dev["horizon"].min() == config.min_horizon
    assert dev["horizon"].max() == config.max_horizon
    recorded = json.loads((results / store.STATUS_FILE).read_text())
    assert len(recorded) == len(tasks)


def test_a_fit_that_raises_is_stored_as_failed(
    fitted_flat: str,
    tasks: dict[str, ForecastTask],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_: object, **__: object) -> None:
        raise RuntimeError("no fit")

    monkeypatch.setattr(store, "run_forecasts", boom)
    stored = store.fit(fitted_flat, tasks[sorted(tasks)[-1]], {}, "c")
    assert stored.meta["status"] == "failed"
    assert "no fit" in stored.meta["error"]
    assert stored.forecasts.empty


@pytest.fixture
def candidate_flat(fitted_flat: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """Make the stand-in a submission candidate, config `flatcfg`."""
    from bdbvhub.submission import fitting
    from nowcastrenewal import forecaster as renewal
    from nowcastutils import base

    spec = base._REGISTRY[fitted_flat]
    make = spec.factory

    def write_fit_dir(
        task: ForecastTask, fit_dir: Path, config_name: str
    ) -> dict[str, object]:
        del task
        (Path(fit_dir) / "samples.csv.gz").write_bytes(b"draws")
        return {"sampler": "nuts", "config": config_name, "worst_rhat": 1.0}

    def candidate() -> object:
        model = make()
        model.write_fit_dir = write_fit_dir
        return model

    monkeypatch.setitem(
        base._REGISTRY,
        fitted_flat,
        base.ModelSpec(fitted_flat, candidate, "Fitted.", fitted=True),
    )
    monkeypatch.setitem(renewal.FIT_VARIANTS, "flatcfg", fitted_flat)
    monkeypatch.setitem(
        fitting._CONFIGS,
        "flatcfg",
        fitting.FitConfig(
            "flatcfg", "Stand-in.", lambda *_: {}, lambda *_: None
        ),
    )
    return fitted_flat


def test_a_candidate_fit_carries_what_the_submission_reads(
    candidate_flat: str,
    tasks: dict[str, ForecastTask],
    tmp_path: Path,
) -> None:
    from bdbvhub.submission.fitting import read_fit as read_record

    root = tmp_path / "store"
    keys = store.current_keys(tasks, [candidate_flat], {}, "c")
    newest, older, broken = (
        sorted(tasks)[-1],
        sorted(tasks)[-2],
        sorted(tasks)[0],
    )
    stored = store.fit(candidate_flat, tasks[newest], {}, "c")
    assert set(stored.files) == {
        "diagnostics.json",
        "fit.json",
        "samples.csv.gz",
    }
    store.write_fit(root, stored)
    meta = {
        **stored.meta,
        "origin": broken,
        "key": keys[(candidate_flat, broken)],
    }
    store.write_fit(root, store.failed(meta, RuntimeError("x")))
    (root / ".commit").write_text("abc123\n")

    out = tmp_path / "fit"
    state, found = store.unpack(root, keys, candidate_flat, newest, out)
    assert state == "ok"
    assert found is not None
    assert found.meta["key"] == keys[(candidate_flat, newest)]
    assert (out / "samples.csv.gz").read_bytes() == b"draws"
    record = read_record(out)
    assert record["config"] == "flatcfg"
    assert record["vintage"] == newest
    diag = json.loads((out / "diagnostics.json").read_text())
    assert diag["worst_rhat"] == 1.0
    where = json.loads((out / store.UNPACKED_FILE).read_text())
    assert where["key"] == keys[(candidate_flat, newest)]
    assert where["store_commit"] == "abc123"
    assert where["commit"] == stored.meta["commit"]
    assert where["current_key"] == where["key"]
    # No fit at all, or one that failed.
    assert store.unpack(root, keys, candidate_flat, older, tmp_path / "a")[
        0
    ] == ("missing")
    assert store.unpack(root, keys, candidate_flat, broken, tmp_path / "b")[
        0
    ] == ("failed")


def test_unpack_takes_the_newest_stored_fit_when_the_key_changed(
    candidate_flat: str,
    tasks: dict[str, ForecastTask],
    tmp_path: Path,
) -> None:
    root = tmp_path / "store"
    origin = sorted(tasks)[-1]
    stale = store.fit(candidate_flat, tasks[origin], {}, "old")
    for key, at in (("k1", "2026-11-01"), ("k2", "2026-11-02")):
        meta = {**stale.meta, "key": key, "fitted_at": at, "commit": key}
        store.write_fit(root, dataclasses.replace(stale, meta=meta))
    keys = store.current_keys(tasks, [candidate_flat], {}, "new")
    state, found = store.unpack(
        root, keys, candidate_flat, origin, tmp_path / "out"
    )
    assert state == "ok"
    assert found is not None
    assert found.meta["key"] == "k2"
    where = json.loads((tmp_path / "out" / store.UNPACKED_FILE).read_text())
    assert where["key"] == "k2"
    assert where["commit"] == "k2"
    assert where["current_key"] == keys[(candidate_flat, origin)]
    # Each model chooses on its own: one with a current-key fit keeps it.
    current = store.fit(candidate_flat, tasks[origin], {}, "new")
    store.write_fit(root, current)
    state, found = store.unpack(
        root, keys, candidate_flat, origin, tmp_path / "again"
    )
    assert found is not None
    assert found.meta["key"] == keys[(candidate_flat, origin)]


def test_newest_fit_is_the_fit_load_uses_at_the_newest_origin_with_one(
    candidate_flat: str,
    tasks: dict[str, ForecastTask],
    tmp_path: Path,
) -> None:
    root = tmp_path / "store"
    older, newer, newest = sorted(tasks)[-3:]
    keys = store.current_keys(tasks, [candidate_flat], {}, "new")
    assert store.newest_fit(root, keys, candidate_flat) is None
    stale = store.fit(candidate_flat, tasks[older], {}, "old")
    for key, at in (("k1", "2026-11-01"), ("k2", "2026-11-02")):
        meta = {**stale.meta, "key": key, "fitted_at": at}
        store.write_fit(root, dataclasses.replace(stale, meta=meta))
    # The newest good fit of older code, when the current key has none.
    found = store.newest_fit(root, keys, candidate_flat)
    assert found is not None
    assert (found.meta["origin"], found.meta["key"]) == (older, "k2")
    # A newer origin with only a failed fit is passed over.
    broken = store.fit(candidate_flat, tasks[newest], {}, "new")
    meta = {**broken.meta, "status": "failed"}
    store.write_fit(root, dataclasses.replace(broken, meta=meta))
    found = store.newest_fit(root, keys, candidate_flat)
    assert found is not None
    assert found.meta["origin"] == older
    # The current key's fit, at the newest origin that has one.
    store.write_fit(root, store.fit(candidate_flat, tasks[newer], {}, "new"))
    found = store.newest_fit(root, keys, candidate_flat)
    assert found is not None
    assert found.meta["origin"] == newer
    assert found.meta["key"] == keys[(candidate_flat, newer)]


def test_unpack_chooses_per_model(
    candidate_flat: str,
    tasks: dict[str, ForecastTask],
    tmp_path: Path,
) -> None:
    root = tmp_path / "store"
    origin = sorted(tasks)[-1]
    fitted = store.fit(candidate_flat, tasks[origin], {}, "new")
    keys = {
        (candidate_flat, origin): fitted.meta["key"],
        ("other", origin): "current-other",
        ("empty", origin): "current-empty",
    }
    store.write_fit(root, fitted)
    old = {**fitted.meta, "model": "other", "key": "older", "commit": "o"}
    store.write_fit(root, dataclasses.replace(fitted, meta=old))
    own = store.unpack(root, keys, candidate_flat, origin, tmp_path / "a")
    other = store.unpack(root, keys, "other", origin, tmp_path / "b")
    assert own[1] is not None
    assert own[1].meta["key"] == fitted.meta["key"]
    assert other[1] is not None
    assert other[1].meta["key"] == "older"
    none = store.unpack(root, keys, "empty", origin, tmp_path / "c")
    assert none[0] == "missing"


def test_a_model_with_no_config_stores_no_files(
    fitted_flat: str, tasks: dict[str, ForecastTask]
) -> None:
    stored = store.fit(fitted_flat, tasks[sorted(tasks)[-1]], {}, "c")
    assert stored.files == {}


def test_load_writes_the_zone_fits_zone_samples(tmp_path: Path) -> None:
    import base64
    import gzip

    zones = pd.DataFrame(
        {
            "location": ["CD-IT-01", "CD-IT-01"],
            "target_end_date": ["2026-10-24", "2026-10-24"],
            "sample": [1, 1],
            "value": [3.0, 1.0],
            "as_of": [None, "2026-10-24"],
        }
    )
    body = base64.b64encode(
        gzip.compress(zones.to_csv(index=False).encode())
    ).decode()
    meta = {
        "model": "renewal",
        "origin": "2026-10-17",
        "key": "k",
        "commit": "c",
        "fitted_at": "2026-11-13T00:00:00+00:00",
        "settings": "",
        "status": "ok",
    }
    empty = pd.DataFrame()
    fit = store.StoredFit(
        meta, empty, empty, empty, files={"zones.csv.gz": body}
    )
    store.write_fit(tmp_path / "store", fit)
    # A fit with no zone samples adds no rows.
    plain = store.StoredFit(
        {**meta, "model": "randomwalknowcast", "key": "p"}, empty, empty, empty
    )
    store.write_fit(tmp_path / "store", plain)
    store.load(
        tmp_path / "store",
        {
            ("renewal", "2026-10-17"): "k",
            ("randomwalknowcast", "2026-10-17"): "p",
        },
        tmp_path / "res",
    )
    written = pd.read_csv(tmp_path / "res" / store.ZONE_FITS_FILE)
    # Final counts only, by model and origin.
    assert written[
        ["model", "vintage", "location", "value"]
    ].to_numpy().tolist() == [["renewal", "2026-10-17", "CD-IT-01", 3.0]]


def test_load_compacts_the_zone_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64
    import gzip

    # As the forecasts: zone samples are compacted per fit and
    # stacked, so the store's zone samples never sit in memory as text.
    empty = pd.DataFrame()
    keys = {}
    for origin in ("2026-10-17", "2026-10-24"):
        zones = pd.DataFrame(
            {
                "location": ["CD-IT-01"] * 2,
                "target_end_date": [origin] * 2,
                "sample": [1, 2],
                "value": [3.0, 1.0],
            }
        )
        body = base64.b64encode(
            gzip.compress(zones.to_csv(index=False).encode())
        ).decode()
        meta = {
            "model": "renewal",
            "origin": origin,
            "key": origin,
            "commit": "c",
            "fitted_at": "2026-11-13T00:00:00+00:00",
            "settings": "",
            "status": "ok",
        }
        store.write_fit(
            tmp_path / "store",
            store.StoredFit(
                meta, empty, empty, empty, files={"zones.csv.gz": body}
            ),
        )
        keys[("renewal", origin)] = origin
    merged = {}
    monkeypatch.setattr(
        store, "_merge", lambda path, frames: merged.update({path.name: frames})
    )
    store.load(tmp_path / "store", keys, tmp_path / "res")
    (frame,) = merged[store.ZONE_FITS_FILE]
    assert len(frame) == 4
    for col in ("model", "vintage", "location", "target_end_date"):
        assert isinstance(frame[col].dtype, pd.CategoricalDtype), col


@pytest.mark.usefixtures("in_root", "offline_bvd")
def test_zone_data_keys_only_the_models_that_read_it(
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
    daily_zones: pd.DataFrame,
    health_zones: pd.DataFrame,
    config: BacktestConfig,
    tasks: dict[str, ForecastTask],
) -> None:
    zoned = store.origin_tasks(
        target,
        delays,
        config,
        daily,
        ZoneData(health_zones, daily_zones, ("CD-IT-01", "CD-NK-01")),
    )
    latest = real_vintages(target)[-1]
    assert zoned[latest].zone_history is not None
    assert zoned[latest].zone_daily_history is not None
    assert zoned[latest].zone_codes == ("CD-IT-01", "CD-NK-01")
    sampler = store.samplers()
    # Every stored model reads them: the province models split their
    # zones in their forecast, and Chronos-3 forecasts them.
    reads = ["renewal", "foundation_zeroshot_complete"]
    assert store.current_keys(zoned, reads, sampler, "c") != (
        store.current_keys(tasks, reads, sampler, "c")
    )


def _block_size(groups, horizon, n, _seed):
    """A sampler whose every draw is the number of series in the block."""
    return [
        np.full((n, len(g["target"]), horizon), float(len(g["target"])))
        for g in groups
    ]


@pytest.mark.usefixtures("in_root", "zero_head")
def test_a_live_run_forecasts_the_provinces_as_the_stored_fit(
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
    config: BacktestConfig,
) -> None:
    zones = load_zone_data(DATA)
    latest = real_vintages(target)[-1]
    stored = store.origin_tasks(target, delays, config, daily, zones)[latest]
    # The live paths: a submission (`vintage_task`) and the docs and the
    # hub comparison (`make_tasks`).
    real = target.loc[target["kind"] == "real"]
    live = [
        vintage_task(target, delays, config, latest, daily, zones=zones)[0],
        make_tasks(
            real.loc[real["vintage"] == latest],
            delays,
            config,
            history=real,
            daily=daily,
            zones=zones,
        )[0],
    ]
    model = dataclasses.replace(
        get_model("foundation_zeroshot"), sample=_block_size
    )

    def provinces(task: ForecastTask) -> pd.Series:
        # The daily draws, where the block size shows: the weeks past the
        # context are the aggregation head's.
        _, out = model.forecast_both(task)
        out = out.loc[out["location"].isin(task.locations)]
        return out.set_index(["location", "date", "sample"])["value"]

    want = provinces(stored)
    for task in live:
        got = provinces(task)
        pd.testing.assert_series_equal(got, want.reindex(got.index))
    # Without the zones the block is smaller, and so are the draws.
    plain = vintage_task(target, delays, config, latest, daily)[0]
    got = provinces(plain)
    assert not got.equals(want.reindex(got.index))


class _Hub:
    """A stand-in for `cli._hub_forecast`, recording each call."""

    def __init__(self, fail: str | None = None) -> None:
        self.calls: dict[str, dict] = {}
        self.fail = fail

    def __call__(
        self,
        model: str,
        *,
        config: str | None = None,
        fit_dir: Path | None = None,
        forecast: Forecast | None = None,
    ) -> pd.DataFrame:
        from bdbvhub.submission.hub import HUB_COLUMNS

        if model == self.fail:
            raise ValueError("no forecast")
        files = sorted(p.name for p in fit_dir.iterdir()) if fit_dir else []
        self.calls[model] = {
            "config": config,
            "files": files,
            "forecast": forecast,
        }
        row = dict.fromkeys(HUB_COLUMNS, "x") | {"location": "CD"}
        return pd.DataFrame([row])


def _plain(fitted_flat: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Register `plain`, a model the store does not hold."""
    from nowcastutils import base

    factory = base._REGISTRY[fitted_flat].factory
    monkeypatch.setitem(
        base._REGISTRY, "plain", base.ModelSpec("plain", factory, "Not fitted.")
    )


def test_the_archive_holds_the_fit_the_store_holds_at_record_time(
    fitted_flat: str,
    tasks: dict[str, ForecastTask],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from bdbvhub.store import archive as store_archive

    _plain(fitted_flat, monkeypatch)
    root = tmp_path / "store"
    origin = sorted(tasks)[-1]
    task = tasks[origin]
    models = {fitted_flat: None, "plain": None}

    def code(_: str) -> str:
        return "c"

    # Only a fit of older code: it is archived, and is not current.
    old = store.fit(fitted_flat, task, {}, "old")
    store.write_fit(root, old)
    hub = _Hub()
    table = store_archive.archive(root, task, task, models, {}, hub, code)
    assert list(table.columns) == list(store_archive.COLUMNS)
    got = table.set_index("model")
    assert got.loc[fitted_flat, "key"] == old.meta["key"]
    assert got.loc[fitted_flat, "fitted_at"] == old.meta["fitted_at"]
    assert not got.loc[fitted_flat, "current"]
    assert set(got["vintage"]) == {origin}
    # A stored model that is no candidate submits its stored samples, for
    # the round's weeks only.
    samples = hub.calls[fitted_flat]["forecast"].samples
    assert list(samples.columns) == list(SAMPLE_COLUMNS)
    weeks = {str(d) for d in task.target_end_dates}
    assert set(samples["target_end_date"].astype(str)) == weeks
    # The model the store does not hold is forecast now and not stored.
    assert hub.calls["plain"] == {
        "config": None,
        "files": [],
        "forecast": None,
    }
    assert bool(got.loc["plain", "current"])
    assert not (root / "plain").exists()

    # The fit of the current code, with a fit directory, as a candidate:
    # it forecasts from that directory with the candidate's config.
    now = store.fit(fitted_flat, task, {}, "c")
    body = base64.b64encode(b"{}").decode()
    store.write_fit(root, dataclasses.replace(now, files={"fit.json": body}))
    hub = _Hub()
    models = {fitted_flat: "flatconfig"}
    table = store_archive.archive(root, task, task, models, {}, hub, code)
    assert hub.calls[fitted_flat]["config"] == "flatconfig"
    assert hub.calls[fitted_flat]["files"] == ["fit.json"]
    got = table.set_index("model").loc[fitted_flat]
    assert got["key"] == now.meta["key"]
    assert bool(got["current"])

    # With nothing to archive, the table still has its columns.
    empty = store_archive.archive(root, task, task, {}, {}, hub, code)
    assert empty.empty
    assert list(empty.columns) == list(store_archive.COLUMNS)


def test_a_stored_fit_with_zones_archives_its_own_zones(
    fitted_flat: str,
    tasks: dict[str, ForecastTask],
    tmp_path: Path,
) -> None:
    # A zone fit stores its zones (`ZONES_FILE`). With no candidate config
    # the archive still gives them to the hub table, beside the stored
    # samples, so its zones are the ones the model would submit.
    from bdbvhub.store import archive as store_archive
    from nowcastrenewal.zones import ZONES_FILE

    root = tmp_path / "store"
    task = tasks[sorted(tasks)[-1]]
    fit = store.fit(fitted_flat, task, {}, "c")
    body = base64.b64encode(b"zones").decode()
    store.write_fit(root, dataclasses.replace(fit, files={ZONES_FILE: body}))
    hub = _Hub()
    store_archive.archive(
        root, task, task, {fitted_flat: None}, {}, hub, lambda _: "c"
    )
    call = hub.calls[fitted_flat]
    assert call["config"] is None
    assert call["files"] == [ZONES_FILE]
    assert call["forecast"] is not None


def test_a_round_model_archives_its_stored_forecast(
    fitted_flat: str,
    tasks: dict[str, ForecastTask],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # A round model's stored fit is its forecast, with its checkpoint and
    # copula beside it. The policy gives it a config, but there is no fit
    # to forecast from, so the archive reads the stored forecast.
    from bdbvhub.store import archive as store_archive

    monkeypatch.setattr(store, "ROUND_MODELS", (fitted_flat,))
    root = tmp_path / "store"
    task = tasks[sorted(tasks)[-1]]
    fit = store.fit(fitted_flat, task, {}, "c")
    body = base64.b64encode(b"{}").decode()
    files = {store.CHECKPOINT_FILE: body, "copula.json": body}
    store.write_fit(root, dataclasses.replace(fit, files=files))
    hub = _Hub()
    store_archive.archive(
        root, task, task, {fitted_flat: "foundation"}, {}, hub, lambda _: "c"
    )
    call = hub.calls[fitted_flat]
    assert call["config"] is None
    assert call["forecast"] is not None


def test_a_model_that_fails_leaves_the_others_archived(
    fitted_flat: str,
    tasks: dict[str, ForecastTask],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from bdbvhub.store import archive as store_archive
    from nowcastutils import base

    _plain(fitted_flat, monkeypatch)

    # As a fine-tuned model whose checkpoint's release cannot be read.
    def broken() -> object:
        raise ConnectionError("no release")

    monkeypatch.setitem(
        base._REGISTRY,
        "broken",
        base.ModelSpec("broken", broken, "Broken.", fitted=True),
    )
    monkeypatch.setitem(
        base._REGISTRY,
        "nocode",
        base.ModelSpec("nocode", base._REGISTRY[fitted_flat].factory, "",
                       fitted=True),
    )  # fmt: skip
    monkeypatch.setitem(base._REGISTRY, "fails", base._REGISTRY["plain"])
    task = tasks[sorted(tasks)[-1]]
    root = tmp_path / "store"
    store.write_fit(root, store.fit(fitted_flat, task, {}, "c"))

    def code(model: str) -> str:
        if model == "nocode":
            raise KeyError("nocode has no fit code")
        return "c"

    models = dict.fromkeys(
        ["broken", "nocode", "fails", "missing", fitted_flat, "plain"]
    )
    monkeypatch.setitem(
        base._REGISTRY,
        "missing",
        base.ModelSpec("missing", base._REGISTRY[fitted_flat].factory, "",
                       fitted=True),
    )  # fmt: skip
    hub = _Hub(fail="fails")
    # Every model is tried, then one error names each that failed.
    with pytest.raises(
        store_archive.ArchiveError, match="broken, fails, missing, nocode"
    ) as failed:
        store_archive.archive(root, task, task, models, {}, hub, code)
    assert set(failed.value.table["model"]) == {fitted_flat, "plain"}
    assert sorted(failed.value.failed) == [
        "broken",
        "fails",
        "missing",
        "nocode",
    ]
    err = capsys.readouterr().err
    assert "broken not archived: ConnectionError('no release')" in err
    assert "nocode not archived: KeyError" in err
    assert "fails not archived: ValueError('no forecast')" in err
    assert "missing not archived: LookupError" in err
    # Each failure prints its traceback, so a bug can be told from a
    # missing fit.
    assert err.count("Traceback (most recent call last)") == 4
    # No store task at the origin: the stored models are reported.
    with pytest.raises(store_archive.ArchiveError, match=fitted_flat) as failed:
        store_archive.archive(root, task, None, models, {}, hub, code)
    assert set(failed.value.table["model"]) == {"plain"}
    assert f"{fitted_flat} not archived" in capsys.readouterr().err


def test_the_candidate_models_are_the_policy_and_the_stored_models() -> None:
    from bdbvhub.store import archive as store_archive

    models = store_archive.candidate_models(
        ROOT / "packages/bdbvsubmission/policy.toml"
    )
    # A random walk candidate runs its model, as `candidate.sh` does.
    assert models["randomwalk"] is None
    assert models["randomwalknowcast"] is None
    # Any other candidate forecasts with its fit config.
    policy = tomllib.loads(
        (ROOT / "packages/bdbvsubmission/policy.toml").read_text()
    )
    for c in policy["candidates"]:
        if c["kind"] != "randomwalk":
            assert models[c["model"]] == c["config"]
    assert set(store.stored_models()) <= set(models)


def test_stored_samples_keep_the_unassigned_national_part(
    fitted_flat: str,
    tasks: dict[str, ForecastTask],
    tmp_path: Path,
) -> None:
    from bdbvhub.store import archive as store_archive

    task = tasks[sorted(tasks)[-1]]
    fit = store.fit(fitted_flat, task, {}, "c")
    rows = fit.forecasts
    # The model fits the nation on its own: 5 cases no province holds.
    national = rows["location"] == NATIONAL
    rows.loc[national, "value"] = rows.loc[national, "value"] + 5
    # A nowcast of an earlier report date, which is no forecast.
    nowcast = rows.loc[~national].assign(as_of="2026-01-01")
    rows = pd.concat([rows, nowcast], ignore_index=True)
    root = tmp_path / "store"
    store.write_fit(root, dataclasses.replace(fit, forecasts=rows))
    hub = _Hub()
    store_archive.archive(
        root, task, task, {fitted_flat: None}, {}, hub, lambda _: "c"
    )
    forecast = hub.calls[fitted_flat]["forecast"]
    assert NATIONAL not in set(forecast.samples["location"])
    assert not forecast.samples.duplicated(
        ["location", "target_end_date", "sample"]
    ).any()
    assert (forecast.unassigned["value"] == 5).all()
    n_weeks = len(task.target_end_dates)
    n_samples = forecast.samples["sample"].nunique()
    assert len(forecast.unassigned) == n_weeks * n_samples


def test_a_stored_own_national_model_keeps_its_national_rows(
    fitted_flat: str,
    tasks: dict[str, ForecastTask],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from bdbvhub.store import archive as store_archive
    from bdbvhub.submission.hub import to_hub_table

    # As a Chronos-3 model, which forecasts the country in its joint
    # block and submits those national draws (`own_national`).
    monkeypatch.setattr(
        store_archive,
        "own_national",
        lambda name: name == fitted_flat,
        raising=False,
    )
    task = tasks[sorted(tasks)[-1]]
    fit = store.fit(fitted_flat, task, {}, "c")
    rows = fit.forecasts
    national = rows["location"] == NATIONAL
    rows.loc[national, "value"] = rows.loc[national, "value"] + 5
    root = tmp_path / "store"
    store.write_fit(root, dataclasses.replace(fit, forecasts=rows))

    def hub(_: str, *, forecast: Forecast, **__: object) -> pd.DataFrame:
        # As `cli._hub_forecast` writes an own-national model's table.
        return to_hub_table(
            forecast.samples,
            task.reference_date,
            unassigned=forecast.unassigned,
            n_samples=task.n_samples,
            forecast_date=task.reference_date,
            national="own",
        )

    table = store_archive.archive(
        root, task, task, {fitted_flat: None}, {}, hub, lambda _: "c"
    )
    assert "not archived" not in capsys.readouterr().err
    got = table.loc[table["location"] == NATIONAL]
    assert not got.empty
    weeks = {str(d) for d in task.target_end_dates}
    want = rows.loc[national & rows["target_end_date"].astype(str).isin(weeks)]
    assert got["value"].sum() == want["value"].round().sum()


def test_stored_samples_missing_a_week_are_not_archived(
    fitted_flat: str,
    tasks: dict[str, ForecastTask],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from bdbvhub.store import archive as store_archive

    task = tasks[sorted(tasks)[-1]]
    fit = store.fit(fitted_flat, task, {}, "c")
    last = max(fit.forecasts["target_end_date"])
    rows = fit.forecasts.loc[fit.forecasts["target_end_date"] != last]
    root = tmp_path / "store"
    store.write_fit(root, dataclasses.replace(fit, forecasts=rows))
    with pytest.raises(store_archive.ArchiveError) as failed:
        store_archive.archive(
            root, task, task, {fitted_flat: None}, {}, _Hub(), lambda _: "c"
        )
    assert failed.value.table.empty
    assert f"{fitted_flat} not archived: ValueError" in capsys.readouterr().err


def test_the_policy_candidates_are_the_policy_models() -> None:
    from bdbvhub.store import archive as store_archive

    policy = ROOT / "packages/bdbvsubmission/policy.toml"
    candidates = store_archive.policy_candidates(policy)
    # Every candidate's model, and the random walk a candidate that names
    # none runs, whatever candidates the policy holds.
    raw = tomllib.loads(policy.read_text())["candidates"]
    want = {c.get("model", store_archive.RANDOM_WALK) for c in raw}
    assert set(candidates) == want
    assert {"renewal", "randomwalk", "randomwalknowcast"} <= want
    assert set(candidates) <= set(store_archive.candidate_models(policy))


@pytest.mark.usefixtures("in_root", "offline_bvd")
def test_the_archive_s_store_task_keys_zone_models_as_the_store(
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
    daily_zones: pd.DataFrame,
    health_zones: pd.DataFrame,
    config: BacktestConfig,
) -> None:
    # Models that read the zones are keyed on them, so the archive's task
    # needs them to find their stored fits.
    from bdbvhub.store import archive as store_archive

    zones = ZoneData(health_zones, daily_zones, ("CD-IT-01", "CD-NK-01"))
    latest = real_vintages(target)[-1]
    stored = store.origin_tasks(target, delays, config, daily, zones)[latest]
    task = store_archive.store_task(
        target, delays, config, daily, latest, zones=zones
    )
    sampler = store.samplers()
    reads = ["foundation_zeroshot_complete"]
    assert store.current_keys({latest: task}, reads, sampler, "c") == (
        store.current_keys({latest: stored}, reads, sampler, "c")
    )


def test_the_dependency_export_names_no_workspace_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `# via <package>` lines would change every key when modules move
    # between packages.
    seen: list[list[str]] = []

    def run(args, **_):
        seen.append(list(args))
        return subprocess.CompletedProcess(args, 0, stdout="")

    monkeypatch.setattr(store.subprocess, "run", run)
    store._export.cache_clear()
    store._export(".", "lock-for-this-test")
    assert "--no-annotate" in seen[0]


def test_places_key_only_the_models_that_read_them(
    tasks: dict[str, ForecastTask],
) -> None:
    from dataclasses import replace

    latest = max(tasks)
    moved = {
        v: replace(
            t,
            imputation_delay=np.array([1.0]),
            places=t.places.assign(population=1.0),
        )
        for v, t in tasks.items()
    }
    sampler = store.samplers()
    walk = ["randomwalk"]
    assert store.current_keys(moved, walk, sampler, "c") == (
        store.current_keys(tasks, walk, sampler, "c")
    )
    assert tasks[latest].places is not None
    renewal = ["renewal"]
    assert store.current_keys(moved, renewal, sampler, "c") != (
        store.current_keys(tasks, renewal, sampler, "c")
    )


def test_the_backtest_takes_its_draws_from_the_config_unless_given() -> None:
    from bdbvhub import cli

    assert cli.build_parser().parse_args(["backtest"]).samples is None
    got = cli.build_parser().parse_args(["backtest", "--samples", "7"])
    assert got.samples == 7


@pytest.mark.parametrize("name", ["randomwalk", "randomwalknowcast"])
def test_the_walks_are_stored_and_forecast_from_the_store(
    name: str,
    tasks: dict[str, ForecastTask],
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
    config: BacktestConfig,
    tmp_path: Path,
) -> None:
    """The submission reads a walk's stored forecast, as a fitted model's."""
    from bdbvhub.submission import fitting

    assert name in store.stored_models()
    origin = sorted(tasks)[-1]
    stored = store.fit(name, tasks[origin], {}, "c")
    assert stored.meta["status"] == "ok"
    assert {"diagnostics.json", "fit.json", "ppc.json"} <= set(stored.files)
    root = tmp_path / "store"
    store.write_fit(root, stored)
    keys = store.current_keys({origin: tasks[origin]}, [name], {}, "c")
    out = tmp_path / "fit"
    state, found = store.unpack(root, keys, name, origin, out)
    assert state == "ok"
    assert found is not None
    assert (out / fitting.STORED_FORECASTS).exists()
    diag = json.loads((out / "diagnostics.json").read_text())
    assert diag["sampler"] == "none"
    # The round's task: the origin's weeks, which the stored task covers.
    zones = load_zone_data(DATA)
    task = vintage_task(target, delays, config, origin, daily, zones=zones)[0]
    got = fitting.run_forecast(fitting.get_config(name), task, out)
    rows = stored.forecasts
    rows = rows.loc[
        rows["as_of"].isna()
        & (rows["location"] != NATIONAL)
        & rows["target_end_date"].astype(str).isin(task.target_end_dates)
    ]
    want = rows.set_index(["location", "target_end_date", "sample"])["value"]
    have = got.samples.set_index(["location", "target_end_date", "sample"])
    assert len(have) == len(want)
    assert np.allclose(
        have["value"].sort_index().to_numpy(),
        want.rename(index=str, level=1).sort_index().to_numpy(),
    )


def _sorted_samples(frame: pd.DataFrame) -> pd.DataFrame:
    keys = list(SAMPLE_COLUMNS)
    out = frame[keys].astype({"location": str, "target_end_date": str})
    return out.sort_values(keys[:3]).reset_index(drop=True)


@pytest.mark.parametrize("name", ["randomwalk", "randomwalknowcast"])
def test_a_walk_stores_its_zone_run_in_a_file_of_its_own(
    name: str, tasks: dict[str, ForecastTask], tmp_path: Path
) -> None:
    """A walk's zone run is made once, by its stored fit.

    It is the run on every hub zone of the stored task, as the
    submission's zones are. It sits in its own file beside the fit, as it
    holds about 20 times the fit's rows, so `read_fit` leaves it alone.
    """
    from nowcastbaselines.zones import zone_forecast
    from nowcastutils.hierarchy import is_zone
    from nowcastutils.snapshots import weekly_counts

    origin = sorted(tasks)[-1]
    task = tasks[origin]
    stored = store.fit(name, task, {}, "c")
    path = store.write_fit(tmp_path, stored)
    zones = store.zones_path(tmp_path, name, origin, stored.meta["key"])
    assert zones.exists()
    back = store.read_fit(path)
    assert back.zones.empty
    assert not back.forecasts["location"].map(is_zone).any()
    daily = task.zone_daily_history
    assert daily is not None
    want = zone_forecast(
        get_model(name), task, weekly_counts(daily, origin), task.zone_codes,
        daily,
    )  # fmt: skip
    got = store.read_zones(zones)
    assert set(got["model"]) == {name}
    assert set(got["kind"]) == {"real"}
    assert set(got["vintage"].astype(str)) == {origin}
    ref = task.reference_date.isoformat()
    assert set(got["reference_date"].astype(str)) == {ref}
    weeks = (
        pd.to_datetime(got["target_end_date"].astype(str)) - pd.Timestamp(ref)
    ).dt.days // 7
    assert (got["horizon"].to_numpy() == weeks.to_numpy()).all()
    pd.testing.assert_frame_equal(
        _sorted_samples(got), _sorted_samples(want), check_dtype=False
    )


def test_the_nowcast_walk_stores_its_zone_delay(
    tasks: dict[str, ForecastTask], tmp_path: Path
) -> None:
    # The zone backtest draws the reported counts under the zone run's
    # own delay, so the stored fit keeps it.
    origin = sorted(tasks)[-1]
    stored = store.fit("randomwalknowcast", tasks[origin], {}, "c")
    assert not stored.zone_delays.empty
    back = store.read_fit(store.write_fit(tmp_path, stored))
    pd.testing.assert_frame_equal(
        back.zone_delays.reset_index(drop=True),
        stored.zone_delays.reset_index(drop=True),
        check_dtype=False,
    )
    walk = store.fit("randomwalk", tasks[origin], {}, "c")
    assert walk.zone_delays.empty


def test_the_stored_zones_are_the_zone_runs_load_used(
    tasks: dict[str, ForecastTask], config: BacktestConfig, tmp_path: Path
) -> None:
    from nowcastutils.hierarchy import is_zone

    name = "randomwalknowcast"
    origins = sorted(tasks)[-2:]
    root = tmp_path / "store"
    for origin in origins:
        store.write_fit(root, store.fit(name, tasks[origin], {}, "c"))
    keys = store.current_keys({o: tasks[o] for o in origins}, [name], {}, "c")
    results = tmp_path / "results"
    store.load(root, keys, results, config.min_horizon, config.max_horizon)
    every = store.stored_zones(root, results)
    assert set(every["vintage"].astype(str)) == set(origins)
    assert every["location"].astype(str).map(is_zone).all()
    one = store.stored_zones(root, results, origins=[origins[-1]])
    assert set(one["vintage"].astype(str)) == {origins[-1]}
    assert store.stored_zones(root, results, models=["renewal"]).empty
    delays = store.stored_zone_delays(root, results)
    assert set(delays["origin"].astype(str)) == set(origins)
    # `load` leaves the zone runs in the store, so no results file holds
    # them unless a consumer asks.
    dev = pd.read_csv(results / "forecasts.csv.gz")
    assert not dev["location"].map(is_zone).any()
    assert not (results / store.ZONE_FITS_FILE).exists()


def test_unpack_writes_a_walk_s_zones_for_the_submission(
    tasks: dict[str, ForecastTask], tmp_path: Path
) -> None:
    # The submission takes a walk's zones from its fit directory, as it
    # takes a zone fit's.
    from nowcastrenewal.zones import ZONES_FILE

    name = "randomwalk"
    origin = sorted(tasks)[-1]
    stored = store.fit(name, tasks[origin], {}, "c")
    root = tmp_path / "store"
    store.write_fit(root, stored)
    keys = store.current_keys({origin: tasks[origin]}, [name], {}, "c")
    out = tmp_path / "fit"
    state, _ = store.unpack(root, keys, name, origin, out)
    assert state == "ok"
    got = pd.read_csv(out / ZONES_FILE, dtype={"target_end_date": str})
    assert list(got.columns) == list(SAMPLE_COLUMNS)
    want = store.read_zones(
        store.zones_path(root, name, origin, stored.meta["key"])
    )
    pd.testing.assert_frame_equal(
        _sorted_samples(got), _sorted_samples(want), check_dtype=False
    )


@pytest.mark.usefixtures("in_root", "offline_bvd")
def test_zone_data_keys_the_walks(
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
    daily_zones: pd.DataFrame,
    health_zones: pd.DataFrame,
    config: BacktestConfig,
    tasks: dict[str, ForecastTask],
) -> None:
    # Their stored fits hold their zone runs, which read the zone data.
    zoned = store.origin_tasks(
        target,
        delays,
        config,
        daily,
        ZoneData(health_zones, daily_zones, ("CD-IT-01", "CD-NK-01")),
    )
    walks = list(store.SAMPLE_FREE)
    assert store.current_keys(zoned, walks, {}, "c") != (
        store.current_keys(tasks, walks, {}, "c")
    )
    assert store.ZONE_CODE in store.fit_code("randomwalk", ROOT)


def test_the_artifact_store_moves_a_fit_s_zone_run_with_it() -> None:
    from bdbvhub.store import artifact

    assert artifact.ZONES_SUFFIX == store.ZONES_SUFFIX
    assert artifact.VERSION_FILE == store.COMMIT_FILE


def test_a_failed_fit_is_not_replaced_by_an_older_fit(
    fitted_flat: str,
    tasks: dict[str, ForecastTask],
    config: BacktestConfig,
    tmp_path: Path,
) -> None:
    # The current code was fitted at the origin and failed: the model has
    # no forecast there, not one from a fit made on other code or data.
    root = tmp_path / "store"
    origin = sorted(tasks)[-1]
    keys = store.current_keys({origin: tasks[origin]}, [fitted_flat], {}, "c")
    old = store.fit(fitted_flat, tasks[origin], {}, "old")
    store.write_fit(root, old)
    meta = {**old.meta, "key": keys[(fitted_flat, origin)]}
    store.write_fit(root, store.failed(meta, RuntimeError("x")))
    results = tmp_path / "results"
    (status,) = store.load(
        root, keys, results, config.min_horizon, config.max_horizon
    )
    assert status.failed
    assert not status.pending
    assert status.used is None
    assert status.commit is None
    assert not (results / "forecasts.csv.gz").exists()
    assert store.newest_fit(root, keys, fitted_flat) is None


def test_a_pending_fit_falls_back_to_an_older_fit_labelled_pending(
    fitted_flat: str,
    tasks: dict[str, ForecastTask],
    config: BacktestConfig,
    tmp_path: Path,
) -> None:
    # The current code has not been fitted at the origin yet: the newest
    # good fit of older code is used and labelled pending, unless only
    # current fits are asked for.
    root = tmp_path / "store"
    origin = sorted(tasks)[-1]
    keys = store.current_keys({origin: tasks[origin]}, [fitted_flat], {}, "c")
    old = store.fit(fitted_flat, tasks[origin], {}, "old")
    store.write_fit(root, old)
    (status,) = store.load(
        root, keys, tmp_path / "a", config.min_horizon, config.max_horizon
    )
    assert status.pending
    assert not status.current
    assert not status.failed
    assert status.used == old.meta["key"]
    assert status.commit == old.meta["commit"]
    recorded = json.loads((tmp_path / "a" / store.STATUS_FILE).read_text())
    assert recorded[0]["pending"]
    (only,) = store.load(
        root,
        keys,
        tmp_path / "b",
        config.min_horizon,
        config.max_horizon,
        current_only=True,
    )
    assert only.pending
    assert only.used is None
    assert not (tmp_path / "b" / "forecasts.csv.gz").exists()
    # Once the current code's fit is stored, it is used.
    store.write_fit(root, store.fit(fitted_flat, tasks[origin], {}, "c"))
    (now,) = store.load(root, keys, tmp_path / "c", current_only=True)
    assert now.current
    assert not now.pending
    assert now.used == keys[(fitted_flat, origin)]


def test_the_origins_name_the_fit_each_stored_model_was_scored_from() -> None:
    origins = pd.DataFrame(
        {
            "origin": ["2026-10-03", "2026-10-03", "2026-10-10"],
            "model": ["renewal", "randomwalk", "renewal"],
            "status": ["scored", "no forecast", "scored"],
            "reason": ["", "too few releases", ""],
        }
    )

    def row(model, origin, used, current, failed, pending):
        return {
            "model": model,
            "origin": origin,
            "key": "now",
            "used": used,
            "commit": None if used is None else f"c-{used}",
            "current": current,
            "failed": failed,
            "pending": pending,
        }

    status = [
        row("renewal", "2026-10-03", "now", True, False, False),
        row("renewal", "2026-10-10", "old", False, False, True),
        # Already listed as no forecast by its run: not listed again.
        row("randomwalk", "2026-10-03", None, False, True, False),
        row("renewalsp", "2026-10-03", None, False, True, False),
        row("renewalsp", "2026-10-10", None, False, False, True),
        # Not a scored origin.
        row("renewalsp", "2026-11-01", None, False, False, True),
    ]
    got = store.label_origins(origins, status)
    by = got.set_index(["model", "origin"])
    assert len(got) == 5
    assert by.loc[("renewal", "2026-10-03"), "fit"] == "current"
    assert by.loc[("renewal", "2026-10-03"), "fit_key"] == "now"
    assert by.loc[("renewal", "2026-10-03"), "fit_commit"] == "c-now"
    assert by.loc[("renewal", "2026-10-10"), "fit"] == "pending"
    assert by.loc[("renewal", "2026-10-10"), "fit_commit"] == "c-old"
    assert by.loc[("randomwalk", "2026-10-03"), "status"] == "no forecast"
    assert by.loc[("renewalsp", "2026-10-03"), "status"] == "no forecast"
    assert by.loc[("renewalsp", "2026-10-03"), "fit"] == "failed"
    assert by.loc[("renewalsp", "2026-10-10"), "status"] == "no forecast"
    assert by.loc[("renewalsp", "2026-10-10"), "fit"] == "pending"
