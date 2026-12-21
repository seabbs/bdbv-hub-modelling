"""One process holds the model; workers ask it for passes (`backends.served`).

The server runs here on the CPU, with a tiny Chronos-3 that reads each
pass's rows (`chronos_toy.served_pipeline`), loaded in its own process.
"""

from __future__ import annotations

import multiprocessing
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")

import chronos_toy  # noqa: E402

from nowcastfoundation import forecaster  # noqa: E402
from nowcastfoundation.backends import chronos3 as b3  # noqa: E402
from nowcastfoundation.backends import served  # noqa: E402
from nowcastutils import workers  # noqa: E402

HORIZONS = (9, 16, 30)
"""Horizons within one output patch, at its end, and over two."""


@pytest.fixture(autouse=True)
def _cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test on the CPU, with no quantiles kept and no pipeline held."""
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.delenv("PRECISION", raising=False)
    monkeypatch.delenv(served.SERVER_ENV, raising=False)
    monkeypatch.delenv(forecaster.QUANTILE_CACHE_ENV, raising=False)
    chronos = forecaster._chronos
    forecaster.clear_quantiles()
    chronos.cache_clear()
    yield
    forecaster.clear_quantiles()
    chronos.cache_clear()


@pytest.fixture
def server():
    with served.serve(chronos_toy.served_pipeline) as running:
        yield running


def _local(monkeypatch: pytest.MonkeyPatch, checkpoint=None):
    """The toy pipeline in this process, as `_chronos` gives it."""
    pipeline = chronos_toy.served_pipeline(checkpoint)
    monkeypatch.setattr(forecaster, "_chronos", lambda *_: pipeline)
    return pipeline


@pytest.mark.usefixtures("server")
def test_a_worker_s_pipeline_is_the_server_s() -> None:
    # Within `serve` this process is a worker: its pipeline holds no
    # model and reads the server's levels and weights' identity.
    pipeline = forecaster._chronos(None)
    assert isinstance(pipeline, served.Pipeline)
    local = chronos_toy.served_pipeline(None)
    assert list(pipeline.quantiles) == list(local.quantiles)
    assert getattr(pipeline, "cache_identity", None) is None
    assert forecaster._whole_patches(pipeline, 17) == 32


@pytest.mark.usefixtures("server")
@pytest.mark.parametrize("horizon", HORIZONS)
def test_served_quantiles_are_one_process_s_bit_for_bit(horizon: int) -> None:
    # Each call's groups go to the model in the passes one process runs
    # (`runtime._predict`), so every group's quantiles are the same.
    groups = chronos_toy.served_groups(horizon=horizon)
    got = forecaster._native(forecaster._chronos(None), groups, horizon)
    want = forecaster._native(
        chronos_toy.served_pipeline(None), groups, horizon
    )
    assert len(got) == len(want) == len(groups)
    for g, w in zip(got, want, strict=True):
        assert g.dtype == w.dtype
        np.testing.assert_array_equal(g, w)


@pytest.mark.usefixtures("server")
def test_served_window_totals_are_one_process_s_bit_for_bit() -> None:
    groups = chronos_toy.served_groups(horizon=20)[:3]
    windows = np.zeros((3, 20), dtype=bool)
    windows[0, :7] = True
    windows[1, 7:14] = True
    windows[2, 13:] = True
    levels = np.array([0.1, 0.5, 0.9])
    got = b3.window_quantiles(
        forecaster._chronos(None), groups, 20, windows, levels
    )
    want = b3.window_quantiles(
        chronos_toy.served_pipeline(None), groups, 20, windows, levels
    )
    for g, w in zip(got, want, strict=True):
        assert g.device.type == "cpu"
        assert torch.equal(g, w)


def test_served_draws_are_one_process_s(monkeypatch) -> None:
    # The draws stay the worker's: its seed gives the same trajectories.
    groups = chronos_toy.served_groups()
    with served.serve(chronos_toy.served_pipeline):
        got = forecaster.chronos_sampler(groups, 16, 50, 7)
    _local(monkeypatch)
    want = forecaster.chronos_sampler(groups, 16, 50, 7)
    for g, w in zip(got, want, strict=True):
        np.testing.assert_array_equal(g, w)


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded")
def test_a_pool_s_workers_share_one_model_loaded_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Three worker processes ask the one server at once: each gets the
    # quantiles one process gives, and the model is loaded once, in the
    # server.
    loads = tmp_path / "loads"
    monkeypatch.setenv(chronos_toy.LOADS_ENV, str(loads))
    tasks = [
        (chronos_toy.served_groups(seed, horizon), horizon)
        for seed in range(3)
        for horizon in (9, 30)
    ]
    with served.serve(chronos_toy.served_pipeline) as running:
        got = list(
            workers.pooled(
                chronos_toy.served_quantiles,
                tasks,
                3,
                chronos_toy.served_start,
                (),
            )
        )
        pid = running.process.pid
    assert loads.read_text().split() == [str(pid)]
    local = chronos_toy.served_pipeline(None)
    assert len(got) == len(tasks)
    for (groups, horizon), (kind, quantiles) in got:
        assert kind == "Pipeline"
        want = forecaster._native(local, groups, horizon)
        for g, w in zip(quantiles, want, strict=True):
            np.testing.assert_array_equal(g, w)


def test_a_pass_out_of_memory_in_the_server_is_split_as_in_one_process() -> (
    None
):
    groups = chronos_toy.served_groups()[:2]
    with served.serve(chronos_toy.served_pipeline) as _:
        pipeline = served.Pipeline("oom", served.client())
        levels = np.asarray(pipeline.quantiles, dtype=float)
        got = pipeline.predict(groups, 16, levels)
    want = forecaster._predict(
        chronos_toy.served_pipeline(None), groups, 16, levels
    )
    for g, w in zip(got, want, strict=True):
        assert torch.equal(g, w)


@pytest.mark.usefixtures("server")
def test_a_server_error_reaches_its_worker_and_the_server_goes_on() -> None:
    pipeline = served.Pipeline("oom-1", served.client())
    levels = np.asarray(pipeline.quantiles, dtype=float)
    group = chronos_toy.served_groups()[:1]
    # A single group out of memory is the worker's error, as in one
    # process.
    with pytest.raises(torch.OutOfMemoryError, match="toy card full"):
        pipeline.predict(group, 16, levels)
    bad = {**group[0], "target_places": [0, 1]}
    with pytest.raises(ValueError, match="2 target places for 3 targets"):
        forecaster._chronos(None).predict([bad], 16, levels)
    got = forecaster._native(forecaster._chronos(None), group, 16)
    want = forecaster._native(chronos_toy.served_pipeline(None), group, 16)
    np.testing.assert_array_equal(got[0], want[0])


def _ask_and_leave(where: str) -> None:
    """A worker that asks for a pass and exits before its answer."""
    os.environ[served.SERVER_ENV] = where
    client = served.client()
    pipeline = served.Pipeline(None, client)
    levels = np.asarray(pipeline.quantiles, dtype=float)
    groups = chronos_toy.served_groups(horizon=32)
    client.send("predict", None, groups, 32, levels)
    os._exit(0)


def test_a_worker_that_dies_leaves_the_server_serving_the_rest(
    server,
) -> None:
    context = multiprocessing.get_context(workers.START_METHOD)
    gone = context.Process(target=_ask_and_leave, args=(server.address,))
    gone.start()
    gone.join(60)
    assert gone.exitcode == 0
    groups = chronos_toy.served_groups()
    got = forecaster._native(forecaster._chronos(None), groups, 16)
    want = forecaster._native(chronos_toy.served_pipeline(None), groups, 16)
    for g, w in zip(got, want, strict=True):
        np.testing.assert_array_equal(g, w)
    assert server.process.is_alive()


def test_a_stopped_server_is_its_workers_error() -> None:
    with served.serve(chronos_toy.served_pipeline) as running:
        pipeline = forecaster._chronos(None)
        running.process.kill()
        running.process.join(30)
        levels = np.asarray(pipeline.quantiles, dtype=float)
        with pytest.raises(RuntimeError, match="model server"):
            pipeline.predict(chronos_toy.served_groups(), 16, levels)


def test_serve_stops_its_server_and_restores_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Its workers take the server's precision, so they never ask the
    # card for it; once done the server has exited and its socket gone.
    monkeypatch.setenv("PRECISION", "auto")
    with served.serve(chronos_toy.served_pipeline) as running:
        assert os.environ[served.SERVER_ENV] == running.address
        assert os.environ["PRECISION"] == "fp32"
        assert Path(running.address).exists()
        forecaster._chronos(None)
    assert running.process.exitcode == 0
    assert not Path(running.address).parent.exists()
    assert served.SERVER_ENV not in os.environ
    assert os.environ["PRECISION"] == "auto"
    assert served.client() is None
    # No pipeline of the stopped server is kept.
    assert forecaster._chronos.cache_info().currsize == 0


@pytest.mark.usefixtures("server")
def test_the_server_logs_its_card_memory_for_its_workers() -> None:
    # On the CPU torch has no card memory to give.
    assert served.client().memory() == {}


def test_a_served_worker_names_the_server_s_card_without_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The quantiles kept are keyed by the card (`_quantile_code`): a
    # worker takes the server's card and precision, never asking CUDA,
    # and keys them as the server's own process would.
    monkeypatch.setenv("DEVICE", "cuda")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: "NVIDIA A40")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (8, 6))
    forecaster._quantile_code.cache_clear()
    want = forecaster._quantile_code()

    def no_cuda(*_args):
        raise AssertionError("a served worker asked CUDA")

    class Facts:
        def facts(self) -> dict[str, str]:
            return {"precision": "bf16", "gpu": "NVIDIA A40"}

    monkeypatch.setattr(torch.cuda, "get_device_name", no_cuda)
    monkeypatch.setattr(torch.cuda, "get_device_capability", no_cuda)
    monkeypatch.setattr(served, "client", Facts)
    monkeypatch.setenv("PRECISION", "bf16")
    forecaster._quantile_code.cache_clear()
    try:
        assert forecaster._quantile_code() == want
    finally:
        forecaster._quantile_code.cache_clear()


def test_a_unit_is_served_only_on_cuda_with_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEVICE", "cuda")
    assert served.wanted(8)
    assert not served.wanted(1)
    monkeypatch.setenv("DEVICE", "cpu")
    assert not served.wanted(8)
