"""Per-series layers in chunks of series give the unchunked outputs."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos")

from test_group_attention import (  # noqa: E402
    BIASES,
    forecast,
    installed_model,
    run,
)

from nowcastfoundation import group_attention as ga  # noqa: E402
from nowcastfoundation import memory  # noqa: E402


@pytest.mark.parametrize("pairs", BIASES)
@pytest.mark.parametrize("chunk", [1, 4, 7])
def test_series_chunks_forecast_as_one_pass(pairs, chunk):
    # Time attention, layer norms and feed-forward act on each series
    # alone, so chunks of series change nothing beyond the rounding of
    # matrix products over fewer rows.
    whole = forecast(installed_model(pairs, kernel="sdpa"), pairs)
    got = forecast(
        installed_model(pairs, kernel="sdpa", series_chunk=chunk), pairs
    )
    torch.testing.assert_close(got, whole, rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize("pairs", [None, ("delays", "agg_of", "up", "down")])
def test_a_training_step_is_never_chunked(pairs, monkeypatch):
    # With gradients the chunks would hold the same activations, so a
    # step runs whole and its gradients are the same.
    calls = []
    real = ga._chunked_block

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(ga, "_chunked_block", spy)
    whole = run(installed_model(pairs, kernel="sdpa"), pairs)
    got = run(installed_model(pairs, kernel="sdpa", series_chunk=3), pairs)
    assert not calls
    torch.testing.assert_close(got[0], whole[0], rtol=0, atol=0)


def test_series_chunks_come_from_the_settings_or_the_memory_model():
    cpu = torch.device("cpu")
    assert ga.series_chunk(cpu, ga.Settings(series_chunk=5), 100, 27) == 5
    # Off CUDA nothing is chunked unless asked.
    assert ga.series_chunk(cpu, ga.Settings(), 100_000, 27) is None


def test_the_memory_model_chunks_only_a_pass_that_would_not_fit():
    gib = 2**30
    free, total = 7 * gib, 8 * gib
    # A pass that fits runs whole, so it is no slower.
    assert memory.series_chunk(free, total, 2_000, 27) is None
    # A larger block on an 8 GB card: chunks that fit beside the states
    # every layer holds whole.
    chunk = memory.series_chunk(free, total, 9_000, 27)
    assert chunk is not None
    assert 1_000 <= chunk < 9_000
    # On a 48 GB card it fits whole.
    big = 48 * 10**9
    assert memory.series_chunk(big - gib, big, 24_570, 27) is None
