"""Period totals from Chronos-3's aggregation head (`backends.chronos3`)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")

from chronos3_toy import tiny_model  # noqa: E402

from nowcastfoundation.backends import chronos3 as b3  # noqa: E402
from nowcastfoundation.backends.chronos2 import _predict  # noqa: E402

LEVELS = np.array([0.1, 0.5, 0.9])
HORIZON = 20


def _pipeline():
    return b3._pipeline_class()(model=tiny_model(aggregation=True))


def _groups():
    rng = np.random.default_rng(0)
    return [
        {"target": rng.poisson(lam, (2, 64)).astype(float)}
        for lam in (3.0, 40.0)
    ]


def _windows():
    out = np.zeros((3, HORIZON), dtype=bool)
    out[0, 0:7] = True
    out[1, 7:14] = True
    out[2, 13:20] = True
    return out


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("PRECISION", "fp32")


def test_every_window_s_total_in_one_pass_is_upstream_s_alone():
    pipeline = _pipeline()
    windows = _windows()
    got = b3.window_quantiles(pipeline, _groups(), HORIZON, windows, LEVELS)
    for g, q in zip(_groups(), got, strict=True):
        assert q.shape == (2, len(windows), len(LEVELS))
        for k, window in enumerate(windows):
            want, _ = pipeline.predict_quantiles(
                [b3_input(g)],
                prediction_length=HORIZON,
                quantile_levels=LEVELS.tolist(),
                aggregation="sum",
                aggregation_indices=np.flatnonzero(window).tolist(),
            )
            torch.testing.assert_close(
                q[:, k], want[0][:, 0], rtol=1e-5, atol=1e-4
            )


def test_the_windows_do_not_change_the_per_step_forecast():
    pipeline = _pipeline()
    before = _predict(pipeline, _groups(), HORIZON, LEVELS)
    b3.window_quantiles(pipeline, _groups(), HORIZON, _windows(), LEVELS)
    after = _predict(pipeline, _groups(), HORIZON, LEVELS)
    for a, b in zip(before, after, strict=True):
        assert torch.equal(a, b)


def test_a_window_s_total_is_at_least_its_largest_step():
    pipeline = _pipeline()
    got = b3.window_quantiles(pipeline, _groups(), HORIZON, _windows(), LEVELS)
    steps = _predict(pipeline, _groups(), HORIZON, LEVELS)
    for q, s in zip(got, steps, strict=True):
        # Medians of non-negative counts: a total is no less than a day.
        assert (q[:, 0, 1] + 1e-4 >= s[:, :7, 1].max(-1).values).all()


def b3_input(group):
    from nowcastfoundation.backends.chronos2 import _chronos_input

    return _chronos_input(group)
