"""The forecast cost diagnostic's count-space loss (HPC test 1)."""

import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).parents[1] / "scripts" / "forecast_cost.py"


def _script():
    spec = importlib.util.spec_from_file_location("forecast_cost", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_quantile_loss_is_never_negative_and_zero_at_the_truth():
    fc = _script()
    rng = np.random.default_rng(1)
    tau = np.array([0.1, 0.5, 0.9])[None, :, None]
    q = np.sort(rng.normal(size=(4, 3, 7)), axis=1)
    y = rng.normal(size=(4, 1, 7)) * 3
    assert (fc.pinball(q, y, tau) >= 0).all()
    assert np.allclose(fc.pinball(y.repeat(3, 1), y, tau), 0)
    # Under the median by 2: twice 0.5 times 2.
    assert fc.pinball(np.array(3.0), np.array(5.0), 0.5) == 2.0
