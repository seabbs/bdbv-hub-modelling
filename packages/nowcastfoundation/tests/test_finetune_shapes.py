"""Fixed batch shapes: padding a training batch leaves its loss."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")

from chronos_toy import tiny_model, toy_block  # noqa: E402

from nowcastfoundation import group_attention as ga  # noqa: E402
from nowcastfoundation import series_bias  # noqa: E402
from nowcastfoundation.finetune import shapes  # noqa: E402


def test_buckets_grow_geometrically_to_cover_the_largest_step():
    buckets = shapes.series_buckets(2000)
    assert buckets[-1] >= 2000
    assert list(buckets) == sorted(set(buckets))
    assert all(b % shapes.SERIES_STEP == 0 for b in buckets)
    ratios = np.diff(buckets) / np.array(buckets[:-1])
    assert ratios.max() <= shapes.GROWTH + 0.1


def test_a_step_takes_the_smallest_bucket_that_holds_it():
    buckets = (64, 128, 256)
    assert shapes.bucket(1, buckets) == 64
    assert shapes.bucket(64, buckets) == 64
    assert shapes.bucket(65, buckets) == 128
    assert shapes.bucket(300, buckets) is None


def test_compile_is_on_for_cuda_alone_unless_set():
    assert shapes.resolve_compile("auto", "cuda") is True
    assert shapes.resolve_compile("auto", "cpu") is False
    assert shapes.resolve_compile("auto", "mps") is False
    assert shapes.resolve_compile("off", "cuda") is False
    assert shapes.resolve_compile("on", "cuda") is True


def batch() -> dict:
    a = toy_block(0)["context"]
    b = toy_block(1)["context"].copy()
    b[:, :20] = np.nan
    context = torch.from_numpy(np.concatenate([a, b]))
    n = context.shape[0]
    rows = np.stack([np.repeat(np.arange(6), 3), np.full(n, -1), np.full(n, 2)])
    return {
        "context": context[:, :48],
        "future_target": context[:, 48:64],
        "future_covariates": torch.full((n, 16), float("nan")),
        "group_ids": torch.tensor([0] * (n // 2) + [1] * (n // 2)),
        "num_output_patches": 1,
        "series_rows": rows,
    }


def test_a_padded_batch_holds_the_batch_then_rows_of_its_own():
    raw = batch()
    padded = shapes.pad_batch(raw, 24, 64)
    n = raw["context"].shape[0]
    assert padded["context"].shape == (24, 64)
    torch.testing.assert_close(
        padded["context"][:n, 16:],
        raw["context"],
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    assert torch.isnan(padded["context"][:n, :16]).all()
    assert torch.isnan(padded["context"][n:]).all()
    assert torch.isnan(padded["future_target"][n:]).all()
    assert set(padded["group_ids"][n:].tolist()) == {2}
    assert padded["series_rows"].shape == (3, 24)
    assert padded["loss_scale"] == pytest.approx(24 / n)


def test_a_padded_batch_trains_as_the_batch():
    model = tiny_model()
    ga.install(model)
    series_bias.attach(model)
    with torch.no_grad():
        for p in model.series_bias.parameters():
            p.normal_()
    raw = batch()

    def run(b):
        model.zero_grad()
        inputs = {
            k: v for k, v in b.items() if k not in ("series_rows", "loss_scale")
        }
        with series_bias.assigned(model, b["series_rows"]):
            loss = model(**inputs).loss * b.get("loss_scale", 1.0)
            loss.backward()
        grads = [
            p.grad.clone() for p in model.parameters() if p.grad is not None
        ]
        return loss.detach(), grads

    want, want_grads = run(raw)
    got, got_grads = run(shapes.pad_batch(raw, 24, 64))
    assert torch.isfinite(got)
    assert got == pytest.approx(float(want), rel=1e-6)
    for a, b in zip(got_grads, want_grads, strict=True):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-6)
