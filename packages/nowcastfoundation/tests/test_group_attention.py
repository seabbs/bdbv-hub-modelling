"""Group attention from a `GroupMask` against Chronos-2's dense mask."""

import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos")

from chronos_toy import LAG, N_PLACES, tiny_model, toy_block  # noqa: E402

from nowcastfoundation import group_attention as ga  # noqa: E402
from nowcastfoundation import series_bias  # noqa: E402

PER = N_PLACES * (1 + LAG)
"""Rows of one toy block."""


def ragged_inputs() -> dict:
    """Two toy blocks in two groups, one with shorter series.

    The second block's series start later (missing early steps), so its
    early time steps mask every key of its group, as a batch of blocks
    of different lengths has them.
    """
    a = toy_block(0)["context"]
    b = toy_block(1)["context"].copy()
    b[:, :20] = np.nan
    context = torch.from_numpy(np.concatenate([a, b]))[:, :48]
    target = torch.from_numpy(np.concatenate([a, b]))[:, 48:64]
    groups = torch.tensor([0] * PER + [1] * PER)
    return {
        "context": context,
        "group_ids": groups,
        "num_output_patches": 1,
        "future_target": target,
    }


def two_block_rows() -> np.ndarray:
    one = series_bias.block_rows(range(N_PLACES), N_PLACES * LAG, [-1, 0, 0])
    return series_bias.batch_rows([one, one])


def dense_reference(model) -> None:
    """Add the bias to the dense mask whole, as the bias always has.

    Each layer's bias, `[heads, rows, rows]` from `pair_masks`, summed
    in fp32 and cast to the mask's dtype, added to the encoder's dense
    `(time, 1, rows, rows)` mask: the maths `group_attention` computes
    in chunks or inside FlexAttention.
    """
    from chronos.chronos2.layers import GroupSelfAttention

    groups = [m for m in model.modules() if isinstance(m, GroupSelfAttention)]
    for layer, group in enumerate(groups):
        attention = group.self_attention
        forward = attention.forward

        def biased(hidden, mask, *args, _f=forward, _l=layer, **kwargs):
            state = getattr(model, series_bias.STATE)
            rows = state["rows"]
            if rows is None:
                return _f(hidden, mask, *args, **kwargs)
            place, parent, role = rows.to(mask.device)
            module = getattr(model, series_bias.BIAS_MODULE)
            masks = series_bias.pair_masks(place, parent, role, module.pairs)
            weights = module(_l)
            bias = 0
            for i, name in enumerate(module.pairs):
                bias = bias + weights[i][:, None, None] * masks[name]
            return _f(hidden, mask + bias[None].to(mask.dtype), *args, **kwargs)

        attention.forward = biased


def with_bias(model, pairs, seed: int = 0):
    """Attach the bias with random values, as a trained one has."""
    series_bias.attach(model, pairs)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in getattr(model, series_bias.BIAS_MODULE).parameters():
            p.copy_(torch.randn(p.shape, generator=gen))
    return model


def reference_model(pairs=None, d_kv=8):
    """Chronos-2 with its dense mask, and the bias added to it whole."""
    model = tiny_model(d_kv=d_kv)
    if pairs is None:
        return model
    # The bias module and its state, without the `GroupMask` path.
    module = series_bias._bias_module(2, 4, pairs)
    setattr(model, series_bias.BIAS_MODULE, module)
    setattr(model, series_bias.STATE, {"rows": None, "checkpoint": True})
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=gen))
    dense_reference(model)
    return model


def installed_model(pairs=None, d_kv=8, **settings):
    model = tiny_model(d_kv=d_kv)
    if pairs is None:
        ga.install(model, ga.Settings(**settings))
        return model
    ga.install(model, ga.Settings(**settings))
    return with_bias(model, pairs)


def run(model, pairs, train: bool = True):
    """Return the loss, the quantiles and every gradient of one step."""
    model.train(train)
    model.zero_grad()
    inputs = ragged_inputs()
    rows = two_block_rows() if pairs is not None else None
    with series_bias.assigned(model, rows):
        out = model(**inputs)
        out.loss.backward()
    grads = {
        n: p.grad.clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }
    return out.loss.detach(), out.quantile_preds.detach(), grads


def assert_same(a, b, rtol=1e-5, atol=1e-6):
    loss_a, preds_a, grads_a = a
    loss_b, preds_b, grads_b = b
    torch.testing.assert_close(loss_a, loss_b, rtol=rtol, atol=atol)
    torch.testing.assert_close(preds_a, preds_b, rtol=rtol, atol=atol)
    assert grads_a.keys() == grads_b.keys()
    for n in grads_a:
        torch.testing.assert_close(
            grads_a[n], grads_b[n], rtol=rtol, atol=atol, msg=n
        )


BIASES = [None, *[(p,) for p in series_bias.PAIRS], series_bias.PAIRS]
"""No bias, each kind of pair alone, and every kind."""


@pytest.mark.parametrize("pairs", BIASES)
def test_one_chunk_is_the_dense_mask_bit_for_bit(pairs):
    assert_same(
        run(installed_model(pairs, kernel="sdpa"), pairs),
        run(reference_model(pairs), pairs),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("pairs", BIASES)
@pytest.mark.parametrize("chunk", [1, 7, 4 * 12 * 5])
def test_chunks_of_steps_and_series_match_the_dense_mask(pairs, chunk):
    # A chunk of one element is one step and one query series a call.
    assert_same(
        run(installed_model(pairs, kernel="sdpa", chunk=chunk), pairs),
        run(reference_model(pairs), pairs),
    )


def forecast(model, pairs, device="cpu"):
    """Return the quantiles of a forward pass without gradients."""
    model.to(device).eval()
    inputs = {
        k: v.to(device) if torch.is_tensor(v) else v
        for k, v in ragged_inputs().items()
    }
    rows = two_block_rows() if pairs is not None else None
    with torch.no_grad(), series_bias.assigned(model, rows):
        return model(**inputs).quantile_preds.cpu()


@pytest.mark.parametrize("pairs", BIASES)
@pytest.mark.parametrize("chunk", [None, 1, 7, 4 * 18 * 5])
def test_sdpa_forecasts_as_the_dense_mask(pairs, chunk):
    # Without gradients each query chunk's bias serves all its steps.
    got = forecast(installed_model(pairs, kernel="sdpa", chunk=chunk), pairs)
    want = forecast(reference_model(pairs), pairs)
    if chunk is None:
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    else:
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("pairs", BIASES)
def test_flex_attention_forecasts_as_the_dense_mask(pairs):
    pytest.importorskip("torch.nn.attention.flex_attention")
    torch.testing.assert_close(
        forecast(installed_model(pairs, kernel="flex"), pairs),
        forecast(reference_model(pairs), pairs),
        rtol=1e-4,
        atol=1e-5,
    )


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")


@CUDA
@pytest.mark.parametrize("pairs", BIASES)
def test_on_cuda_flex_attention_forecasts_as_the_dense_mask(pairs):
    pytest.importorskip("torch.nn.attention.flex_attention")
    if not ga.flex_available(torch.device("cuda")):
        pytest.skip("no FlexAttention on this device")
    torch.testing.assert_close(
        forecast(installed_model(pairs, d_kv=16, kernel="flex"), pairs, "cuda"),
        forecast(reference_model(pairs, d_kv=16), pairs, "cuda"),
        rtol=1e-4,
        atol=1e-4,
    )


@CUDA
@pytest.mark.parametrize("pairs", BIASES)
def test_on_cuda_sdpa_chunks_train_as_the_dense_mask(pairs):
    def step(model):
        model.to("cuda").train()
        inputs = {
            k: v.to("cuda") if torch.is_tensor(v) else v
            for k, v in ragged_inputs().items()
        }
        rows = two_block_rows() if pairs is not None else None
        with series_bias.assigned(model, rows):
            out = model(**inputs)
            out.loss.backward()
        grads = {
            n: p.grad.cpu()
            for n, p in model.named_parameters()
            if p.grad is not None
        }
        return out.loss.detach().cpu(), out.quantile_preds.detach().cpu(), grads

    assert_same(
        step(installed_model(pairs, kernel="sdpa", chunk=7)),
        step(reference_model(pairs)),
        rtol=1e-4,
        atol=1e-5,
    )


@pytest.mark.parametrize("pairs", [None, series_bias.PAIRS])
def test_held_chunks_give_the_same_gradients(pairs):
    model = installed_model(pairs, kernel="sdpa", chunk=7)
    model.train()
    inputs = ragged_inputs()
    rows = two_block_rows() if pairs is not None else None
    with series_bias.assigned(model, rows, checkpoint=False):
        out = model(**inputs)
        out.loss.backward()
    held = {n: p.grad.clone() for n, p in model.named_parameters()}
    assert_same(
        (out.loss.detach(), out.quantile_preds.detach(), held),
        run(reference_model(pairs), pairs),
    )


def test_recomputing_group_attention_above_a_threshold(monkeypatch):
    import torch.utils.checkpoint as tc

    calls = []
    real = tc.checkpoint

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(tc, "checkpoint", spy)
    pairs = series_bias.PAIRS
    plain = run(installed_model(pairs, kernel="sdpa"), pairs)
    before = len(calls)
    model = installed_model(pairs, kernel="sdpa", recompute_above=2 * PER - 1)
    assert_same(run(model, pairs), plain, rtol=0, atol=0)
    # Each of the two layers' group attention too, beside its chunk.
    assert len(calls) - before > 2
    calls.clear()
    run(installed_model(pairs, kernel="sdpa", recompute_above=2 * PER), pairs)
    assert len(calls) == 2


def test_a_recomputed_block_does_not_recompute_its_attention_again(
    monkeypatch,
):
    from chronos.chronos2.model import Chronos2EncoderBlock

    from nowcastfoundation.finetune import stream as fs

    # Restored after the test, as the trainer's checkpointing patches it.
    monkeypatch.setattr(
        Chronos2EncoderBlock, "forward", Chronos2EncoderBlock.forward
    )
    fs.checkpoint_large_batches(0)
    groups = []
    real = ga._ORIGINAL["group"]

    def spy(self, hidden, attention_mask, *args, **kwargs):
        groups.append(1)
        return real(self, hidden, attention_mask, *args, **kwargs)

    monkeypatch.setitem(ga._ORIGINAL, "group", spy)
    pairs = series_bias.PAIRS
    plain = run(installed_model(pairs, kernel="sdpa"), pairs)
    whole = len(groups)
    groups.clear()
    both = run(installed_model(pairs, kernel="sdpa", recompute_above=0), pairs)
    # As often as with the blocks alone recomputed: not a third time.
    assert len(groups) == whole
    assert_same(both, plain, rtol=0, atol=0)


def test_the_dense_mask_is_never_built(monkeypatch):
    from chronos.chronos2.model import Chronos2Encoder

    model = installed_model(series_bias.PAIRS, kernel="sdpa")
    built = []
    real = torch.einsum

    def spy(*args, **kwargs):
        built.append(args[0])
        return real(*args, **kwargs)

    # Chronos-2's dense mask, laid out as each chronos-forecasting
    # version builds it.
    dense = {"qb, bt -> qbt", "qb, bt -> tqb"}
    monkeypatch.setattr(torch, "einsum", spy)
    run(model, series_bias.PAIRS, train=False)
    assert not dense & set(built)
    # A model without it still builds Chronos-2's own.
    assert Chronos2Encoder._construct_and_invert_group_time_mask
    run(tiny_model(), None, train=False)
    assert dense & set(built)


def test_a_deep_copy_runs_on_its_own_bias():
    model = installed_model(series_bias.PAIRS, kernel="sdpa")
    twin = copy.deepcopy(model)
    with torch.no_grad():
        getattr(twin, series_bias.BIAS_MODULE).delays.add_(5.0)
    a = run(model, series_bias.PAIRS, train=False)[1]
    b = run(twin, series_bias.PAIRS, train=False)[1]
    assert not torch.equal(a, b)
    assert_same(
        run(model, series_bias.PAIRS),
        run(
            installed_model(series_bias.PAIRS, kernel="sdpa"), series_bias.PAIRS
        ),
        rtol=0,
        atol=0,
    )


def test_the_kernel_follows_the_device_and_dropout():
    cpu = torch.device("cpu")
    assert ga.kernel_for(ga.Settings(), cpu, dropout=False) == "sdpa"
    assert ga.kernel_for(ga.Settings("sdpa"), cpu, dropout=False) == "sdpa"
    assert ga.kernel_for(ga.Settings("flex"), cpu, dropout=False) == "flex"
    # Gradients take sdpa unless flex is asked for.
    assert ga.kernel_for(ga.Settings(), cpu, False, grad=True) == "sdpa"
    assert ga.kernel_for(ga.Settings("flex"), cpu, False, grad=True) == "flex"
    with pytest.raises(ValueError, match="dropout"):
        ga.kernel_for(ga.Settings("flex"), cpu, dropout=True)
    assert not ga.flex_available(cpu)
    with pytest.raises(ValueError, match="not one of"):
        ga.Settings("dense")


def test_chunks_are_sized_from_the_settings_or_the_device():
    cpu = torch.device("cpu")
    assert ga.chunk_elements(cpu, ga.Settings(chunk=99)) == 99
    assert ga.chunk_elements(cpu, ga.Settings()) == ga.CPU_ELEMENTS


def test_settings_come_from_the_environment(monkeypatch):
    monkeypatch.setenv(ga.KERNEL_ENV, "sdpa")
    monkeypatch.setenv(ga.CHUNK_ENV, "1000")
    monkeypatch.setenv(ga.MARGIN_ENV, "0.2")
    assert ga.Settings.from_env() == ga.Settings("sdpa", 1000, 0.2)
    assert ga.Settings.from_env(kernel="flex", chunk=None).kernel == "flex"


def test_the_chunk_mask_is_the_dense_mask_plus_bias():
    model = with_bias(tiny_model(), series_bias.PAIRS)
    ga.install(model, ga.Settings("sdpa"))
    rows = torch.as_tensor(two_block_rows())
    getattr(model, series_bias.STATE)["rows"] = rows
    valid = torch.rand(3, 2 * PER) > 0.3
    mask = ga.GroupMask(
        groups=torch.tensor([0] * PER + [1] * PER),
        valid=valid,
        dtype=torch.float32,
        owner=model,
        settings=ga.Settings("sdpa"),
        elements=1,
    )
    bias = ga._owner_rows(mask, 1, 2 * PER)
    whole = ga.chunk_mask(mask, slice(None), slice(None), bias)
    group = (mask.groups[:, None] == mask.groups[None, :]).float()
    dense = torch.einsum("qb, bt -> qbt", group, valid.T.float())
    dense = (1.0 - dense.permute(2, 0, 1)[:, None]) * torch.finfo().min
    place, parent, role = rows
    masks = series_bias.pair_masks(place, parent, role)
    weights = getattr(model, series_bias.BIAS_MODULE)(1)
    extra = 0
    for i, name in enumerate(series_bias.PAIRS):
        extra = extra + weights[i][:, None, None] * masks[name]
    torch.testing.assert_close(whole, dense + extra[None], rtol=0, atol=0)
    part = ga.chunk_mask(mask, slice(1, 2), slice(4, 9), bias)
    torch.testing.assert_close(part, whole[1:2, :, 4:9], rtol=0, atol=0)


def test_flex_blocks_cover_every_pair_in_a_group():
    pytest.importorskip("torch.nn.attention.flex_attention")
    groups = torch.tensor([0] * 300 + [1] * 5 + [2] * 400)
    block = ga._block_mask(groups)
    dense = block.to_dense()[0, 0].bool()
    want = groups[:, None] == groups[None, :]
    n = -(-len(groups) // ga.FLEX_BLOCK)
    pad = torch.zeros(n * ga.FLEX_BLOCK, n * ga.FLEX_BLOCK, dtype=torch.bool)
    pad[: len(groups), : len(groups)] = want
    hit = pad.reshape(n, ga.FLEX_BLOCK, n, ga.FLEX_BLOCK).any(3).any(1)
    assert torch.equal(dense, hit)
    assert ga._block_mask(torch.zeros(10, dtype=torch.long)) is None


def test_step_runs_are_the_steps_that_observe_the_same_series():
    valid = torch.tensor(
        [[0, 1], [0, 1], [1, 1], [1, 1], [1, 1], [0, 1]], dtype=torch.bool
    )
    assert ga.step_runs(valid) == [(0, 2), (2, 5), (5, 6)]
    assert ga.step_runs(valid[:1]) == [(0, 1)]


def group_calls(monkeypatch) -> list:
    """Record the query shape of each group attention SDPA call."""
    calls = []
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def counted(query, *args, **kwargs):
        if query.shape[2] == 2 * PER:
            calls.append(tuple(query.shape))
        return sdpa(query, *args, **kwargs)

    monkeypatch.setattr(
        torch.nn.functional, "scaled_dot_product_attention", counted
    )
    return calls


@pytest.mark.parametrize("pairs", [None, series_bias.PAIRS])
def test_a_forecast_runs_one_call_for_steps_that_observe_the_same_series(
    monkeypatch, pairs
):
    # The second toy block's first patch is unobserved, every later step
    # observes every series: two runs of steps, each one call a layer.
    calls = group_calls(monkeypatch)
    forecast(installed_model(pairs, kernel="sdpa"), pairs)
    runs = [c[0] for c in calls]
    assert runs == [1, 4] * 2


@pytest.mark.parametrize("pairs", BIASES)
@pytest.mark.parametrize("chunk", [None, 1, 7, 4 * 18 * 5])
def test_shared_step_masks_forecast_as_one_step_a_call_bit_for_bit(
    monkeypatch, pairs, chunk
):
    # Each step's attention is its own in the kernel, so a mask shared
    # over steps gives what one call a step gives, to the bit.
    model = installed_model(pairs, kernel="sdpa", chunk=chunk)
    shared = forecast(copy.deepcopy(model), pairs)
    monkeypatch.setattr(
        ga, "step_runs", lambda valid: [(t, t + 1) for t in range(len(valid))]
    )
    torch.testing.assert_close(forecast(model, pairs), shared, rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32]
)
def test_a_kernel_mask_is_the_cast_mask_and_gives_its_gradients(dtype):
    # Built at the kernel's precision in an aligned buffer, the mask holds
    # what autocast's cast of the full-precision mask holds, and passes
    # back the gradients that cast and `torch.where` pass back.
    g = torch.Generator().manual_seed(0)
    steps, heads, rows, keys = 3, 4, 5, 13
    allowed = torch.rand(steps, 1, rows, keys, generator=g) < 0.6
    weight = torch.randn(heads, 1, 1, generator=g)
    pair = torch.rand(rows, keys, generator=g) < 0.3

    def build(kernel):
        w = weight.clone().requires_grad_()
        on = w * pair
        off = torch.finfo(torch.float32).min + on
        if kernel:
            out = ga.kernel_mask(allowed, on, off, dtype)
        else:
            out = torch.where(allowed, on, off).to(dtype)
        grad = torch.randn(
            out.shape, generator=torch.Generator().manual_seed(1)
        )
        out.backward(grad.to(dtype))
        return out.detach(), w.grad

    want, want_grad = build(False)
    got, got_grad = build(True)
    assert got.dtype == dtype
    assert got.shape == want.shape
    assert got.stride(-2) % ga.MASK_ALIGN == 0
    assert torch.equal(got, want)
    assert torch.equal(got_grad, want_grad)


def test_a_kernel_mask_without_the_bias_is_the_cast_mask():
    allowed = torch.rand(2, 1, 3, 7) < 0.5
    on = torch.zeros(())
    off = torch.full((), torch.finfo(torch.float32).min)
    got = ga.kernel_mask(allowed, on, off, torch.float16)
    want = torch.where(allowed, on, off).to(torch.float16)
    assert torch.equal(got, want)
    assert got.stride(-2) % ga.MASK_ALIGN == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_on_cuda_the_kernel_mask_trains_as_the_cast_mask():
    torch.manual_seed(0)
    dev = "cuda"
    steps, heads, rows, d = 3, 4, 37, 16
    q, k, v = (torch.randn(steps, heads, rows, d, device=dev) for _ in range(3))
    allowed = torch.rand(steps, 1, rows, rows, device=dev) < 0.7
    pair = torch.rand(rows, rows, device=dev) < 0.3
    weight = torch.randn(heads, 1, 1, device=dev)

    def run(kernel):
        w = weight.clone().requires_grad_()
        on = w * pair
        off = torch.finfo(torch.float32).min + on
        with torch.autocast("cuda", dtype=torch.float16):
            mask = (
                ga.kernel_mask(allowed, on, off, torch.float16)
                if kernel
                else torch.where(allowed, on, off)
            )
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, scale=1.0
            )
        out.float().sum().backward()
        return out.detach(), w.grad

    want, want_grad = run(False)
    got, got_grad = run(True)
    assert torch.equal(got, want)
    assert torch.equal(got_grad, want_grad)
