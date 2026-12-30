"""The delay layer in a model: trained, saved, loaded and forecast with."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")
pytest.importorskip("peft")

import chronos_toy  # noqa: E402
from chronos_toy import tiny_model, toy_block  # noqa: E402
from peft import get_peft_model  # noqa: E402

from nowcastfoundation import (  # noqa: E402
    checkpoints,
    delay_layer,
    forecaster,
    place_scale,
    series_bias,
)
from nowcastfoundation.backends import runtime, served  # noqa: E402
from nowcastfoundation.finetune import adapter  # noqa: E402
from nowcastfoundation.finetune import stream as fs  # noqa: E402


@pytest.fixture(autouse=True)
def short_context(monkeypatch):
    monkeypatch.setattr(fs.ft, "CONTEXT", 48)


def block(seed: int = 0) -> dict:
    return {**toy_block(seed), "levels": ["national", "leaf", "leaf"]}


def model_with(delay: bool, scale_first: bool = False):
    model = tiny_model()
    if scale_first:
        place_scale.apply(model, "place")
    fs.attach_attention(model, True, delay=delay)
    if not scale_first:
        place_scale.apply(model, "place")
    return model


def trained(model):
    with torch.no_grad():
        for name, p in model.named_parameters():
            if f"{delay_layer.MODULE}." in name:
                p.add_(0.05 * torch.randn_like(p))
    return model


def test_a_new_layer_leaves_the_loss_bit_for_bit():
    with_layer = fs.validation_loss(model_with(True), [block()], 100)
    assert with_layer == fs.validation_loss(model_with(False), [block()], 100)


@pytest.mark.parametrize("scale_first", [True, False])
def test_a_trained_layer_changes_the_loss_whatever_is_attached_first(
    scale_first,
):
    torch.manual_seed(1)
    got = fs.validation_loss(
        trained(model_with(True, scale_first)), [block()], 100
    )
    plain = fs.validation_loss(model_with(False), [block()], 100)
    assert np.isfinite(got)
    assert got != plain


def test_a_model_with_the_layer_refuses_rows_without_delays():
    from chronos.chronos2.dataset import DatasetMode

    model = model_with(True)
    batch = fs.ByLength([block()], 100, DatasetMode.VALIDATION, bias=True)
    batch = batch._build_batch([0])
    batch.pop("series_days")
    with pytest.raises(ValueError, match="delay"):
        fs.forward(model, batch, adapter.accepted_inputs())


@pytest.mark.parametrize(("source", "step"), [("daily", 1), ("weekly", 7)])
def test_training_and_forecasts_give_a_lag_one_delay(source, step):
    n_lags, start, steps = 12, 30, 40
    partial = np.full((2, steps, n_lags), np.nan)
    for d in range(n_lags):
        partial[:, : start + 1 - d, d] = 1.0
    tri = type("T", (), {"final": np.ones((2, steps)), "partial": partial})
    group = forecaster.layout_block(tri, "ragged", ["CD", "CD-KN"], start)
    group["step_days"] = step
    days = runtime._group_days(group)
    names = sorted(group["past_covariates"])
    want = [int(n.rsplit("_", 1)[1]) * step for n in names]
    assert np.isnan(days[:2]).all()
    assert days[2:].tolist() == want
    cut = {
        "context": np.concatenate(
            [np.ones((2, steps)), partial.transpose(0, 2, 1).reshape(24, -1)]
        ),
        "n_targets": 2,
        "source": source,
    }
    assert (
        fs.block_days([cut])[2:].tolist()
        == [d * step for d in range(n_lags)] * 2
    )


def test_a_reporting_triangle_is_forecast_with_the_layer(monkeypatch):
    pd = pytest.importorskip("pandas")
    pipeline = chronos_toy.served_pipeline_with_delays(None)
    monkeypatch.setattr(checkpoints, "_pipeline", lambda _: pipeline)
    counts = np.arange(1.0, 121.0).reshape(40, 3)
    t, d = np.indices(counts.shape)
    counts[t + d > 39] = np.nan
    weeks = pd.date_range("2026-01-03", periods=40, freq="7D")
    out = checkpoints.forecast_triangle(
        pd.DataFrame(counts, index=weeks), horizon=2, model=None
    )
    assert np.isfinite(out["value"]).all()
    # Rows with no dates have no known days per step.
    with pytest.raises(ValueError, match="delay"):
        checkpoints.forecast_triangle(
            pd.DataFrame(counts), horizon=2, model=None
        )


def test_quantiles_kept_for_days_and_weeks_are_apart():
    (group, *_) = chronos_toy.served_groups()
    day, week = (
        forecaster.group_key({**group, "step_days": k}, 16) for k in (1, 7)
    )
    assert day != week
    assert day == forecaster.group_key(group, 16)


def test_a_forecast_group_without_its_step_has_no_delays():
    group = {"target": np.ones((1, 4)), "past_covariates": {}, "places": ["a"]}
    assert runtime._group_days(group) is None


def test_the_layer_trains_at_its_own_rate_beside_the_adapter():
    model = get_peft_model(
        model_with(True), adapter.lora_config(True, delay=True)
    )
    groups = fs.param_groups(model, 1e-5, 1e-3, 1e-4)
    assert [(g["name"], g["lr"]) for g in groups] == [
        ("lora", 1e-5),
        ("bias", 1e-3),
        ("delay", 1e-4),
    ]
    names = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
    ours = {names[id(p)].rsplit(".", 1)[-1] for p in groups[2]["params"]}
    assert ours == {"label"}
    assert sum(len(g["params"]) for g in groups) == len(names)


def test_a_saved_layer_loads_and_forecasts_as_it_trained(tmp_path):
    torch.manual_seed(2)
    model = get_peft_model(
        model_with(True), adapter.lora_config(True, delay=True)
    )
    trained(model)
    want = fs.validation_loss(model, [block()], 100)
    model.save_pretrained(tmp_path)
    fresh = tiny_model()
    loaded = series_bias.load_adapter(fresh, tmp_path)
    place_scale.apply(loaded, "place")
    assert delay_layer.installed(loaded)
    assert fs.validation_loss(loaded, [block()], 100) == pytest.approx(
        want, rel=1e-6
    )
    started = get_peft_model(
        model_with(True), adapter.lora_config(True, delay=True)
    )
    fs.start_from(started, tmp_path)
    assert fs.validation_loss(started, [block()], 100) == want


def test_a_run_never_starts_from_an_adapter_of_the_other_kind(tmp_path):
    for have in (True, False):
        model = get_peft_model(
            model_with(have), adapter.lora_config(True, delay=have)
        )
        model.save_pretrained(tmp_path / str(have))
        other = get_peft_model(
            model_with(not have), adapter.lora_config(True, delay=not have)
        )
        with pytest.raises(ValueError, match="delay layer"):
            fs.start_from(other, tmp_path / str(have))


def test_the_settings_name_the_layer_only_when_it_trains():
    assert delay_layer.settings(None) == {}
    assert delay_layer.settings(1e-4)["delay_layer"]["learning_rate"] == 1e-4
    update = adapter.Update()
    for delay in (False, True):
        saved = adapter.lora_settings(True, update, delay=delay)
        assert (delay_layer.MODULE in saved["modules_to_save"]) == delay


def test_the_layer_trains_only_with_the_series_bias():
    with pytest.raises(ValueError, match="series bias"):
        fs.attach_attention(tiny_model(), False, delay=True)


def test_a_half_precision_model_forecasts_with_the_layer():
    # Forecasts on a GPU run at half precision, without autocast.
    torch.manual_seed(3)
    want = fs.validation_loss(trained(model_with(True)), [block()], 100)
    torch.manual_seed(3)
    half = trained(model_with(True)).to(torch.bfloat16)
    got = fs.validation_loss(half, [block()], 100)
    assert got == pytest.approx(want, rel=0.05)


def test_the_layer_trains_under_half_precision_autocast():
    from chronos.chronos2.dataset import DatasetMode

    model = trained(model_with(True))
    batch = fs.ByLength([block()], 100, DatasetMode.VALIDATION, bias=True)
    batch = batch._build_batch([0])
    with torch.autocast("cpu", torch.bfloat16):
        loss = fs.forward(model, batch, adapter.accepted_inputs()).loss
    loss.backward()
    grad = getattr(place_scale._model(model), delay_layer.MODULE).label.grad
    assert grad.dtype == torch.float32
    assert torch.isfinite(grad).all()
    assert grad.any()


def test_a_model_server_forecasts_with_the_layer(monkeypatch):
    # A worker's groups reach the server with their days per step.
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.delenv(served.SERVER_ENV, raising=False)
    groups = [
        {**g, "step_days": 1}
        for g in chronos_toy.served_groups()
        if "past_covariates" in g
    ]
    levels = np.array([0.1, 0.5, 0.9])
    with served.serve(chronos_toy.served_pipeline_with_delays):
        pipeline = served.Pipeline(None, served.client())
        got = pipeline.predict(groups, 16, levels)
        bare = {k: v for k, v in groups[0].items() if k != "step_days"}
        with pytest.raises(ValueError, match="delay"):
            pipeline.predict([bare], 16, levels)
    local = chronos_toy.served_pipeline_with_delays(None)
    want = runtime._predict(local, groups, 16, levels)
    plain = runtime._predict(
        chronos_toy.served_pipeline(None), groups, 16, levels
    )
    for g, w, p in zip(got, want, plain, strict=True):
        assert torch.equal(torch.as_tensor(g), torch.as_tensor(w))
        assert not torch.equal(torch.as_tensor(g), torch.as_tensor(p))
