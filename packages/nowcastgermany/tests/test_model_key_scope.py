"""A German model's key covers only the code it reaches."""

from nowcastgermany import checkpoint
from nowcastutils import stages


def test_the_trainer_is_not_in_a_forecast_model_s_key():
    found = stages.stage_parts("german-model", variant="foundation_zeroshot")
    assert any(f.startswith("nowcastfoundation.forecaster:") for f in found)
    assert not any(
        f.startswith("nowcastfoundation.finetune.stream") for f in found
    )
    assert "file:packages/nowcastgermany/config/germany.toml" in found
    assert checkpoint.model_key("foundation_zeroshot") == stages.stage_value(
        "german-model", variant="foundation_zeroshot"
    )
