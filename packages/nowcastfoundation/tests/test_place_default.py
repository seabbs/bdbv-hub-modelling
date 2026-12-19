"""Place scaling is the default for every foundation model.

A place's count row and its lag rows share one loc and scale; a place of
one row keeps Chronos-3's own scaling.
"""

import json

import pytest

from nowcastfoundation import place_scale
from nowcastfoundation.backends import chronos3 as backend3

torch = pytest.importorskip("torch")
pytest.importorskip("chronos")


def test_zero_shot_scales_by_place():
    assert backend3.weights_of().scale == "place"


def test_an_adapter_scales_as_it_trained(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps({"size": "tiny"}))
    assert backend3.weights_of(tmp_path).scale == "row"
    (tmp_path / "settings.json").write_text(
        json.dumps({"size": "tiny", **place_scale.settings("place")})
    )
    assert backend3.weights_of(tmp_path).scale == "place"


def test_the_trainers_scale_by_place_by_default():
    from nowcastfoundation.finetune import realdata
    from nowcastfoundation.finetune import stream as fs

    sims = fs.build_parser().get_default("scale")
    real = realdata.build_parser().get_default("scale")
    assert sims == real == "place"


def test_rows_of_a_place_share_one_loc_and_scale():
    # Place 0: a count row and two lag rows; place 1: a count row alone.
    rows = torch.tensor([[0, 1, 0, 0], [-1, 0, -1, -1], [0, 0, 1, 1]])
    context = torch.tensor(
        [[1.0, 2.0, 3.0], [5.0, 5.0, 9.0], [0.0, 1.0, 1.0], [2.0, 0.0, 4.0]]
    )
    loc, scale = place_scale.shared_loc_scale(context, None, rows)
    pooled = context[[0, 2, 3]].flatten()
    for r in (0, 2, 3):
        assert loc[r, 0] == pytest.approx(float(pooled.mean()))
        assert scale[r, 0] == pytest.approx(float(pooled.std(unbiased=False)))
    assert place_scale.alone_rows(rows, 4).tolist() == [
        False,
        True,
        False,
        False,
    ]


def test_a_place_of_one_row_keeps_upstream_s_scaling():
    from chronos_toy import tiny_model

    from nowcastfoundation import group_attention, series_bias

    model = tiny_model()
    group_attention.install(model)
    # Three univariate places: every row is its place's only row.
    rows = torch.tensor([[0, 1, 2], [-1, 0, 0], [0, 0, 0]])
    context = torch.rand(3, 64) * 10
    context[2] = 3.0  # a constant row, which upstream scales its own way
    with torch.no_grad():
        want = model(context=context, num_output_patches=1)
        place_scale.install(model)
        with series_bias.assigned(model, rows):
            got = model(context=context, num_output_patches=1)
    torch.testing.assert_close(
        got.quantile_preds, want.quantile_preds, rtol=0, atol=0
    )
