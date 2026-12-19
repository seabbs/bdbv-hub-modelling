"""Active zones join the joint block; the others take their province's."""

import dataclasses

import numpy as np
import pytest

pytest.importorskip("jax")

from nowcastfoundation.forecaster import (
    BLOCK_LIMIT_ENV,
    FoundationModel,
    HubTriangle,
    active_places,
    active_views,
    active_zone_rule,
    block_views,
)

PLACES = ("CD", "CD-AA", "CD-BB", "CD-AA-01", "CD-AA-02", "CD-BB-01")
TOPS, ZONES = PLACES[:3], PLACES[3:]


def _owners(views):
    return [p for _, owned in views for p in owned]


def test_active_zones_join_the_top_and_the_rest_come_from_province_views():
    views = active_views(PLACES, {"CD-AA-01"}, None)
    assert views == [
        ((*TOPS, "CD-AA-01"),) * 2,
        (("CD-AA", "CD-AA-01", "CD-AA-02"), ("CD-AA-02",)),
        (("CD-BB", "CD-BB-01"), ("CD-BB-01",)),
    ]


def test_with_every_zone_active_there_is_one_block():
    assert active_views(PLACES, set(ZONES), None) == [(PLACES, PLACES)]


def test_blocks_over_the_limit_are_cut_and_each_place_has_one_owner():
    views = active_views(PLACES, {"CD-AA-01"}, 2)
    assert all(len(v) <= 2 for v, _ in views)
    assert sorted(_owners(views)) == sorted(PLACES)
    # Every zone, active ones too, is in the zones' forecast.
    rest = [v for v, o in views if not set(o) & {*TOPS, "CD-AA-01"}]
    assert {p for v in rest for p in v} >= set(ZONES) - {"CD-AA-01"}


def _tri(older, recent):
    # 70 days; each zone's daily count is `older` from day 14 to day 41
    # and `recent` over the last 28 days (the last 4 weeks).
    final = np.ones((len(PLACES), 70))
    final[3:] = 0.0
    final[3:, 14:42] = np.asarray(older, dtype=float)[:, None]
    final[3:, 42:] = np.asarray(recent, dtype=float)[:, None]
    partial = np.full((len(PLACES), 70, 3), 0.5)
    days = [
        str(np.datetime64("2026-09-01") + np.timedelta64(d, "D"))
        for d in range(70)
    ]
    return HubTriangle(days, final, partial, last=69)


def test_a_zone_is_active_with_enough_cases_and_one_lately():
    # 8 weeks: zone 1 has 28 + 28 * 0.5 = 42 cases with recent ones;
    # zone 2 has 28 cases, none in the last 4 weeks; zone 3 has 14.
    tri = _tri([1.0, 1.0, 0.0], [0.5, 0.0, 0.5])
    assert active_places(PLACES, tri, 20, 8, 4, "daily") == {"CD-AA-01"}
    # With no recent-case rule, zone 2 is active too.
    assert active_places(PLACES, tri, 20, 8, 0, "daily") == {
        "CD-AA-01",
        "CD-AA-02",
    }
    # At least the cases: 14 counts when the threshold is 14.
    assert "CD-BB-01" in active_places(PLACES, tri, 14, 8, 4, "daily")


def test_the_rule_is_read_from_the_finetune_config(tmp_path):
    path = tmp_path / "finetune.toml"
    path.write_text(
        'hash = "x"\nactive_zone_cases = 20\nactive_zone_weeks = 8\n'
        "active_zone_recent_weeks = 4\n"
    )
    assert active_zone_rule(path) == (20, 8, 4)
    path.write_text('hash = "x"\n')
    assert active_zone_rule(path) == (None, 8, 4)


def test_the_most_active_zones_are_kept_when_capped():
    # Zone 1 has 42 cases in 8 weeks, zone 3 has 28 (with a recent one).
    tri = _tri([1.0, 1.0, 1.0], [0.5, 0.0, 0.0])
    tri.final[5, 60] = 1.0
    assert active_places(PLACES, tri, 20, 8, 4, "daily", most=1) == {"CD-AA-01"}
    assert active_places(PLACES, tri, 20, 8, 4, "daily", most=0) == set()


def test_the_model_splits_by_activity_with_or_without_a_limit():
    # A place is a count row and 3 lag series: 4 series.
    model = FoundationModel(
        name="m",
        source="daily",
        layout="ragged",
        active_zone_cases=20,
        active_zone_weeks=8,
        active_zone_recent_weeks=4,
    )
    tri = _tri([1.0, 1.0, 0.0], [0.5, 0.0, 0.5])
    per = 1 + tri.partial.shape[2]
    assert per == 4
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv(BLOCK_LIMIT_ENV, raising=False)
        # No limit: the joint block of the tops and every active zone, and
        # the province blocks, always.
        assert model._views(PLACES, tri) == active_views(
            PLACES, {"CD-AA-01"}, None
        )
        # With no rule and no limit: one block.
        off = dataclasses.replace(model, active_zone_cases=None)
        assert off._views(PLACES, tri) == [(PLACES, PLACES)]
    # A limit with room for the tops and one zone.
    over = dataclasses.replace(model, block_limit=per * 4)
    assert over._views(PLACES, tri) == active_views(PLACES, {"CD-AA-01"}, 4)
    # Room for the tops alone: no active zone joins them.
    tight = dataclasses.replace(model, block_limit=per * 3)
    assert tight._views(PLACES, tri) == active_views(PLACES, set(), 3)
    # With no rule, training's views over the limit.
    off = dataclasses.replace(over, active_zone_cases=None)
    assert off._views(PLACES, tri) == block_views(PLACES, 4)


@pytest.mark.parametrize(
    "name",
    [
        "foundation_zeroshot",
        "foundation_zeroshot_complete",
        "foundation_zeroshot_baselinenowcast",
    ],
)
def test_zero_shot_models_cut_blocks_as_their_fine_tuned_ones(name):
    # Only the weights differ from the fine-tuned model (`_finetuned`), so
    # the zero-shot models take the same active-zone rule.
    from nowcastutils.base import get_model

    model = get_model(name)
    assert (
        model.active_zone_cases,
        model.active_zone_weeks,
        model.active_zone_recent_weeks,
    ) == active_zone_rule()
