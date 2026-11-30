"""The truth at $T$: which release gives each target's truth."""

import numpy as np
import pytest

from nowcastutils.truth import truth_release


def _days(*iso: str) -> np.ndarray:
    return np.array(iso, dtype="datetime64[D]")


def test_the_truth_is_the_latest_release_on_or_before_t_plus_t() -> None:
    as_of = _days("2026-10-05", "2026-10-12", "2026-10-19")
    due = _days("2026-10-05", "2026-10-11", "2026-10-19")
    assert truth_release(as_of, due).tolist() == [0, 0, 2]


def test_first_after_takes_the_first_release_on_or_after() -> None:
    as_of = _days("2026-10-05", "2026-10-12", "2026-10-19")
    due = _days("2026-10-05", "2026-10-11", "2026-10-13")
    got = truth_release(as_of, due, first_after=True)
    assert got.tolist() == [0, 1, 2]


def test_a_target_due_after_the_last_release_is_masked() -> None:
    as_of = _days("2026-10-05", "2026-10-12")
    due = _days("2026-10-12", "2026-10-13")
    assert truth_release(as_of, due).tolist() == [1, -1]
    assert truth_release(as_of, due, first_after=True).tolist() == [1, -1]


def test_a_later_last_release_unmasks_a_target() -> None:
    # A place whose releases have no row past 10-12 while others go on.
    as_of = _days("2026-10-05", "2026-10-12")
    due = _days("2026-10-13", "2026-10-13")
    last = _days("2026-10-12", "2026-10-20")
    assert truth_release(as_of, due, last=last).tolist() == [-1, 1]


def test_a_target_due_before_every_release_is_masked() -> None:
    as_of = _days("2026-10-05")
    assert truth_release(as_of, _days("2026-10-01")).tolist() == [-1]


def test_groups_pick_only_their_own_releases() -> None:
    as_of = _days("2026-10-05", "2026-10-12", "2026-10-08")
    groups = np.array([0, 0, 1])
    due = _days("2026-10-10", "2026-10-10", "2026-10-06")
    got = truth_release(
        as_of, due, release_group=groups, target_group=np.array([0, 1, 1])
    )
    # Group 1's only release is 10-08: on or before 10-10, after 10-06.
    assert got.tolist() == [0, 2, -1]
    got = truth_release(
        as_of,
        due,
        first_after=True,
        release_group=groups,
        target_group=np.array([0, 1, 1]),
    )
    assert got.tolist() == [1, -1, 2]


def test_no_releases_masks_every_target() -> None:
    got = truth_release(_days(), _days("2026-10-05"))
    assert got.tolist() == [-1]


def test_groups_come_in_pairs() -> None:
    with pytest.raises(ValueError, match="together"):
        truth_release(
            _days("2026-10-05"),
            _days("2026-10-05"),
            release_group=np.array([0]),
        )
