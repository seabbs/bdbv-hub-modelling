# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""The truth at $T$: which release gives each target's truth.

A target $t$ is scored against, and trained on, its count as reported
$T$ days after it (the rolling truth): the count in the latest release
on or before $t + T$, or the first on or after it where releases come
at irregular gaps. A target whose $t + T$ is after the last release is
masked, since a later release could still change it.

`truth_release` is that one rule. The fine-tune's training and
validation targets (`nowcastfoundation.finetune.rolling_counts`), the
paper's scoring truth (`paperfigs.truth.rolling_truth`) and the release
backtest's (`nowcasteval.nowcast.rolling_truth`) all take it. A training
or validation target whose $t + T$ is before its block's cut-off is
instead its count at the cut-off (`nowcastfoundation.finetune.at_cutoff`).
"""

from __future__ import annotations

import numpy as np

__all__ = ["truth_release"]


def truth_release(
    as_of: np.ndarray,
    due: np.ndarray,
    last: np.ndarray | None = None,
    first_after: bool = False,
    release_group: np.ndarray | None = None,
    target_group: np.ndarray | None = None,
) -> np.ndarray:
    """Return the release giving each target's truth, -1 where masked.

    Parameters
    ----------
    as_of : numpy.ndarray
        Each release's date (`datetime64[D]` or days), sorted within its
        group. Releases sharing a date keep their order, and
        `first_after` takes the first of them.
    due : numpy.ndarray
        Each target's $t + T$, in the units of `as_of`.
    last : numpy.ndarray, optional
        Each target's last release date: a target due after it is
        masked. By default the last of its group's releases.
    first_after : bool
        Take the first release on or after `due` rather than the latest
        on or before it.
    release_group, target_group : numpy.ndarray, optional
        Integer groups of the releases and the targets, given together:
        a target takes only its own group's releases.

    Returns
    -------
    numpy.ndarray
        For each target, the index into `as_of` of its truth's release,
        or -1 where it has none.

    Raises
    ------
    ValueError
        If only one of the groups is given.
    """
    if (release_group is None) != (target_group is None):
        raise ValueError("release_group and target_group go together")
    on = np.asarray(as_of).astype("datetime64[D]").astype(np.int64)
    at = np.asarray(due).astype("datetime64[D]").astype(np.int64)
    out = np.full(at.shape, -1, dtype=np.int64)
    if not len(on) or not len(at):
        return out
    if release_group is None:
        rg = np.zeros(len(on), dtype=np.int64)
        tg = np.zeros(len(at), dtype=np.int64)
    else:
        rg = np.asarray(release_group, dtype=np.int64)
        tg = np.asarray(target_group, dtype=np.int64)
    # One sorted axis over every group: a group's dates, offset by the
    # group, so a search never crosses into another group.
    lo = min(on.min(), at.min())
    span = max(on.max(), at.max()) - lo + 2
    key = rg * span + (on - lo)
    order = np.lexsort((np.arange(len(on)), key))
    key = key[order]
    want = tg * span + (at - lo)
    if first_after:
        pick = np.searchsorted(key, want, side="left")
        ok = pick < len(key)
    else:
        pick = np.searchsorted(key, want, side="right") - 1
        ok = pick >= 0
    pick = np.clip(pick, 0, len(key) - 1)
    ok &= rg[order][pick] == tg
    if last is None:
        # The last release of each target's group.
        ends = np.searchsorted(key, (tg + 1) * span, side="left") - 1
        ends = np.clip(ends, 0, len(key) - 1)
        ok &= (rg[order][ends] == tg) & (key[ends] >= want)
    else:
        ends = np.asarray(last).astype("datetime64[D]").astype(np.int64)
        ok &= np.broadcast_to(ends, at.shape) >= at
    out[ok] = order[pick[ok]]
    return out
