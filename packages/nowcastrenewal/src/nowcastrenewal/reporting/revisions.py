# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""Revisions of a reporting triangle's counts.

Each reported count $y$ of stratum $g$, reference day $t$ and report day
$r$ may be revised:

- cases reported in error, Poisson($o_{g,t} y$), are in the releases
  from $r$ and removed $k_g$ days later;
- cases filed under a nearby reference day, Binomial($y$, $m_g$), moved
  $\pm(1 + \text{Poisson}(1))$ days (never after $r$, never before the
  first day), are moved back $k_g$ days later.

A correction is released on the first report day at least $k_g$ days
later (`report_days`), so it keeps the system's report days. In a system
that corrects in cleans (`cleans`), a correction waits for the next one
instead, so one release corrects many past days at once; after the last
clean each correction again comes $k_g$ days later. A correction with no
report day left falls on the last day, so the counts as of the last day
are the unrevised ones. Corrections are not bound by the delay window:
one may land past the longest delay, $D$, and is mostly negative, as real
corrections often are.

The error rate is over-reporting that is withdrawn (`withdrawal_rates`):
a share $w_g$ of the first reports of stratum $g$ in error over a segment
of its reference days, so $o_{g,t} = w_g / (1 - w_g)$ there and 0
elsewhere. The segment starts at a drawn share of the way through and
lasts a drawn number of days, so it is tied to no weekday; a segment
longer than the series runs to its end. The reports made on day $r$ are
in error, or moved, `level[g, r]` times as often (`quality`).

One-off corrections (`OneOffs`) are single releases: on one day a place
withdraws cases in error it reported over the weeks before, then goes on
as usual. The errors are Poisson at a rate that makes the withdrawal a
drawn share of a week's reports.

Over-reporting bursts (`OverReportingBursts`) are short and large: for a
few reference days in one stratum, the first report is $m$ times the
day's final count, the excess, Poisson($m Y_{g,t} - y_{g,t,d^*}$) with
$Y$ the final count and $d^*$ the first delay with a report, withdrawn on
the first report day at least $k$ days later (or the last day). Bursts
add to the counts before the revisions (`revise`'s `bursts`).

The revised counts are increments by
reference day and report day, `(G, T, T)`: they leave the delay window,
so they are not a `(G, T, D)` triangle.

The draws are numpyro sites, `"{name}::errors"`, `"{name}::moved"`,
`"{name}::later"` (direction, 0 earlier, 1 later), `"{name}::extra"` and,
with one-off corrections, `"{name}::one_offs"`.
PyRenew has no revision process, so this is our own `RandomVariable`.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax import Array
from jax.typing import ArrayLike
from pyrenew.metaclass import RandomVariable

__all__ = [
    "OneOffs",
    "OverReportingBursts",
    "Revisions",
    "one_offs",
    "revise",
    "withdrawal_rates",
]

MOST_MOVED = 0.9
"""The largest share of a day's reports filed under a nearby day."""


def withdrawal_rates(frame: Any, share: Any, at: Any, span: Any) -> np.ndarray:
    """Return the error rate by stratum and reference day, `(G, T)`.

    The rate is $w_g / (1 - w_g)$ on stratum $g$'s segment and 0
    elsewhere, with $w_g$ capped at 0.99 so the rate stays finite. The
    segment is `round(span_g * observed)` days, starting `at_g` of the
    way into the observed days it leaves free.

    Parameters
    ----------
    frame : object
        The triangle's frame (`effects.ReferenceFrame`).
    share, at, span : array_like
        By stratum (or one for all): $w_g$, `at_g` and `span_g`.

    Returns
    -------
    numpy.ndarray
        `(G, T)`.
    """
    G, T = len(frame.place), len(frame.dates)
    obs = int(frame.observed)

    def by_stratum(x: Any) -> np.ndarray:
        return np.broadcast_to(np.atleast_1d(np.asarray(x, float)), (G,))

    w, a = by_stratum(share), by_stratum(at)
    n = np.round(np.clip(by_stratum(span), 0.0, 1.0) * obs)
    start = np.round(np.clip(a, 0.0, 1.0) * (obs - n))
    day = np.arange(T)[None, :]
    on = (day >= start[:, None]) & (day < (start + n)[:, None])
    w = np.clip(w, 0.0, 0.99)
    rate = w / (1 - w)
    return np.where(on, rate[:, None], 0.0)


class OneOffs(NamedTuple):
    """One-off corrections by stratum and day a report was made, `(G, T)`."""

    rate: np.ndarray
    """The errors per report made that day; 0 outside a one-off's weeks."""
    due: np.ndarray
    """The day those errors are withdrawn."""


MOST_ONE_OFF = 0.5
"""The most errors per report before a one-off correction."""


def one_offs(
    frame: Any, places: Any, day: Any, back: Any, size: Any
) -> OneOffs:
    """Return the errors that each one-off correction withdraws.

    A one-off on day $r$ withdraws, in every stratum of its place, errors
    in the reports made over the `back` days before it. Their rate is
    `size * 7 / back`, so the withdrawal is about `size` of a week's
    reports. One on or past the last observed day has no effect. Where two
    of a place overlap, a day's errors go with the earlier correction.

    Parameters
    ----------
    frame : object
        The triangle's frame (`effects.ReferenceFrame`).
    places : sequence of int
        Each one-off's place, as in `frame.place`.
    day, back : sequence of int
        Each one-off's day and how many days of reports it corrects.
    size : sequence of float
        Each one-off's size over a week's reports.
    """
    G, T = len(frame.place), len(frame.dates)
    rate, due = np.zeros((G, T)), np.zeros((G, T), dtype=int)
    each = zip(day, places, back, size, strict=True)
    for r, place, b, x in sorted(each):
        if r >= frame.observed - 1:
            continue
        on = np.zeros((G, T), dtype=bool)
        on[np.asarray(frame.place) == place, max(0, r - b) : r] = True
        on &= rate == 0
        rate[on] = min(x * 7 / b, MOST_ONE_OFF)
        due[on] = r
    return OneOffs(rate, due)


def revise(
    counts: ArrayLike,
    errors: ArrayLike,
    moved: ArrayLike,
    shift: ArrayLike,
    keep: ArrayLike,
    n_days: int | None = None,
    bursts: ArrayLike | None = None,
    reports: ArrayLike | None = None,
    cleans: ArrayLike | None = None,
    one_off: ArrayLike | None = None,
    due: ArrayLike | None = None,
) -> Array:
    """Return the revised counts by reference and report day.

    Parameters
    ----------
    counts : array_like
        Reported counts, `(G, T, D)`; cells reported after the last day
        (`t + d >= T`) are dropped.
    errors, moved : array_like
        Each cell's cases in error and cases moved, `(G, T, D)`.
    shift : array_like
        Each cell's move in days, nonzero, `(G, T, D)`.
    keep : array_like
        Days until a correction, by stratum, `(G,)` (rounded, at least 1).
    n_days : int, optional
        The triangle's days, the first `n_days` of `T`; all of them if
        None. Later days pad the arrays to a shared shape and hold none.
    bursts : array_like, optional
        Increments added to the counts by reference day and delay,
        `(G, T, D)`, not revised (`OverReportingBursts`).
    reports : array_like, optional
        1 on report days, by stratum and report day from the first
        reference day, at least `n_days` long (`effects.report_days`);
        every day if None. A correction waits for the next report day.
    cleans : array_like, optional
        1 on the days of a clean, by stratum and day, at least `n_days`
        long. A correction waits for the next clean after its report,
        while there is one.
    one_off, due : array_like, optional
        Each cell's cases in error withdrawn by a one-off correction,
        `(G, T, D)`, and the day that is, by stratum and day of report,
        `(G, T)` (`OneOffs`); the next report day if it is not one.

    Returns
    -------
    Array
        Increments by stratum, reference day and report day, `(G, T, T)`.
    """
    y = jnp.asarray(counts)
    G, T, D = y.shape
    last = (T if n_days is None else int(n_days)) - 1
    g = jnp.broadcast_to(jnp.arange(G)[:, None, None], (G, T, D))
    t = jnp.broadcast_to(jnp.arange(T)[None, :, None], (G, T, D))
    r = t + jnp.arange(D)[None, None, :]
    inside = r <= last
    k = jnp.maximum(1, jnp.round(jnp.asarray(keep))).astype(int)
    later = jnp.minimum(r + k[:, None, None], last)
    if reports is not None:
        later = _next_report_day(jnp.asarray(reports), last)[g, later]
    if cleans is not None:
        nxt = _next_day(jnp.asarray(cleans), last)
        nxt = nxt[g, jnp.minimum(r + 1, last)]
        later = jnp.where((r < last) & (nxt <= last), nxt, later)
    to = jnp.clip(t + jnp.asarray(shift).astype(int), 0, r)
    rr = jnp.minimum(r, last)

    def on(x: ArrayLike) -> Array:
        return jnp.where(inside, jnp.asarray(x), 0)

    err, mv = on(errors), on(moved)
    single: tuple[tuple[Array, Array, Array], ...] = ()
    if one_off is not None:
        at = jnp.minimum(jnp.asarray(due)[g, rr], last)
        if reports is not None:
            at = _next_report_day(jnp.asarray(reports), last)[g, at]
        wrong = on(one_off)
        single = ((t, rr, wrong), (t, at, -wrong))
    out = jnp.zeros((G, T, T), dtype=jnp.result_type(y, err, float))
    if bursts is not None:
        out = out.at[g, t, rr].add(on(bursts))
    for ref, rep, x in (
        (t, rr, on(y)),
        (t, rr, err),
        (t, later, -err),
        (t, rr, -mv),
        (to, rr, mv),
        (t, later, mv),
        (to, later, -mv),
        *single,
    ):
        out = out.at[g, ref, rep].add(x)
    return out


def _next_report_day(reports: Array, last: int) -> Array:
    """Return each day's next report day by stratum, the last day if none.

    `(G, last + 1)`: for day `j`, the first report day `>= j` and `<=
    last`.
    """
    return jnp.minimum(_next_day(reports, last), last)


def _next_day(marked: Array, last: int) -> Array:
    """Return each day's next marked day by stratum, `last + 1` if none."""
    day = jnp.arange(last + 1)
    nxt = jnp.where(marked[:, : last + 1] > 0, day, last + 1)
    return jax.lax.cummin(nxt, axis=1, reverse=True)


class Revisions(RandomVariable):
    """Revisions of a triangle's counts (module docstring).

    Parameters
    ----------
    name : str
        Name of the component.
    over : array_like
        The error rate $o$ by stratum, `(G,)`, or by stratum and
        reference day, `(G, T)` (`withdrawal_rates`).
    move, keep : array_like
        By stratum: the share moved $m$ and the days until a correction
        $k$ (`revise_move`, `revise_keep`).
    n_days : int, optional
        The triangle's days (`revise`).
    reports : array_like, optional
        Report days by stratum and day (`revise`); every day if None.
    level : array_like, optional
        How many times as often the reports made on each day are in error
        or moved, by stratum and day, `(G, T)` (`quality`); 1 if None.
    cleans : array_like, optional
        Days of a clean by stratum and day (`revise`).
    single : OneOffs, optional
        One-off corrections (`one_offs`).
    """

    def __init__(
        self,
        name: str,
        over: ArrayLike,
        move: ArrayLike,
        keep: ArrayLike,
        n_days: int | None = None,
        reports: ArrayLike | None = None,
        level: ArrayLike | None = None,
        cleans: ArrayLike | None = None,
        single: OneOffs | None = None,
    ) -> None:
        super().__init__(name=name)
        self.n_days = n_days
        self.reports = None if reports is None else np.asarray(reports)
        self.level = None if level is None else np.asarray(level, dtype=float)
        self.cleans = None if cleans is None else np.asarray(cleans)
        self.single = single
        over = np.asarray(over, dtype=float)
        self.over = over if over.ndim == 2 else np.atleast_1d(over)
        self.move = np.atleast_1d(np.asarray(move, dtype=float))
        self.keep = np.atleast_1d(np.asarray(keep, dtype=float))

    def sample(
        self,
        counts: ArrayLike,
        bursts: ArrayLike | None = None,
        **kwargs: object,
    ) -> Array:
        """Draw the revisions and return the revised counts.

        Parameters
        ----------
        counts : array_like
            Reported counts, `(G, T, D)`.
        bursts : array_like, optional
            Increments added unrevised, `(G, T, D)` (`revise`).
        **kwargs
            Ignored, for the PyRenew interface.

        Returns
        -------
        Array
            Increments by stratum, reference day and report day,
            `(G, T, T)`; recorded as `"{name}::counts"`.
        """
        y = jnp.asarray(counts)
        G = y.shape[0]
        if self.over.ndim == 2:
            T = y.shape[1]
            over = jnp.asarray(self.over[:, :T])[:, :, None]
        else:
            over = jnp.broadcast_to(jnp.asarray(self.over), (G,))
            over = over[:, None, None]
        move = jnp.broadcast_to(jnp.asarray(self.move), (G,))[:, None, None]
        T, D = y.shape[1:]
        made = np.minimum(np.arange(T)[:, None] + np.arange(D), T - 1)
        if self.level is not None:
            level = jnp.asarray(self.level[:, made])
            over = over * level
            move = jnp.minimum(move * level, MOST_MOVED)
        n = y.astype(int)
        errors = numpyro.sample(f"{self.name}::errors", dist.Poisson(over * y))
        moved = numpyro.sample(
            f"{self.name}::moved", dist.Binomial(total_count=n, probs=move)
        )
        direction = numpyro.sample(
            f"{self.name}::later", dist.Bernoulli(probs=0.5 * jnp.ones_like(y))
        )
        extra = numpyro.sample(
            f"{self.name}::extra", dist.Poisson(jnp.ones_like(y))
        )
        shift = (2 * direction - 1) * (1 + extra)
        keep = jnp.broadcast_to(jnp.asarray(self.keep), (G,))
        wrong = due = None
        if self.single is not None:
            due = self.single.due
            rate = jnp.asarray(self.single.rate[:, made])
            wrong = numpyro.sample(
                f"{self.name}::one_offs", dist.Poisson(rate * y)
            )
        out = revise(
            y,
            errors,
            moved,
            shift,
            keep,
            self.n_days,
            bursts,
            self.reports,
            self.cleans,
            wrong,
            due,
        )
        numpyro.deterministic(f"{self.name}::counts", out)
        return out


class OverReportingBursts(RandomVariable):
    """Short over-reporting bursts, withdrawn within days (module docstring).

    Parameters
    ----------
    name : str
        Name of the component; its draws are `"{name}::errors"`, by
        stratum and reference day.
    frame : object
        The triangle's frame (`effects.ReferenceFrame`).
    strata : sequence of int
        Each burst's stratum, from 1.
    at : sequence of float
        Each burst's first reference day, a share of the observed days.
    days : sequence of int
        Each burst's reference days.
    mult : sequence of float
        Each burst's first report over the final count, $m$.
    keep : sequence of int
        Each burst's days until the excess is withdrawn, $k$.
    """

    def __init__(
        self,
        name: str,
        frame: Any,
        strata: Any,
        at: Any,
        days: Any,
        mult: Any,
        keep: Any,
    ) -> None:
        super().__init__(name=name)
        G, T = len(frame.place), len(frame.dates)
        self.last = int(frame.observed) - 1
        m = np.zeros((G, T))
        k = np.ones((G, T), dtype=int)
        for s, a, n, x, w in zip(
            np.atleast_1d(strata),
            np.atleast_1d(at),
            np.atleast_1d(days),
            np.atleast_1d(mult),
            np.atleast_1d(keep),
            strict=True,
        ):
            start = int(np.round(float(a) * frame.observed))
            window = np.arange(start, min(start + int(n), frame.observed))
            m[int(s) - 1, window] = np.maximum(m[int(s) - 1, window], x)
            k[int(s) - 1, window] = max(1, int(w))
        self.mult = m
        self.keep = k

    def sample(
        self, counts: ArrayLike, log_expected: ArrayLike, **kwargs: object
    ) -> Array:
        """Draw the bursts and return them as increments.

        Parameters
        ----------
        counts : array_like
            Reported counts, `(G, T, D)`.
        log_expected : array_like
            Log expected reports, `(G, T, D)`; a delay with none (minus
            infinity, as off a report day) takes no withdrawal.
        **kwargs
            Ignored, for the PyRenew interface.

        Returns
        -------
        Array
            Increments by stratum, reference day and delay, `(G, T, D)`:
            the excess at the first report and its withdrawal.
        """
        y = jnp.asarray(counts)
        G, T, D = y.shape
        reported = y > 0
        first = jnp.argmax(reported, axis=-1)
        total = y.sum(axis=-1)
        head = jnp.take_along_axis(y, first[..., None], axis=-1)[..., 0]
        d = jnp.arange(D)[None, None, :]
        keep = jnp.asarray(self.keep)
        report = jnp.isfinite(jnp.asarray(log_expected))
        later = report & (d >= (first + keep)[..., None])
        withdraw = jnp.argmax(later, axis=-1)
        t = jnp.arange(T)[None, :]
        withdraw = jnp.minimum(withdraw, self.last - t)
        mult = jnp.asarray(self.mult)
        on = (
            (mult > 0)
            & reported.any(axis=-1)
            & later.any(axis=-1)
            & (withdraw > first)
        )
        rate = jnp.where(on, jnp.maximum(mult * total - head, 0.0), 0.0)
        errors = numpyro.sample(f"{self.name}::errors", dist.Poisson(rate))
        g = jnp.broadcast_to(jnp.arange(G)[:, None], (G, T))
        tt = jnp.broadcast_to(t, (G, T))
        out = jnp.zeros((G, T, D), dtype=jnp.result_type(y, float))
        out = out.at[g, tt, first].add(errors)
        return out.at[g, tt, withdraw].add(-errors)
