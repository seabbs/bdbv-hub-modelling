# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""Reference-date effects on the reporting delay, as numpyro sites.

The delay of a report from reference day $t$ in stratum $g$ has a
parametric part, a delay with location $\mu_{g,t}$ and scale $\sigma$
(`components.pmfs.Delay`), and a non-parametric part on the logit hazard
by delay $d$. Each is a regression on the reference day's covariates
(`change_covariates`: the shared menu's trend, smooth variation, steps
and periodic term (`components.temporal`), a slowdown, backlogs) and
random effects by place, age, weekday or weekday within place, with
standard normal sites scaled by their standard deviations (non-centred):

$$\mu_{g,t} = \mu_0 + \sum_c \beta_c \tilde x_{c,g,t}
+ \sum_e s_e \tilde z_{e}[g, t],$$

where a tilde is a value less its mean over the frame's rows, as
epinowcast centres its design matrices (`centring_offsets`) when the
module has an intercept. The non-parametric part is a random walk over
delays, $s_w \sum_{j \le d} z_{w,j}$ (epinowcast's `rw(delay)`), plus an
iid effect by delay, plus, when there is no parametric part, an
intercept, the covariates and the random effects (centred).

The forms, and the simulator's values for each term, are epinowcast's at
the pinned commit; two differences are listed in `ReferenceEffects`.
The delay's structure across strata and time beyond that regression
(a change by stratum, a link to the stratum's expected counts, and noise
layers by time, stratum and both) is in `structure`.
PyRenew has no reporting-delay regression,
so this is our own `RandomVariable`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax import Array
from pyrenew.metaclass import RandomVariable

from ..components.pmfs import Delay, censored_log_pmf, censored_logit_hazard
from ..components.smooth import NOISE_DAYS
from ..components.temporal import (
    COMPONENTS,
    own_pattern,
    pattern,
    shared_pattern,
)

__all__ = [
    "CHANGE_TERMS",
    "WEEKDAY_PARTS",
    "ReferenceEffects",
    "ReferenceFrame",
    "ReportEffects",
    "change_betas",
    "change_covariates",
    "change_kinds",
    "change_path",
    "change_term",
    "delay_pattern",
    "report_days",
    "weekday_profile",
]

CHANGE_TERMS: dict[str, tuple[str, ...]] = {
    "static": (),
    **{k: (k,) for k in COMPONENTS},
    "slowdown": ("slowdown",),
}
"""The covariates of each component of a delay change
(`design["delay_change"]`, components joined by `+`): the shared menu
(`components.temporal`) and the delay's own slowdown; a `backlog`
covariate is added for backlog shocks."""

SLOW_SETTINGS = ("slow_at", "slow_weeks", "slow_mult")
"""A slowdown's settings, beyond the shared menu's."""


@dataclass(frozen=True)
class ReferenceFrame:
    """The strata and reference days of a reporting triangle.

    Attributes
    ----------
    dates : numpy.ndarray
        Reference dates, `datetime64[D]`, consecutive, `(T,)`.
    place, age : numpy.ndarray
        Each stratum's place and age group, 0-based, `(G,)`.
    n_days : int, optional
        The triangle's reference days, the first `n_days` dates; all of
        them if None. Later dates pad the arrays to a shared shape: the
        covariates and the centring use the triangle's days only.
    """

    dates: np.ndarray
    place: np.ndarray
    age: np.ndarray
    n_days: int | None = None

    @property
    def observed(self) -> int:
        """The triangle's reference days."""
        return len(self.dates) if self.n_days is None else int(self.n_days)

    def cropped(self) -> ReferenceFrame:
        """Return the frame over the triangle's days only."""
        return ReferenceFrame(self.dates[: self.observed], self.place, self.age)

    @property
    def day(self) -> np.ndarray:
        """Days since the first reference date, `(T,)`."""
        d = np.asarray(self.dates, dtype="datetime64[D]")
        return np.asarray((d - d[0]).astype(int))

    @property
    def week(self) -> np.ndarray:
        """Weeks since the first reference date (epinowcast's `week`)."""
        return self.day // 7

    @property
    def day_of_week(self) -> np.ndarray:
        """Weekday of each reference date, Monday 0, `(T,)`."""
        d = np.asarray(self.dates, dtype="datetime64[D]")
        # 1970-01-01 was a Thursday (3).
        return (d.astype(int) + 3) % 7

    @property
    def n_places(self) -> int:
        """Places."""
        return int(np.max(self.place)) + 1

    @property
    def n_ages(self) -> int:
        """Age groups."""
        return int(np.max(self.age)) + 1


def _window(
    start_share: float, weeks: float, v: Mapping[str, Any]
) -> tuple[int, int]:
    # R's round() rounds half to even, as NumPy's does.
    start = int(np.round(start_share * v["weeks"] * 7))
    return start, start + 7 * int(weeks) - 1


def change_kinds(design: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the components of a simulation's shared delay change.

    `design["delay_change"]`, components joined by `+`; none if
    `"static"`.
    """
    kinds = str(design.get("delay_change", "static")).split("+")
    return tuple(k for k in kinds if k != "static")


def delay_pattern(v: Mapping[str, Any]) -> dict[str, Any]:
    """Return the delay's shared change values, unprefixed."""
    out = shared_pattern(v, "delay_", SLOW_SETTINGS)
    out["weeks"] = v["weeks"]
    return out


def change_term(
    term: str, frame: ReferenceFrame, v: Mapping[str, Any]
) -> np.ndarray:
    """Return one change covariate by reference day, `(T,)`.

    Over the frame's days: a menu component's path
    (`components.temporal.pattern`, its size included) or a slowdown's
    window, 1 over its days and 0 elsewhere.

    Parameters
    ----------
    term : str
        A covariate (`CHANGE_TERMS`).
    frame : ReferenceFrame
        The triangle's dates.
    v : mapping
        The change's values, unprefixed (`delay_pattern`).

    Returns
    -------
    numpy.ndarray
        `(T,)`.
    """
    day = frame.day
    if term in COMPONENTS:
        x = pattern((term,), v, day)
    elif term == "slowdown":
        a, b = _window(v["slow_at"], v["slow_weeks"], v)
        x = ((day >= a) & (day <= b)).astype(float)
    else:
        raise ValueError(f"unknown change covariate {term}")
    return np.asarray(x, dtype=float)


def change_covariates(
    frame: ReferenceFrame, design: Mapping[str, Any], v: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    """Return the reference-date covariates of a simulation's delay change.

    Parameters
    ----------
    frame : ReferenceFrame
        The triangle's strata and dates.
    design : mapping
        The design (`delay_change`, `delay_change_combine`, `shocks`).
    v : mapping
        The values.

    Returns
    -------
    dict
        Each covariate by stratum and reference day, `(G, T)`; on padded
        days, the last day's.
    """
    pad = len(frame.dates) - frame.observed
    if pad:
        own = change_covariates(frame.cropped(), design, v)
        return {
            k: np.pad(x, ((0, 0), (0, pad)), "edge") for k, x in own.items()
        }
    G, T = len(frame.place), len(frame.dates)
    day = frame.day
    terms = [t for k in change_kinds(design) for t in CHANGE_TERMS[k]]
    shared = delay_pattern(v) if terms else {}
    out: dict[str, np.ndarray] = {}
    for term in terms:
        out[term] = np.broadcast_to(
            change_term(term, frame, shared), (G, T)
        ).copy()
    if design["shocks"] == "backlog":
        # A backlog's covariate is the log of its multiplier, in the
        # shocked place over the shock's reference dates.
        x2 = np.zeros((G, T))
        places = np.atleast_1d(v["shock_places"])
        for k, p in enumerate(places):
            a, b = _window(
                np.atleast_1d(v["shock_at"])[k],
                np.atleast_1d(v["shock_weeks"])[k],
                v,
            )
            on = (frame.place == int(p) - 1)[:, None] & (
                (day >= a) & (day <= b)
            )[None, :]
            x2 += on * np.log(np.atleast_1d(v["shock_mult"])[k])
        out["backlog"] = x2
    return out


def change_betas(
    terms: Any, v: Mapping[str, Any], sign: float
) -> dict[str, float]:
    """Return each change covariate's coefficient.

    Every change lengthens or shortens the mean delay: a menu component
    and a backlog carry their sizes, so their coefficient is the
    direction, on the location (`sign` 1) or, opposite, on the logit
    hazard (`sign` -1); a slowdown's is its log multiplier times it.

    Parameters
    ----------
    terms : iterable of str
        The covariates.
    v : mapping
        The values.
    sign : float
        1 for the location, -1 for the logit hazard.

    Returns
    -------
    dict
        Coefficient by covariate.
    """
    out = {}
    for term in terms:
        if term == "slowdown":
            mult = v.get("delay_slow_mult", v.get("slow_mult"))
            out[term] = float(np.log(mult)) * sign
        else:
            out[term] = float(sign)
    return out


def change_path(
    frame: ReferenceFrame,
    kinds: Any,
    v: Mapping[str, Any],
    sign: float,
) -> np.ndarray:
    """Return a change's shift by reference day, `(T,)`.

    The sum of the kinds' covariates times their coefficients
    (`change_term`, `change_betas`), uncentred, over the frame's observed
    days and the last day's value on padded ones.

    Parameters
    ----------
    frame : ReferenceFrame
        The triangle's dates.
    kinds : iterable of str
        Components (`CHANGE_TERMS`).
    v : mapping
        The change's values, unprefixed (`components.temporal.SETTINGS`
        and a slowdown's).
    sign : float
        1 for the location, -1 for the logit hazard.

    Returns
    -------
    numpy.ndarray
        `(T,)`.
    """
    own = frame.cropped()
    terms = [t for k in kinds for t in CHANGE_TERMS[k]]
    betas = change_betas(terms, v, sign)
    x = np.zeros(len(own.dates))
    for term in terms:
        x = x + betas[term] * change_term(term, own, v)
    return np.pad(x, (0, len(frame.dates) - len(own.dates)), "edge")


def _effects(
    frame: ReferenceFrame, design: Mapping[str, Any], v: Mapping[str, Any]
) -> dict[str, tuple[np.ndarray, int, float]]:
    """Return the random effects: index `(G, T)`, levels and sd, by name."""
    G, T = len(frame.place), len(frame.dates)
    place = np.broadcast_to(frame.place[:, None], (G, T))
    age = np.broadcast_to(frame.age[:, None], (G, T))
    dow = np.broadcast_to(frame.day_of_week[None, :], (G, T))
    multi_place, multi_age = frame.n_places > 1, frame.n_ages > 1
    out = {}
    if multi_place and design["delay_places"] != "shared":
        out["place"] = (place, frame.n_places, float(v["delay_place_sd"]))
    if multi_age:
        out["age"] = (age, frame.n_ages, float(v["delay_age_sd"]))
    if design["delay_dow"] == "yes":
        sd = float(v["delay_dow_sd"])
        if multi_place and design["delay_places"] == "independent":
            out["day_of_week_place"] = (
                dow * frame.n_places + place,
                7 * frame.n_places,
                sd,
            )
        else:
            out["day_of_week"] = (dow, 7, sd)
    return out


class ReferenceEffects(RandomVariable):
    r"""The reporting delay's logit hazards from reference-date effects.

    Returns the parametric and non-parametric logit hazards by stratum,
    reference day and delay, `(G, T, D)` each, for
    `triangle.combine_logit_hazards`. The sites are standard normal
    (non-centred): `"{name}::mean_{effect}"` for the location's random
    effects, `"{name}::hazard_walk"` and `"{name}::hazard_delay"` (one
    per delay), and `"{name}::hazard_{effect}"` for the hazard's random
    effects when there is no parametric part.

    Two choices where epinowcast's formula interface differs:

    - the weekday effect within place (`delay_places = "independent"`
      with `delay_dow = "yes"` and several places) is one effect per
      weekday and place, as epinowcast's `(1 | day_of_week:place)` fails
      at the pin (its fixed design drops a weekday while its random
      design keeps all);
    - the scale has no random effects, so the scale is its intercept.

    Parameters
    ----------
    name : str
        Name of the component.
    frame : ReferenceFrame
        The triangle's strata and dates.
    design, values : mapping
        The simulation's design and values.
    max_delay : int
        Delays in the window, $D$.
    as_log_pmf : bool
        Return the parametric part as the delay's log pmf rather than its
        logit hazard (epinowcast's `ref_as_p`, `expectation`).
    """

    def __init__(
        self,
        name: str,
        frame: ReferenceFrame,
        design: Mapping[str, Any],
        values: Mapping[str, Any],
        max_delay: int,
        as_log_pmf: bool = False,
    ) -> None:
        super().__init__(name=name)
        self.frame = frame
        self.design = design
        self.values = values
        self.max_delay = max_delay
        self.as_log_pmf = as_log_pmf
        self.parametric = design["delay_form"] != "non_parametric"
        self.hazard = design["delay_form"] != "parametric"
        self.covariates = change_covariates(frame, design, values)
        self.effects = _effects(frame, design, values)
        from .structure import (
            CountCoupling,
            NoiseLayers,
            StructuredChange,
            noise_layers,
        )

        # The delay change by stratum (`structure.StructuredChange`):
        # strata share it, or mix it with their own, or follow their own.
        relation = str(design.get("delay_change_strata", "shared"))
        self.change = None
        if relation != "shared" and len(frame.place) > 1:
            kinds = change_kinds(design)
            shared = delay_pattern(values)
            own = []
            for g in range(len(frame.place)):
                k, v = own_pattern(values, "delay_own_", g, SLOW_SETTINGS)
                own.append((k, {**v, "weeks": values["weeks"]}))
            self.change = StructuredChange(
                f"{name}::change",
                frame,
                shared=lambda sign: change_path(frame, kinds, shared, sign),
                own=own,
                relation=relation,
                rho=float(values["delay_change_rho"]),
                switch=str(design.get("delay_change_switch", "none")),
                switch_at=float(values["delay_switch_at"]),
                switch_days=float(values["delay_switch_days"]),
            )

        # The delay's location by the stratum's log expected counts
        # (`structure.CountCoupling`).
        level = str(design.get("delay_counts", "none"))
        self.coupling = None
        if level != "none":
            G = len(frame.place)
            sign = np.atleast_1d(values["delay_counts_sign"])
            self.coupling = CountCoupling(
                f"{name}::counts",
                frame,
                slope=float(values["delay_counts_slope"])
                * np.broadcast_to(sign, (G,)),
                level=level,
                sd=float(values["delay_counts_sd"]),
                scale_days=float(values.get("noise_days", NOISE_DAYS)),
            )
        # Noise on the delay's parameters (`structure.NoiseLayers`): by
        # stratum on every parameter (`delay_strata_noise`), and by time
        # (`delay_jitter`) and by stratum and time on its spread only
        # (the scale, or a non-parametric delay's shape), smooth over the
        # simulation's time scale (`noise_days`). The location moves over
        # time by the shared menu (`delay_change`) alone.
        time, strata, both = noise_layers(design, values)
        days = float(values.get("noise_days", NOISE_DAYS))
        self.noise = NoiseLayers(name, frame, 0.0, strata, 0.0, scale_days=days)
        self.spread_noise = NoiseLayers(
            name, frame, time, 0.0, both, scale_days=days
        )

    def _random(self, prefix: str) -> Array:
        """Each stratum and day's random effects, centred, `(G, T)`."""
        G, T = len(self.frame.place), len(self.frame.dates)
        total = jnp.zeros((G, T))
        for effect, (idx, n, sd) in self.effects.items():
            z = numpyro.sample(
                f"{self.name}::{prefix}_{effect}",
                dist.Normal(0.0, 1.0).expand([n]),
            )
            x = sd * z[idx]
            total = total + x - x[:, : self.frame.observed].mean()
        return total

    def _fixed(self, sign: float, centre: bool) -> Array:
        """Each stratum and day's change covariates times coefficients."""
        betas = change_betas(self.covariates, self.values, sign)
        G, T = len(self.frame.place), len(self.frame.dates)
        obs = self.frame.observed
        total = jnp.zeros((G, T))
        for term, x in self.covariates.items():
            if self.change is not None and term != "backlog":
                continue
            xc = x - x[:, :obs].mean() if centre else x
            total = total + betas[term] * jnp.asarray(xc)
        if self.change is not None:
            change = self.change(sign=sign)
            if centre:
                change = change - change[:, :obs].mean()
            total = total + change
        return total

    def location(self, log_lambda: Any = None) -> Array:
        r"""Return $\mu_{g,t}$, `(G, T)` (centred effects).

        `log_lambda`, the log expected counts by stratum and reference
        day, is needed with a count coupling (`delay_counts`).
        """
        delay = Delay.from_values(self.design["delay_family"], self.values)
        mu = (
            jnp.asarray(delay.mu)
            + self._fixed(1.0, centre=True)
            + self._random("mean")
        )
        if self.coupling is not None:
            mu = mu + self.coupling(log_lambda=log_lambda)
        if self.noise:
            mu = mu + self.noise(term="location")
        return mu

    def non_parametric(self, log_lambda: Any = None) -> Array:
        """Return the non-parametric logit hazard, `(G, T, D)`.

        `log_lambda` as `location`.
        """
        v, D = self.values, self.max_delay
        G, T = len(self.frame.place), len(self.frame.dates)
        z_w = numpyro.sample(
            f"{self.name}::hazard_walk", dist.Normal(0.0, 1.0).expand([D])
        )
        z_d = numpyro.sample(
            f"{self.name}::hazard_delay", dist.Normal(0.0, 1.0).expand([D])
        )
        walk = float(v["hazard_walk_sd"]) * jnp.cumsum(z_w)
        by_delay = walk + float(v["hazard_sd"]) * z_d
        if self.parametric:
            # No intercept: epinowcast does not centre the module.
            return jnp.broadcast_to(by_delay, (G, T, D))
        by_delay = by_delay - by_delay.mean()
        intercept = jnp.log(1 / v["delay_mean"])  # logit(1 / (1 + mean))
        by_day = self._fixed(-1.0, centre=True) + self._random("hazard")
        if self.coupling is not None:
            by_day = by_day - self.coupling(log_lambda=log_lambda)
        out = intercept + by_day[..., None] + by_delay
        # The level and the shape (a tilt across delays).
        tilt = (jnp.arange(D) - (D - 1) / 2) / D
        if self.noise:
            out = (
                out
                + self.noise(term="hazard")[..., None]
                + self.noise(term="shape")[..., None] * tilt
            )
        if self.spread_noise:
            out = out + self.spread_noise(term="shape")[..., None] * tilt
        return jnp.asarray(out)

    def sample(
        self, log_lambda: Any = None, **kwargs: object
    ) -> tuple[Array, Array]:
        """Return the parametric and non-parametric logit hazards.

        Parameters
        ----------
        log_lambda : array_like, optional
            Log expected counts by stratum and reference day, `(G, T)`;
            needed with a count coupling (`delay_counts`).
        **kwargs
            Ignored, for the PyRenew interface.

        Returns
        -------
        tuple of Array
            Each `(G, T, D)`; a part that is absent is 0.
        """
        G, T, D = len(self.frame.place), len(self.frame.dates), self.max_delay
        zeros = jnp.zeros((G, T, D))
        parametric = zeros
        if self.parametric:
            family = self.design["delay_family"]
            sigma = Delay.from_values(family, self.values).sigma
            mu = self.location(log_lambda)
            numpyro.deterministic(f"{self.name}::location", mu)
            scale = jnp.broadcast_to(jnp.asarray(sigma, dtype=float), mu.shape)
            if self.noise:
                scale = scale * jnp.exp(self.noise(term="scale"))
            if self.spread_noise:
                scale = scale * jnp.exp(self.spread_noise(term="scale"))
            numpyro.deterministic(f"{self.name}::scale", scale)
            delay = Delay(family, mu, scale)
            parametric = (
                censored_log_pmf(delay, D)
                if self.as_log_pmf
                else censored_logit_hazard(delay, D)
            )
        non_parametric = (
            self.non_parametric(log_lambda) if self.hazard else zeros
        )
        return parametric, non_parametric


_WEEKDAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def report_days(
    frame: ReferenceFrame,
    design: Mapping[str, Any],
    v: Mapping[str, Any],
    max_delay: int,
) -> np.ndarray | None:
    """Return which days each stratum reports on, or None for every day.

    Reports are made on the design's weekdays (`report_weekdays`, ";"
    separated) unless it reports daily, not at all after reporting stops
    (`report_stop`, from `report_stop_at` of the way through), and not at
    all over an outage:
    the shocked place's report dates within the shock's window of
    reference dates.

    Parameters
    ----------
    frame : ReferenceFrame
        The triangle's strata and dates.
    design : mapping
        The design (`report_days`, `report_weekdays`, `shocks`).
    v : mapping
        The values (`weeks`, `shock_*`).
    max_delay : int
        Delays in the window, $D$.

    Returns
    -------
    numpy.ndarray or None
        1 on report days, by stratum and report day from the first
        reference date, `(G, T + D - 1)`; None if every day is one.
    """
    G, T = len(frame.place), len(frame.dates)
    n = T + max_delay - 1
    dow = (frame.day_of_week[0] + np.arange(n)) % 7
    daily = design["report_days"] == "daily"
    outage = design["shocks"] == "outage"
    stop = design.get("report_stop") == "yes"
    if daily and not outage and not stop:
        return None
    on = np.ones((G, n), dtype=int)
    if stop:
        # Reporting stops for good `report_stop_at` of the way through
        # the triangle's reference days: no later report day, so no
        # later reports.
        stop_at = round(float(v["report_stop_at"]) * frame.observed)
        on[:, np.arange(n) >= stop_at] = 0
    if not daily:
        days = [
            _WEEKDAYS.index(d) for d in design["report_weekdays"].split(";")
        ]
        on[:, ~np.isin(dow, days)] = 0
    if outage:
        day = np.arange(n)
        for k, p in enumerate(np.atleast_1d(v["shock_places"])):
            a, b = _window(
                np.atleast_1d(v["shock_at"])[k],
                np.atleast_1d(v["shock_weeks"])[k],
                v,
            )
            rows = frame.place == int(p) - 1
            on[np.ix_(rows, (day >= a) & (day <= b))] = 0
    return on


class ReportEffects(RandomVariable):
    r"""Report-date and reference-weekday effects of a simulation.

    Returns the report-date logit hazard effect by stratum and report day,
    `(G, T + D - 1)` (a report weekday effect where reports are daily
    with one, else None), and the reference weekday's effect on the log
    expected counts by stratum and reference day, `(G, T)` (or None).
    Both are standard normal sites scaled by their standard deviations,
    not centred (as epinowcast's report and observation modules):
    `"{name}::day_of_week"` and `"{name}::reference_day_of_week"`.

    Parameters
    ----------
    name : str
        Name of the component.
    frame : ReferenceFrame
        The triangle's strata and dates.
    design, values : mapping
        The simulation's design and values.
    max_delay : int
        Delays in the window, $D$.
    """

    def __init__(
        self,
        name: str,
        frame: ReferenceFrame,
        design: Mapping[str, Any],
        values: Mapping[str, Any],
        max_delay: int,
    ) -> None:
        super().__init__(name=name)
        self.frame = frame
        self.design = design
        self.values = values
        self.max_delay = max_delay

    @property
    def has_report_effect(self) -> bool:
        """Whether reports are daily with a report weekday effect."""
        return bool(
            self.design["report_days"] == "daily"
            and self.design["report_dow"] == "yes"
        )

    def sample(self, **kwargs: object) -> tuple[Array | None, Array | None]:
        """Return the report-date and reference-weekday effects.

        Parameters
        ----------
        **kwargs
            Ignored, for the PyRenew interface.

        Returns
        -------
        tuple
            `(G, T + D - 1)` or None, and `(G, T)` or None.
        """
        G, T = len(self.frame.place), len(self.frame.dates)
        report = None
        if self.has_report_effect:
            z = numpyro.sample(
                f"{self.name}::day_of_week", dist.Normal(0.0, 1.0).expand([7])
            )
            z = self._shaped(z, "report")
            n = T + self.max_delay - 1
            dow = (self.frame.day_of_week[0] + np.arange(n)) % 7
            report = jnp.broadcast_to(
                float(self.values["dow_sd"]) * z[dow], (G, n)
            )
        reference = None
        if self.design["reference_dow"] == "yes":
            z = numpyro.sample(
                f"{self.name}::reference_day_of_week",
                dist.Normal(0.0, 1.0).expand([7]),
            )
            z = self._shaped(z, "reference")
            sd = float(self.values["reference_dow_sd"])
            reference = jnp.broadcast_to(sd * z[self.frame.day_of_week], (G, T))
        return report, reference

    def _shaped(self, z: Any, kind: str) -> Any:
        """Return the weekday draws `z`, or a pattern plus their noise.

        A sim with a `<kind>_dow_profile` (Monday to Sunday, unit sd;
        `weekday_profile`) takes it plus `weekday_noise`
        times `z`, a structured pattern rather than a free profile.
        """
        profile = self.values.get(f"{kind}_dow_profile")
        if profile is None:
            return z
        noise = float(self.values.get("weekday_noise", 0.0))
        return jnp.asarray(profile, dtype=float) + noise * z


WEEKDAY_PARTS: Final = (
    "weekend_dip",
    "monday_dip",
    "first_day_catch_up",
    "friday_surge",
    "quiet_day",
    "weekdays_high",
)
"""The parts a structured weekday pattern draws from
(`nowcastfoundation.simulator.draws.weekday_parts`)."""


def _after(low: Sequence[int]) -> int:
    """Return the first day after a run of low days, round the week."""
    if not low:
        return 0
    ends = [d for d in low if (d + 1) % 7 not in low]
    return (ends[0] + 1) % 7 if ends else 0


def weekday_profile(
    parts: Sequence[Mapping[str, Any]], sizes: Sequence[float]
) -> np.ndarray:
    """Return a structured log weekday profile, Monday to Sunday, unit sd.

    Each part (`draws.weekday_parts`) adds its size: a weekend dip on its
    days, a Sunday and Monday dip, a catch-up on the first day after the
    low days so far read round the week, a Friday surge, a quiet day, or
    Monday to Friday above the weekend. The sum is centred and scaled to
    unit sd.

    Parameters
    ----------
    parts : sequence of mapping
        The parts, in order: each a `part` and, for a weekend dip or a
        quiet day, its `days` (0 Monday).
    sizes : sequence of float
        Each part's size.

    Returns
    -------
    numpy.ndarray
        Shape `(7,)`; zeros if the parts cancel out.

    Raises
    ------
    ValueError
        If a part is not in `WEEKDAY_PARTS`.
    """
    p = np.zeros(7)
    low: list[int] = []
    for part, size in zip(parts, sizes, strict=True):
        name = part["part"]
        if name == "weekend_dip":
            days = [int(d) for d in part["days"]]
            low = sorted(set(low) | set(days))
            p[days] -= size
        elif name == "monday_dip":
            low = sorted(set(low) | {6, 0})
            p[[6, 0]] -= size
        elif name == "first_day_catch_up":
            p[_after(low)] += size
        elif name == "friday_surge":
            p[4] += size
        elif name == "quiet_day":
            p[int(part["days"][0])] -= size
        elif name == "weekdays_high":
            p[:5] += size / 2
            p[5:] -= size / 2
        else:
            raise ValueError(f"unknown weekday pattern part {name}")
    if p.std() == 0:
        return np.zeros(7)
    return (p - p.mean()) / p.std()
