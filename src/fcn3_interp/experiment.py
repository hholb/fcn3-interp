"""Which forecasts make up each experiment."""

from dataclasses import dataclass

import numpy as np

from fcn3_interp.sun import TRUE_SUN, ShiftedSun, SunClock

_FIRST_SEED = 1000


@dataclass(frozen=True)
class Run:
    """One forecast: a start time, a Sun clock and an ensemble member."""

    start: np.datetime64
    clock: SunClock
    member: int
    steps: int
    thinning: int

    @property
    def seed(self) -> int:
        """Depends on the member only, so every clock sees the same noise."""
        return _FIRST_SEED + self.member


@dataclass(frozen=True)
class Experiment:
    name: str
    starts: tuple[np.datetime64, ...]
    clocks: tuple[SunClock, ...]
    members: int
    steps: int
    thinning: int
    """Keep every nth grid point of the 0.25 degree output."""


def runs_from(experiment: Experiment, start: np.datetime64) -> tuple[Run, ...]:
    return tuple(
        Run(start, clock, member, experiment.steps, experiment.thinning)
        for clock in experiment.clocks
        for member in range(experiment.members)
    )


def starts_by_date(experiment: Experiment) -> tuple[tuple[np.datetime64, ...], ...]:
    """Starts grouped by calendar day, the unit one cloud worker handles."""
    dates = sorted({start.astype("datetime64[D]") for start in experiment.starts})
    return tuple(
        tuple(start for start in experiment.starts if start.astype("datetime64[D]") == date)
        for date in dates
    )


def _hours(*hours: int) -> tuple[SunClock, ...]:
    return tuple(ShiftedSun(hours=h) for h in hours)


def _days(*days: int) -> tuple[SunClock, ...]:
    return _hours(*(24 * d for d in days))


_SEASON_DATES = ("2020-01-15", "2020-04-15", "2020-07-15", "2020-10-15")
_MIDNIGHT_STARTS = tuple(np.datetime64(f"{date}T00") for date in _SEASON_DATES)
# Starting at 00 and 03 UTC samples the daily cycle every 3 hours from a 6 hour model.
_STAGGERED_STARTS = tuple(
    np.datetime64(f"{date}T{hour}") for date in _SEASON_DATES for hour in ("00", "03")
)

# The model was trained on starts at every hour, so hourly starts trace the whole
# daily cycle with single steps and no rollout.
_HOURLY_STARTS = tuple(
    np.datetime64(f"{date}T00") + np.timedelta64(hour, "h")
    for date in _SEASON_DATES
    for hour in range(24)
)

SMOKE = Experiment(
    name="smoke",
    starts=(np.datetime64("2020-07-15T03"), np.datetime64("2020-07-15T09")),
    clocks=(TRUE_SUN, *_hours(6, 24)),
    members=1,
    steps=1,
    thinning=4,
)

ONE_STEP = Experiment(
    name="one_step",
    starts=_HOURLY_STARTS,
    clocks=(TRUE_SUN, *_hours(-6, -3, -1, 1, 3, 6, 12, 24)),
    members=1,
    steps=1,
    thinning=4,
)

DAILY_CYCLE = Experiment(
    name="daily_cycle",
    starts=_STAGGERED_STARTS,
    clocks=(TRUE_SUN, *_hours(3, 6, 9, 12, 24)),
    members=4,
    steps=20,
    thinning=4,
)

SEASON = Experiment(
    name="season",
    starts=_MIDNIGHT_STARTS,
    clocks=(TRUE_SUN, *_days(30, 91, 182)),
    members=8,
    steps=240,
    thinning=4,
)

_EXPERIMENTS = {e.name: e for e in (SMOKE, ONE_STEP, DAILY_CYCLE, SEASON)}


def experiment_named(name: str) -> Experiment:
    if name not in _EXPERIMENTS:
        raise ValueError(f"Unknown experiment {name!r}; choose from {sorted(_EXPERIMENTS)}")
    return _EXPERIMENTS[name]
