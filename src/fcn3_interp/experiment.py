"""Which forecasts make up each experiment."""

from dataclasses import dataclass, replace

import numpy as np

from fcn3_interp.sun import TRUE_SUN, BlockwiseSun, NightlessSun, ShiftedSun, SunClock

_FIRST_SEED = 1000


@dataclass(frozen=True)
class Run:
    """One forecast: a start time, a Sun clock and an ensemble member."""

    start: np.datetime64
    clock: SunClock
    member: int
    steps: int
    thinning: int
    noise_sample: int = 0

    @property
    def seed(self) -> int:
        """Depends on the member and noise sample only, so every clock sees the same noise."""
        return _FIRST_SEED + self.noise_sample + self.member


@dataclass(frozen=True)
class Experiment:
    name: str
    starts: tuple[np.datetime64, ...]
    clocks: tuple[SunClock, ...]
    members: int
    steps: int
    thinning: int
    """Keep every nth grid point of the 0.25 degree output."""
    paired_with: str | None = None
    """An experiment from the same starts whose forecasts this one is compared against."""
    noise_sample: int = 0
    """Which draw of the model's random noise to use; a repeat with another draw changes only this."""
    repeats: str | None = None
    """The experiment this one repeats under other conditions, to check its results hold."""


def runs_from(experiment: Experiment, start: np.datetime64) -> tuple[Run, ...]:
    return tuple(
        Run(start, clock, member, experiment.steps, experiment.thinning, experiment.noise_sample)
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

# Two repeats of the single steps, to check the results do not hang on one draw
# of the model's noise or on the four days chosen.
_OTHER_DATES = ("2021-02-15", "2021-05-15", "2021-08-15", "2021-11-15")

ONE_STEP_OTHER_NOISE = replace(
    ONE_STEP, name="one_step_other_noise", noise_sample=1, repeats="one_step"
)

ONE_STEP_OTHER_DAYS = replace(
    ONE_STEP,
    name="one_step_other_days",
    repeats="one_step",
    starts=tuple(
        np.datetime64(f"{date}T00") + np.timedelta64(hour, "h") for date in _OTHER_DATES for hour in range(24)
    ),
)

# The same single steps with the Sun's night-time values removed, to see whether the
# model uses the Sun's position below the horizon.
NIGHTLESS = Experiment(
    name="nightless",
    starts=_HOURLY_STARTS,
    clocks=tuple(NightlessSun(clock) for clock in (TRUE_SUN, *_hours(-3, -1, 1, 3))),
    members=1,
    steps=1,
    thinning=4,
    paired_with="one_step",
)

# The model has ten processing blocks. Two work on whole-globe patterns and eight
# on each place's neighbourhood.
ALL_BLOCKS = frozenset(range(10))
WHOLE_GLOBE_BLOCKS = frozenset({0, 5})
LOCAL_BLOCKS = ALL_BLOCKS - WHOLE_GLOBE_BLOCKS


def _block_choices() -> tuple[frozenset[int], ...]:
    """Every block alone and every block left out, plus the groups by kind."""
    alone = tuple(frozenset({block}) for block in sorted(ALL_BLOCKS))
    left_out = tuple(ALL_BLOCKS - {block} for block in sorted(ALL_BLOCKS))
    return (ALL_BLOCKS, WHOLE_GLOBE_BLOCKS, LOCAL_BLOCKS, *alone, *left_out)


# The same single steps with the moved Sun given to some blocks only, to find
# which blocks carry its effect.
BLOCK_SWAP = Experiment(
    name="block_swap",
    starts=_HOURLY_STARTS,
    clocks=tuple(BlockwiseSun(ShiftedSun(hours=3), blocks) for blocks in _block_choices()),
    members=1,
    steps=1,
    thinning=4,
    paired_with="one_step",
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

_EXPERIMENTS = {
    e.name: e
    for e in (
        SMOKE,
        ONE_STEP,
        ONE_STEP_OTHER_NOISE,
        ONE_STEP_OTHER_DAYS,
        NIGHTLESS,
        BLOCK_SWAP,
        DAILY_CYCLE,
        SEASON,
    )
}


def experiments_paired_with(name: str) -> tuple[Experiment, ...]:
    return tuple(e for e in _EXPERIMENTS.values() if e.paired_with == name)


def experiments_repeating(name: str) -> tuple[Experiment, ...]:
    return tuple(e for e in _EXPERIMENTS.values() if e.repeats == name)


def experiment_named(name: str) -> Experiment:
    if name not in _EXPERIMENTS:
        raise ValueError(f"Unknown experiment {name!r}; choose from {sorted(_EXPERIMENTS)}")
    return _EXPERIMENTS[name]
