"""Does the wind near a storm tell its motion better than the wind forecasters usually take?

    uv run python -m fcn3_interp.steering_report results/storm_signals/tropical.npz cases/tropical-states.json

Each estimate of the steering wind is fitted on storms from the fitting years
and scored on storms from the test years, once alone and once together with
the storm's motion over the past 12 hours, which any forecaster has. Beside
them go the past motion by itself and, for what really happened, the model's
own storm.

A score is the share of the spread in motion that is told on the test storms.
Each comes with the range it takes when the test storms are drawn again, and
with how far it stands above the usual estimate over the same draws, so that
"better than the usual estimate" has a range of its own.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fcn3_interp.readout import read, scored
from fcn3_interp.signal_report import FEWEST_STATES, OUTCOMES, WHAT_HAPPENED, Signals, signals_from
from fcn3_interp.steering import USUAL, wind_estimates
from fcn3_interp.storm_states import PAST_HOURS

MOTION = {outcome: label for outcome, label in OUTCOMES.items() if "east_km" in outcome or "north_km" in outcome}
PAST_MOTION = f"the storm's motion over the past {PAST_HOURS} hours"
MODELS_STORM = "the model's own storm, next 6 h"
_PAST = [f"east_km_past_{PAST_HOURS}h", f"north_km_past_{PAST_HOURS}h"]
_MODELS = ["model_east_km", "model_north_km"]
DRAWS = 2000
RANGE = (2.5, 97.5)


def estimates_of(signals: Signals, outcome: str) -> dict[str, np.ndarray]:
    """Each set of numbers a storm's motion is read from: (state, number).

    The model's own storm is offered only for what really happened; reading
    the model's motion from itself would say nothing.
    """
    winds = wind_estimates(signals.inputs, signals.input_variables)
    if outcome not in WHAT_HAPPENED:
        return winds
    return {**winds, MODELS_STORM: signals.states[_MODELS].to_numpy(dtype=float)}


def _summed_by_storm(values: np.ndarray, storms: np.ndarray) -> np.ndarray:
    return pd.Series(values).groupby(np.asarray(storms)).sum().to_numpy()


def squared_misses(features, actual, storms, fit: np.ndarray, test: np.ndarray) -> np.ndarray:
    """How far off a fit made on the fitting storms is on each test storm, squared and summed over its states."""
    found = scored(features[fit], actual[fit], storms[fit], features[test], actual[test])
    return _summed_by_storm((actual[test] - read(found.reading, features[test])) ** 2, storms[test])


def storms_drawn_again(storms: int, draws: int = DRAWS, seed: int = 0) -> np.ndarray:
    """Which storms stand in each draw: (draw, storm). The first draw is the storms as they are."""
    again = np.random.default_rng(seed).integers(0, storms, (draws, storms))
    return np.vstack([np.arange(storms), again])


def shares_told(misses: np.ndarray, spread: np.ndarray, drawn: np.ndarray) -> np.ndarray:
    """The share of the spread in motion that is told, in each draw of the storms."""
    return 1.0 - misses[drawn].sum(axis=1) / spread[drawn].sum(axis=1)


@dataclass(frozen=True)
class Share:
    value: float
    low: float
    high: float


def with_range(over_draws: np.ndarray) -> Share:
    low, high = np.percentile(over_draws[1:], RANGE)
    return Share(float(over_draws[0]), float(low), float(high))


@dataclass(frozen=True)
class Told:
    share: Share
    above_usual: Share


@dataclass(frozen=True)
class Motion:
    """How well one kind of motion is told by each estimate, on held-out storms."""

    outcome: str
    fitted_on: int
    tested_on: int
    storms_tested_on: int
    typical_km: float
    """How far the test storms' motion typically lies from the fitting storms' average."""
    past_motion: Share
    alone: dict[str, Told]
    with_past_motion: dict[str, Told]


def _usable(signals: Signals, outcome: str) -> np.ndarray:
    needed = [outcome, *_PAST, *(_MODELS if outcome in WHAT_HAPPENED else ())]
    return signals.states[needed].notna().all(axis=1).to_numpy()


def _beside_the_usual(shares: dict[str, np.ndarray]) -> dict[str, Told]:
    return {label: Told(with_range(told), with_range(told - shares[USUAL])) for label, told in shares.items()}


def motion_told(signals: Signals, outcome: str, tested_on: str = "test") -> Motion:
    usable = _usable(signals, outcome)
    fit = usable & (signals.states.part == "fit").to_numpy()
    test = usable & (signals.states.part == tested_on).to_numpy()
    if min(fit.sum(), test.sum()) < FEWEST_STATES:
        raise ValueError(f"Too few storm-states with {outcome!r}: {fit.sum()} to fit on, {test.sum()} to test on")
    actual = signals.states[outcome].to_numpy(dtype=float)
    storms = signals.states.storm.to_numpy()
    past = signals.states[_PAST].to_numpy(dtype=float)
    spread = _summed_by_storm((actual[test] - actual[fit].mean()) ** 2, storms[test])
    drawn = storms_drawn_again(len(spread))

    def told_by(numbers: np.ndarray) -> np.ndarray:
        return shares_told(squared_misses(numbers, actual, storms, fit, test), spread, drawn)

    estimates = estimates_of(signals, outcome)
    return Motion(
        outcome,
        int(fit.sum()),
        int(test.sum()),
        len(spread),
        float(np.sqrt(spread.sum() / test.sum())),
        with_range(told_by(past)),
        _beside_the_usual({label: told_by(numbers) for label, numbers in estimates.items()}),
        _beside_the_usual({label: told_by(np.hstack([numbers, past])) for label, numbers in estimates.items()}),
    )


def _shown(share: Share) -> str:
    return f"{share.value:+.2f}  {f'{share.low:+.2f} to {share.high:+.2f}':15s}"


def _row(told: Told) -> str:
    return f"{_shown(told.share)}  {_shown(told.above_usual)}"


_LABEL = 68
_HEADS = "share  95% range        above  95% range     "


def lines_for(found: Motion) -> list[str]:
    lines = [
        f"{MOTION[found.outcome]} (fitted on {found.fitted_on} storm-states, tested on {found.tested_on} "
        f"from {found.storms_tested_on} storms; the motion to tell is typically {found.typical_km:.0f} km)",
        f"  {'':{_LABEL}s} {'alone, and above the usual estimate':{len(_HEADS)}s}   with the storm's past motion",
        f"  {'':{_LABEL}s} {_HEADS}   {_HEADS}".rstrip(),
        f"  {PAST_MOTION:{_LABEL}s} {_shown(found.past_motion)}",
    ]
    lines += [
        f"  {label:{_LABEL}s} {_row(found.alone[label])}   {_row(found.with_past_motion[label])}".rstrip()
        for label in found.alone
    ]
    return [*lines, ""]


def motion_lines(signals: Signals, tested_on: str = "test") -> list[str]:
    lines = []
    for outcome in MOTION:
        if outcome in signals.states and signals.states[outcome].notna().any():
            lines += lines_for(motion_told(signals, outcome, tested_on))
    return lines


_INSIDE_THE_MODEL = ("blocks", "forecast")


def outside_the_model(stored) -> dict:
    """What was gathered, less what the model made of it: that is large and no steering estimate reads it."""
    unread = np.zeros((len(stored["name"]), 0))
    kept = {key: stored[key] for key in stored if key not in _INSIDE_THE_MODEL}
    return {**kept, **dict.fromkeys(_INSIDE_THE_MODEL, unread)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score estimates of the steering wind against storms' motion")
    parser.add_argument("gathered", type=Path)
    parser.add_argument("states", type=Path)
    parser.add_argument("--tested-on", default="test", choices=("test", "final"))
    args = parser.parse_args()
    with np.load(args.gathered) as stored:
        signals = signals_from(outside_the_model(stored), json.loads(args.states.read_text()))
    print(f"{len(signals.states)} storm-states: {signals.states.part.value_counts().to_dict()}")
    print("A share is how much of the spread in motion is told on held-out storms; 0 is none of it.")
    print("Above is how far the share stands above the usual estimate's. Ranges are over the test storms drawn again.\n")
    print("\n".join(motion_lines(signals, args.tested_on)))


if __name__ == "__main__":
    main()
