"""How well can a storm's coming change be read from inside the model, block by block?

    uv run python -m fcn3_interp.signal_report results/storm_signals/winter.npz cases/winter-states.json

Each reading is fitted on storms from the fitting years and scored on storms
from the test years, once as a weighted sum and once as a reading that may
bend. A block's reading is worth something only where it beats the readings
from outside the model: the measures forecasters already use, the starting
weather, and, for what really happened, the model's own forecast: both what
its storm does and the weather it forecasts round the storm. The starting
weather, the forecast and the blocks are all sampled in the same places.

The last column asks the question directly: of what the best reading from
outside the model leaves unexplained, how much does a block account for?

A reading that may bend judges two states by how far apart all their numbers
are, so with hundreds of numbers it bends little. Among the outside readings
it is the known measures, a handful of numbers, that it serves best.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fcn3_interp.predictors import known_measures
from fcn3_interp.readout import (
    CURVED,
    STRAIGHT,
    Scored,
    read,
    read_leaving_storms_out,
    scored,
    skill,
    skill_with_nothing_to_find,
)
from fcn3_interp.regions import as_read
from fcn3_interp.storm_states import OUTCOME_HOURS, PAST_HOURS, part_of

MODELS_OWN = {
    "model_deepening_hpa": "the model's own deepening, next 6 h",
    "model_surroundings_change_hpa": "the model's own change in the pressure round the storm, next 6 h",
    "model_east_km": "the model's own eastward motion, next 6 h",
    "model_north_km": "the model's own northward motion, next 6 h",
}
WHAT_HAPPENED = {
    **{f"era5_deepening_next_{hours}h": f"ERA5's deepening, next {hours} h" for hours in OUTCOME_HOURS},
    **{
        f"era5_surroundings_change_next_{hours}h": f"ERA5's change in the pressure round the storm, next {hours} h"
        for hours in OUTCOME_HOURS
    },
    **{f"strength_change_next_{hours}h": f"change in strength, next {hours} h" for hours in OUTCOME_HOURS},
    **{f"east_km_next_{hours}h": f"eastward motion, next {hours} h" for hours in OUTCOME_HOURS},
    **{f"north_km_next_{hours}h": f"northward motion, next {hours} h" for hours in OUTCOME_HOURS},
}
OUTCOMES = {**MODELS_OWN, **WHAT_HAPPENED}
OWN_RECORD = (
    "strength",
    "lat",
    "depth_hpa",
    f"strength_change_past_{PAST_HOURS}h",
    f"east_km_past_{PAST_HOURS}h",
    f"north_km_past_{PAST_HOURS}h",
)
RECORD = "the storm's own record"
KNOWN = "known measures and record"
WEATHER = "starting weather and record"
FORECAST = "the model's own storm and record"
FORECAST_WEATHER = "the model's forecast weather and record"
OUTSIDE = (RECORD, KNOWN, WEATHER, FORECAST, FORECAST_WEATHER)
FEWEST_STATES = 20
# Tropical storms that have left the tropics move with the mid-latitude flow; scores are also given apart.
LATITUDE_BANDS = {"within 30 degrees of the equator": (0.0, 30.0), "poleward of 30 degrees": (30.0, 90.0)}


@dataclass(frozen=True)
class Signals:
    """Recordings and outcomes for the same storm-states, row for row."""

    states: pd.DataFrame
    blocks: np.ndarray
    """(state, block, channel, place)"""
    inputs: np.ndarray
    """(state, variable, place)"""
    forecast: np.ndarray
    """(state, variable, place)"""
    input_variables: np.ndarray


def signals_from(gathered: dict, records: list[dict]) -> Signals:
    """Join the gathered recordings to the storm-states they were made from, by name."""
    recorded = pd.DataFrame({key: gathered[key] for key in gathered if key != "input_variables" and np.ndim(gathered[key]) == 1})
    recorded["row"] = np.arange(len(recorded))
    states = pd.DataFrame(records).merge(recorded, on="name", how="inner")
    if states.empty:
        raise ValueError("None of the recordings belong to these storm-states")
    rows = states.row.to_numpy()
    states = states.assign(part=[part_of(time) for time in states.time])
    return Signals(
        states.reset_index(drop=True),
        np.asarray(gathered["blocks"])[rows],
        np.asarray(gathered["inputs"])[rows],
        np.asarray(gathered["forecast"])[rows],
        np.asarray(gathered["input_variables"]).astype(str),
    )


def _flat(values: np.ndarray) -> np.ndarray:
    return values.reshape(len(values), -1)


def read_from(signals: Signals, outcome: str) -> dict[str, np.ndarray]:
    """Each set of numbers an outcome might be read from: (state, number).

    The storm's own record goes with every one of them, so that none is ahead
    for knowing what the storm did before. The model's own forecast is offered
    only for what really happened; reading the model's forecast from itself
    would say nothing.
    """
    record = signals.states[list(OWN_RECORD)].to_numpy(dtype=float)
    known = known_measures(signals.inputs, signals.input_variables).to_numpy()
    sources = {
        RECORD: record,
        KNOWN: np.hstack([known, record]),
        WEATHER: np.hstack([_flat(as_read(signals.inputs)), record]),
    }
    if outcome in WHAT_HAPPENED:
        own_storm = signals.states[list(MODELS_OWN)].to_numpy(dtype=float)
        sources[FORECAST] = np.hstack([own_storm, record])
        sources[FORECAST_WEATHER] = np.hstack([_flat(as_read(signals.forecast)), own_storm, record])
    blocks = {
        f"block {block}": np.hstack([_flat(as_read(signals.blocks[:, block])), record])
        for block in range(signals.blocks.shape[1])
    }
    return {**sources, **blocks}


@dataclass(frozen=True)
class Skills:
    """How well one outcome is read from each source, on held-out storms."""

    outcome: str
    fitted_on: int
    tested_on: int
    straight: dict[str, Scored]
    curved: dict[str, Scored]
    best_outside: str
    """The outside reading that did best on the storms it was fitted on, each read by a fit that left it out."""
    beyond: dict[str, float]
    """For each block, the share it accounts for of what the best outside reading leaves unexplained."""
    nothing_to_find: float
    """The highest skill the best block's weighted sum reaches when the outcomes are shuffled."""
    by_latitude: dict[str, dict[str, float]]

    @property
    def best_block(self) -> str:
        return max(self.beyond, key=lambda label: self.straight[label].skill)


def _usable(signals: Signals, outcome: str) -> np.ndarray:
    """States with the outcome and everything the outside readings need."""
    needed = [outcome, *OWN_RECORD, *(MODELS_OWN if outcome in WHAT_HAPPENED else ())]
    return signals.states[needed].notna().all(axis=1).to_numpy()


def skills(signals: Signals, outcome: str, tested_on: str = "test") -> Skills:
    usable = _usable(signals, outcome)
    fit = usable & (signals.states.part == "fit").to_numpy()
    test = usable & (signals.states.part == tested_on).to_numpy()
    if min(fit.sum(), test.sum()) < FEWEST_STATES:
        raise ValueError(f"Too few storm-states with {outcome!r}: {fit.sum()} to fit on, {test.sum()} to test on")
    actual = signals.states[outcome].to_numpy(dtype=float)
    storms = signals.states.storm.to_numpy()
    sources = read_from(signals, outcome)
    outside = [label for label in sources if label in OUTSIDE]
    blocks = [label for label in sources if label not in OUTSIDE]

    def reading(numbers: np.ndarray, kind, fit_outcome=actual, test_outcome=actual) -> Scored:
        return scored(numbers[fit], fit_outcome[fit], storms[fit], numbers[test], test_outcome[test], kind)

    straight = {label: reading(numbers, STRAIGHT) for label, numbers in sources.items()}
    curved = {label: reading(numbers, CURVED) for label, numbers in sources.items()}

    def left_out(label: str, kind, found: Scored) -> np.ndarray:
        return read_leaving_storms_out(kind, sources[label][fit], actual[fit], storms[fit], found.strength)

    candidates = {
        **{f"{label}, weighted sum": (label, STRAIGHT, straight[label]) for label in outside},
        **{f"{label}, may bend": (label, CURVED, curved[label]) for label in outside},
    }
    held_out = {name: left_out(label, kind, found) for name, (label, kind, found) in candidates.items()}
    best_outside = max(held_out, key=lambda name: skill(held_out[name], actual[fit], actual[fit].mean()))
    label, _, found = candidates[best_outside]
    left_over = np.full(len(actual), np.nan)
    left_over[fit] = actual[fit] - held_out[best_outside]
    left_over[test] = actual[test] - read(found.reading, sources[label][test])
    beyond = {block: reading(sources[block], STRAIGHT, left_over, left_over).skill for block in blocks}

    best_block = max(blocks, key=lambda block: straight[block].skill)
    luck = skill_with_nothing_to_find(
        straight[best_block], sources[best_block][fit], actual[fit], storms[fit], sources[best_block][test], actual[test]
    )

    def skill_within(found: Scored, numbers: np.ndarray, where: np.ndarray) -> float:
        return skill(read(found.reading, numbers[where]), actual[where], found.reading.level)

    latitude = signals.states.lat.abs().to_numpy(dtype=float)
    by_latitude = {}
    for band, (nearest, farthest) in LATITUDE_BANDS.items():
        where = test & (latitude >= nearest) & (latitude < farthest)
        if where.sum() >= FEWEST_STATES and where.sum() < test.sum():
            by_latitude[band] = {
                "states": int(where.sum()),
                "best block": skill_within(straight[best_block], sources[best_block], where),
                "best outside": skill_within(found, sources[label], where),
            }
    return Skills(
        outcome, int(fit.sum()), int(test.sum()), straight, curved, best_outside, beyond, luck, by_latitude
    )


def _shown(result: Scored) -> str:
    return f"{result.skill:+.2f}{'*' if result.at_a_limit else ' '}"


def lines_for(found: Skills) -> list[str]:
    lines = [
        f"{OUTCOMES[found.outcome]} (fitted on {found.fitted_on} storm-states, tested on {found.tested_on})",
        f"  {'':40s} weighted sum   may bend   beyond the best outside reading",
    ]
    for label in found.straight:
        beyond = f"{found.beyond[label]:+10.2f}" if label in found.beyond else ""
        lines.append(f"  {label:40s} {_shown(found.straight[label]):>12s}  {_shown(found.curved[label]):>9s} {beyond}")
    lines += [
        f"  {'by luck alone, at the best block':40s} {found.nothing_to_find:+12.2f}",
        f"  best block: {found.best_block}; best outside reading: {found.best_outside}",
    ]
    lines += [
        f"  {band} ({scores['states']} storm-states): best block {scores['best block']:+.2f}, "
        f"best outside reading {scores['best outside']:+.2f}"
        for band, scores in found.by_latitude.items()
    ]
    return [*lines, ""]


def skill_lines(signals: Signals, tested_on: str = "test") -> list[str]:
    lines = []
    for outcome in OUTCOMES:
        if outcome not in signals.states:
            continue
        if signals.states[outcome].notna().any():
            lines += lines_for(skills(signals, outcome, tested_on))
        else:
            lines.append(f"{outcome}: no values for any storm-state; was it stored for this population?")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Score readings of storm outcomes from inside the model")
    parser.add_argument("gathered", type=Path)
    parser.add_argument("states", type=Path)
    parser.add_argument("--tested-on", default="test", choices=("test", "final"))
    args = parser.parse_args()
    with np.load(args.gathered) as stored:
        signals = signals_from({key: stored[key] for key in stored}, json.loads(args.states.read_text()))
    counts = signals.states.part.value_counts().to_dict()
    print(f"{len(signals.states)} storm-states: {counts}")
    print("Skill is the share of the outcome's spread accounted for on held-out storms; 0 is no skill.")
    print("* marks a fit that wanted to be held back more, or less, than anything tried.\n")
    print("\n".join(skill_lines(signals, args.tested_on)))


if __name__ == "__main__":
    main()
