"""Read an outcome from many numbers, and say how well the reading holds on other storms.

Two kinds of reading are fitted. A straight one is a weighted sum of the
numbers. A curved one may bend: it reads a state by its likeness to the states
it was fitted on, so it can pick up quantities that no weighted sum gives, such
as the strength of a wind from its two components. Comparing what the model
carries with the starting weather is fair only if the weather gets a curved
reading too.

Both are ridge regressions worked through the likeness of states to each
other, so their cost grows with the number of states and not of numbers. The
likeness is worked out once for a set of states and serves every outcome and
every strength tried on them.
"""

from dataclasses import dataclass

import numpy as np

# Tried from gentlest to firmest; the fit is held back by the one that does best on storms left out.
STRENGTHS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)
FOLDS = 5
SHUFFLES = 20


@dataclass(frozen=True)
class Reading:
    """A fitted reading of an outcome from a state's numbers."""

    centre: np.ndarray
    scale: np.ndarray
    fitted_on: np.ndarray
    """The states the reading was fitted on, centred and scaled."""
    shares: np.ndarray
    """How much each of those states counts for."""
    level: float
    width: float | None = None
    """How alike two states must be to count as near, for a curved reading; none for a straight one."""

    @property
    def weights(self) -> np.ndarray:
        """A straight reading's weight on each number, for numbers centred and scaled as above."""
        if self.width is not None:
            raise ValueError("A curved reading has no one weight for each number")
        return self.fitted_on.T @ self.shares


def _scaled(features: np.ndarray, centre: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (np.asarray(features, dtype=float) - centre) / scale


def _squared_distances(one: np.ndarray, other: np.ndarray) -> np.ndarray:
    distances = (one**2).sum(axis=1)[:, None] + (other**2).sum(axis=1)[None, :] - 2.0 * one @ other.T
    return np.maximum(distances, 0.0)


def _likeness(one: np.ndarray, other: np.ndarray, width: float | None) -> np.ndarray:
    """How alike each state of one set is to each of another: straight, or falling off with distance."""
    if width is None:
        return one @ other.T
    return np.exp(-_squared_distances(one, other) / (2.0 * width**2))


def _typical_distance(scaled: np.ndarray) -> float:
    distances = _squared_distances(scaled, scaled)
    apart = distances[np.triu_indices(len(scaled), k=1)]
    return float(np.sqrt(np.median(apart))) if apart.size and np.median(apart) > 0 else 1.0


@dataclass(frozen=True)
class Likeness:
    """What a fit needs from the states it is fitted on, whatever the outcome and however firmly it is held back."""

    centre: np.ndarray
    scale: np.ndarray
    scaled: np.ndarray
    width: float | None
    sizes: np.ndarray
    directions: np.ndarray
    """The likeness of the states to each other, taken apart: directions @ diag(sizes) @ directions.T."""


def likeness_among(features: np.ndarray, curved: bool) -> Likeness:
    features = np.asarray(features, dtype=float)
    centre, scale = features.mean(axis=0), features.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    scaled = _scaled(features, centre, scale)
    width = _typical_distance(scaled) if curved else None
    sizes, directions = np.linalg.eigh(_likeness(scaled, scaled, width))
    return Likeness(centre, scale, scaled, width, np.maximum(sizes, 0.0), directions)


def reading_from(likeness: Likeness, outcome: np.ndarray, strength: float) -> Reading:
    """The reading of ``outcome`` from states whose likeness is known, held back by ``strength``."""
    outcome = np.asarray(outcome, dtype=float)
    held_back = strength * likeness.sizes.mean()
    along = likeness.directions.T @ (outcome - outcome.mean())
    shares = likeness.directions @ (along / (likeness.sizes + held_back))
    return Reading(likeness.centre, likeness.scale, likeness.scaled, shares, float(outcome.mean()), likeness.width)


@dataclass(frozen=True)
class Kind:
    """A kind of reading: straight or curved. Calling it fits one."""

    curved: bool

    def __call__(self, features: np.ndarray, outcome: np.ndarray, strength: float) -> Reading:
        return reading_from(likeness_among(features, self.curved), outcome, strength)


STRAIGHT, CURVED = Kind(curved=False), Kind(curved=True)


def fitted(features: np.ndarray, outcome: np.ndarray, strength: float) -> Reading:
    """The weighted sum that best reads ``outcome`` from ``features`` (state, number), held back by ``strength``."""
    return STRAIGHT(features, outcome, strength)


def fitted_curved(features: np.ndarray, outcome: np.ndarray, strength: float) -> Reading:
    """A reading that may bend, held back by ``strength``."""
    return CURVED(features, outcome, strength)


def read(reading: Reading, features: np.ndarray) -> np.ndarray:
    scaled = _scaled(features, reading.centre, reading.scale)
    return _likeness(scaled, reading.fitted_on, reading.width) @ reading.shares + reading.level


def skill(read_values: np.ndarray, outcome: np.ndarray, level: float) -> float:
    """The share of the outcome's spread the reading accounts for, against always saying ``level``.

    One is perfect, zero is no better than the level, and it is negative when worse.
    """
    outcome = np.asarray(outcome, dtype=float)
    spread = np.sum((outcome - level) ** 2)
    return float(1.0 - np.sum((outcome - read_values) ** 2) / spread) if spread > 0 else float("nan")


def folds_by_storm(storms: np.ndarray, folds: int = FOLDS) -> np.ndarray:
    """Which fold each state falls in, with all of a storm's states in one fold."""
    names = np.unique(storms)
    fold_of = {name: index % folds for index, name in enumerate(names)}
    return np.array([fold_of[name] for name in storms])


def read_leaving_storms_out_at(fit: Kind, features, outcome, storms, strengths) -> dict[float, np.ndarray]:
    """For each strength, each state read by a fit that never saw its storm."""
    features, outcome = np.asarray(features), np.asarray(outcome, dtype=float)
    fold = folds_by_storm(np.asarray(storms))
    read_values = {strength: np.empty(len(outcome)) for strength in strengths}
    for left_out in np.unique(fold):
        inside = fold != left_out
        likeness = likeness_among(features[inside], fit.curved)
        for strength in strengths:
            read_values[strength][~inside] = read(reading_from(likeness, outcome[inside], strength), features[~inside])
    return read_values


def read_leaving_storms_out(fit: Kind, features, outcome, storms, strength: float) -> np.ndarray:
    """Each state read by a fit that never saw its storm: what the reading is worth on the states it was fitted on."""
    return read_leaving_storms_out_at(fit, features, outcome, storms, (strength,))[strength]


def best_strength(features, outcome, storms, fit: Kind = STRAIGHT, strengths=STRENGTHS) -> float:
    """How firmly to hold the fit back, chosen on storms left out of it in turn."""
    outcome = np.asarray(outcome, dtype=float)
    left_out = read_leaving_storms_out_at(fit, features, outcome, storms, strengths)
    return max(strengths, key=lambda strength: skill(left_out[strength], outcome, outcome.mean()))


@dataclass(frozen=True)
class Scored:
    reading: Reading
    strength: float
    skill: float
    """On the test states, which took no part in the fit."""

    @property
    def at_a_limit(self) -> bool:
        """Whether the fit wanted to be held back more, or less, than anything tried."""
        return self.strength in (STRENGTHS[0], STRENGTHS[-1])


def scored(fit_features, fit_outcome, fit_storms, test_features, test_outcome, fit: Kind = STRAIGHT) -> Scored:
    """Fit on one set of storms and score on another."""
    strength = best_strength(fit_features, fit_outcome, fit_storms, fit)
    reading = fit(fit_features, fit_outcome, strength)
    return Scored(reading, strength, skill(read(reading, test_features), test_outcome, reading.level))


def shuffled(outcome: np.ndarray, storms: np.ndarray, seed: int) -> np.ndarray:
    """The outcomes dealt out again among the states, storm by storm.

    The storms are put in a random order and their outcomes handed down the
    list of states in that order, so a storm's states keep each other's
    company as far as the storms' sizes allow.
    """
    outcome, storms = np.asarray(outcome), np.asarray(storms)
    names = np.unique(storms)
    dealt = np.concatenate([outcome[storms == name] for name in np.random.default_rng(seed).permutation(names)])
    again = np.empty_like(outcome)
    again[np.concatenate([np.flatnonzero(storms == name) for name in names])] = dealt
    return again


def skill_with_nothing_to_find(
    found: Scored,
    fit_features,
    fit_outcome,
    fit_storms,
    test_features,
    test_outcome,
    fit: Kind = STRAIGHT,
    shuffles: int = SHUFFLES,
) -> float:
    """The highest skill among fits made after shuffling the outcomes: what luck alone can reach."""
    likeness = likeness_among(fit_features, fit.curved)
    alike = _likeness(_scaled(test_features, likeness.centre, likeness.scale), likeness.scaled, likeness.width)

    def one(seed: int) -> float:
        reading = reading_from(likeness, shuffled(fit_outcome, fit_storms, seed), found.strength)
        return skill(alike @ reading.shares + reading.level, test_outcome, reading.level)

    return max(one(seed) for seed in range(shuffles))
