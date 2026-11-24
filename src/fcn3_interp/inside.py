"""What a block computes with the Sun.

A block receives the Sun as a smooth whole-globe pattern, positive by day and
negative by night. Inside, a linear step mixes it with the weather, a
nonlinear step follows, and a second linear step writes the result back.

We give one block the moved Sun, record how three of its layers change, and
ask which kind of pattern explains the change best:

* a dipole: the Sun's raw pattern, passed along unchanged in kind;
* daylight: zero wherever the Sun is down, which needs a nonlinear step;
* daylight on land only, which also needs the block to know where land is.

The arithmetic works on any array type with ``@``, ``*`` and ``sum``, so the
large sums can run on a GPU while this module stays testable with NumPy.
"""

from dataclasses import dataclass, field

import numpy as np

from fcn3_interp.sun import cos_zenith, sun_time, sunlight_over_step, SunClock

LAYERS = ("before_nonlinearity", "after_nonlinearity", "written")
FAMILIES = {"dipole": slice(0, 4), "daylight": slice(4, 8), "daylight_on_land": slice(8, 12)}
_EVERY_PREDICTOR = slice(0, 12)
_STEP_INSTANTS_HOURS = (0, 6)
_DAYLIGHT_INSTANTS_HOURS = (0, 3, 6)
_LATITUDE_NUDGE = 0.1


def gaussian_grid(latitudes: int, longitudes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Latitudes (north first), longitudes and area weights of the model's internal grid."""
    nodes, weights = np.polynomial.legendre.leggauss(latitudes)
    lat = np.degrees(np.arcsin(nodes))[::-1]
    lon = np.arange(longitudes) * (360.0 / longitudes)
    area = np.repeat(weights[::-1] / weights.sum(), longitudes) / longitudes
    return lat, lon, area


def _northward_slope(time, lat, lon) -> np.ndarray:
    """How fast the Sun's height changes going north: the other half of a local view of it."""
    north = cos_zenith(time, lat + _LATITUDE_NUDGE, lon)
    south = cos_zenith(time, lat - _LATITUDE_NUDGE, lon)
    return (north - south) / (2 * _LATITUDE_NUDGE)


def _sun_patterns(time, lat, lon, land) -> np.ndarray:
    """Twelve candidate patterns for one Sun position, as [pattern, lat, lon]."""
    at = [time + np.timedelta64(hours, "h") for hours in _STEP_INSTANTS_HOURS]
    dipole = [cos_zenith(t, lat, lon) for t in at] + [_northward_slope(t, lat, lon) for t in at]
    daylight = [
        np.clip(cos_zenith(time + np.timedelta64(hours, "h"), lat, lon), 0.0, None)
        for hours in _DAYLIGHT_INSTANTS_HOURS
    ] + [sunlight_over_step(time, lat, lon)]
    return np.stack([*dipole, *daylight, *(land * pattern for pattern in daylight)])


def predictors(clock: SunClock, start: np.datetime64, lat, lon, land) -> np.ndarray:
    """How each candidate pattern changes when the Sun moves from the true clock to ``clock``.

    Returns [pattern, place] with places flattened row by row.
    """
    moved = _sun_patterns(sun_time(clock, start, start), lat, lon, land)
    true = _sun_patterns(start, lat, lon, land)
    return (moved - true).reshape(moved.shape[0], -1).astype(np.float32)


def sufficient_statistics(change, patterns, area, night):
    """Everything later fits need from one forecast, as four small arrays.

    ``change`` is [channel, place], ``patterns`` is [pattern, place], and
    ``area`` and ``night`` are per place. Works for NumPy arrays and for tensors.
    """
    weighted = patterns * area
    squared = change * change
    return (
        weighted @ patterns.T,
        weighted @ change.T,
        (squared * area).sum(axis=1),
        (squared * (area * night)).sum(axis=1),
    )


@dataclass
class Tally:
    """Sums over forecasts for one layer of one block."""

    gram: np.ndarray = field(default_factory=lambda: np.zeros((12, 12)))
    cross: np.ndarray | None = None
    total: np.ndarray | None = None
    at_night: np.ndarray | None = None

    def add(self, gram, cross, total, at_night) -> None:
        self.gram = self.gram + np.asarray(gram, dtype=float)
        self.cross = np.asarray(cross, dtype=float) + (0 if self.cross is None else self.cross)
        self.total = np.asarray(total, dtype=float) + (0 if self.total is None else self.total)
        self.at_night = np.asarray(at_night, dtype=float) + (0 if self.at_night is None else self.at_night)

    def explained_by_channel(self, patterns: slice) -> np.ndarray:
        """Energy of each channel's change that the chosen patterns account for."""
        cross = self.cross[patterns]
        return np.einsum("kc,kc->c", cross, np.linalg.pinv(self.gram[patterns, patterns]) @ cross)

    def explained(self, patterns: slice) -> float:
        """Share of the layer's whole change the chosen patterns account for."""
        return float(self.explained_by_channel(patterns).sum() / self.total.sum())

    @property
    def night_share(self) -> float:
        """Share of the change that falls where it is dark under both Suns."""
        return float(self.at_night.sum() / self.total.sum())

    @property
    def channels_involved(self) -> float:
        """How many channels the change is spread over, counting equal shares as one each."""
        return float(self.total.sum() ** 2 / (self.total**2).sum())

    def best_family_shares(self) -> dict[str, float]:
        """Share of the change in channels best explained by each kind of pattern."""
        by_family = np.stack([self.explained_by_channel(patterns) for patterns in FAMILIES.values()])
        best = by_family.argmax(axis=0)
        return {
            name: float(self.total[best == index].sum() / self.total.sum())
            for index, name in enumerate(FAMILIES)
        }


def summary(tallies: dict[int, dict[str, Tally]]) -> dict:
    """Plain numbers for every block and layer, ready to store or print."""
    return {
        str(block): {
            layer: {
                "explained": {name: tally.explained(patterns) for name, patterns in FAMILIES.items()}
                | {"all": tally.explained(_EVERY_PREDICTOR)},
                "best_family_shares": tally.best_family_shares(),
                "night_share": tally.night_share,
                "channels": int(tally.total.size),
                "channels_involved": tally.channels_involved,
            }
            for layer, tally in layers.items()
        }
        for block, layers in tallies.items()
    }


_LAYER_NAMES = {
    "before_nonlinearity": "before the nonlinear step",
    "after_nonlinearity": "after the nonlinear step",
    "written": "written back",
}


def summary_lines(blocks: dict) -> list[str]:
    lines = [
        "Share of each layer's change, when one block is given the moved Sun, explained by each kind of pattern.",
        "block | layer                     | dipole | daylight | daylight on land |  all | at night | channels involved",
    ]
    for block, layers in blocks.items():
        for layer, numbers in layers.items():
            explained = numbers["explained"]
            lines.append(
                f"{block:>5} | {_LAYER_NAMES[layer]:<25} | {explained['dipole']:>6.2f} | {explained['daylight']:>8.2f} | "
                f"{explained['daylight_on_land']:>16.2f} | {explained['all']:>4.2f} | {numbers['night_share']:>8.2f} | "
                f"{numbers['channels_involved']:>6.0f} of {numbers['channels']}"
            )
    return lines


# ---------------------------------------------------------------------------
# Following single units
# ---------------------------------------------------------------------------

SUN_HEIGHT_EDGES = np.linspace(-1.0, 1.0, 41)
SURFACES = ("land", "ocean")
_DEGREES_PER_HOUR = 15.0


def leading_units(tally: Tally, count: int) -> list[tuple[int, float]]:
    """The units that carry most of a layer's change, with each one's share of it."""
    order = np.argsort(-tally.total)[:count]
    return [(int(unit), float(tally.total[unit] / tally.total.sum())) for unit in order]


def dipole_weights(tally: Tally, unit: int) -> np.ndarray:
    """How a unit's change follows the Sun's raw pattern: at the start and end of the step, then its slopes."""
    patterns = FAMILIES["dipole"]
    return np.linalg.pinv(tally.gram[patterns, patterns]) @ tally.cross[patterns][:, unit]


@dataclass(frozen=True)
class SunReading:
    hours_into_step: float
    """Which moment's Sun the unit follows: 0 is the start of the forecast step, 6 its end."""
    rises_with_sun: bool


def sun_reading(weight_at_start: float, weight_at_end: float) -> SunReading:
    """Read a unit's two weights on the Sun as one Sun at some moment of the step.

    The Sun six hours later is the same daily wave a quarter turn on, so a mix
    of the two is that wave at an angle in between.
    """
    angle = np.degrees(np.arctan2(weight_at_end, weight_at_start))
    rises = abs(angle) <= 90.0
    if not rises:
        angle = angle - 180.0 if angle > 0 else angle + 180.0
    return SunReading(hours_into_step=float(angle / _DEGREES_PER_HOUR), rises_with_sun=bool(rises))


@dataclass
class ResponseCurve:
    """A unit's average activity at each height of the Sun, over land and over ocean."""

    weight: np.ndarray = field(default_factory=lambda: np.zeros((2, SUN_HEIGHT_EDGES.size - 1)))
    total: np.ndarray = field(default_factory=lambda: np.zeros((2, SUN_HEIGHT_EDGES.size - 1)))

    def add(self, sun_height: np.ndarray, activity: np.ndarray, area: np.ndarray, land: np.ndarray) -> None:
        bins = np.clip(np.digitize(sun_height, SUN_HEIGHT_EDGES) - 1, 0, self.weight.shape[1] - 1)
        for row, on_surface in enumerate((land, ~land)):
            weights = area * on_surface
            self.weight[row] += np.bincount(bins, weights=weights, minlength=self.weight.shape[1])
            self.total[row] += np.bincount(bins, weights=weights * activity, minlength=self.weight.shape[1])

    def means(self) -> dict[str, list[float | None]]:
        with np.errstate(invalid="ignore", divide="ignore"):
            means = self.total / self.weight
        return {
            surface: [float(value) if np.isfinite(value) else None for value in means[row]]
            for row, surface in enumerate(SURFACES)
        }


def write_destinations(write: np.ndarray, levels: list[str], channels_per_level: int) -> dict[str, float]:
    """Share of a unit's write going to each pressure level's channels and to the surface channels.

    The model keeps one group of channels per pressure level, in order, then the surface group.
    """
    energy = np.asarray(write, dtype=float) ** 2
    atmosphere = energy[: len(levels) * channels_per_level].reshape(len(levels), channels_per_level).sum(axis=1)
    shares = {level: float(amount / energy.sum()) for level, amount in zip(levels, atmosphere)}
    return shares | {"surface": float(energy[len(levels) * channels_per_level :].sum() / energy.sum())}


def _mean_where(curve: dict, surface: str, lowest: float, highest: float) -> float:
    centres = (SUN_HEIGHT_EDGES[:-1] + SUN_HEIGHT_EDGES[1:]) / 2
    values = [v for v, centre in zip(curve[surface], centres) if v is not None and lowest <= centre < highest]
    return float(np.mean(values)) if values else float("nan")


def unit_lines(blocks: dict) -> list[str]:
    lines = [
        "The units that carry most of the Sun's change after the nonlinear step.",
        "Activity is each unit's average output over land, with the Sun well down and well up.",
        "block | unit | share | follows the Sun at | direction | Sun down | Sun up | writes mostly to",
    ]
    for block, units in blocks.items():
        for unit in units:
            destinations = sorted(unit["writes"].items(), key=lambda item: -item[1])[:3]
            lines.append(
                f"{block:>5} | {unit['unit']:>4} | {unit['share_of_change']:>5.2f} | "
                f"{unit['reads_hours_into_step']:>+5.1f} h into step | "
                f"{'rises' if unit['rises_with_sun'] else 'falls':>9} | "
                f"{_mean_where(unit['activity'], 'land', -1.0, -0.3):>8.2f} | "
                f"{_mean_where(unit['activity'], 'land', 0.5, 1.0):>6.2f} | "
                + ", ".join(f"{name} {share:.2f}" for name, share in destinations)
            )
    return lines


# ---------------------------------------------------------------------------
# Choosing units to switch
# ---------------------------------------------------------------------------

UNIT_KINDS = ("night", "daylight on land", "daylight")
_WELL_UP = 0.5
_WELL_DOWN = -0.5
_LAND_ONLY_FACTOR = 3.0
_SILENT = 0.02


def unit_kind(unit: dict) -> str:
    """What a followed unit responds to, from its average activity at each height of the Sun."""
    if not unit["rises_with_sun"]:
        return "night"
    on_land = _mean_where(unit["activity"], "land", _WELL_UP, 1.0)
    on_ocean = _mean_where(unit["activity"], "ocean", _WELL_UP, 1.0)
    return "daylight on land" if on_land > _LAND_ONLY_FACTOR * max(on_ocean, _SILENT) else "daylight"


def unit_choices(blocks: dict, singles_per_block: int) -> list[dict]:
    """The units to switch one at a time, then together by kind, then all at once.

    ``blocks`` maps each block to its followed units, leading unit first.
    """
    followed = [(int(block), unit) for block, units in blocks.items() for unit in units]
    singles = [
        {"name": f"block {block} unit {unit['unit']}", "units": [[int(block), unit["unit"]]]}
        for block, units in blocks.items()
        for unit in units[:singles_per_block]
    ]
    by_kind = [
        {"name": f"all {kind} units", "units": [[block, unit["unit"]] for block, unit in followed if unit_kind(unit) == kind]}
        for kind in UNIT_KINDS
    ]
    everything = {"name": "all followed units", "units": [[block, unit["unit"]] for block, unit in followed]}
    return [*singles, *(choice for choice in by_kind if choice["units"]), everything]


# ---------------------------------------------------------------------------
# Ranking units by what they write
# ---------------------------------------------------------------------------
#
# A block's write is a fixed linear map of its units' activity, so the change
# in the write splits exactly into one piece per unit. A unit's share is how
# much of the whole change its piece accounts for. Shares sum to 1; a pair of
# units whose pieces cancel shows up as one large positive and one large
# negative share.


def write_pieces(change_in_activity, write_weights, area):
    """Each unit's part of the change in a block's write, and the size of the whole change.

    ``change_in_activity`` is [unit, place], ``write_weights`` is [channel, unit]
    and ``area`` is per place. Works for NumPy arrays and for tensors. Returns
    one number per unit and one number for the whole; dividing gives shares.
    """
    change_in_write = write_weights @ change_in_activity
    seen_by_each_unit = write_weights.T @ change_in_write
    per_unit = (change_in_activity * seen_by_each_unit * area).sum(axis=1)
    whole = ((change_in_write * change_in_write) * area).sum()
    return per_unit, whole


@dataclass
class WriteRanking:
    """Units of one block ranked by their share of the change in what the block writes."""

    per_unit: np.ndarray | None = None
    whole: float = 0.0

    def add(self, per_unit, whole) -> None:
        self.per_unit = np.asarray(per_unit, dtype=float) + (0 if self.per_unit is None else self.per_unit)
        self.whole += float(whole)

    @property
    def shares(self) -> np.ndarray:
        return self.per_unit / self.whole

    def leading(self, count: int) -> list[int]:
        """The units with the largest shares in either direction, largest first."""
        return [int(unit) for unit in np.argsort(-np.abs(self.shares))[:count]]


def ladder(units: int) -> list[int]:
    """How many leading units to swap at each rung: 1, 2, 4, ... and finally all of them."""
    rungs = [2**power for power in range(units.bit_length()) if 2**power < units]
    return [*rungs, units]


def ladder_lines(found: dict) -> list[str]:
    whole = found["whole"]
    lines = [
        "Share of the response to a moved Sun carried by each block's leading units, ranked by what they write.",
        f"Whole response: sunlit land {whole['sunlit']['rms']:.2f} K RMS; land deep in the night {whole['dark']['rms']:.2f} K RMS.",
    ]
    for block, numbers in found["blocks"].items():
        leading = ", ".join(f"{unit['unit']} ({unit['share']:+.2f})" for unit in numbers["ranked"][:8])
        lines += [
            "",
            f"Block {block}: leading units and their share of the block's write: {leading}",
            "units swapped | sunlit: alone | lost | dark: alone | lost",
            *(
                f"{rung['units']:>13} | {rung['alone']['sunlit']['share']:>13.2f} | {1 - rung['frozen']['sunlit']['share']:>4.2f} | "
                f"{rung['alone']['dark']['share']:>11.2f} | {1 - rung['frozen']['dark']['share']:>4.2f}"
                for rung in numbers["ladder"]
            ),
        ]
    return lines
