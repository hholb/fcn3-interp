"""What moves the forecast where no sunlight falls?

Where it is dark under both the true and the fake Sun, a pure heat source
changes nothing. Two other uses of the Sun would show up there:

* A clock on the state: the model resets the weather to what is usual for the
  fake time. Its answer is the forecast started at the fake time, minus the
  forecast started at the true time.
* A clock on the rate: the state persists, but the model paces its night-time
  cooling by where the Sun is. Its answer is the 6-hour change forecast from
  the fake time, minus the 6-hour change forecast from the true time.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import xarray as xr

from fcn3_interp.daily_cycle import area_weights
from fcn3_interp.sun import (
    ShiftedSun,
    below_twilight,
    highest_sun_over_step,
    lowest_sun_over_step,
    parse_clock,
    sun_time,
)

_THREE_HOURS = np.timedelta64(3, "h")
_ONE_HOUR = np.timedelta64(1, "h")
_DEGREES_PER_HOUR = 15.0

# How far the Sun stays below the horizon through the step, under both clocks.
# This is also the distance in degrees of arc to the nearest place that sees the Sun.
DEPTH_BANDS_DEGREES = ((0, 6), (6, 12), (12, 20), (20, 30), (30, 45), (45, 60), (60, 90))
DEEP_NIGHT_DEGREES = 12.0

SIDES = ("evening", "morning")
PREDICTIONS = ("state_clock", "rate_clock")


@dataclass
class _Tally:
    weight: float = 0.0
    total: float = 0.0

    def add(self, values: np.ndarray, weights: np.ndarray) -> None:
        self.weight += float(weights.sum())
        self.total += float((weights * values).sum())

    @property
    def mean(self) -> float:
        return self.total / self.weight if self.weight > 0 else float("nan")


@dataclass(frozen=True)
class _Case:
    """One forecast pair, with what each kind of clock would have done instead."""

    observed: np.ndarray
    predicted: dict[str, np.ndarray]
    depth: np.ndarray
    evening: np.ndarray


def degrees_below_horizon(start, told, lat, lon) -> np.ndarray:
    highest = np.maximum(
        highest_sun_over_step(start, lat, lon), highest_sun_over_step(told, lat, lon)
    )
    return -np.degrees(np.arcsin(np.clip(highest, -1.0, 1.0)))


def _is_evening(start, lon) -> np.ndarray:
    """Whether the middle of the step falls between local noon and midnight."""
    middle = start + _THREE_HOURS
    utc_hour = (middle - middle.astype("datetime64[D]")) / _ONE_HOUR
    local_hour = (utc_hour + np.asarray(lon) / _DEGREES_PER_HOUR) % 24
    return (local_hour >= 12)[None, :]


def _cases(
    t2m: xr.DataArray, start_temperature: xr.DataArray, clock: str, baseline: str
) -> Iterator[_Case]:
    """Pairs of forecasts under ``clock`` and ``baseline`` from the same start.

    What a clock would have done is always taken from forecasts under the true Sun.
    """
    first_step = t2m.isel(lead_time=0)
    true_sun = first_step.sel(clock="true")
    reference = first_step.sel(clock=baseline)
    changed = first_step.sel(clock=clock)
    lat, lon = t2m.lat.values, t2m.lon.values
    starts = list(t2m.start.values)
    for start in starts:
        told = sun_time(parse_clock(clock), start, start)
        told_at_baseline = sun_time(parse_clock(baseline), start, start)
        depth = degrees_below_horizon(told_at_baseline, told, lat, lon)
        evening = _is_evening(start, lon)
        for member in t2m.member.values:
            here = true_sun.sel(start=start, member=member).values
            predicted = {}
            if told in starts:
                there = true_sun.sel(start=told, member=member).values
                warming_here = here - start_temperature.sel(start=start).values
                warming_there = there - start_temperature.sel(start=told).values
                predicted = {"state_clock": there - here, "rate_clock": warming_there - warming_here}
            observed = (
                changed.sel(start=start, member=member).values
                - reference.sel(start=start, member=member).values
            )
            yield _Case(observed, predicted, depth, evening)


@dataclass(frozen=True)
class NightBand:
    nearest_degrees: float
    farthest_degrees: float
    rms_change: float
    change: dict[str, float]
    """Mean change in kelvin on the evening and morning sides of the night."""
    state_clock: dict[str, float]
    rate_clock: dict[str, float]


def night_response(
    t2m: xr.DataArray,
    land: xr.DataArray,
    start_temperature: xr.DataArray,
    clock: str,
    baseline: str = "true",
    bands: tuple[tuple[float, float], ...] = DEPTH_BANDS_DEGREES,
) -> list[NightBand]:
    """Land 2 m temperature change in the dark, by how deep into the night a place is.

    ``t2m`` is (start, clock, member, lead_time, lat, lon) with a single lead and
    ``start_temperature`` is (start, lat, lon), the temperature each forecast began from.
    The change is the forecast under ``clock`` minus the one under ``baseline``.
    """
    on_land = area_weights(t2m.lat.values) * land.values

    def tallies() -> dict[str, list[_Tally]]:
        return {side: [_Tally() for _ in bands] for side in SIDES}

    squares = [_Tally() for _ in bands]
    seen = tallies()
    predicted = {name: tallies() for name in PREDICTIONS}

    for case in _cases(t2m, start_temperature, clock, baseline):
        sides = {"evening": case.evening, "morning": ~case.evening}
        for band, (nearest, farthest) in enumerate(bands):
            in_band = on_land * ((case.depth >= nearest) & (case.depth < farthest))
            squares[band].add(case.observed**2, in_band)
            for side, on_side in sides.items():
                seen[side][band].add(case.observed, in_band * on_side)
                for name, values in case.predicted.items():
                    predicted[name][side][band].add(values, in_band * on_side)

    def means(tally: dict[str, list[_Tally]], band: int) -> dict[str, float]:
        return {side: tally[side][band].mean for side in SIDES}

    return [
        NightBand(
            nearest_degrees=nearest,
            farthest_degrees=farthest,
            rms_change=float(np.sqrt(squares[band].mean)),
            change=means(seen, band),
            state_clock=means(predicted["state_clock"], band),
            rate_clock=means(predicted["rate_clock"], band),
        )
        for band, (nearest, farthest) in enumerate(bands)
    ]


@dataclass
class _Moments:
    """Weighted sums for the correlation and slope of observed against predicted."""

    sums: dict[str, float] = field(
        default_factory=lambda: dict.fromkeys(("w", "o", "p", "oo", "pp", "op"), 0.0)
    )

    def add(self, observed: np.ndarray, predicted: np.ndarray, weights: np.ndarray) -> None:
        for key, values in (
            ("w", 1.0),
            ("o", observed),
            ("p", predicted),
            ("oo", observed**2),
            ("pp", predicted**2),
            ("op", observed * predicted),
        ):
            self.sums[key] += float(np.sum(weights * values))

    def mean(self, of: str) -> float:
        return self.sums[of] / self.sums["w"]

    def _covariance(self, product: str, a: str, b: str) -> float:
        s = self.sums
        return s[product] / s["w"] - (s[a] / s["w"]) * (s[b] / s["w"])

    @property
    def correlation(self) -> float:
        spread = self._covariance("oo", "o", "o") * self._covariance("pp", "p", "p")
        return self._covariance("op", "o", "p") / np.sqrt(spread) if spread > 0 else float("nan")

    @property
    def slope(self) -> float:
        """How much of the predicted change shows up: 1 is all of it, 0 is none."""
        predicted_spread = self._covariance("pp", "p", "p")
        return self._covariance("op", "o", "p") / predicted_spread if predicted_spread > 0 else float("nan")


@dataclass(frozen=True)
class Match:
    correlation: float
    slope: float
    seen_mean: float
    """Mean change the model made, in kelvin."""
    predicted_mean: float
    """Mean change this kind of clock would have made."""


_NO_MATCH = Match(np.nan, np.nan, np.nan, np.nan)


def clocks_with_shared_night(t2m: xr.DataArray) -> list[str]:
    """Sun clocks moved by few enough hours that much of the night is dark under both."""
    hours = {
        str(label): parse_clock(str(label)).hours
        for label in t2m.clock.values
        if isinstance(parse_clock(str(label)), ShiftedSun)
    }
    return sorted((label for label, moved in hours.items() if 0 < abs(moved) <= 6), key=hours.get)


def deep_night_match(
    t2m: xr.DataArray,
    land: xr.DataArray,
    start_temperature: xr.DataArray,
    clock: str,
    baseline: str = "true",
) -> dict[str, Match]:
    """How well each kind of clock explains the change on land deep in the night."""
    on_land = area_weights(t2m.lat.values) * land.values
    moments = {name: _Moments() for name in PREDICTIONS}
    for case in _cases(t2m, start_temperature, clock, baseline):
        deep = on_land * (case.depth >= DEEP_NIGHT_DEGREES)
        for name, values in case.predicted.items():
            moments[name].add(case.observed, values, deep)
    return {
        name: Match(float(m.correlation), float(m.slope), m.mean("o"), m.mean("p"))
        if m.sums["w"] > 0
        else _NO_MATCH
        for name, m in moments.items()
    }


# Cosine zenith with the Sun 30 degrees above the horizon: daylight, and at
# least 36 degrees of arc from any place below twilight.
_HIGH_SUN = 0.5


REGION_LABELS = {
    "land_high_sun": "land, Sun high all step (input untouched, far from night)",
    "land_day": "land, above twilight at the start (input untouched)",
    "land_night": "land, below twilight at the start (input edited)",
    "ocean_day": "ocean, above twilight at the start (input untouched)",
    "ocean_night": "ocean, below twilight at the start (input edited)",
}


@dataclass(frozen=True)
class RegionChange:
    rms: float
    mean: float


def change_by_what_the_model_was_shown(
    t2m: xr.DataArray, land: xr.DataArray, clock: str, baseline: str = "true"
) -> dict[str, RegionChange]:
    """Change in 2 m temperature, split by whether a place's own Sun input was edited.

    A night-less Sun differs from the true one only below twilight. Change where
    the Sun is high all step comes from the Sun the model was shown elsewhere.
    """
    first_step = t2m.isel(lead_time=0)
    change = first_step.sel(clock=clock) - first_step.sel(clock=baseline)
    lat, lon = t2m.lat.values, t2m.lon.values
    area = area_weights(lat)
    on_land = land.values
    squares = {}
    totals = {}
    for start in t2m.start.values:
        told = sun_time(parse_clock(baseline), start, start)
        night_at_start = below_twilight(told, lat, lon)
        high_all_step = lowest_sun_over_step(told, lat, lon) > _HIGH_SUN
        regions = {
            "land_high_sun": on_land & high_all_step,
            "land_day": on_land & ~night_at_start,
            "land_night": on_land & night_at_start,
            "ocean_day": ~on_land & ~night_at_start,
            "ocean_night": ~on_land & night_at_start,
        }
        for member in t2m.member.values:
            field = change.sel(start=start, member=member).values
            for name, region in regions.items():
                squares.setdefault(name, _Tally()).add(field**2, area * region)
                totals.setdefault(name, _Tally()).add(field, area * region)
    return {
        name: RegionChange(rms=float(np.sqrt(squares[name].mean)), mean=totals[name].mean)
        for name in squares
    }
