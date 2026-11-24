"""Where the Sun is, and where the model is told it is."""

import re
from dataclasses import dataclass

import numpy as np

_J2000 = np.datetime64("2000-01-01T12:00:00")
_ONE_DAY = np.timedelta64(1, "D")
_SIX_HOURS = np.timedelta64(6, "h")


def _days_since_j2000(time) -> np.ndarray:
    return (np.asarray(time, dtype="datetime64[s]") - _J2000) / _ONE_DAY


def _declination_and_greenwich_hour_angle(time) -> tuple[np.ndarray, np.ndarray]:
    """Low-precision solar position from the Astronomical Almanac, in radians."""
    days = _days_since_j2000(time)
    mean_longitude = np.deg2rad(280.460 + 0.9856474 * days)
    mean_anomaly = np.deg2rad(357.528 + 0.9856003 * days)
    ecliptic_longitude = (
        mean_longitude
        + np.deg2rad(1.915) * np.sin(mean_anomaly)
        + np.deg2rad(0.020) * np.sin(2 * mean_anomaly)
    )
    obliquity = np.deg2rad(23.439 - 4e-7 * days)
    right_ascension = np.arctan2(
        np.cos(obliquity) * np.sin(ecliptic_longitude), np.cos(ecliptic_longitude)
    )
    declination = np.arcsin(np.sin(obliquity) * np.sin(ecliptic_longitude))
    sidereal_time = np.deg2rad(15.0 * (18.697374558 + 24.06570982441908 * days))
    return declination, sidereal_time - right_ascension


def cos_zenith(time, lat, lon) -> np.ndarray:
    """Cosine of the solar zenith angle, negative at night.

    ``time`` is UTC and may be a scalar or an array; ``lat`` and ``lon`` are 1D
    in degrees. The result has shape ``time.shape + (lat, lon)``.
    """
    declination, hour_angle = _declination_and_greenwich_hour_angle(time)
    declination = np.asarray(declination)[..., None, None]
    hour_angle = np.asarray(hour_angle)[..., None, None]
    lat_rad = np.deg2rad(np.asarray(lat))[:, None]
    lon_rad = np.deg2rad(np.asarray(lon))[None, :]
    return np.sin(lat_rad) * np.sin(declination) + np.cos(lat_rad) * np.cos(
        declination
    ) * np.cos(hour_angle + lon_rad)


def _times_within_step(start, step, samples: int) -> np.ndarray:
    step_seconds = step / np.timedelta64(1, "s")
    offsets = np.linspace(0.0, step_seconds, samples).astype("timedelta64[s]")
    return np.asarray(start, dtype="datetime64[s]") + offsets


def sunlight_over_step(start, lat, lon, step=_SIX_HOURS, samples: int = 25) -> np.ndarray:
    """Mean daylight (cosine zenith, zero at night) over one forecast step."""
    times = _times_within_step(start, step, samples)
    return np.clip(cos_zenith(times, lat, lon), 0.0, None).mean(axis=0)


# Cosine zenith with the Sun about six degrees below the horizon, the end of civil twilight.
_END_OF_TWILIGHT = -0.1


def highest_sun_over_step(start, lat, lon, step=_SIX_HOURS, samples: int = 25) -> np.ndarray:
    """The largest cosine zenith the Sun reaches during one forecast step."""
    times = _times_within_step(start, step, samples)
    return cos_zenith(times, lat, lon).max(axis=0)


def lowest_sun_over_step(start, lat, lon, step=_SIX_HOURS, samples: int = 25) -> np.ndarray:
    """The smallest cosine zenith the Sun reaches during one forecast step."""
    times = _times_within_step(start, step, samples)
    return cos_zenith(times, lat, lon).min(axis=0)


def below_twilight(start, lat, lon) -> np.ndarray:
    """Where the Sun is below the end of twilight at one instant."""
    return cos_zenith(start, lat, lon) < _END_OF_TWILIGHT


def dark_throughout_step(start, lat, lon, step=_SIX_HOURS, samples: int = 25) -> np.ndarray:
    """Where the Sun stays below twilight for a whole forecast step."""
    return highest_sun_over_step(start, lat, lon, step, samples) < _END_OF_TWILIGHT


@dataclass(frozen=True)
class ShiftedSun:
    """The Sun runs ``hours`` ahead of the true time, or behind it if negative."""

    hours: int


@dataclass(frozen=True)
class FrozenSun:
    """The Sun stays where it was when the forecast started."""


@dataclass(frozen=True)
class NightlessSun:
    """The Sun on another clock, but with no information once it is below twilight.

    Every place where the Sun is below the end of twilight sees the same value,
    so the model can no longer tell what time of night it is.
    """

    clock: "ShiftedSun | FrozenSun"


@dataclass(frozen=True)
class BlockwiseSun:
    """Chosen blocks of the model see the Sun on another clock; the rest see the true Sun.

    The model as a whole is told the true time. Only the Sun handed to the
    listed processing blocks differs, which shows which blocks use it.
    """

    clock: "ShiftedSun | NightlessSun"
    blocks: frozenset[int]


SunClock = ShiftedSun | FrozenSun | NightlessSun | BlockwiseSun

TRUE_SUN = ShiftedSun(hours=0)


def sun_time(clock: SunClock, start: np.datetime64, valid_time: np.datetime64) -> np.datetime64:
    """The time the Sun is computed for when the true time is ``valid_time``."""
    match clock:
        case ShiftedSun(hours=hours):
            return valid_time + np.timedelta64(hours, "h")
        case FrozenSun():
            return start
        case NightlessSun(clock=inner):
            return sun_time(inner, start, valid_time)
        case BlockwiseSun():
            return valid_time


def sun_as_seen(clock: SunClock, cos_zenith_field: np.ndarray) -> np.ndarray:
    """The Sun field the model is given under ``clock``, from the field for its time."""
    match clock:
        case NightlessSun():
            return np.maximum(cos_zenith_field, _END_OF_TWILIGHT)
        case _:
            return cos_zenith_field


def hours_moved(clock: SunClock) -> int | None:
    """How far ahead the Sun runs, for clocks that move it by a fixed amount."""
    match clock:
        case ShiftedSun(hours=hours):
            return hours
        case NightlessSun(clock=inner):
            return hours_moved(inner)
        case _:
            return None


def clock_label(clock: SunClock) -> str:
    match clock:
        case ShiftedSun(hours=0):
            return "true"
        case ShiftedSun(hours=hours):
            return f"shift{hours:+d}h"
        case FrozenSun():
            return "frozen"
        case NightlessSun(clock=inner):
            return f"{_NIGHTLESS_PREFIX}{clock_label(inner)}"
        case BlockwiseSun(clock=inner, blocks=blocks):
            return f"{clock_label(inner)}{_IN_BLOCKS}{'-'.join(str(block) for block in sorted(blocks))}"


_NIGHTLESS_PREFIX = "nightless_"
_IN_BLOCKS = "@blocks-"
_SHIFT_LABEL = re.compile(r"shift([+-]\d+)h")


def parse_clock(label: str) -> SunClock:
    if _IN_BLOCKS in label:
        inner, blocks = label.split(_IN_BLOCKS)
        return BlockwiseSun(
            clock=parse_clock(inner), blocks=frozenset(int(block) for block in blocks.split("-"))
        )
    if label.startswith(_NIGHTLESS_PREFIX):
        return NightlessSun(clock=parse_clock(label.removeprefix(_NIGHTLESS_PREFIX)))
    if label == "true":
        return TRUE_SUN
    if label == "frozen":
        return FrozenSun()
    if shift := _SHIFT_LABEL.fullmatch(label):
        return ShiftedSun(hours=int(shift.group(1)))
    raise ValueError(
        f"Unknown Sun clock {label!r}; expected 'true', 'frozen' or 'shift<+/-hours>h', "
        f"optionally prefixed with '{_NIGHTLESS_PREFIX}'"
    )
