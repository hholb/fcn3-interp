"""Which weather round a storm is exchanged for another storm's before the model sees it.

Swapping what blocks add says where in the model a storm's motion is held.
It does not say which weather the motion is worked out from. Here the
recipient's step is taken from its own starting weather with some of it,
round its centre, replaced by the donor's from round the donor's centre: all
of it within reach, only what is at the storm, only what is round it, or
round it one kind of weather at a time.

What is swapped round the storm is swapped a second time with weather from
well to the east of the donor, which knows nothing of the donor's storm.
What is swapped at the storm has no such control: weather from elsewhere laid
over the centre leaves no storm to follow.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import re

import numpy as np

from fcn3_interp.swaps import AWAY, ELSEWHERE_KM, EVERYWHERE, FROM_ELSEWHERE, NEAR, Window, reach

WINDS_LOW = "the winds low down"
WINDS_MIDDLE = "the winds at middle heights"
WINDS_HIGH = "the winds high up"
PRESSURE_AND_HEIGHTS = "the pressure and heights"
TEMPERATURE = "the temperature"
MOISTURE = "the moisture"
KINDS = (WINDS_LOW, WINDS_MIDDLE, WINDS_HIGH, PRESSURE_AND_HEIGHTS, TEMPERATURE, MOISTURE)
EVERY_KIND = frozenset(KINDS)

# A storm is usually taken to be steered by the winds from 850 to 200 hPa. They are split
# here so that the layer the model leans on can be told: up to 850 hPa is low, 700 to 400
# hPa is the middle, 300 hPa and above is high.
_HIGHEST_LOW_HPA = 850
_HIGHEST_MIDDLE_HPA = 400
_AT_THE_SURFACE = {
    "u10m": WINDS_LOW,
    "v10m": WINDS_LOW,
    "u100m": WINDS_LOW,
    "v100m": WINDS_LOW,
    "msl": PRESSURE_AND_HEIGHTS,
    "t2m": TEMPERATURE,
    "tcwv": MOISTURE,
}
_ON_A_LEVEL = re.compile(r"([uvztq])(\d+)")
_NOT_WIND = {"z": PRESSURE_AND_HEIGHTS, "t": TEMPERATURE, "q": MOISTURE}


def _winds_at(hpa: int) -> str:
    if hpa >= _HIGHEST_LOW_HPA:
        return WINDS_LOW
    return WINDS_MIDDLE if hpa >= _HIGHEST_MIDDLE_HPA else WINDS_HIGH


def kind_of(field: str) -> str:
    """Which kind of weather one of the model's fields is."""
    if field in _AT_THE_SURFACE:
        return _AT_THE_SURFACE[field]
    on_a_level = _ON_A_LEVEL.fullmatch(field)
    if on_a_level is None:
        raise ValueError(f"Cannot tell what kind of weather the field {field!r} is")
    quantity, hpa = on_a_level[1], int(on_a_level[2])
    return _winds_at(hpa) if quantity in "uv" else _NOT_WIND[quantity]


@dataclass(frozen=True)
class WeatherSwap:
    label: str
    where: str = EVERYWHERE
    """Whether weather is swapped everywhere the swap reaches, only at the storm or only round it."""
    kinds: frozenset[str] = EVERY_KIND
    taken_km_east: float = 0.0
    """How far east of the donor's storm its weather is taken from."""


ALL_WITHIN_REACH = WeatherSwap("all the weather within reach")
AT_THE_STORM = WeatherSwap("the weather at the storm", where=NEAR)
WITH_NO_CONTROL = (ALL_WITHIN_REACH.label, AT_THE_STORM.label)
_ROUND_THE_STORM = (
    ("the weather round the storm", EVERY_KIND),
    *((f"{kind} round the storm", frozenset({kind})) for kind in KINDS),
)


def _beside_its_control(label: str, kinds: frozenset[str]) -> tuple[WeatherSwap, WeatherSwap]:
    """Weather swapped round the storm, and the same taking it from where the donor's storm is not."""
    return (
        WeatherSwap(label, AWAY, kinds),
        WeatherSwap(f"{label}{FROM_ELSEWHERE}", AWAY, kinds, taken_km_east=ELSEWHERE_KM),
    )


_BESIDE_THEIR_CONTROLS = tuple(_beside_its_control(label, kinds) for label, kinds in _ROUND_THE_STORM)
WEATHER_ROUND_THE_STORM = "weather-round-the-storm"
WEATHER_SWAP_SETS: dict[str, tuple[WeatherSwap, ...]] = {
    WEATHER_ROUND_THE_STORM: (
        ALL_WITHIN_REACH,
        AT_THE_STORM,
        *(swap for beside in _BESIDE_THEIR_CONTROLS for swap in beside),
    ),
}
WEATHER_CONTROLS: dict[str, str] = {swap.label: control.label for swap, control in _BESIDE_THEIR_CONTROLS}


@dataclass(frozen=True)
class WeatherRound:
    """A storm's starting weather, and the windows a swap cuts from it or lays into it."""

    fields: np.ndarray
    """(field, row, column)."""
    names: Sequence[str]
    windows: dict[float, Window]
    """By how far east of the storm each lies."""


def _inside(fields: np.ndarray, window: Window) -> np.ndarray:
    return fields[:, window.rows][:, :, window.columns]


def weather_given(own: WeatherRound, donors: WeatherRound, swap: WeatherSwap) -> np.ndarray:
    """The recipient's (field, row, column) weather with the swap made: the donor's laid centre on centre over its own."""
    into, taken = own.windows[0.0], donors.windows[swap.taken_km_east]
    swapped = np.array([kind_of(name) in swap.kinds for name in own.names])
    weight = swapped[:, None, None] * reach(into, swap.where)
    kept = _inside(own.fields, into)
    given = own.fields.copy()
    given[:, into.rows, into.columns] = kept + weight * (_inside(donors.fields, taken) - kept)
    return given
