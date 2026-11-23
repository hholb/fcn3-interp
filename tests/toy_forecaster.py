"""Stand-in weather models with known answers to "how do you use the Sun?"."""

from collections.abc import Callable

import numpy as np
import xarray as xr

from fcn3_interp.rollout import STATE_DIMS
from fcn3_interp.sun import cos_zenith, sunlight_over_step

LAT = np.linspace(90.0, -90.0, 19)
LON = np.arange(0.0, 360.0, 10.0)
LAND = xr.DataArray(
    np.broadcast_to(LON < 180.0, (LAT.size, LON.size)).copy(),
    dims=("lat", "lon"),
    coords={"lat": LAT, "lon": LON},
)

_EPOCH = np.datetime64("2020-01-01T00")
_SIX_HOURS = np.timedelta64(6, "h")
_THREE_HOURS = np.timedelta64(3, "h")
_RESTING_K = 280.0
_MEMORY = 0.5
_WARMING_K = np.where(LAND.values, 10.0, 0.5)
_NOISE_K = 0.05

# How the next temperature follows from the current one, the time the model is
# told, and the time on a clock carried in the model's own state.
Physics = Callable[[np.ndarray, np.datetime64, np.datetime64], np.ndarray]


def heated_by_the_sun(t2m, told, remembered) -> np.ndarray:
    """The state persists and daylight over the coming step warms it."""
    return _RESTING_K + _MEMORY * (t2m - _RESTING_K) + _WARMING_K * sunlight_over_step(told, LAT, LON)


def relabelled_by_the_sun(t2m, told, remembered) -> np.ndarray:
    """The state is replaced by the usual temperature for the time the Sun implies.

    The cycle peaks mid-afternoon and keeps running through the night, so it
    responds to the Sun's position even where no sunlight falls.
    """
    return _RESTING_K + _WARMING_K * cos_zenith(told + _THREE_HOURS, LAT, LON)


def keeps_its_own_clock(t2m, told, remembered) -> np.ndarray:
    """Heated by the Sun at the time on its own clock; the told time is ignored."""
    return heated_by_the_sun(t2m, remembered, remembered)


def _state(time, lead, t2m, clock_hours) -> xr.DataArray:
    fields = np.stack([t2m, np.full_like(t2m, clock_hours)])
    return xr.DataArray(
        fields[None, None].astype(np.float32),
        dims=STATE_DIMS,
        coords={
            "time": np.array([time], dtype="datetime64[ns]"),
            "lead_time": np.array([lead], dtype="timedelta64[ns]"),
            "variable": ["t2m", "clock"],
            "lat": LAT,
            "lon": LON,
        },
    )


def initial_state(start: np.datetime64) -> xr.DataArray:
    hours = (start - _EPOCH) / np.timedelta64(1, "h")
    resting = np.full((LAT.size, LON.size), _RESTING_K)
    return _state(start, np.timedelta64(0, "h"), resting, hours)


class ToyForecaster:
    def __init__(self, physics: Physics):
        self.physics = physics
        self._seed = 0

    def set_rng(self, seed: int) -> None:
        self._seed = seed

    def initialize(self, x: xr.DataArray):
        return self.step(x, np.random.default_rng(self._seed))

    def step(self, y: xr.DataArray, rng):
        lead = y.lead_time.values[-1]
        clock_hours = float(y.sel(variable="clock").mean())
        told = y.time.values[0] + lead
        remembered = _EPOCH + np.timedelta64(int(round(clock_hours * 3600)), "s")
        t2m = self.physics(y.sel(variable="t2m").values[0, 0], told, remembered)
        t2m = t2m + _NOISE_K * rng.standard_normal(t2m.shape)
        return _state(y.time.values[0], lead + _SIX_HOURS, t2m, clock_hours + 6.0), rng
