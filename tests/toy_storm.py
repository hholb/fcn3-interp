"""A stand-in weather model whose storm deepens only when its surroundings favour it."""

import numpy as np
import xarray as xr

from fcn3_interp.cases import Case
from fcn3_interp.rollout import STATE_DIMS
from fcn3_interp.storms import box_around, km_between

LAT = np.arange(40.0, -0.5, -1.0)
# Spans 0 degrees east, where a grid's longitudes wrap.
LON = np.arange(300.0, 380.0, 1.0) % 360.0
# Deeper than any storm here and far from all of them: latitude, longitude, depth in hPa.
FAR_LOW = (35.0, 305.0, 50.0)

WINDOW_OPENS = np.datetime64("2024-09-02T00")
STEPS = 12

_BACKGROUND_PA = 101_000.0
_WIDTH_KM = 400.0
_NOISE_HPA = 0.3
_SIX_HOURS = np.timedelta64(6, "h")
_START_LON = 10.0
_WEST_PER_STEP = 2.0


def _dip(lat: float, lon: float, depth_hpa: float) -> np.ndarray:
    km = km_between(lat, lon, LAT[:, None], LON[None, :])
    return 100.0 * depth_hpa * np.exp(-0.5 * (km / _WIDTH_KM) ** 2)


def _state(time, lead, lat, lon, depth_hpa, favourable) -> xr.DataArray:
    """A storm, the far low, and a wind field that says whether the surroundings favour deepening."""
    pressure = _BACKGROUND_PA - _dip(lat, lon, depth_hpa) - _dip(*FAR_LOW)
    fields = np.stack([pressure, np.full_like(pressure, favourable), np.zeros_like(pressure)])
    return xr.DataArray(
        fields[None, None].astype(np.float32),
        dims=STATE_DIMS,
        coords={
            "time": np.array([time], dtype="datetime64[ns]"),
            "lead_time": np.array([lead], dtype="timedelta64[ns]"),
            "variable": ["msl", "u10m", "v10m"],
            "lat": LAT,
            "lon": LON,
        },
    )


def toy_case(index: int, deepens: bool) -> Case:
    lat = 12.0 + index
    path = (_START_LON - _WEST_PER_STEP * np.arange(STEPS + 1)) % 360.0
    return Case(
        name=f"{'deepening' if deepens else 'steady'}-{index}",
        population="tropical",
        deepens=deepens,
        window_opens=WINDOW_OPENS,
        lat=lat,
        lon=_START_LON,
        box=box_around(np.full(path.shape, lat), path, margin=10.0),
        strength=50.0,
        change=40.0 if deepens else 0.0,
    )


def initial_state(case: Case, index: int, storm_present: bool = True) -> xr.DataArray:
    depth = 10.0 + 2.0 * index if storm_present else 0.0
    return _state(case.start, np.timedelta64(0, "h"), case.lat, case.lon, depth, float(case.deepens))


def restarted(state: xr.DataArray) -> xr.DataArray:
    """A forecast state relabelled as the start of a new forecast."""
    valid = state.time.values[0] + state.lead_time.values[0]
    return state.assign_coords(time=[valid], lead_time=[np.timedelta64(0, "ns")])


class ToyStormModel:
    """Moves its storm west and deepens it by a set amount per step where the surroundings favour it."""

    def __init__(self, hpa_per_step: float, degrees_west_per_step: float = _WEST_PER_STEP):
        self.hpa_per_step = hpa_per_step
        self.degrees_west_per_step = degrees_west_per_step
        self._seed = 0

    def set_rng(self, seed: int) -> None:
        self._seed = seed

    def initialize(self, x: xr.DataArray):
        return self.step(x, np.random.default_rng(self._seed))

    def step(self, y: xr.DataArray, rng):
        pressure = y.sel(variable="msl").values[0, 0].astype(float)
        favourable = float(y.sel(variable="u10m").mean())
        storm_alone = pressure + _dip(*FAR_LOW)
        row, column = np.unravel_index(np.argmin(storm_alone), storm_alone.shape)
        depth = (_BACKGROUND_PA - storm_alone[row, column]) / 100.0
        deeper = depth + self.hpa_per_step * favourable + _NOISE_HPA * rng.standard_normal()
        moved = (LON[column] - self.degrees_west_per_step) % 360.0
        lead = y.lead_time.values[-1] + _SIX_HOURS
        return _state(y.time.values[0], lead, LAT[row], moved, deeper, favourable), rng
