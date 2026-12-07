"""Roll a forecast forward while telling the model where the Sun is.

The model computes the Sun from the time label on its input, so an
intervention only relabels that time. The weather state is never touched.
"""

from collections.abc import Iterator, Sequence
from typing import Any, Protocol

import numpy as np
import xarray as xr

from fcn3_interp.experiment import Run
from fcn3_interp.sun import SunClock, sun_time

STATE_DIMS = ("time", "lead_time", "variable", "lat", "lon")

DIAGNOSTICS = ("t2m", "msl", "tcwv", "t1000", "t925", "t850", "t700", "t500", "z500")


class Forecaster(Protocol):
    """The part of Earth2Studio's prognostic model interface a rollout needs."""

    def set_rng(self, seed: int) -> None: ...

    def initialize(self, x: xr.DataArray) -> tuple[xr.DataArray, Any]: ...

    def step(self, y: xr.DataArray, state: Any) -> tuple[xr.DataArray, Any]: ...


def told_time(clock: SunClock, start: np.datetime64, lead: np.timedelta64) -> np.datetime64:
    """The time label that puts the model's Sun where the clock says it is."""
    return sun_time(clock, start, start + lead) - lead


def with_sun(state: xr.DataArray, clock: SunClock, start: np.datetime64) -> xr.DataArray:
    lead = state.lead_time.values[-1]
    label = np.array([told_time(clock, start, lead)], dtype="datetime64[ns]")
    return state.assign_coords(time=label)


def forecast(model: Forecaster, initial_state: xr.DataArray, run: Run) -> Iterator[xr.DataArray]:
    model.set_rng(run.seed)
    state, memory = model.initialize(with_sun(initial_state, run.clock, run.start))
    yield state
    for _ in range(run.steps - 1):
        state, memory = model.step(with_sun(state, run.clock, run.start), memory)
        yield state


def _on_host(data) -> np.ndarray:
    return data.get() if hasattr(data, "get") else np.asarray(data)


def in_memory(kept: xr.DataArray) -> xr.DataArray:
    """Part of one forecast step as a plain in-memory array."""
    kept = kept.transpose(*STATE_DIMS)
    dims = STATE_DIMS[1:]
    return xr.DataArray(
        _on_host(kept.data)[0],
        dims=dims,
        coords={dim: kept[dim].values for dim in dims},
    )


def diagnostics(state: xr.DataArray, variables: Sequence[str], thinning: int) -> xr.DataArray:
    """The fields we keep from one forecast step, on every nth grid point."""
    every_nth = slice(None, None, thinning)
    return in_memory(state.sel(variable=list(variables)).isel(lat=every_nth, lon=every_nth))


def run_forecast(
    model: Forecaster,
    initial_state: xr.DataArray,
    run: Run,
    variables: Sequence[str] = DIAGNOSTICS,
) -> xr.DataArray:
    steps = forecast(model, initial_state, run)
    return xr.concat(
        [diagnostics(state, variables, run.thinning) for state in steps], dim="lead_time"
    )
