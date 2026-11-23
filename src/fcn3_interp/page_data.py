"""Write an experiment's numbers into the results page.

    uv run python -m fcn3_interp.page_data one_step --results results --page docs/sun-intervention-results.html
"""

import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr

from fcn3_interp.daily_cycle import (
    NO_SPIN_UP,
    agreement_with_observations,
    area_weights,
    phase_response,
    phase_slope,
    state_carried_cycle,
)
from fcn3_interp.experiment import Experiment, experiment_named
from fcn3_interp.response import step_response
from fcn3_interp.rollout import DIAGNOSTICS
from fcn3_interp.storage import load_experiment, load_reference
from fcn3_interp.sun import parse_clock, sun_time, sunlight_over_step

_ONE_HOUR = np.timedelta64(1, "h")
_HOURS_PER_DAY = 24
_DEGREES_PER_HOUR = 15.0
# Polar day and night have no daily cycle to show.
_MAX_LATITUDE = 60.0
_MAP_START = np.datetime64("2020-07-15T00")
_MAP_CLOCK = "shift+6h"
_MAP_THINNING = 2


def _control_daily_mean(t2m: xr.DataArray) -> xr.DataArray:
    """Each start's day-mean temperature under the true Sun, the baseline for anomalies."""
    control = t2m.sel(clock="true")
    days = control.start.values.astype("datetime64[D]")
    return control.groupby(xr.DataArray(days, dims="start", name="day")).map(
        lambda day: day - day + day.mean("start")
    )


def local_time_cycle(t2m: xr.DataArray, land: xr.DataArray) -> dict[str, list[float]]:
    """Mean land temperature anomaly by local solar hour of the forecast, for each Sun clock.

    ``t2m`` is (start, clock, member, lead_time, lat, lon) with a single lead.
    """
    one_lead = t2m.isel(lead_time=0)
    anomaly = (one_lead - _control_daily_mean(one_lead)).mean("member")
    valid = one_lead.start.values + t2m.lead_time.values[0]
    utc_hour = (valid - valid.astype("datetime64[D]")) / _ONE_HOUR
    local_hour = (utc_hour[:, None] + one_lead.lon.values[None, :] / _DEGREES_PER_HOUR) % _HOURS_PER_DAY
    bins = np.floor(local_hour).astype(int)[:, None, :]
    within_latitudes = np.abs(one_lead.lat.values)[:, None] <= _MAX_LATITUDE
    weights = area_weights(one_lead.lat.values) * land.values * within_latitudes

    def by_local_hour(field: np.ndarray) -> list[float]:
        shape = field.shape
        hour = np.broadcast_to(bins, shape).ravel()
        weight = np.broadcast_to(weights, shape).ravel()
        total = np.bincount(hour, weights=weight * field.ravel(), minlength=_HOURS_PER_DAY)
        return (total / np.bincount(hour, weights=weight, minlength=_HOURS_PER_DAY)).round(3).tolist()

    return {
        str(clock): by_local_hour(anomaly.sel(clock=clock).transpose("start", "lat", "lon").values)
        for clock in one_lead.clock.values
    }


def example_map(t2m: xr.DataArray, land: xr.DataArray) -> dict:
    """One forecast's temperature change beside the change in daylight that caused it."""
    every_nth = slice(None, None, _MAP_THINNING)
    step = t2m.sel(start=_MAP_START, member=0).isel(lead_time=0)
    change = (step.sel(clock=_MAP_CLOCK) - step.sel(clock="true")).isel(lat=every_nth, lon=every_nth)
    lat, lon = change.lat.values, change.lon.values
    told = sun_time(parse_clock(_MAP_CLOCK), _MAP_START, _MAP_START)
    daylight = sunlight_over_step(told, lat, lon) - sunlight_over_step(_MAP_START, lat, lon)
    return {
        "start": str(_MAP_START),
        "shift_hours": parse_clock(_MAP_CLOCK).hours,
        "lat": lat.tolist(),
        "lon": lon.tolist(),
        "land": land.isel(lat=every_nth, lon=every_nth).values.astype(int).tolist(),
        "temperature_change": change.values.round(2).tolist(),
        "daylight_change": daylight.round(3).tolist(),
    }


def page_data(experiment: Experiment, root: Path) -> dict:
    reference = load_reference(root, experiment)
    forecast = load_experiment(root, experiment, DIAGNOSTICS)
    t2m = forecast.sel(variable="t2m")
    land = reference.land
    phases = phase_response(t2m, land, NO_SPIN_UP)
    stays = state_carried_cycle(phases)
    observed = agreement_with_observations(
        t2m.sel(clock="true"), reference.era5_t2m, land, NO_SPIN_UP
    )
    shifted = [str(clock) for clock in forecast.clock.values if clock != "true"]
    steps = [step_response(forecast, land, clock) for clock in shifted]
    return {
        "forecasts": len(experiment.starts) * len(experiment.clocks) * experiment.members,
        "starts": len(experiment.starts),
        "clocks": len(experiment.clocks),
        "agreement": {
            "amplitude_ratio": round(observed.amplitude_ratio, 3),
            "phase_advance_hours": round(observed.phase_advance_hours, 2),
        },
        "phase": [
            {
                "shift_hours": p.applied_hours,
                "advance_hours": round(p.comparison.phase_advance_hours, 2),
                "amplitude_ratio": round(p.comparison.amplitude_ratio, 3),
            }
            for p in phases
        ],
        "slope": round(phase_slope(phases), 3),
        "stays": {
            "share": round(stays.share, 3),
            "lag_hours": round(stays.lag_hours, 2),
            "misfit": round(stays.misfit, 3),
            "rigid_shift_misfit": round(stays.rigid_shift_misfit, 3),
        },
        "local_cycle": local_time_cycle(t2m, land),
        "steps": [
            {
                "shift_hours": parse_clock(s.clock).hours,
                "rms_land": {name: round(value, 3) for name, value in s.rms_land.items()},
                "rms_ocean": {name: round(value, 3) for name, value in s.rms_ocean.items()},
                "rms_lit_land": round(s.rms_lit_land, 3),
                "rms_dark_land": round(s.rms_dark_land, 3),
                "sunlight_correlation": round(s.sunlight_correlation, 3),
                "instant_correlation": round(s.instant_correlation, 3),
            }
            for s in steps
        ],
        "map": example_map(t2m, land),
    }


_DATA_STARTS = "/*SUN-RESULTS-START*/"
_DATA_ENDS = "/*SUN-RESULTS-END*/"


def with_data(page: str, data: dict) -> str:
    """The page with its embedded numbers replaced, so it stays a single file."""
    if page.count(_DATA_STARTS) != 1 or page.count(_DATA_ENDS) != 1:
        raise ValueError(f"Expected one {_DATA_STARTS} ... {_DATA_ENDS} block in the page")
    before, rest = page.split(_DATA_STARTS)
    _, after = rest.split(_DATA_ENDS)
    embedded = f"window.SUN_RESULTS = {json.dumps(data, separators=(',', ':'))};"
    return f"{before}{_DATA_STARTS}{embedded}{_DATA_ENDS}{after}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--page", type=Path, required=True)
    args = parser.parse_args()
    data = page_data(experiment_named(args.experiment), args.results)
    args.page.write_text(with_data(args.page.read_text(), data))


if __name__ == "__main__":
    main()
