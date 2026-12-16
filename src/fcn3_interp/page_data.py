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
    cycle_split_by_surface,
    phase_response,
    phase_slope,
    state_carried_cycle,
)
from fcn3_interp.blocks import block_effects, largest_difference
from fcn3_interp.experiment import (
    ALL_BLOCKS,
    WHOLE_GLOBE_BLOCKS,
    Experiment,
    experiment_named,
    experiments_paired_with,
    experiments_repeating,
)
from fcn3_interp.headline import headline
from fcn3_interp.night import (
    DEPTH_BANDS_DEGREES,
    change_by_what_the_model_was_shown,
    clocks_with_shared_night,
    deep_night_match,
    night_response,
)
from fcn3_interp.response import step_response
from fcn3_interp.rollout import DIAGNOSTICS
from fcn3_interp.storage import is_stored, load_experiment, load_reference
from fcn3_interp.sun import (
    BlockwiseSun,
    NightlessSun,
    clock_label,
    cos_zenith,
    hours_moved,
    parse_clock,
    sun_time,
    sunlight_over_step,
)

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


def observed_local_cycle(era5_t2m: xr.DataArray, land: xr.DataArray, lead: np.timedelta64) -> list[float]:
    """ERA5's land temperature anomaly by local solar hour at the forecasts' valid times."""
    observed = era5_t2m.sel(lead_time=[lead]).expand_dims(clock=["true"], member=[0])
    return local_time_cycle(observed, land)["true"]


def example_map(t2m: xr.DataArray, land: xr.DataArray) -> dict:
    """One forecast's temperature change beside the two changes in the Sun that could explain it."""
    every_nth = slice(None, None, _MAP_THINNING)
    step = t2m.sel(start=_MAP_START, member=0).isel(lead_time=0)
    change = (step.sel(clock=_MAP_CLOCK) - step.sel(clock="true")).isel(lat=every_nth, lon=every_nth)
    lat, lon = change.lat.values, change.lon.values
    told = sun_time(parse_clock(_MAP_CLOCK), _MAP_START, _MAP_START)
    daylight = sunlight_over_step(told, lat, lon) - sunlight_over_step(_MAP_START, lat, lon)
    instant = cos_zenith(told, lat, lon) - cos_zenith(_MAP_START, lat, lon)
    return {
        "start": str(_MAP_START),
        "shift_hours": parse_clock(_MAP_CLOCK).hours,
        "lat": lat.tolist(),
        "lon": lon.tolist(),
        "land": land.isel(lat=every_nth, lon=every_nth).values.astype(int).tolist(),
        "temperature_change": change.values.round(2).tolist(),
        "daylight_change": daylight.round(3).tolist(),
        "instant_change": instant.round(3).tolist(),
    }


def _number(value: float, digits: int) -> float | None:
    return round(float(value), digits) if np.isfinite(value) else None


def night_data(t2m: xr.DataArray, land: xr.DataArray, start_temperature: xr.DataArray) -> dict:
    """The response in the dark by depth into the night, and how each kind of clock compares."""

    def for_clock(clock: str) -> dict:
        matches = deep_night_match(t2m, land, start_temperature, clock)
        return {
            "shift_hours": parse_clock(clock).hours,
            "rms": [_number(band.rms_change, 3) for band in night_response(t2m, land, start_temperature, clock)],
            "match": {
                name: {
                    "slope": _number(match.slope, 3),
                    "correlation": _number(match.correlation, 3),
                    "seen_mean": _number(match.seen_mean, 3),
                    "predicted_mean": _number(match.predicted_mean, 3),
                }
                for name, match in matches.items()
            },
        }

    return {
        "bands": [list(band) for band in DEPTH_BANDS_DEGREES],
        "clocks": [for_clock(clock) for clock in clocks_with_shared_night(t2m)],
    }


def memory_data(forecast: xr.DataArray, land: xr.DataArray) -> list[dict]:
    """How much of each variable's daily cycle stays put, over land and over ocean."""
    return [
        {
            "variable": variable,
            **{
                f"{surface}_{quantity}": _number(getattr(split, attribute), 3)
                for surface, split in surfaces.items()
                for quantity, attribute in (("share", "share"), ("lag_hours", "lag_hours"))
            },
        }
        for variable, surfaces in cycle_split_by_surface(forecast, land, NO_SPIN_UP).items()
    ]


_SUN_UP = (-90, 0)


def _stored_counterpart(experiment: Experiment, root: Path, kind_of_sun: type) -> Experiment | None:
    """The stored experiment that repeats this one under one kind of altered Sun."""
    return next(
        (
            paired
            for paired in experiments_paired_with(experiment.name)
            if all(isinstance(clock, kind_of_sun) for clock in paired.clocks) and is_stored(root, paired)
        ),
        None,
    )


def block_data(by_block: Experiment, root: Path, t2m: xr.DataArray, land: xr.DataArray) -> dict:
    """How much of the response to a moved Sun each choice of blocks reproduces."""
    both = xr.concat([t2m, load_experiment(root, by_block, ["t2m"]).sel(variable="t2m")], dim="clock")
    (whole_model,) = {clock.clock for clock in by_block.clocks}
    label = clock_label(whole_model)
    in_every_block = clock_label(BlockwiseSun(whole_model, ALL_BLOCKS))
    return {
        "forecasts": len(by_block.starts) * len(by_block.clocks) * by_block.members,
        "shift_hours": hours_moved(whole_model),
        "whole_globe_blocks": sorted(WHOLE_GLOBE_BLOCKS),
        "largest_difference": _number(largest_difference(both, in_every_block, label), 4),
        "effects": [
            {
                "blocks": sorted(effect.blocks),
                "sunlit_share": _number(effect.sunlit.share, 4),
                "sunlit_rms": _number(effect.sunlit.rms, 3),
                "dark_share": _number(effect.dark.share, 4),
                "dark_rms": _number(effect.dark.rms, 3),
            }
            for effect in block_effects(both, land, label)
        ],
    }


def nightless_data(
    nightless: Experiment, root: Path, t2m: xr.DataArray, land: xr.DataArray, began_at: xr.DataArray
) -> dict:
    """What changes when the model cannot see where the Sun is at night."""
    blind = load_experiment(root, nightless, ["t2m"]).sel(variable="t2m")
    both = xr.concat([t2m, blind], dim="clock")

    def pacing(clock: str, baseline: str) -> dict:
        match = deep_night_match(both, land, began_at, clock, baseline)["rate_clock"]
        return {"slope": _number(match.slope, 3), "correlation": _number(match.correlation, 3)}

    def pair(clock: NightlessSun) -> dict:
        seeing, unseeing = clock_label(clock.clock), clock_label(clock)
        return {
            "shift_hours": hours_moved(clock),
            "rms_seeing": [_number(b.rms_change, 3) for b in night_response(both, land, began_at, seeing)],
            "rms_blind": [
                _number(b.rms_change, 3)
                for b in night_response(both, land, began_at, unseeing, baseline="nightless_true")
            ],
            "pacing_seeing": pacing(seeing, "true"),
            "pacing_blind": pacing(unseeing, "nightless_true"),
        }

    removed = night_response(both, land, began_at, "nightless_true", bands=(_SUN_UP, *DEPTH_BANDS_DEGREES))
    moved = sorted((clock for clock in nightless.clocks if hours_moved(clock)), key=hours_moved)
    return {
        "forecasts": len(nightless.starts) * len(nightless.clocks) * nightless.members,
        "regions": [
            {"id": name, "rms": _number(region.rms, 5), "mean": _number(region.mean, 5)}
            for name, region in change_by_what_the_model_was_shown(both, land, "nightless_true").items()
        ],
        "removed": [
            {
                "band": [band.nearest_degrees, band.farthest_degrees],
                "rms": _number(band.rms_change, 3),
                "evening": _number(band.change["evening"], 3),
                "morning": _number(band.change["morning"], 3),
            }
            for band in removed
        ],
        "pairs": [pair(clock) for clock in moved],
    }


INSIDE_BLOCKS_FILE = "inside_blocks.json"
SUN_UNITS_FILE = "sun_units.json"
UNIT_SWITCHES_FILE = "unit_switches.json"
UNIT_RANKING_FILE = "unit_ranking.json"


def saved_measurement(root: Path, name: str) -> dict | None:
    """What a measurement made inside the model found, if it has been run and saved."""
    found = Path(root) / name
    return json.loads(found.read_text()) if found.exists() else None


def repeat_data(experiment: Experiment, root: Path) -> dict | None:
    """The headline findings of this experiment beside each stored repeat of it."""
    repeats = [repeat for repeat in experiments_repeating(experiment.name) if is_stored(root, repeat)]
    if not repeats:
        return None
    return {
        run.name: {finding: _number(value, 4) for finding, value in headline(run, root).items()}
        for run in (experiment, *repeats)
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
    began_at = reference.era5_t2m.isel(lead_time=0)
    nightless = _stored_counterpart(experiment, root, NightlessSun)
    by_block = _stored_counterpart(experiment, root, BlockwiseSun)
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
        "observed_cycle": observed_local_cycle(reference.era5_t2m, land, t2m.lead_time.values[0]),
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
        "night": night_data(t2m, land, began_at),
        "memory": memory_data(forecast, land),
        "nightless": nightless_data(nightless, root, t2m, land, began_at) if nightless else None,
        "blocks": block_data(by_block, root, t2m, land) if by_block else None,
        "inside": saved_measurement(root, INSIDE_BLOCKS_FILE),
        "units": saved_measurement(root, SUN_UNITS_FILE),
        "switches": saved_measurement(root, UNIT_SWITCHES_FILE),
        "ranking": saved_measurement(root, UNIT_RANKING_FILE),
        "repeats": repeat_data(experiment, root),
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
