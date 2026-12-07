"""The storm check's work on a machine that has ERA5 or the model: fetch, forecast, report.

Each job takes cases as plain records and a folder to keep results in, and
skips what is already there, so it can be run again after an interruption.
None of them knows which service submitted it.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from fcn3_interp.cases import case_from, record_of
from fcn3_interp.experiment import Experiment, runs_from
from fcn3_interp.lows import lows_followed, winter_cases
from fcn3_interp.model import era5_fields, load_model, starting_state
from fcn3_interp.rollout import in_memory
from fcn3_interp.storage import run_path, save_run
from fcn3_interp.storm_check import (
    FIELDS,
    FORECAST_STEPS,
    MEMBERS,
    around,
    forecasts_for,
    observed_leads,
    observed_path,
    report,
    save_observed,
    single_steps_for,
    storm_forecast,
)
from fcn3_interp.storms import Box

_SIX_HOURS = np.timedelta64(6, "h")


def _nothing_more() -> None:
    """What to do after each result is stored, where storing it is all there is to do."""


def store_observed(
    records: Sequence[dict],
    root: Path | str,
    steps: int = FORECAST_STEPS,
    after_storing: Callable[[], None] = _nothing_more,
) -> int:
    """Store ERA5's fields around each storm over the forecast period; returns how many were new."""
    new = 0
    for case in (case_from(record) for record in records):
        path = observed_path(root, case)
        if path.exists():
            continue
        era5 = era5_fields([case.start], FIELDS, lead_time=observed_leads(steps))
        save_observed(in_memory(around(era5, case.box)), path)
        after_storing()
        new += 1
    return new


def _forecast_what_is_missing(model, experiment: Experiment, box: Box, root: Path | str, after_storing) -> int:
    """Run one storm's forecasts that are not stored yet; returns how many."""
    new = 0
    for start in experiment.starts:
        pending = [
            (run, path)
            for run in runs_from(experiment, start)
            if not (path := run_path(root, experiment.name, run)).exists()
        ]
        if not pending:
            continue
        state = starting_state(model, start)
        for run, path in pending:
            save_run(storm_forecast(model, state, run, box), path)
            after_storing()
        new += len(pending)
    return new


def forecast_storms(
    records: Sequence[dict],
    root: Path | str,
    members: int = MEMBERS,
    steps: int = FORECAST_STEPS,
    after_storing: Callable[[], None] = _nothing_more,
) -> int:
    """Forecast each storm from 24 hours before its window, keeping the fields around it."""
    model = load_model()
    cases = [case_from(record) for record in records]
    return sum(
        _forecast_what_is_missing(model, forecasts_for(case, members, steps), case.box, root, after_storing)
        for case in cases
    )


def step_through_windows(
    records: Sequence[dict], root: Path | str, after_storing: Callable[[], None] = _nothing_more
) -> int:
    """Take one step from each 6-hourly state inside each storm's window."""
    model = load_model()
    cases = [case_from(record) for record in records]
    return sum(
        _forecast_what_is_missing(model, single_steps_for(case), case.box, root, after_storing) for case in cases
    )


def _thinned_north(field):
    """Every fourth grid point from 20 to 75 N: enough to find lows a thousand kilometres across."""
    north = np.flatnonzero((field.lat.values >= 20) & (field.lat.values <= 75))
    return field.isel(lat=slice(int(north[0]), int(north[-1]) + 1, 4), lon=slice(None, None, 4))


def lows_through(first_day: str, last_day: str) -> pd.DataFrame:
    """Every low over the northern oceans through one period, named so that periods do not clash."""
    times = np.arange(np.datetime64(first_day, "h"), np.datetime64(last_day, "h") + 4 * _SIX_HOURS, _SIX_HOURS)
    land = _thinned_north(era5_fields(times[:1], ["lsm"]))
    weeks = np.array_split(times, max(1, len(times) // 28))
    pressure = np.concatenate([_thinned_north(era5_fields(week, ["msl"])).values[:, 0, 0] for week in weeks])
    tracks = lows_followed(
        pressure / 100.0, times, land.lat.values, land.lon.values, sea=land.values[0, 0, 0] < 0.5
    )
    return tracks.assign(storm=first_day[:4] + "-" + tracks.storm)


def winter_case_records(periods: Sequence[tuple[str, str]], count: int) -> list[dict]:
    """Follow every low through each period, given as first and last day, and draw the cases from them all."""
    tracks = pd.concat([lows_through(first_day, last_day) for first_day, last_day in periods], ignore_index=True)
    return [record_of(case) for case in winter_cases(tracks, count)]


def report_lines(
    records: Sequence[dict], root: Path | str, members: int = MEMBERS, steps: int = FORECAST_STEPS
) -> list[str]:
    """The check's verdict and per-case results, from what is stored."""
    return report([case_from(record) for record in records], Path(root), members, steps)
