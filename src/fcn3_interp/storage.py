"""Where forecasts and reference data live on disk."""

from collections.abc import Sequence
import os
from pathlib import Path
import shutil
import socket

import numpy as np
import pandas as pd
import xarray as xr

from fcn3_interp.experiment import Experiment, Run, runs_from
from fcn3_interp.sun import clock_label

_THREE_HOURS = np.timedelta64(3, "h")
_SIX_HOURS = np.timedelta64(6, "h")


def run_path(root: Path | str, experiment_name: str, run: Run) -> Path:
    start = np.datetime_as_string(run.start, unit="h")
    return (
        Path(root)
        / experiment_name
        / f"start={start}"
        / f"clock={clock_label(run.clock)}"
        / f"member={run.member}.zarr"
    )


def is_stored(root: Path | str, experiment: Experiment) -> bool:
    """Whether every forecast of an experiment is on disk."""
    return all(
        run_path(root, experiment.name, run).exists()
        for start in experiment.starts
        for run in runs_from(experiment, start)
    )


def reference_path(root: Path | str, experiment_name: str) -> Path:
    return Path(root) / experiment_name / "reference.zarr"


def store_whole(dataset: xr.Dataset, path: Path) -> None:
    """Write a zarr store under a name of this writer's own, then move it into place.

    A job cut off mid-write leaves nothing that looks stored. Where two jobs
    write the same store at once, the first whole copy stays and the other is
    discarded.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(f"{path.name}.unfinished-{socket.gethostname()}-{os.getpid()}")
    dataset.to_zarr(unfinished, mode="w")
    try:
        unfinished.rename(path)
    except OSError:
        if not path.exists():
            raise
        shutil.rmtree(unfinished)


def save_run(result: xr.DataArray, path: Path) -> None:
    store_whole(result.to_dataset(name="forecast"), path)


def _load_run(path: Path, variables: Sequence[str]) -> xr.DataArray:
    if not path.exists():
        raise FileNotFoundError(f"Missing forecast {path}; has this experiment finished?")
    return xr.open_zarr(path).forecast.sel(variable=list(variables)).load()


def _along(name: str, values) -> pd.Index:
    return pd.Index(values, name=name)


def load_experiment(
    root: Path | str, experiment: Experiment, variables: Sequence[str]
) -> xr.DataArray:
    """Every forecast of an experiment: (start, clock, member, lead_time, variable, lat, lon)."""

    def one_start(start: np.datetime64) -> xr.DataArray:
        runs = runs_from(experiment, start)
        by_clock = [
            xr.concat(
                [
                    _load_run(run_path(root, experiment.name, run), variables)
                    for run in runs
                    if run.clock == clock
                ],
                dim=_along("member", range(experiment.members)),
            )
            for clock in experiment.clocks
        ]
        return xr.concat(
            by_clock, dim=_along("clock", [clock_label(c) for c in experiment.clocks])
        )

    return xr.concat(
        [one_start(start) for start in experiment.starts],
        dim=_along("start", list(experiment.starts)),
    )


def reference_leads(experiment: Experiment) -> np.ndarray:
    """Three-hourly lead times covering the experiment's forecasts."""
    return np.arange(
        np.timedelta64(0, "h"),
        experiment.steps * _SIX_HOURS + _THREE_HOURS,
        _THREE_HOURS,
    )


def reference_dataset(
    era5_t2m: xr.DataArray, land_fraction: xr.DataArray, thinning: int
) -> xr.Dataset:
    """Observed 2 m temperature and the land mask on the experiment's grid.

    ``era5_t2m`` is (time, lead_time, variable, lat, lon) and ``land_fraction``
    is the same with a single time and lead.
    """
    every_nth = slice(None, None, thinning)
    t2m = era5_t2m.sel(variable="t2m").isel(lat=every_nth, lon=every_nth)
    land = land_fraction.sel(variable="lsm").isel(time=0, lead_time=0, lat=every_nth, lon=every_nth)
    grid = {"lat": t2m.lat.values, "lon": t2m.lon.values}
    return xr.Dataset(
        {
            "era5_t2m": xr.DataArray(
                np.asarray(t2m.values),
                dims=("start", "lead_time", "lat", "lon"),
                coords={"start": t2m.time.values, "lead_time": t2m.lead_time.values, **grid},
            ),
            "land": xr.DataArray(np.asarray(land.values) > 0.5, dims=("lat", "lon"), coords=grid),
        },
        attrs={"thinning": thinning},
    )


def save_reference(reference: xr.Dataset, path: Path) -> None:
    store_whole(reference, path)


def reference_fits(path: Path, experiment: Experiment) -> bool:
    """Whether a stored reference covers exactly the experiment's starts, leads and grid."""
    stored = xr.open_zarr(path)
    return (
        stored.attrs.get("thinning") == experiment.thinning
        and np.array_equal(stored.start.values.astype("datetime64[h]"), np.array(experiment.starts, "datetime64[h]"))
        and np.array_equal(
            stored.lead_time.values.astype("timedelta64[h]"), reference_leads(experiment).astype("timedelta64[h]")
        )
    )


def load_reference(root: Path | str, experiment: Experiment) -> xr.Dataset:
    path = reference_path(root, experiment.name)
    if not path.exists():
        raise FileNotFoundError(f"Missing reference data {path}")
    return xr.open_zarr(path).load()
