"""Storing results so an interrupted or doubled job leaves only whole copies."""

import dataclasses

import numpy as np
import xarray as xr

from fcn3_interp.experiment import SMOKE
from fcn3_interp.storage import reference_fits, reference_leads, store_whole


def labelled(value: float) -> xr.Dataset:
    return xr.Dataset({"x": ("i", np.full(3, value))})


def stored_reference_for(experiment) -> xr.Dataset:
    starts, leads = np.array(experiment.starts, "datetime64[ns]"), reference_leads(experiment)
    return xr.Dataset(
        {"era5_t2m": (("start", "lead_time"), np.zeros((len(starts), len(leads))))},
        coords={"start": starts, "lead_time": leads},
        attrs={"thinning": experiment.thinning},
    )


def test_a_second_writer_leaves_the_first_whole_copy_and_no_leftovers(tmp_path):
    path = tmp_path / "run.zarr"
    store_whole(labelled(1.0), path)
    store_whole(labelled(2.0), path)
    assert float(xr.open_zarr(path).x[0]) == 1.0
    assert [p.name for p in tmp_path.iterdir()] == ["run.zarr"]


def test_a_reference_fits_the_experiment_it_was_stored_for(tmp_path):
    path = tmp_path / "reference.zarr"
    store_whole(stored_reference_for(SMOKE), path)
    assert reference_fits(path, SMOKE)


def test_a_reference_no_longer_fits_once_the_grid_or_steps_change(tmp_path):
    path = tmp_path / "reference.zarr"
    store_whole(stored_reference_for(SMOKE), path)
    assert not reference_fits(path, dataclasses.replace(SMOKE, thinning=SMOKE.thinning + 1))
    assert not reference_fits(path, dataclasses.replace(SMOKE, steps=SMOKE.steps + 1))
