"""Record what the model carries round a storm while it takes one step.

A recording holds, for one storm-state: each block's output sampled round the
storm, the starting weather and the model's forecast sampled the same way, and
the surface fields before and after the step, from which the model's own storm
is followed.

The rings are set on the storm's position in the reference track. The core
points are set on the lowest pressure in the starting weather near it, which
is where the model's own storm is.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr

from fcn3_interp.experiment import Run
from fcn3_interp.inside import gaussian_grid
from fcn3_interp.regions import Regions, box_within, region_means, regions_round
from fcn3_interp.rollout import Forecaster, forecast, in_memory
from fcn3_interp.storm_states import StormState
from fcn3_interp.storm_check import SEARCH_KM
from fcn3_interp.storms import PA_PER_HPA, Fix, grid_inside, nearest_low
from fcn3_interp.sun import TRUE_SUN

STUDY = "storm_signals"
# Sea level pressure is kept this far from the storm, so that after the step the storm can
# be found and its surroundings measured, however fast it moved.
KEPT_KM = 1700.0
PRESSURE = "msl"
# Recordings sampled another way are kept apart, under the name of how these are sampled.
SAMPLED = "five-rings-and-core"


@dataclass(frozen=True)
class Recording:
    blocks: np.ndarray
    """(block, channel, place): what each block hands on, sampled round the storm."""
    inputs: np.ndarray
    """(variable, place): the starting weather, sampled the same way."""
    forecast: np.ndarray
    """(variable, place): the weather the model forecasts for the end of the step, sampled the same way."""
    input_variables: np.ndarray
    """The name of each variable of the starting weather and of the forecast."""
    core: tuple[float, float]
    """The latitude and longitude the core points are set on."""
    before: xr.DataArray
    after: xr.DataArray
    """(variable, lat, lon): sea level pressure round the storm at the start and after the step."""


def one_step_from(state: StormState) -> Run:
    return Run(start=state.time, clock=TRUE_SUN, member=0, steps=1, thinning=1)


def _averaged_on_the_gpu(output, regions: Regions) -> np.ndarray:
    import torch

    if output.shape[0] != 1:
        raise ValueError(f"Expected one forecast at a time, but a block handled {output.shape[0]}")
    columns = torch.as_tensor(regions.columns, device=output.device)
    weights = torch.as_tensor(
        regions.weights.reshape(len(regions.weights), -1), dtype=torch.float32, device=output.device
    )
    # The model runs in half precision, which NumPy cannot hold; the averaging is done in full.
    with torch.autocast(device_type=output.device.type, enabled=False):
        patch = output[..., regions.rows, :][..., columns].flatten(-2).float()
        return (patch @ weights.T)[0].float().cpu().numpy()


@contextmanager
def block_outputs_averaged(
    network, state: StormState, core: tuple[float, float]
) -> Iterator[dict[int, list[np.ndarray]]]:
    """While open, keep every block's output sampled round the storm, on the model's internal grid."""
    kept: dict[int, list[np.ndarray]] = {}
    regions: dict[tuple[int, int], Regions] = {}

    def regions_on(shape: tuple[int, int]) -> Regions:
        if shape not in regions:
            lat, lon, _ = gaussian_grid(*shape)
            regions[shape] = regions_round(state.lat, state.lon, lat, lon, core)
        return regions[shape]

    def keeping(block: int):
        def keep(part, inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            kept.setdefault(block, []).append(_averaged_on_the_gpu(tensor, regions_on(tuple(tensor.shape[-2:]))))

        return keep

    hooks = [block.register_forward_hook(keeping(index)) for index, block in enumerate(network.blocks)]
    try:
        yield kept
    finally:
        for hook in hooks:
            hook.remove()


def _once_per_block(kept: dict[int, list[np.ndarray]]) -> np.ndarray:
    counts = {block: len(outputs) for block, outputs in kept.items()}
    if not counts or set(counts.values()) != {1}:
        raise ValueError(f"Expected each block to run once in one step; they ran {counts}")
    return np.stack([kept[block][0] for block in sorted(kept)])


def sampled_round_the_storm(weather: xr.DataArray, regions: Regions) -> np.ndarray:
    """One time's weather sampled in each place round the storm: (variable, place)."""
    patch = in_memory(weather.isel(lat=regions.rows).isel(lon=regions.columns))
    return region_means(patch.values[0], regions)


def lowest_pressure_near(pressure: xr.DataArray, state: StormState) -> tuple[float, float]:
    """Where the storm is in a (variable, lat, lon) pressure field: its lowest pressure near the track's position.

    The track's own position where the field has no low within reach of it.
    """
    low = nearest_low(
        pressure.sel(variable=PRESSURE).values / PA_PER_HPA,
        pressure.lat.values,
        pressure.lon.values,
        Fix(state.lat, state.lon, np.nan),
        SEARCH_KM[state.population],
    )
    return (low.lat, low.lon) if low.centred else (state.lat, state.lon % 360.0)


def pressure_round_the_storm(weather: xr.DataArray, state: StormState) -> xr.DataArray:
    """One time's sea level pressure, kept far enough round the storm to follow it through a step: (variable, lat, lon)."""
    rows, columns = grid_inside(box_within(state.lat, state.lon, KEPT_KM), weather.lat.values, weather.lon.values)
    kept = weather.sel(variable=[PRESSURE]).isel(lat=rows).isel(lon=columns)
    return in_memory(kept).isel(lead_time=0, drop=True)


def recorded_step(model: Forecaster, network, initial_state: xr.DataArray, state: StormState) -> Recording:
    """Take one step from a storm-state's starting weather and keep what the network carried."""
    before = pressure_round_the_storm(initial_state, state)
    core = lowest_pressure_near(before, state)
    with block_outputs_averaged(network, state, core) as kept:
        stepped = next(forecast(model, initial_state, one_step_from(state)))
    regions = regions_round(state.lat, state.lon, initial_state.lat.values, initial_state.lon.values, core)
    variables = initial_state["variable"].values
    return Recording(
        blocks=_once_per_block(kept).astype(np.float32),
        inputs=sampled_round_the_storm(initial_state, regions).astype(np.float32),
        forecast=sampled_round_the_storm(stepped.sel(variable=variables), regions).astype(np.float32),
        input_variables=variables.astype(str),
        core=core,
        before=before,
        after=pressure_round_the_storm(stepped, state),
    )


def recording_path(root: Path | str, state: StormState) -> Path:
    return Path(root) / STUDY / "recordings" / SAMPLED / state.population / f"{state.name}.npz"


def save_recording(recording: Recording, path: Path) -> None:
    """One file per storm-state: a shared file system is slow with many small ones."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".unfinished.npz")
    np.savez_compressed(
        unfinished,
        blocks=recording.blocks,
        inputs=recording.inputs,
        forecast=recording.forecast,
        input_variables=recording.input_variables,
        core=np.array(recording.core),
        before=recording.before.values.astype(np.float32),
        after=recording.after.values.astype(np.float32),
        variable=recording.before["variable"].values.astype(str),
        lat=recording.before.lat.values,
        lon=recording.before.lon.values,
    )
    unfinished.replace(path)


def load_recording(path: Path) -> Recording:
    with np.load(path) as stored:
        coords = {"variable": stored["variable"], "lat": stored["lat"], "lon": stored["lon"]}
        fields = {name: xr.DataArray(stored[name], dims=tuple(coords), coords=coords) for name in ("before", "after")}
        return Recording(
            blocks=stored["blocks"],
            inputs=stored["inputs"],
            forecast=stored["forecast"],
            input_variables=stored["input_variables"],
            core=tuple(stored["core"].tolist()),
            before=fields["before"],
            after=fields["after"],
        )
