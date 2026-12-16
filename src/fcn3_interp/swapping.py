"""Take one step of the model while chosen blocks add what they added for another storm.

Each block hands on what it received, without the channels every block is
shown afresh, plus what it adds. The hooks here keep what each block adds
round a storm, and on a later step put other additions in their place.

A step can also be taken from starting weather that is partly another
storm's, worked out as a plain array and handed back to the model's device.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import xarray as xr

from fcn3_interp.inside import gaussian_grid
from fcn3_interp.recording import one_step_from, pressure_round_the_storm
from fcn3_interp.rollout import STATE_DIMS, Forecaster, forecast, in_memory
from fcn3_interp.storm_states import StormState
from fcn3_interp.swaps import BLOCKS, Smoothing, Swap, Window, part_taken, reach, what_is_added, windows_for

Windows = Callable[[tuple[int, int]], dict[float, Window]]


@dataclass(frozen=True)
class OwnStep:
    """A storm's step with nothing swapped."""

    state: StormState
    windows: Windows
    added: dict[float, dict[int, object]]
    """What each block added, by how far east of the storm and then by block: (1, channel, row, column) each."""
    before: xr.DataArray
    after: xr.DataArray
    """(variable, lat, lon): sea level pressure round the storm at the start and after the step."""


def windows_on_the_models_grid(centre: tuple[float, float], most_poleward: float) -> Windows:
    """A storm's windows on a grid of the model's own kind, worked out once for each grid size."""
    found: dict[tuple[int, int], dict[float, Window]] = {}

    def windows(shape: tuple[int, int]) -> dict[float, Window]:
        if shape not in found:
            lat, lon, _ = gaussian_grid(*shape)
            found[shape] = windows_for(centre, most_poleward, lat, lon)
        return found[shape]

    return windows


def refuse_unless_as_expected(network) -> None:
    if len(network.blocks) != BLOCKS:
        raise ValueError(f"The swaps are laid out for {BLOCKS} blocks, but this model has {len(network.blocks)}")


def _columns(window: Window, tensor):
    import torch

    return torch.as_tensor(window.columns, device=tensor.device)


def _smoothing_beside(window: Window, tensor) -> Smoothing:
    import torch

    def beside(shares):
        return torch.as_tensor(shares, dtype=torch.float32, device=tensor.device)

    return Smoothing(beside(window.smoothing.along_rows), beside(window.smoothing.down_columns))


def _inside(tensor, window: Window):
    return tensor[..., window.rows, :][..., _columns(window, tensor)].float()


def _received_and_added(inputs, output, window: Window):
    """What a block received and what it added, inside a window, in full precision."""
    if not hasattr(output, "shape"):
        raise TypeError(f"Expected a block to hand on one array, but it handed on {type(output).__name__}")
    (given,) = inputs
    received = _inside(given[..., : output.shape[-3], :, :], window)
    return received, _inside(output, window) - received


@contextmanager
def additions_kept(network, windows: Windows) -> Iterator[dict[float, dict[int, object]]]:
    """While open, keep what every block adds inside each of a storm's windows."""
    import torch

    kept: dict[float, dict[int, object]] = {}

    def keeping(block: int):
        def keep(part, inputs, output):
            with torch.autocast(device_type=output.device.type, enabled=False):
                for km_east, window in windows(tuple(output.shape[-2:])).items():
                    _, added = _received_and_added(inputs, output, window)
                    kept.setdefault(km_east, {})[block] = added.detach().clone()

        return keep

    hooks = [block.register_forward_hook(keeping(index)) for index, block in enumerate(network.blocks)]
    try:
        yield kept
    finally:
        for hook in hooks:
            hook.remove()


@contextmanager
def blocks_adding(network, swap: Swap, recipient: OwnStep, donor: OwnStep) -> Iterator[None]:
    """While open, the recipient's step is taken with the swap made."""
    import torch

    own, given = recipient.added[swap.km_east], donor.added[swap.taken_from]

    def changing(block: int):
        def change(part, inputs, output):
            window = recipient.windows(tuple(output.shape[-2:]))[swap.km_east]
            with torch.autocast(device_type=output.device.type, enabled=False):
                received, live = _received_and_added(inputs, output, window)
                weight = torch.as_tensor(reach(window, swap.where), dtype=torch.float32, device=output.device)
                part = part_taken(swap.part, _smoothing_beside(window, output))
                added = what_is_added(
                    live, own[block], given[block], weight, block in swap.blocks, swap.rest_held, part
                )
                changed = output.clone()
                changed[..., window.rows, _columns(window, output)] = (received + added).to(output.dtype)
            return changed

        return change

    touched = range(len(network.blocks)) if swap.rest_held else sorted(swap.blocks)
    hooks = [network.blocks[block].register_forward_hook(changing(block)) for block in touched]
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


def own_step(model: Forecaster, network, initial_state: xr.DataArray, state: StormState, windows: Windows) -> OwnStep:
    """Take a storm's step as it is, keeping what each block added round it."""
    with additions_kept(network, windows) as added:
        stepped = next(forecast(model, initial_state, one_step_from(state)))
    return OwnStep(
        state,
        windows,
        added,
        before=pressure_round_the_storm(initial_state, state),
        after=pressure_round_the_storm(stepped, state),
    )


def swapped_step(
    model: Forecaster, network, initial_state: xr.DataArray, recipient: OwnStep, donor: OwnStep, swap: Swap
) -> xr.DataArray:
    """Sea level pressure round the recipient after its step with the swap made."""
    with blocks_adding(network, swap, recipient, donor):
        stepped = next(forecast(model, initial_state, one_step_from(recipient.state)))
    return pressure_round_the_storm(stepped, recipient.state)


def on_host(weather: xr.DataArray) -> np.ndarray:
    """One time's starting weather as a plain (field, row, column) array."""
    return in_memory(weather).isel(lead_time=0).values


def _beside(there, values: np.ndarray):
    """A plain array as the kind of array ``there`` is, on its device."""
    if isinstance(there, np.ndarray):
        return values
    import cupy

    return cupy.asarray(values)


def as_the_model_takes_it(fields: np.ndarray, like: xr.DataArray) -> xr.DataArray:
    """(field, row, column) weather as starting weather laid out like another's, on the same device."""
    laid_out = like.transpose(*STATE_DIMS)
    return laid_out.copy(data=_beside(laid_out.data, fields[None, None].astype(laid_out.dtype)))


def step_from(model: Forecaster, weather: xr.DataArray, state: StormState) -> tuple[xr.DataArray, xr.DataArray]:
    """Sea level pressure round a storm before and after one step from this weather."""
    stepped = next(forecast(model, weather, one_step_from(state)))
    return pressure_round_the_storm(weather, state), pressure_round_the_storm(stepped, state)
