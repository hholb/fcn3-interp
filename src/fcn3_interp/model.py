"""The real model: loading it, giving it ERA5, and measuring what it needs.

PyTorch and Earth2Studio are imported inside the functions, so this module can
be imported where neither is installed. Everything here runs the same on any
machine with a GPU, whoever submits the job.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
import os
from pathlib import Path

import numpy as np
import xarray as xr

from fcn3_interp.experiment import Run
from fcn3_interp.rollout import run_forecast
from fcn3_interp.sun import TRUE_SUN, cos_zenith

# Decoding the 13 pressure levels four at a time cuts the model's peak GPU memory
# from 49 GB to 19 GB, so it fits a 40 GB GPU. The forecast is the same to the last
# bit in every field compared but one, which moves by one unit of rounding.
LEVELS_DECODED_AT_A_TIME = 4

CHECK_START = np.datetime64("2020-07-15T03")

_GB = 2**30

# Every start time fetched from ERA5 leaves about half a gigabyte behind if it is kept.
# Keeping it pays where the same few starts are fetched again and again, and fills the
# disk where hundreds of starts are each fetched once.
KEEP_FETCHED_WEATHER = "FCN3_KEEP_FETCHED_WEATHER"


def keeps_fetched_weather() -> bool:
    return os.environ.get(KEEP_FETCHED_WEATHER, "1") != "0"


def network_of(model):
    """The network inside the model's wrappers: the part with the processing blocks."""
    return next(module for module in model.modules() if hasattr(module, "n_aux_chans"))


def in_smaller_batches(part, at_a_time: int):
    """Wrap a part of the network so it handles a few samples at a time.

    Samples pass through it independently, so the result should not change
    while the peak memory falls with the batch; the model check measures both.
    """
    import torch

    class InSmallerBatches(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.part = part

        def forward(self, x):
            return torch.cat([self.part(samples) for samples in x.split(at_a_time)], dim=0)

    return InSmallerBatches()


def decode_levels_in_batches(network, at_a_time: int) -> None:
    """Have the network decode its 13 pressure levels a few at a time.

    As shipped it decodes them as one batch on the full grid, which is the
    model's whole memory peak and the reason it needs an 80 GB GPU.
    """
    network.atmo_decoder = in_smaller_batches(network.atmo_decoder, at_a_time)


def load_model():
    """The model on the GPU, set up the way every experiment runs it."""
    from earth2studio.models.px import FCN3

    model = FCN3.load_model(FCN3.load_default_package()).to("cuda")
    decode_levels_in_batches(network_of(model), LEVELS_DECODED_AT_A_TIME)
    return model


def era5_fields(time, variable, lead_time=np.array([np.timedelta64(0, "h")]), device="cpu") -> xr.DataArray:
    from earth2studio.data import ARCO_ERA5, fetch_data

    return fetch_data(
        ARCO_ERA5(cache=keeps_fetched_weather(), verbose=False),
        time=np.asarray(time),
        variable=np.asarray(variable),
        lead_time=lead_time,
        device=device,
    )


def starting_state(model, start: np.datetime64) -> xr.DataArray:
    return era5_fields([start], model.variables, device="cuda")


def sun_disagreement(start: np.datetime64, lat, lon) -> float:
    """Largest difference between our Sun and the one the model computes."""
    from datetime import timezone

    from makani.third_party.climt.zenith_angle import cos_zenith_angle

    utc_start = start.astype("datetime64[s]").item().replace(tzinfo=timezone.utc)
    theirs = cos_zenith_angle([utc_start], *np.meshgrid(lon, lat))[0]
    return float(np.abs(cos_zenith(start, lat, lon) - theirs).max())


def gpu_gb_in_use() -> float:
    """Memory held on the GPU, read from the device.

    Earth2Studio replaces PyTorch's allocator with a pooled one, which keeps what
    it has claimed and does not support PyTorch's own peak counters.
    """
    import torch

    free, total = torch.cuda.mem_get_info()
    return (total - free) / _GB


def stages(network) -> Iterator[tuple[str, object]]:
    """The network's parts by name, with each processing block as a part of its own.

    A part that also runs inside another (the spherical transforms the
    whole-globe blocks share) is left to the part that runs it.
    """
    import torch

    children = list(network.named_children())
    used_inside_others = {id(inner) for _, part in children for inner in part.modules() if inner is not part}
    for name, part in children:
        if id(part) in used_inside_others:
            continue
        if isinstance(part, torch.nn.ModuleList):
            yield from ((f"{name}[{index}]", block) for index, block in enumerate(part))
        else:
            yield name, part


@contextmanager
def memory_by_stage(network):
    """Record, for each part of the network, the GPU memory held when it starts and its peak while it runs.

    Needs PyTorch's own allocator. Shows whether any one part is too large for a
    smaller GPU, and how much each half would need if the network were split.
    """
    import torch

    found = {}

    def on_entry(name):
        def note(part, inputs):
            torch.cuda.reset_peak_memory_stats()
            found[name] = {"held_on_entry_gb": torch.cuda.memory_allocated() / _GB}

        return note

    def on_exit(name):
        def note(part, inputs, output):
            found[name]["peak_gb"] = torch.cuda.max_memory_allocated() / _GB

        return note

    hooks = [
        hook
        for name, part in stages(network)
        for hook in (part.register_forward_pre_hook(on_entry(name)), part.register_forward_hook(on_exit(name)))
    ]
    try:
        yield found
    finally:
        for hook in hooks:
            hook.remove()


def _largest_difference(one: xr.DataArray, other: xr.DataArray, variable: str) -> float:
    return float(np.abs(one.sel(variable=variable) - other.sel(variable=variable)).max())


def _largest_difference_in_each_field(one: xr.DataArray, other: xr.DataArray) -> dict[str, float]:
    return {str(name): _largest_difference(one, other, name) for name in one["variable"].values}


def model_facts(
    pooled_memory: bool = True,
    levels_at_a_time: int = LEVELS_DECODED_AT_A_TIME,
    compare_with_shipped: bool = False,
) -> dict:
    """Facts the experiments rely on, measured on the real model.

    Earth2Studio pools GPU memory, and a pool keeps what it has claimed, so the
    memory in use overstates what the model needs. With ``pooled_memory`` off,
    PyTorch's own allocator is kept and the peak it reports is exact.

    ``levels_at_a_time`` is how many pressure levels are decoded together; 0
    leaves the model as shipped. ``compare_with_shipped`` first runs the model
    as shipped, which needs an 80 GB GPU, and reports how far decoding in
    batches moves the forecast.
    """
    import json
    import os
    import time

    if not pooled_memory:
        os.environ["EARTH2STUDIO_DISABLE_RMM"] = "1"

    import torch

    import earth2studio.models.px.fcn3 as fcn3_module
    from earth2studio.models.px import FCN3

    package = FCN3.load_default_package()
    config = json.loads(Path(package.get("config.json")).read_text())
    model = FCN3.load_model(package).to("cuda")
    network = network_of(model)
    held_after_loading = None if pooled_memory else torch.cuda.memory_allocated() / _GB

    state = starting_state(model, CHECK_START)
    control = Run(CHECK_START, TRUE_SUN, member=0, steps=1, thinning=1)

    shipped = run_forecast(model, state, control) if compare_with_shipped else None
    if levels_at_a_time:
        decode_levels_in_batches(network, levels_at_a_time)
    if not pooled_memory:
        torch.cuda.reset_peak_memory_stats()

    first = run_forecast(model, state, control)
    tick = time.perf_counter()
    repeat = run_forecast(model, state, control)
    seconds_per_step = time.perf_counter() - tick
    other_member = run_forecast(model, state, replace(control, member=1))
    peak = None if pooled_memory else torch.cuda.max_memory_allocated() / _GB

    by_stage = {}
    if not pooled_memory:
        with memory_by_stage(network) as by_stage:
            run_forecast(model, state, control)

    return {
        "config": {key: config.get(key) for key in ("pos_embed", "add_grid", "add_zenith", "num_layers")},
        "auxiliary_input_channels": int(network.n_aux_chans),
        "auxiliary_latent_channels": int(network.aux_embed_dim),
        "fast_convolutions_available": bool(fcn3_module._cuda_extension_available),
        "levels_decoded_at_a_time": levels_at_a_time or "all 13, as shipped",
        "seconds_per_step": seconds_per_step,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_gb_total": torch.cuda.mem_get_info()[1] / _GB,
        "gpu_gb_in_use": gpu_gb_in_use(),
        "peak_gb_the_model_asked_for": peak,
        "gb_held_after_loading": held_after_loading,
        "memory_by_stage": by_stage,
        "change_from_decoding_in_batches": (
            {} if shipped is None else _largest_difference_in_each_field(first, shipped)
        ),
        "same_seed_max_t2m_difference_K": _largest_difference(first, repeat, "t2m"),
        "other_seed_max_t2m_difference_K": _largest_difference(first, other_member, "t2m"),
        "sun_max_disagreement": sun_disagreement(CHECK_START, first.lat.values, first.lon.values),
    }


def fact_lines(facts: dict) -> list[str]:
    """The model's facts, one per line, with the memory of each part of the network set out."""

    def lines(name: str, value) -> list[str]:
        if name == "memory_by_stage":
            return [
                f"{name}:",
                *(
                    f"  {stage}: " + ", ".join(f"{what} {gb:.1f}" for what, gb in memory.items())
                    for stage, memory in value.items()
                ),
            ]
        return [f"{name}: {value}"]

    return [line for name, value in facts.items() for line in lines(name, value)]
