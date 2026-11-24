"""Run Sun-intervention forecasts on cloud GPUs.

    uv run modal run modal_app.py::check
    uv run modal run modal_app.py::main --experiment smoke
"""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import modal
import numpy as np

from fcn3_interp.experiment import Experiment, Run, experiment_named, runs_from, starts_by_date
from fcn3_interp.rollout import run_forecast
from fcn3_interp.storage import (
    reference_dataset,
    reference_leads,
    reference_path,
    run_path,
    save_reference,
    save_run,
)
from fcn3_interp.sun import TRUE_SUN, BlockwiseSun, ShiftedSun, SunClock, cos_zenith, sun_as_seen

# The commit of Earth2Studio whose FCN3 wrapper this code was written against,
# with the Makani and torch-harmonics revisions that commit pins.
EARTH2STUDIO = "git+https://github.com/NVIDIA/earth2studio@0083dc7989b3d5cd33d36e8808e5e60ff4ebf37f"
MAKANI = "git+https://github.com/NVIDIA/makani.git@b38fcb2799d7dbc146fa60459f3f9823394a8bf1"
TORCH_HARMONICS = "git+https://github.com/NVIDIA/torch-harmonics.git@a632ca748a12bd9f74dbc1e00653317810991f74"

RESULTS_DIR = "/results"
CACHE_DIR = "/cache"
GPU = "H100"
HOUR = 3600

app = modal.App("fcn3-sun-intervention")

results = modal.Volume.from_name("fcn3-sun-intervention-results", create_if_missing=True)
downloads = modal.Volume.from_name("earth2studio-cache", create_if_missing=True)
VOLUMES = {RESULTS_DIR: results, CACHE_DIR: downloads}

# Earth2Studio's lockfile at that commit resolves this PyTorch, built for CUDA 13.
TORCH = "torch==2.13.0"
CUDA_BASE = "nvidia/cuda:13.0.3-devel-ubuntu24.04"

image = (
    modal.Image.from_registry(CUDA_BASE, add_python="3.12")
    .apt_install("git", "build-essential")
    .uv_pip_install(TORCH, "numpy", "setuptools", "setuptools-scm", "wheel")
    # torch-harmonics compiles its convolution kernels against the installed
    # PyTorch, so it cannot build in an isolated environment. The image builder
    # has no GPU, so the target architectures (A100, H100) are named explicitly.
    # The Python that Modal adds was built with clang and would look for it.
    .env(
        {
            "FORCE_CUDA_EXTENSION": "1",
            "TORCH_CUDA_ARCH_LIST": "8.0;9.0",
            "CC": "gcc",
            "CXX": "g++",
        }
    )
    .uv_pip_install(
        TORCH,
        f"torch-harmonics @ {TORCH_HARMONICS}",
        f"earth2studio[fcn3] @ {EARTH2STUDIO}",
        f"makani @ {MAKANI}",
        "zarr>=3",
        extra_options="--no-build-isolation-package torch-harmonics",
    )
    .env({"EARTH2STUDIO_CACHE": CACHE_DIR})
    .add_local_python_source("fcn3_interp")
)


def _load_model():
    from earth2studio.models.px import FCN3

    return FCN3.load_model(FCN3.load_default_package()).to("cuda")


def _era5(time, variable, lead_time=np.array([np.timedelta64(0, "h")]), device="cpu"):
    from earth2studio.data import ARCO_ERA5, fetch_data

    return fetch_data(
        ARCO_ERA5(verbose=False),
        time=np.asarray(time),
        variable=np.asarray(variable),
        lead_time=lead_time,
        device=device,
    )


def _initial_state(model, start: np.datetime64):
    return _era5([start], model.variables, device="cuda")


@contextmanager
def _sun_seen_as(clock: SunClock):
    """Hand the model the Sun field this clock shows it.

    The model's wrapper computes the Sun through this function each step, so
    editing its result edits the field the model receives. Raises if the model
    never asked for the Sun, which would mean the edit silently did nothing.
    """
    import makani.models.model_package as wrapper

    compute = wrapper.cos_zenith_angle
    asked = []

    def edited(*args, **kwargs):
        asked.append(True)
        return sun_as_seen(clock, compute(*args, **kwargs))

    wrapper.cos_zenith_angle = edited
    try:
        yield
    finally:
        wrapper.cos_zenith_angle = compute
    if not asked:
        raise RuntimeError("The model did not compute the Sun through the edited function")


def _network(model):
    """The network inside the model's wrappers: the part with the processing blocks."""
    return next(module for module in model.modules() if hasattr(module, "n_aux_chans"))


def _what_blocks_are_shown(model, initial_state, run: Run):
    """The encoded Sun, terrain and noise that every block receives during one forecast."""
    captured = []
    watching = _network(model).aux_encoder.register_forward_hook(
        lambda module, inputs, output: captured.append(output.detach().clone())
    )
    try:
        with _sun_seen_as(run.clock):
            run_forecast(model, initial_state, run)
    finally:
        watching.remove()
    (shown,) = captured
    return shown


@contextmanager
def _blocks_shown(model, shown, blocks: frozenset[int]):
    """Hand the chosen blocks ``shown`` in place of what the network encoded for this forecast.

    The network appends the same encoding to the input of every block, as its
    last channels. Terrain and noise are the same in both encodings, so only
    the Sun differs.
    """
    channels = shown.shape[-3]

    def shown_instead(block, inputs):
        (given,) = inputs
        replaced = given.clone()
        replaced[..., -channels:, :, :] = shown.reshape(replaced[..., -channels:, :, :].shape)
        return (replaced,)

    network = _network(model)
    hooks = [network.blocks[block].register_forward_pre_hook(shown_instead) for block in sorted(blocks)]
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


@contextmanager
def _sun_by_block(model, initial_state, run: Run, encodings: dict):
    """Apply a Sun that differs by block; other Sun clocks pass through untouched.

    ``encodings`` keeps what the blocks are shown under each other clock, so
    forecasts that differ only in which blocks are chosen share one extra pass.
    """
    if not isinstance(run.clock, BlockwiseSun):
        yield
        return
    if run.steps != 1:
        raise ValueError("A Sun that differs by block is defined for single steps only")
    elsewhere = replace(run, clock=run.clock.clock)
    key = (elsewhere.clock, elsewhere.member)
    if key not in encodings:
        encodings[key] = _what_blocks_are_shown(model, initial_state, elsewhere)
    with _blocks_shown(model, encodings[key], run.clock.blocks):
        yield


def _forecast_from(model, experiment: Experiment, start: np.datetime64) -> int:
    """Run the forecasts from one start that are not stored yet; returns how many."""
    pending = [
        (run, path)
        for run in runs_from(experiment, start)
        if not (path := run_path(RESULTS_DIR, experiment.name, run)).exists()
    ]
    if pending:
        initial_state = _initial_state(model, start)
    encodings = {}
    for run, path in pending:
        with _sun_seen_as(run.clock), _sun_by_block(model, initial_state, run, encodings):
            save_run(run_forecast(model, initial_state, run), path)
        results.commit()
    return len(pending)


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=12 * HOUR)
def forecast_starts(experiment_name: str, starts: list[str]) -> int:
    """Run an experiment's forecasts from several start times on one GPU."""
    experiment = experiment_named(experiment_name)
    model = _load_model()
    return sum(_forecast_from(model, experiment, np.datetime64(start)) for start in starts)


@app.function(image=image, volumes=VOLUMES, timeout=2 * HOUR)
def fetch_reference(experiment_name: str) -> None:
    """Store ERA5 2 m temperature and the land mask the analysis compares against."""
    experiment = experiment_named(experiment_name)
    era5_t2m = _era5(experiment.starts, ["t2m"], lead_time=reference_leads(experiment))
    land_fraction = _era5(experiment.starts[:1], ["lsm"])
    save_reference(
        reference_dataset(era5_t2m, land_fraction, experiment.thinning),
        reference_path(RESULTS_DIR, experiment.name),
    )
    results.commit()


def _sun_disagreement(start: np.datetime64, lat, lon) -> float:
    """Largest difference between our Sun and the one the model computes."""
    from datetime import timezone

    from makani.third_party.climt.zenith_angle import cos_zenith_angle

    utc_start = start.astype("datetime64[s]").item().replace(tzinfo=timezone.utc)
    theirs = cos_zenith_angle([utc_start], *np.meshgrid(lon, lat))[0]
    return float(np.abs(cos_zenith(start, lat, lon) - theirs).max())


def _gpu_gb_in_use() -> float:
    """Memory held on the GPU, read from the device.

    Earth2Studio replaces PyTorch's allocator with a pooled one, which keeps what
    it has claimed and does not support PyTorch's own peak counters.
    """
    import torch

    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**30


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=HOUR)
def check_model() -> dict:
    """Facts the experiment relies on, measured on the real model."""
    import json
    import time

    import earth2studio.models.px.fcn3 as fcn3_module
    from earth2studio.models.px import FCN3

    package = FCN3.load_default_package()
    config = json.loads(Path(package.get("config.json")).read_text())
    model = FCN3.load_model(package).to("cuda")
    network = next(m for m in model.modules() if hasattr(m, "n_aux_chans"))

    start = np.datetime64("2020-07-15T03")
    initial_state = _initial_state(model, start)
    control = Run(start, TRUE_SUN, member=0, steps=1, thinning=1)
    first = run_forecast(model, initial_state, control)

    tick = time.perf_counter()
    repeat = run_forecast(model, initial_state, control)
    seconds_per_step = time.perf_counter() - tick
    other_member = run_forecast(model, initial_state, replace(control, member=1))

    def largest_t2m_difference(other) -> float:
        return float(np.abs(first.sel(variable="t2m") - other.sel(variable="t2m")).max())

    return {
        "config": {key: config.get(key) for key in ("pos_embed", "add_grid", "add_zenith", "num_layers")},
        "auxiliary_input_channels": int(network.n_aux_chans),
        "auxiliary_latent_channels": int(network.aux_embed_dim),
        "fast_convolutions_available": bool(fcn3_module._cuda_extension_available),
        "seconds_per_step": seconds_per_step,
        "gpu_gb_in_use": _gpu_gb_in_use(),
        "same_seed_max_t2m_difference_K": largest_t2m_difference(repeat),
        "other_seed_max_t2m_difference_K": largest_t2m_difference(other_member),
        "sun_max_disagreement": _sun_disagreement(start, first.lat.values, first.lon.values),
    }


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=HOUR)
def check_block_swap() -> dict:
    """Whether handing blocks a different Sun behaves as it must, on one real forecast."""
    model = _load_model()
    network = _network(model)
    start = np.datetime64("2020-07-15T03")
    initial_state = _initial_state(model, start)
    moved = ShiftedSun(hours=3)
    every_block = frozenset(range(len(network.blocks)))
    whole_globe = frozenset(i for i, block in enumerate(network.blocks) if hasattr(block, "global_conv"))
    encodings = {}

    def t2m_under(clock: SunClock):
        run = Run(start, clock, member=0, steps=1, thinning=1)
        with _sun_seen_as(clock), _sun_by_block(model, initial_state, run, encodings):
            return run_forecast(model, initial_state, run).sel(variable="t2m")

    def rms(field) -> float:
        return float(np.sqrt((field**2).mean()))

    control = t2m_under(TRUE_SUN)
    full = t2m_under(moved) - control
    in_every_block = t2m_under(BlockwiseSun(moved, every_block)) - control
    in_whole_globe = t2m_under(BlockwiseSun(moved, whole_globe)) - control
    in_local = t2m_under(BlockwiseSun(moved, every_block - whole_globe)) - control
    return {
        "blocks": len(network.blocks),
        "whole_globe_blocks": sorted(whole_globe),
        "channels_shown_to_each_block": int(next(iter(encodings.values())).shape[-3]),
        "moved_sun_everywhere_rms_K": rms(full),
        "moved_sun_in_every_block_vs_everywhere_max_K": float(np.abs(in_every_block - full).max()),
        "moved_sun_in_whole_globe_blocks_rms_K": rms(in_whole_globe),
        "moved_sun_in_local_blocks_rms_K": rms(in_local),
        "parts_minus_whole_rms_K": rms(in_whole_globe + in_local - full),
    }


@app.local_entrypoint()
def check_blocks() -> None:
    for name, value in check_block_swap.remote().items():
        print(f"{name}: {value}")


@app.local_entrypoint()
def check() -> None:
    for name, value in check_model.remote().items():
        print(f"{name}: {value}")


@app.local_entrypoint()
def main(experiment: str = "smoke") -> None:
    spec = experiment_named(experiment)
    reference = fetch_reference.spawn(spec.name) if spec.paired_with is None else None
    days = [[str(start) for start in day] for day in starts_by_date(spec)]
    new_runs = sum(forecast_starts.map([spec.name] * len(days), days))
    if reference is not None:
        reference.get()
    print(f"{spec.name}: {new_runs} new forecasts stored")
