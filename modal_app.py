"""Run Sun-intervention forecasts on cloud GPUs.

    uv run modal run modal_app.py::check
    uv run modal run modal_app.py::main --experiment smoke
"""

from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path

import modal
import numpy as np

from fcn3_interp.experiment import (
    ONE_STEP,
    Experiment,
    Run,
    experiment_named,
    runs_from,
    starts_by_date,
)
from fcn3_interp.blocks import REGIONS, ShareSums, region_weights, switch_lines, switch_summary
from fcn3_interp.inside import (
    FAMILIES,
    LAYERS,
    SUN_HEIGHT_EDGES,
    ResponseCurve,
    Tally,
    WriteRanking,
    dipole_weights,
    gaussian_grid,
    ladder,
    ladder_lines,
    leading_units,
    predictors,
    sufficient_statistics,
    summary,
    summary_lines,
    sun_reading,
    unit_choices,
    unit_lines,
    write_destinations,
    write_pieces,
)
from fcn3_interp.rollout import run_forecast
from fcn3_interp.storage import (
    reference_dataset,
    reference_leads,
    reference_path,
    run_path,
    save_reference,
    save_run,
)
from fcn3_interp.sun import (
    TRUE_SUN,
    BlockwiseSun,
    ShiftedSun,
    SunClock,
    cos_zenith,
    dark_throughout_step,
    sun_as_seen,
    sun_time,
)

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


def _nonlinear_step(block_module):
    import torch

    return next(m for m in block_module.mlp.modules() if isinstance(m, torch.nn.GELU))


@contextmanager
def _units_taking(network, activity: dict, units: list[list[int]]):
    """Make chosen units take the activity they had in another forecast.

    ``activity`` holds, per block, what came out of the nonlinear step in that
    other forecast. Every other unit keeps whatever this forecast gives it.
    """
    import torch

    by_block = {}
    for block, unit in units:
        by_block.setdefault(block, []).append(unit)
    hooks = []
    for block, chosen in by_block.items():
        index = torch.as_tensor(chosen, device=activity[block].device)

        def taken(layer, inputs, output, source=activity[block], index=index):
            replaced = output.clone()
            replaced[:, index] = source[:, index].to(replaced.dtype)
            return replaced

        hooks.append(_nonlinear_step(network.blocks[block]).register_forward_hook(taken))
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


@contextmanager
def _recording(network, blocks: list[int], layers: tuple[str, ...] = LAYERS):
    """Record chosen layers of the chosen blocks during a forecast.

    Each block mixes its input linearly, applies one nonlinear step, and writes
    the result back. The layers are what goes into and comes out of the
    nonlinear step and what the block hands on. Each recording is large, so
    callers that need only one layer should ask for only that one.
    """
    record = {block: {} for block in blocks}
    hooks = []
    for block in blocks:
        module = network.blocks[block]
        nonlinearity = _nonlinear_step(module)

        def keep_around_nonlinearity(layer, inputs, output, into=record[block]):
            if "before_nonlinearity" in layers:
                into["before_nonlinearity"] = inputs[0].detach().clone()
            if "after_nonlinearity" in layers:
                into["after_nonlinearity"] = output.detach().clone()

        def keep_written(layer, inputs, output, into=record[block]):
            if "written" in layers:
                into["written"] = output.detach().clone()

        hooks += [
            nonlinearity.register_forward_hook(keep_around_nonlinearity),
            module.register_forward_hook(keep_written),
        ]
    try:
        yield record
    finally:
        for hook in hooks:
            hook.remove()


def _on_internal_grid(field: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Sample a field on the 0.25 degree grid at the nearest points to the model's internal grid."""
    rows = np.round((90.0 - lat) / 0.25).astype(int)
    columns = np.round(lon / 0.25).astype(int) % field.shape[-1]
    return field[np.ix_(rows, columns)]


def _land_fraction(start: str) -> np.ndarray:
    return np.asarray(_era5([np.datetime64(start)], ["lsm"]).values)[0, 0, 0]


def _tally_changes(model, blocks: list[int], starts: list[str], moved: SunClock, land_fraction, layers):
    """Sum how chosen layers of each block change when that block alone gets the moved Sun.

    Returns the sums per block and layer, the same for the Sun's own encoding,
    and the shape of the model's internal grid.
    """
    import torch

    network = _network(model)
    tallies = {block: {layer: Tally() for layer in layers} for block in blocks}
    sun_encoding = Tally()

    def on_gpu(array: np.ndarray):
        return torch.as_tensor(array, dtype=torch.float32, device="cuda")

    def flat(tensor):
        return tensor.float().reshape(tensor.shape[-3], -1)

    for start in (np.datetime64(start) for start in starts):
        initial_state = _initial_state(model, start)
        under_true_sun = Run(start, TRUE_SUN, member=0, steps=1, thinning=1)
        shown_moved = _what_blocks_are_shown(model, initial_state, replace(under_true_sun, clock=moved))
        shown_true = _what_blocks_are_shown(model, initial_state, under_true_sun)

        lat, lon, area = gaussian_grid(*shown_true.shape[-2:])
        land = _on_internal_grid(land_fraction, lat, lon) > 0.5
        told = sun_time(moved, start, start)
        night = dark_throughout_step(start, lat, lon) & dark_throughout_step(told, lat, lon)
        patterns, weights, dark = (
            on_gpu(predictors(moved, start, lat, lon, land)),
            on_gpu(area),
            on_gpu(night.reshape(-1)),
        )

        def add_to(tally: Tally, change) -> None:
            tally.add(*(s.cpu().numpy() for s in sufficient_statistics(change, patterns, weights, dark)))

        add_to(sun_encoding, flat(shown_moved - shown_true))
        with _recording(network, blocks) as before:
            run_forecast(model, initial_state, under_true_sun)
        for block in blocks:
            with _recording(network, [block]) as after, _blocks_shown(model, shown_moved, frozenset({block})):
                run_forecast(model, initial_state, under_true_sun)
            for layer in layers:
                add_to(tallies[block][layer], flat(after[block][layer] - before[block][layer]))

    return tallies, sun_encoding, list(shown_true.shape[-2:])


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=2 * HOUR)
def look_inside_blocks(blocks: list[int], starts: list[str], hours: int) -> dict:
    """How three layers of each chosen block change when that block alone gets the moved Sun."""
    model = _load_model()
    tallies, sun_encoding, grid = _tally_changes(
        model, blocks, starts, ShiftedSun(hours=hours), _land_fraction(starts[0]), LAYERS
    )
    return {
        "sun_moved_hours": hours,
        "forecast_starts": len(starts),
        "internal_grid": grid,
        "sun_encoding_explained_by_dipole": sun_encoding.explained(FAMILIES["dipole"]),
        "blocks": summary(tallies),
    }


def _pressure_levels(model, network) -> list[str]:
    """The pressure level of each group of channels the network keeps, in its own order."""
    names = [str(name) for name in model.variables]
    first_of_each = network.atmo_channels.reshape(network.n_atmo_groups, -1)[:, 0].tolist()
    return ["".join(character for character in names[index] if character.isdigit()) for index in first_of_each]


def _what_a_unit_writes(block_module, unit: int) -> np.ndarray:
    """What one internal unit adds to each output channel, per unit of its activity."""
    import torch

    write_back = [m for m in block_module.mlp.modules() if isinstance(m, torch.nn.Conv2d)][-1]
    scale = block_module.layer_scale.weight.reshape(-1)
    return (scale * write_back.weight[:, unit, 0, 0]).detach().float().cpu().numpy()


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=2 * HOUR)
def follow_sun_units(blocks: list[int], starts: list[str], hours: int, units_per_block: int) -> dict:
    """What the few units that carry the Sun do: when they read it, how they respond, where they write."""
    model = _load_model()
    network = _network(model)
    land_fraction = _land_fraction(starts[0])
    around = ("before_nonlinearity", "after_nonlinearity")
    tallies, _, grid = _tally_changes(model, blocks, starts[::4], ShiftedSun(hours=hours), land_fraction, around)

    chosen = {block: leading_units(tallies[block]["after_nonlinearity"], units_per_block) for block in blocks}
    readings = {
        block: {
            unit: sun_reading(*dipole_weights(tallies[block]["before_nonlinearity"], unit)[:2])
            for unit, _ in chosen[block]
        }
        for block in blocks
    }
    curves = {block: {unit: {layer: ResponseCurve() for layer in around} for unit, _ in chosen[block]} for block in blocks}

    lat, lon, area = gaussian_grid(*grid)
    land = (_on_internal_grid(land_fraction, lat, lon) > 0.5).reshape(-1)
    for start in (np.datetime64(start) for start in starts):
        initial_state = _initial_state(model, start)
        with _recording(network, blocks) as record:
            run_forecast(model, initial_state, Run(start, TRUE_SUN, member=0, steps=1, thinning=1))
        for block in blocks:
            for unit, reading in readings[block].items():
                followed = start + np.timedelta64(int(round(reading.hours_into_step * HOUR)), "s")
                sun_height = cos_zenith(followed, lat, lon).reshape(-1)
                for layer in around:
                    activity = record[block][layer][0, unit].float().reshape(-1).cpu().numpy()
                    curves[block][unit][layer].add(sun_height, activity, area, land)

    levels = _pressure_levels(model, network)
    return {
        "sun_moved_hours": hours,
        "forecast_starts": len(starts),
        "sun_height_edges": SUN_HEIGHT_EDGES.tolist(),
        "blocks": {
            str(block): [
                {
                    "unit": unit,
                    "share_of_change": share,
                    "reads_hours_into_step": readings[block][unit].hours_into_step,
                    "rises_with_sun": readings[block][unit].rises_with_sun,
                    "activity": curves[block][unit]["after_nonlinearity"].means(),
                    "input": curves[block][unit]["before_nonlinearity"].means(),
                    "writes": write_destinations(
                        _what_a_unit_writes(network.blocks[block], unit), levels, network.atmo_embed_dim
                    ),
                }
                for unit, share in chosen[block]
            ]
            for block in blocks
        },
    }


# The three blocks that carry almost all of the Sun's effect.
SUN_BLOCKS = [0, 4, 5]


@app.local_entrypoint()
def inside(out: str = "results/inside_blocks.json") -> None:
    starts = [str(start) for start in ONE_STEP.starts[::3]]
    found = look_inside_blocks.remote(SUN_BLOCKS, starts, 3)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(found, indent=2))
    print(f"Sun encoding explained by a dipole: {found['sun_encoding_explained_by_dipole']:.3f}")
    print("\n".join(summary_lines(found["blocks"])))


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=2 * HOUR)
def switch_units(choices: list[dict], starts: list[str], hours: int) -> dict:
    """Whether chosen units carry the response to a moved Sun, by swapping their activity.

    Each choice is tested two ways. Alone: the model sees the true Sun, and only
    the chosen units take the activity they had under the moved Sun. Frozen: the
    model sees the moved Sun, and only the chosen units are held at their
    true-Sun activity.
    """
    model = _load_model()
    network = _network(model)
    moved = ShiftedSun(hours=hours)
    blocks = sorted({block for choice in choices for block, _ in choice["units"]})
    every_unit = [pair for choice in choices for pair in choice["units"]]
    for block, unit in every_unit:
        width = [m for m in network.blocks[block].mlp.modules() if hasattr(m, "out_channels")][0].out_channels
        if not 0 <= unit < width:
            raise ValueError(f"Block {block} has no unit {unit}")
    land_fraction = _land_fraction(starts[0])

    sums = {
        choice["name"]: {mode: {region: ShareSums() for region in REGIONS} for mode in ("alone", "frozen")}
        for choice in choices
    }
    whole_sums = {region: ShareSums() for region in REGIONS}

    for position, start in enumerate(np.datetime64(start) for start in starts):
        initial_state = _initial_state(model, start)
        under_true_sun = Run(start, TRUE_SUN, member=0, steps=1, thinning=4)
        under_moved_sun = replace(under_true_sun, clock=moved)

        def t2m(run: Run):
            return run_forecast(model, initial_state, run, variables=["t2m"]).sel(variable="t2m").isel(lead_time=0)

        with _recording(network, blocks) as recorded_true:
            control = t2m(under_true_sun)
        with _recording(network, blocks) as recorded_moved:
            whole = t2m(under_moved_sun).values - control.values
        true_activity = {block: recorded_true[block]["after_nonlinearity"] for block in blocks}
        moved_activity = {block: recorded_moved[block]["after_nonlinearity"] for block in blocks}

        if position == 0:
            with _units_taking(network, true_activity, every_unit):
                unchanged = t2m(under_true_sun)
            if float(np.abs(unchanged.values - control.values).max()) > 1e-6:
                raise RuntimeError("Giving units their own activity changed the forecast")

        lat, lon = control.lat.values, control.lon.values
        land = _on_internal_grid(land_fraction, lat, lon) > 0.5
        weights = region_weights(start, sun_time(moved, start, start), lat, lon, land)

        def add(tally: dict, part: np.ndarray) -> None:
            for region in REGIONS:
                tally[region].add(part, whole, weights[region])

        add(whole_sums, whole)
        for choice in choices:
            with _units_taking(network, moved_activity, choice["units"]):
                add(sums[choice["name"]]["alone"], t2m(under_true_sun).values - control.values)
            with _units_taking(network, true_activity, choice["units"]):
                add(sums[choice["name"]]["frozen"], t2m(under_moved_sun).values - control.values)

    return {
        "sun_moved_hours": hours,
        "forecast_starts": len(starts),
        "units": {choice["name"]: choice["units"] for choice in choices},
        **switch_summary(sums, whole_sums),
    }


def _write_weights(block_module):
    """The fixed map from a block's internal units to what it adds to each output channel."""
    import torch

    write_back = [m for m in block_module.mlp.modules() if isinstance(m, torch.nn.Conv2d)][-1]
    scale = block_module.layer_scale.weight.reshape(-1, 1)
    return (scale * write_back.weight[:, :, 0, 0]).detach().float()


def _true_and_moved(model, network, blocks: list[int], initial_state, start, moved: SunClock):
    """One start under both Suns: the control forecast, the whole change, and each block's activity under each."""
    under_true_sun = Run(start, TRUE_SUN, member=0, steps=1, thinning=4)

    def t2m(run: Run):
        return run_forecast(model, initial_state, run, variables=["t2m"]).sel(variable="t2m").isel(lead_time=0)

    only_activity = ("after_nonlinearity",)
    with _recording(network, blocks, only_activity) as recorded_true:
        control = t2m(under_true_sun)
    with _recording(network, blocks, only_activity) as recorded_moved:
        whole = t2m(replace(under_true_sun, clock=moved)).values - control.values
    true_activity = {block: recorded_true[block]["after_nonlinearity"] for block in blocks}
    moved_activity = {block: recorded_moved[block]["after_nonlinearity"] for block in blocks}
    return t2m, control, whole, true_activity, moved_activity


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=2 * HOUR)
def rank_units_by_what_they_write(blocks: list[int], starts: list[str], hours: int) -> dict:
    """Rank each block's units by their share of its write, then swap the leading ones in growing sets.

    The ranking is exact for what a block writes. Swapping the leading 1, 2,
    4, ... units then shows how many are needed to carry the block's effect on
    the forecast.
    """
    import torch

    model = _load_model()
    network = _network(model)
    moved = ShiftedSun(hours=hours)
    weights = {block: _write_weights(network.blocks[block]) for block in blocks}
    land_fraction = _land_fraction(starts[0])

    rankings = {block: WriteRanking() for block in blocks}

    def add_to_rankings(start: np.datetime64) -> None:
        """Rank from one start. Its large tensors are released when this returns."""
        initial_state = _initial_state(model, start)
        _, _, _, true_activity, moved_activity = _true_and_moved(model, network, blocks, initial_state, start, moved)
        area = torch.as_tensor(
            gaussian_grid(*true_activity[blocks[0]].shape[-2:])[2], dtype=torch.float32, device="cuda"
        )
        for block in blocks:
            change = (moved_activity.pop(block) - true_activity.pop(block)).float()
            per_unit, whole = write_pieces(change.reshape(change.shape[-3], -1), weights[block], area)
            rankings[block].add(per_unit.cpu().numpy(), whole.item())
            del change, per_unit, whole

    for start in (np.datetime64(start) for start in starts[::4]):
        add_to_rankings(start)

    rungs = {block: ladder(weights[block].shape[1]) for block in blocks}
    order = {block: rankings[block].leading(weights[block].shape[1]) for block in blocks}
    names = {(block, rung): f"block {block} leading {rung}" for block in blocks for rung in rungs[block]}
    sums = {name: {mode: {region: ShareSums() for region in REGIONS} for mode in ("alone", "frozen")} for name in names.values()}
    whole_sums = {region: ShareSums() for region in REGIONS}

    for position, start in enumerate(np.datetime64(start) for start in starts):
        initial_state = _initial_state(model, start)
        t2m, control, whole, true_activity, moved_activity = _true_and_moved(
            model, network, blocks, initial_state, start, moved
        )
        under_true_sun = Run(start, TRUE_SUN, member=0, steps=1, thinning=4)
        under_moved_sun = replace(under_true_sun, clock=moved)
        if position == 0:
            everything = [[block, unit] for block in blocks for unit in order[block]]
            with _units_taking(network, true_activity, everything):
                unchanged = t2m(under_true_sun)
            if float(np.abs(unchanged.values - control.values).max()) > 1e-6:
                raise RuntimeError("Giving units their own activity changed the forecast")

        lat, lon = control.lat.values, control.lon.values
        land = _on_internal_grid(land_fraction, lat, lon) > 0.5
        region = region_weights(start, sun_time(moved, start, start), lat, lon, land)

        def add(tally: dict, part: np.ndarray) -> None:
            for name in REGIONS:
                tally[name].add(part, whole, region[name])

        add(whole_sums, whole)
        for (block, rung), name in names.items():
            chosen = [[block, unit] for unit in order[block][:rung]]
            with _units_taking(network, moved_activity, chosen):
                add(sums[name]["alone"], t2m(under_true_sun).values - control.values)
            with _units_taking(network, true_activity, chosen):
                add(sums[name]["frozen"], t2m(under_moved_sun).values - control.values)

    found = switch_summary(sums, whole_sums)
    return {
        "sun_moved_hours": hours,
        "forecast_starts": len(starts),
        "whole": found["whole"],
        "blocks": {
            str(block): {
                "units": weights[block].shape[1],
                "sum_of_shares": float(rankings[block].shares.sum()),
                "ranked": [
                    {"unit": unit, "share": float(rankings[block].shares[unit])} for unit in order[block][:40]
                ],
                "ladder": [{"units": rung, **found["choices"][names[(block, rung)]]} for rung in rungs[block]],
            }
            for block in blocks
        },
    }


@app.local_entrypoint()
def ranking(out: str = "results/unit_ranking.json") -> None:
    starts = [str(start) for start in ONE_STEP.starts[::6]]
    found = rank_units_by_what_they_write.remote(SUN_BLOCKS, starts, 3)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(found, indent=2))
    print("\n".join(ladder_lines(found)))


@app.local_entrypoint()
def switches(followed: str = "results/sun_units.json", out: str = "results/unit_switches.json") -> None:
    choices = unit_choices(json.loads(Path(followed).read_text())["blocks"], singles_per_block=4)
    starts = [str(start) for start in ONE_STEP.starts[::6]]
    found = switch_units.remote(choices, starts, 3)
    Path(out).write_text(json.dumps(found, indent=2))
    print("\n".join(switch_lines(found)))


@app.local_entrypoint()
def units(out: str = "results/sun_units.json") -> None:
    starts = [str(start) for start in ONE_STEP.starts[::3]]
    found = follow_sun_units.remote(SUN_BLOCKS, starts, 3, 6)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(found, indent=2))
    print("\n".join(unit_lines(found["blocks"])))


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
