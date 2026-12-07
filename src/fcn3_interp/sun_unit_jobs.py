"""What happens inside the blocks that carry the Sun: their layers, their units, and swaps of the units' activity.

Each job runs on a machine with the model and returns what it measured; none
of them stores forecasts. ``progress`` is called as each start time begins, so
a caller can tell a working job from a stuck one. None of them knows which
service submitted it.
"""

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import replace

import numpy as np

from fcn3_interp.blocks import REGIONS, ShareSums, region_weights, switch_lines, switch_summary
from fcn3_interp.experiment import ONE_STEP, Run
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
from fcn3_interp.model import era5_fields, load_model, network_of, starting_state
from fcn3_interp.rollout import run_forecast
from fcn3_interp.sun import TRUE_SUN, ShiftedSun, SunClock, cos_zenith, dark_throughout_step, sun_time
from fcn3_interp.sun_edits import blocks_shown, what_blocks_are_shown

HOUR = 3600
# The three blocks that carry almost all of the Sun's effect.
SUN_BLOCKS = (0, 4, 5)
SUN_MOVED_HOURS = 3


def _nothing_more() -> None:
    """What to do as each start begins, where nothing needs to know."""


def one_step_starts(every: int) -> list[str]:
    """Every nth start of the single-step experiment."""
    return [str(start) for start in ONE_STEP.starts[::every]]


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
    return np.asarray(era5_fields([np.datetime64(start)], ["lsm"]).values)[0, 0, 0]


def _tally_changes(model, blocks: list[int], starts: list[str], moved: SunClock, land_fraction, layers, progress):
    """Sum how chosen layers of each block change when that block alone gets the moved Sun.

    Returns the sums per block and layer, the same for the Sun's own encoding,
    and the shape of the model's internal grid.
    """
    import torch

    network = network_of(model)
    tallies = {block: {layer: Tally() for layer in layers} for block in blocks}
    sun_encoding = Tally()

    def on_gpu(array: np.ndarray):
        return torch.as_tensor(array, dtype=torch.float32, device="cuda")

    def flat(tensor):
        return tensor.float().reshape(tensor.shape[-3], -1)

    for start in (np.datetime64(start) for start in starts):
        progress()
        initial_state = starting_state(model, start)
        under_true_sun = Run(start, TRUE_SUN, member=0, steps=1, thinning=1)
        shown_moved = what_blocks_are_shown(model, initial_state, replace(under_true_sun, clock=moved))
        shown_true = what_blocks_are_shown(model, initial_state, under_true_sun)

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
            with _recording(network, [block]) as after, blocks_shown(model, shown_moved, frozenset({block})):
                run_forecast(model, initial_state, under_true_sun)
            for layer in layers:
                add_to(tallies[block][layer], flat(after[block][layer] - before[block][layer]))

    return tallies, sun_encoding, list(shown_true.shape[-2:])


def look_inside_blocks(blocks: Sequence[int], starts: list[str], hours: int, progress: Callable[[], None] = _nothing_more) -> dict:
    """How three layers of each chosen block change when that block alone gets the moved Sun."""
    model = load_model()
    tallies, sun_encoding, grid = _tally_changes(
        model, blocks, starts, ShiftedSun(hours=hours), _land_fraction(starts[0]), LAYERS, progress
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


def follow_sun_units(
    blocks: Sequence[int], starts: list[str], hours: int, units_per_block: int, progress: Callable[[], None] = _nothing_more
) -> dict:
    """What the few units that carry the Sun do: when they read it, how they respond, where they write."""
    model = load_model()
    network = network_of(model)
    land_fraction = _land_fraction(starts[0])
    around = ("before_nonlinearity", "after_nonlinearity")
    tallies, _, grid = _tally_changes(
        model, blocks, starts[::4], ShiftedSun(hours=hours), land_fraction, around, progress
    )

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
        progress()
        initial_state = starting_state(model, start)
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


def switch_units(choices: list[dict], starts: list[str], hours: int, progress: Callable[[], None] = _nothing_more) -> dict:
    """Whether chosen units carry the response to a moved Sun, by swapping their activity.

    Each choice is tested two ways. Alone: the model sees the true Sun, and only
    the chosen units take the activity they had under the moved Sun. Frozen: the
    model sees the moved Sun, and only the chosen units are held at their
    true-Sun activity.
    """
    model = load_model()
    network = network_of(model)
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
        progress()
        initial_state = starting_state(model, start)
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


def rank_units_by_what_they_write(
    blocks: Sequence[int], starts: list[str], hours: int, progress: Callable[[], None] = _nothing_more
) -> dict:
    """Rank each block's units by their share of its write, then swap the leading ones in growing sets.

    The ranking is exact for what a block writes. Swapping the leading 1, 2,
    4, ... units then shows how many are needed to carry the block's effect on
    the forecast.
    """
    import torch

    model = load_model()
    network = network_of(model)
    moved = ShiftedSun(hours=hours)
    weights = {block: _write_weights(network.blocks[block]) for block in blocks}
    land_fraction = _land_fraction(starts[0])

    rankings = {block: WriteRanking() for block in blocks}

    def add_to_rankings(start: np.datetime64) -> None:
        """Rank from one start. Its large tensors are released when this returns."""
        progress()
        initial_state = starting_state(model, start)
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
        progress()
        initial_state = starting_state(model, start)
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




def switch_followed_units(
    followed: dict, starts: list[str], hours: int, progress: Callable[[], None] = _nothing_more
) -> dict:
    """``switch_units`` on the leading units ``follow_sun_units`` found, singly and in groups."""
    return switch_units(unit_choices(followed["blocks"], singles_per_block=4), starts, hours, progress)


def measurement_lines(measurement: str, found: dict) -> list[str]:
    """What one of these measurements found, as lines to print."""
    match measurement:
        case "inside":
            return [
                f"Sun encoding explained by a dipole: {found['sun_encoding_explained_by_dipole']:.3f}",
                *summary_lines(found["blocks"]),
            ]
        case "units":
            return unit_lines(found["blocks"])
        case "switches":
            return switch_lines(found)
        case "ranking":
            return ladder_lines(found)
    raise ValueError(f"Unknown measurement {measurement!r}; choose inside, units, switches or ranking")
