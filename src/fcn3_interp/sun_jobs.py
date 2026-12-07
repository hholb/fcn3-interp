"""The Sun intervention's work on a machine that has ERA5 or the model: fetch, forecast, check, report.

Each job takes an experiment's name and a folder to keep results in, and skips
what is already there, so it can be run again after an interruption. None of
them knows which service submitted it.
"""

from collections.abc import Callable, Sequence
from itertools import groupby
from pathlib import Path
import shutil
from time import monotonic

import numpy as np

from fcn3_interp.experiment import Run, experiment_named, runs_from
from fcn3_interp.model import CHECK_START, era5_fields, load_model, network_of, starting_state
from fcn3_interp.report import comparison, report
from fcn3_interp.rollout import run_forecast
from fcn3_interp.storage import (
    reference_dataset,
    reference_leads,
    reference_fits,
    reference_path,
    run_path,
    save_reference,
    save_run,
)
from fcn3_interp.sun import TRUE_SUN, BlockwiseSun, ShiftedSun, SunClock
from fcn3_interp.sun_edits import sun_shown


def _nothing_more() -> None:
    """What to do after each result is stored, where storing it is all there is to do."""


def pending_runs(experiment_name: str, root: Path | str, starts: Sequence[str] | None = None) -> list[Run]:
    """The experiment's forecasts not stored yet, in start order, from all starts or only these."""
    experiment = experiment_named(experiment_name)
    chosen = experiment.starts if starts is None else tuple(np.datetime64(start) for start in starts)
    return [
        run
        for start in chosen
        for run in runs_from(experiment, start)
        if not run_path(root, experiment.name, run).exists()
    ]


def forecast(
    experiment_name: str,
    root: Path | str,
    starts: Sequence[str] | None = None,
    minutes: float | None = None,
    after_storing: Callable[[], None] = _nothing_more,
) -> dict[str, int]:
    """Run the experiment's forecasts that are not stored yet; returns how many were new and how many remain.

    With ``minutes``, no new forecast is begun once that long has passed since
    the model was built, so a call returns inside a service's time limit and
    the next call carries on.
    """
    pending = pending_runs(experiment_name, root, starts)
    if not pending:
        return {"new": 0, "remaining": 0}
    model = load_model()
    deadline = None if minutes is None else monotonic() + 60 * minutes
    new = 0
    for start, runs in groupby(pending, key=lambda run: run.start):
        if deadline is not None and monotonic() > deadline:
            break
        state, encodings = starting_state(model, start), {}
        for run in runs:
            if deadline is not None and monotonic() > deadline:
                break
            with sun_shown(model, state, run, encodings):
                result = run_forecast(model, state, run)
            save_run(result, run_path(root, experiment_name, run))
            after_storing()
            new += 1
    return {"new": new, "remaining": len(pending) - new}


def store_reference(experiment_name: str, root: Path | str) -> bool:
    """Store ERA5 2 m temperature and the land mask the analysis compares against; returns whether it was new.

    An experiment paired with another is compared against that one's reference.
    A stored reference that no longer matches the experiment's starts, leads or
    grid is fetched again.
    """
    experiment = experiment_named(experiment_name)
    path = reference_path(root, experiment.name)
    if experiment.paired_with is not None:
        return False
    if path.exists():
        if reference_fits(path, experiment):
            return False
        shutil.rmtree(path)
    era5_t2m = era5_fields(experiment.starts, ["t2m"], lead_time=reference_leads(experiment))
    land_fraction = era5_fields(experiment.starts[:1], ["lsm"])
    save_reference(reference_dataset(era5_t2m, land_fraction, experiment.thinning), path)
    return True


def block_swap_facts() -> dict:
    """Whether handing blocks a different Sun behaves as it must, on one real forecast."""
    model = load_model()
    network = network_of(model)
    initial_state = starting_state(model, CHECK_START)
    moved = ShiftedSun(hours=3)
    every_block = frozenset(range(len(network.blocks)))
    whole_globe = frozenset(i for i, block in enumerate(network.blocks) if hasattr(block, "global_conv"))
    encodings = {}

    def t2m_under(clock: SunClock):
        run = Run(CHECK_START, clock, member=0, steps=1, thinning=1)
        with sun_shown(model, initial_state, run, encodings):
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


def report_lines(experiment_names: Sequence[str], root: Path | str) -> list[str]:
    """What one experiment found, or with several, their headline numbers side by side."""
    if len(experiment_names) == 1:
        return report(experiment_named(experiment_names[0]), Path(root))
    return comparison(list(experiment_names), Path(root))
