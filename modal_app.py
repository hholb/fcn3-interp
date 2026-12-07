"""Run forecasts on Modal's cloud GPUs: the Sun intervention and the storm-deepening check.

The same jobs run on ALCF's Sophia and Crux through ``cluster_app.py``.

    uv run modal run modal_app.py::check
    uv run modal run modal_app.py::main --experiment smoke
    uv run modal run modal_app.py::storms --limit 1 --members 2
"""

import json
from pathlib import Path

import modal

from fcn3_interp import storm_jobs, sun_jobs, sun_unit_jobs
from fcn3_interp.cases import case_from, first_of_each_kind, load_cases, record_of, save_cases
from fcn3_interp.experiment import experiment_named, starts_by_date
from fcn3_interp.model import LEVELS_DECODED_AT_A_TIME, fact_lines, model_facts
from fcn3_interp.storm_check import FORECAST_STEPS, MEMBERS
from fcn3_interp.sun_unit_jobs import SUN_BLOCKS, SUN_MOVED_HOURS, measurement_lines, one_step_starts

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


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=12 * HOUR)
def forecast_starts(experiment_name: str, starts: list[str]) -> int:
    """Run an experiment's forecasts from several start times on one GPU."""
    return sun_jobs.forecast(experiment_name, RESULTS_DIR, starts, after_storing=results.commit)["new"]


@app.function(image=image, volumes=VOLUMES, timeout=2 * HOUR)
def fetch_reference(experiment_name: str) -> None:
    """Store ERA5 2 m temperature and the land mask the analysis compares against."""
    sun_jobs.store_reference(experiment_name, RESULTS_DIR)
    results.commit()


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=HOUR)
def check_model(pooled_memory: bool, levels_at_a_time: int, compare_with_shipped: bool) -> dict:
    """Facts the experiments rely on, measured on the real model."""
    return model_facts(pooled_memory, levels_at_a_time, compare_with_shipped)


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=HOUR)
def check_block_swap() -> dict:
    """Whether handing blocks a different Sun behaves as it must, on one real forecast."""
    return sun_jobs.block_swap_facts()


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=2 * HOUR)
def look_inside_blocks(blocks: list[int], starts: list[str], hours: int) -> dict:
    return sun_unit_jobs.look_inside_blocks(blocks, starts, hours)


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=2 * HOUR)
def follow_sun_units(blocks: list[int], starts: list[str], hours: int, units_per_block: int) -> dict:
    return sun_unit_jobs.follow_sun_units(blocks, starts, hours, units_per_block)


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=2 * HOUR)
def switch_followed_units(followed: dict, starts: list[str], hours: int) -> dict:
    return sun_unit_jobs.switch_followed_units(followed, starts, hours)


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=2 * HOUR)
def rank_units_by_what_they_write(blocks: list[int], starts: list[str], hours: int) -> dict:
    return sun_unit_jobs.rank_units_by_what_they_write(blocks, starts, hours)


def _keep(measurement: str, found: dict, out: str) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(found, indent=2))
    print("\n".join(measurement_lines(measurement, found)))


@app.local_entrypoint()
def inside(out: str = "results/inside_blocks.json") -> None:
    _keep("inside", look_inside_blocks.remote(list(SUN_BLOCKS), one_step_starts(3), SUN_MOVED_HOURS), out)


@app.local_entrypoint()
def units(out: str = "results/sun_units.json") -> None:
    _keep("units", follow_sun_units.remote(list(SUN_BLOCKS), one_step_starts(3), SUN_MOVED_HOURS, 6), out)


@app.local_entrypoint()
def switches(followed: str = "results/sun_units.json", out: str = "results/unit_switches.json") -> None:
    found = switch_followed_units.remote(json.loads(Path(followed).read_text()), one_step_starts(6), SUN_MOVED_HOURS)
    _keep("switches", found, out)


@app.local_entrypoint()
def ranking(out: str = "results/unit_ranking.json") -> None:
    _keep("ranking", rank_units_by_what_they_write.remote(list(SUN_BLOCKS), one_step_starts(6), SUN_MOVED_HOURS), out)


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=12 * HOUR)
def forecast_storms(records: list[dict], members: int, steps: int) -> int:
    """Forecast each storm from 24 hours before its window, keeping the fields around it."""
    return storm_jobs.forecast_storms(records, RESULTS_DIR, members, steps, after_storing=results.commit)


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=12 * HOUR)
def step_through_windows(records: list[dict]) -> int:
    """Take one step from each 6-hourly state inside each storm's window."""
    return storm_jobs.step_through_windows(records, RESULTS_DIR, after_storing=results.commit)


@app.function(image=image, volumes=VOLUMES, timeout=4 * HOUR)
def fetch_observed_storms(records: list[dict], steps: int) -> int:
    """Store ERA5's fields around each storm over the forecast period; returns how many were new."""
    return storm_jobs.store_observed(records, RESULTS_DIR, steps, after_storing=results.commit)


@app.function(image=image, volumes=VOLUMES, timeout=4 * HOUR, memory=16384)
def find_winter_cases(first_day: str, last_day: str, count: int) -> list[dict]:
    """Follow every low over the northern oceans through a winter and draw the cases from them."""
    return storm_jobs.winter_case_records([(first_day, last_day)], count)


def _records(cases_file: str, limit: int) -> list[dict]:
    """The cases in a file, or with a limit the first so many of each kind."""
    cases = load_cases(cases_file)
    return [record_of(case) for case in (first_of_each_kind(cases, limit) if limit else cases)]


def _dealt(records: list[dict], workers: int) -> list[list[dict]]:
    """Share cases between workers, one hand each."""
    return [hand for hand in (records[worker::workers] for worker in range(workers)) if hand]


@app.local_entrypoint()
def storms_observed(cases: str = "cases/tropical.json", limit: int = 0) -> None:
    stored = fetch_observed_storms.remote(_records(cases, limit), FORECAST_STEPS)
    print(f"ERA5 fields stored for {stored} more storms")


@app.local_entrypoint()
def storms(
    cases: str = "cases/tropical.json",
    members: int = MEMBERS,
    limit: int = 0,
    workers: int = 4,
) -> None:
    """Forecast the storms. Stored forecasts are not named by length, so every run uses the check's own."""
    hands = _dealt(_records(cases, limit), workers)
    new = sum(forecast_storms.map(hands, [members] * len(hands), [FORECAST_STEPS] * len(hands)))
    print(f"{new} new forecasts stored")


@app.local_entrypoint()
def storm_steps(cases: str = "cases/tropical.json", limit: int = 12, workers: int = 4) -> None:
    hands = _dealt(_records(cases, limit), workers)
    print(f"{sum(step_through_windows.map(hands))} new single steps stored")


@app.local_entrypoint()
def winter(
    out: str = "cases/winter.json",
    first_day: str = "2023-12-01",
    last_day: str = "2024-02-29",
    count: int = 24,
) -> None:
    cases = [case_from(record) for record in find_winter_cases.remote(first_day, last_day, count)]
    save_cases(cases, out)
    print(f"{len(cases)} winter cases written to {out}")


@app.local_entrypoint()
def check_blocks() -> None:
    for name, value in check_block_swap.remote().items():
        print(f"{name}: {value}")


@app.local_entrypoint()
def check(
    gpu: str = GPU,
    pooled_memory: bool = True,
    levels_at_a_time: int = LEVELS_DECODED_AT_A_TIME,
    compare_with_shipped: bool = False,
) -> None:
    """Measure the model on a chosen GPU.

    ``--no-pooled-memory`` reports the exact memory peak and where it falls.
    ``--compare-with-shipped`` also runs the model as shipped, which needs an
    80 GB GPU, and reports how far decoding the levels in batches moves the forecast.
    """
    measured = check_model.with_options(gpu=gpu).remote(pooled_memory, levels_at_a_time, compare_with_shipped)
    print("\n".join(fact_lines(measured)))


@app.local_entrypoint()
def main(experiment: str = "smoke") -> None:
    spec = experiment_named(experiment)
    reference = fetch_reference.spawn(spec.name) if spec.paired_with is None else None
    days = [[str(start) for start in day] for day in starts_by_date(spec)]
    new_runs = sum(forecast_starts.map([spec.name] * len(days), days))
    if reference is not None:
        reference.get()
    print(f"{spec.name}: {new_runs} new forecasts stored")
