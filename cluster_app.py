# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "torch==2.13.0",
#     "torch-harmonics @ file:///lus/eagle/projects/Garden-Ai/hholb/wheels/torch_harmonics-0.8.1-cp312-cp312-linux_x86_64.whl",
#     "earth2studio[fcn3] @ git+https://github.com/NVIDIA/earth2studio@0083dc7989b3d5cd33d36e8808e5e60ff4ebf37f",
#     "makani @ git+https://github.com/NVIDIA/makani.git@b38fcb2799d7dbc146fa60459f3f9823394a8bf1",
#     "zarr>=3",
# ]
#
# # Earth2Studio and Makani ask for torch-harmonics built from source. The compiled wheel stands in for it.
# [tool.uv]
# override-dependencies = [
#     "torch-harmonics @ file:///lus/eagle/projects/Garden-Ai/hholb/wheels/torch_harmonics-0.8.1-cp312-cp312-linux_x86_64.whl",
# ]
#
# [tool.hog.crux]
# endpoint = "fd8b54bb-9452-411d-8e3a-09408156a886"
# queue = "debug"
# walltime = "01:00:00"
# scheduler_options = "#PBS -l filesystems=home:eagle"
# # Keeps the environment on Eagle, where Sophia's jobs look for it too. The closing "true" is
# # there to be sacrificed: ALCF's endpoint joins groundhog's own start-up line onto the last word.
# worker_init = "export GROUNDHOG_CACHE_DIR=/lus/eagle/projects/Garden-Ai/$USER/groundhog; true"
#
# [tool.hog.sophia]
# # ALCF's multi-user endpoint on Sophia: each job runs as whoever sent it, charged to ALCF_PROJECT.
# endpoint = "fad4d968-8c9a-45ce-9fb4-60a9ab90be60"
# queue = "by-gpu"
# select_options = "ngpus=1"
# walltime = "01:00:00"
# scheduler_options = "#PBS -l filesystems=home:eagle"
# # This endpoint's job template builds its worker_init from ``config_key`` and ignores
# # ``worker_init``. Setting it keeps groundhog's environment on Eagle, where Crux built it, rather
# # than rebuilt in each node's /tmp. The PATH part repeats the endpoint's own default.
# config_key = 'export GROUNDHOG_CACHE_DIR=/lus/eagle/projects/Garden-Ai/$USER/groundhog; export PATH="$PATH:/opt/globus-compute-agent/venv-py313/bin"'
# ///
"""Run the model on ALCF: the same packages as the Modal image, built once and kept on Eagle.

    GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_environment
    GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_fetch
    GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py sophia_check
    GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_observed
    GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_report
    GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py sophia_storms -- --limit 1 --members 2

torch-harmonics is the one package that has to be compiled for the machine. It
is installed from a wheel on Eagle, built by ``cluster/torch_harmonics_wheel.py``
from the same revision the Modal image uses.

The environment is built by whichever job asks for it first. A CPU job on Crux
can do that, after which GPU jobs on Sophia find it ready. It cannot be built on
a laptop, so groundhog is told not to try: nothing here imports the model's
packages outside the functions that run on the cluster.
"""

import json
import os
from pathlib import Path
import time

import groundhog_hpc as hog

# The model's weights are kept on Eagle, so a CPU job can fetch what a GPU job will use. Fetched
# ERA5 is not kept: see ``_with_our_code``.
DOWNLOADS = "/lus/eagle/projects/Garden-Ai/{user}/earth2studio"
# Results are kept there too; a job returns only counts and the report's lines.
RESULTS = "/lus/eagle/projects/Garden-Ai/{user}/fcn3-results"
STEPS = 12
MEMBERS = 8
# Storms forecast in one call: about half an hour of one GPU at eight members each. Short calls
# lose little when one fails and is sent again. Calls that follow each other share one job, so a
# job's time limit has to cover them all.
STORMS_PER_CALL = 8
# Storm-states sent in one call. Recording took about 5 seconds each; the number is set by what
# fits in one call's command (see ``_sent``).
STATES_PER_CALL = 100
# Pairs of storms swapped in one call. The larger set of swaps takes about 90 seconds a pair;
# at twice that a call would still return inside ``LONGEST_CALL_MINUTES``.
PAIRS_PER_CALL = 15
# Winters followed in one call when drawing winter storm-states.
WINTERS_PER_CALL = 3
# The modules the jobs run; whatever they import from the package is sent with them.
JOB_MODULES = ("model", "storm_jobs", "signal_jobs")
SUN_JOB_MODULES = ("sun_jobs",)
SUN_UNIT_JOB_MODULES = ("sun_unit_jobs",)
# Minutes of Sun forecasts begun in one call, kept well inside ``LONGEST_CALL_MINUTES``.
SUN_MINUTES_PER_CALL = 30.0
# A generous allowance for one model step on a Sophia A100 (measured at 2.06 seconds), so
# that a long rollout is not taken for a stuck job.
MINUTES_PER_STEP = 0.05
# A GPU job that stores nothing for this long is ended, so that one stuck on its node cannot
# hold a GPU until the time limit. Building the model takes about six minutes and a forecast
# under one; the endpoint gives the GPU back once its job has been idle five minutes.
# Now and then the model takes far longer to build, for a reason not yet found; such a call
# is ended and sent again.
MINUTES_TO_FIRST_RESULT = 12.0
MINUTES_BETWEEN_RESULTS = 10.0
ATTEMPTS_PER_CALL = 3
STALLED = "Nothing was stored"
PROCESSOR_THREADS = 8
_WHERE = ("name", "population", "time", "lat", "lon")
# A call reaches the node as one shell command argument, which Linux caps at this many bytes.
ONE_ARGUMENT = 131_072
# What groundhog's shell template adds around this script and the arguments (measured at 10.7 KB).
TEMPLATE_BYTES = 11_000
# Calls sent back to back run in one PBS job and share its time limit. Before a call that might
# outlast it, the harness waits this long, so the endpoint gives the GPU back and starts a new job.
SECONDS_FOR_THE_GPU_TO_BE_RETURNED = 600
# The longest any of our calls is expected to run, used to judge whether it fits in the current job.
# The endpoint itself allows far longer.
LONGEST_CALL_MINUTES = 50
STORM_FORECASTS_WALLTIME = "07:00:00"
WINDOW_STEPS_WALLTIME = "02:00:00"
RECORDINGS_WALLTIME = "03:30:00"
SWAPS_WALLTIME = "02:00:00"
SUN_FORECASTS_WALLTIME = "06:00:00"

_PACKAGES = ("torch", "torch-harmonics", "earth2studio", "makani", "numpy", "xarray", "zarr", "cupy-cuda13x", "rmm-cu13")


def _version(package: str) -> str:
    from importlib import metadata

    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def _model_code() -> str:
    """Whether the model's code loads, and whether its fast convolutions were compiled."""
    try:
        import earth2studio.models.px.fcn3 as fcn3
    except Exception as failure:
        return f"FAILED to load: {type(failure).__name__}: {str(failure)[:300]}"
    return "loads; fast convolutions " + ("compiled" if fcn3._cuda_extension_available else "NOT compiled")


@hog.function(endpoint="crux")
def environment() -> dict:
    """What the model's environment holds on the node that runs this."""
    import platform
    import socket

    import torch

    return {
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "system C library": " ".join(platform.libc_ver()),
        "packages": {package: _version(package) for package in _PACKAGES},
        "PyTorch built for CUDA": torch.version.cuda,
        "GPU visible": torch.cuda.is_available(),
        "model code": _model_code(),
    }


def _modules_needed_by(package: Path, modules) -> list[str]:
    """These modules of the package and every module of it they import, directly or not."""
    import re

    imports = re.compile(r"^\s*from fcn3_interp\.(\w+) import|^\s*from fcn3_interp import (\w+)", re.MULTILINE)
    found, waiting = set(), list(modules)
    while waiting:
        module = waiting.pop()
        if module in found or not (package / f"{module}.py").exists():
            continue
        found.add(module)
        waiting += [one or other for one, other in imports.findall((package / f"{module}.py").read_text())]
    return sorted(found)


def _our_code(job_modules: tuple[str, ...] = JOB_MODULES) -> bytes:
    """This repository's package as one xz-compressed tar, read where the job is submitted from.

    Groundhog sends only this script, so the package travels with each call.
    The call is handed to the node as one command argument, which Linux caps
    at 128 KB, so the package has to stay small; ``_sent`` checks the whole
    call. Compressing the modules together takes a quarter less room than
    zipping them one by one.
    """
    import io
    import lzma
    import tarfile

    package = Path(__file__).parent / "src" / "fcn3_interp"
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:xz", preset=9 | lzma.PRESET_EXTREME) as archive:
        for module in ("__init__", *_modules_needed_by(package, job_modules)):
            archive.add(package / f"{module}.py", f"fcn3_interp/{module}.py")
    return packed.getvalue()


def _with_our_code(code: bytes) -> None:
    """Make the package importable on the node, and point downloads at Eagle."""
    import io
    import sys
    import tarfile
    import tempfile

    unpacked = tempfile.mkdtemp()
    with tarfile.open(fileobj=io.BytesIO(code), mode="r:xz") as archive:
        archive.extractall(unpacked, filter="data")
    sys.path.insert(0, unpacked)
    os.environ["EARTH2STUDIO_CACHE"] = DOWNLOADS.format(user=os.environ["USER"])
    os.environ["EARTH2STUDIO_DISABLE_RMM"] = "1"
    # Eagle's space is shared by the whole project, and the storm studies fetch each start once.
    os.environ["FCN3_KEEP_FETCHED_WEATHER"] = "0"
    # A Sophia job has 32 processor threads, and with one worker thread on each the model's
    # tables, built on the processor, sometimes take over ten minutes in place of one or two.
    for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[setting] = str(PROCESSOR_THREADS)
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"


def _end_stalled_job(minutes: float) -> None:
    import faulthandler
    import sys

    print(f"{STALLED} for {minutes:g} minutes: ending this job to free its node.", file=sys.stderr, flush=True)
    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
    os._exit(1)


def _stall_clock(first_minutes: float = MINUTES_TO_FIRST_RESULT, later_minutes: float = MINUTES_BETWEEN_RESULTS):
    """Start timing a job; returns what to call each time a result is stored.

    The job is ended if its first result takes longer than ``first_minutes``,
    or any later one longer than ``later_minutes``.
    """
    import threading

    running = []

    def allow(minutes: float) -> None:
        for timer in running:
            timer.cancel()
        timer = threading.Timer(minutes * 60, _end_stalled_job, [minutes])
        timer.daemon = True
        timer.start()
        running[:] = [timer]

    allow(first_minutes)
    return lambda: allow(later_minutes)


def _gb_under(folder: str) -> float:
    return sum(file.stat().st_size for file in Path(folder).rglob("*") if file.is_file()) / 2**30


@hog.function(endpoint="crux")
def fetched(code: bytes) -> dict:
    """How long the model's weights and one ERA5 starting state take to fetch; only the weights stay on Eagle."""
    import time

    _with_our_code(code)
    from earth2studio.models.px import FCN3

    from fcn3_interp.model import CHECK_START, era5_fields

    began = time.monotonic()
    model = FCN3.load_model(FCN3.load_default_package())
    weights_done = time.monotonic()
    state = era5_fields([CHECK_START], model.variables)
    state_done = time.monotonic()
    return {
        "weights loaded in seconds": round(weights_done - began),
        "ERA5 state fetched in seconds": round(state_done - weights_done),
        "ERA5 state": f"{dict(state.sizes)} for {CHECK_START}",
        "lowest sea level pressure in it, hPa": round(float(state.sel(variable="msl").min()) / 100),
        "downloads on Eagle, GB": round(_gb_under(os.environ["EARTH2STUDIO_CACHE"]), 1),
    }


@hog.function(endpoint="sophia")
def model_check(code: bytes) -> dict:
    """Facts the experiments rely on, measured on the real model on a Sophia GPU."""
    _with_our_code(code)
    from fcn3_interp.model import model_facts

    return model_facts(pooled_memory=False)


def _results() -> str:
    return RESULTS.format(user=os.environ["USER"])


def _packed(records: list[dict]) -> bytes:
    """Cases squeezed small, since a call has little room."""
    import zlib

    return zlib.compress(json.dumps(records).encode())


def _unpacked(cases: bytes) -> list[dict]:
    import zlib

    return json.loads(zlib.decompress(cases))


@hog.function(endpoint="crux", walltime="02:00:00")
def observed_storms(code: bytes, cases: bytes, steps: int) -> int:
    """Store ERA5's own fields around each storm on Eagle; returns how many were new."""
    _with_our_code(code)
    from fcn3_interp import storm_jobs

    return storm_jobs.store_observed(_unpacked(cases), _results(), steps)


@hog.function(endpoint="crux", walltime="02:00:00")
def winter_storms(code: bytes, winters: list[int], count: int) -> list[dict]:
    """Draw winter cases from ERA5 sea level pressure over several winters, each named by its December's year."""
    _with_our_code(code)
    import numpy as np

    from fcn3_interp import storm_jobs

    def december_to_february(year: int) -> tuple[str, str]:
        return f"{year}-12-01", str(np.datetime64(f"{year + 1}-03-01") - np.timedelta64(1, "D"))

    return storm_jobs.winter_case_records([december_to_february(year) for year in winters], count)


@hog.function(endpoint="crux")
def storm_report(code: bytes, cases: bytes, members: int, steps: int) -> list[str]:
    """The check's verdict and per-case results, from what is stored on Eagle."""
    _with_our_code(code)
    from fcn3_interp import storm_jobs

    return storm_jobs.report_lines(_unpacked(cases), _results(), members, steps)


@hog.function(endpoint="sophia", walltime=STORM_FORECASTS_WALLTIME)
def storm_forecasts(code: bytes, cases: bytes, members: int, steps: int) -> int:
    """Forecast each storm on a Sophia GPU, keeping the fields around it on Eagle."""
    stored = _stall_clock()
    _with_our_code(code)
    from fcn3_interp import storm_jobs

    return storm_jobs.forecast_storms(_unpacked(cases), _results(), members, steps, after_storing=stored)


@hog.function(endpoint="sophia", walltime=WINDOW_STEPS_WALLTIME)
def window_steps(code: bytes, cases: bytes) -> int:
    """Take single steps from inside each storm's window on a Sophia GPU."""
    stored = _stall_clock()
    _with_our_code(code)
    from fcn3_interp import storm_jobs

    return storm_jobs.step_through_windows(_unpacked(cases), _results(), after_storing=stored)


@hog.function(endpoint="crux", walltime="02:00:00")
def winter_states(code: bytes, winters: list[int], count: int, seed: int) -> list[dict]:
    """Follow every low through these winters, each named by its December's year, and draw storm-states."""
    _with_our_code(code)
    import numpy as np

    from fcn3_interp import signal_jobs

    def december_to_february(year: int) -> tuple[str, str]:
        return f"{year}-12-01", str(np.datetime64(f"{year + 1}-03-01") - np.timedelta64(1, "D"))

    return signal_jobs.winter_state_records([december_to_february(year) for year in winters], count, seed)


@hog.function(endpoint="sophia", walltime=RECORDINGS_WALLTIME)
def storm_recordings(code: bytes, states: bytes) -> int:
    """Record one step of the model from each storm-state on a Sophia GPU, keeping the result on Eagle."""
    stored = _stall_clock()
    _with_our_code(code)
    from fcn3_interp import signal_jobs

    return signal_jobs.record_storm_states(_unpacked(states), _results(), after_storing=stored)


@hog.function(endpoint="crux", walltime="02:00:00")
def observed_states(code: bytes, states: bytes) -> int:
    """Store ERA5's pressure round each storm, now and later, on Eagle; returns how many were new."""
    _with_our_code(code)
    from fcn3_interp import signal_jobs

    return signal_jobs.observe_storm_states(_unpacked(states), _results())


@hog.function(endpoint="crux", walltime="01:00:00")
def gathered_recordings(code: bytes, states: bytes, population: str, part: int) -> int:
    """Put some of a population's recordings on Eagle in a part file; returns how many there were."""
    _with_our_code(code)
    from fcn3_interp import signal_jobs

    return signal_jobs.gather_recordings(_unpacked(states), _results(), population, part)


@hog.function(endpoint="crux", walltime="01:00:00")
def merged_recordings(code: bytes, population: str, parts: int) -> int:
    """Join a population's gathered parts on Eagle into its one file; returns how many recordings."""
    _with_our_code(code)
    from fcn3_interp import signal_jobs

    return signal_jobs.merge_gathered(_results(), population, parts)


@hog.function(endpoint="sophia", walltime=SWAPS_WALLTIME)
def storm_swaps(code: bytes, pairs: bytes, swaps: str) -> int:
    """Make one set of swaps between paired storms on a Sophia GPU, keeping each pair's results on Eagle."""
    stored = _stall_clock()
    _with_our_code(code)
    from fcn3_interp import signal_jobs

    return signal_jobs.swap_between_storms(_unpacked(pairs), _results(), swaps, after_storing=stored)


@hog.function(endpoint="crux", walltime="00:30:00")
def swap_results(code: bytes, pairs: bytes, swaps: str) -> list[dict]:
    """Every stored result of one set of swaps between these pairs."""
    _with_our_code(code)
    from fcn3_interp import signal_jobs

    return signal_jobs.gathered_swaps(_unpacked(pairs), _results(), swaps)


@hog.function(endpoint="crux", walltime="02:00:00")
def sun_reference(code: bytes, experiment: str) -> bool:
    """Store the ERA5 an experiment is compared against on Eagle; returns whether it was new."""
    _with_our_code(code)
    from fcn3_interp import sun_jobs

    return sun_jobs.store_reference(experiment, _results())


@hog.function(endpoint="sophia", walltime=SUN_FORECASTS_WALLTIME)
def sun_forecasts(code: bytes, experiment: str, minutes: float) -> dict:
    """Run an experiment's forecasts not yet on Eagle for about ``minutes`` on a Sophia GPU.

    Returns how many were new and how many remain. No forecast is begun so late
    that it would run past ``minutes``, so the stall clock and the call's limit
    both allow for the experiment's longest forecast.
    """
    _with_our_code(code)
    from fcn3_interp import sun_jobs
    from fcn3_interp.experiment import experiment_named

    longest = experiment_named(experiment).steps * MINUTES_PER_STEP
    stored = _stall_clock(MINUTES_TO_FIRST_RESULT + longest, MINUTES_BETWEEN_RESULTS + longest)
    return sun_jobs.forecast(experiment, _results(), minutes=max(minutes - longest, 0.0), after_storing=stored)


@hog.function(endpoint="crux", walltime="01:00:00")
def sun_report(code: bytes, experiments: list[str]) -> list[str]:
    """What one experiment found, or several experiments' headline numbers side by side, from Eagle."""
    _with_our_code(code)
    from fcn3_interp import sun_jobs

    return sun_jobs.report_lines(experiments, _results())


@hog.function(endpoint="sophia")
def sun_block_check(code: bytes) -> dict:
    """Whether handing blocks a different Sun behaves as it must, on one real forecast."""
    stored = _stall_clock()
    _with_our_code(code)
    from fcn3_interp import sun_jobs

    found = sun_jobs.block_swap_facts()
    stored()
    return found


@hog.function(endpoint="sophia", walltime="02:00:00")
def sun_unit_measurement(code: bytes, measurement: str, followed: bytes | None = None, starts_every: int = 0) -> dict:
    """One measurement inside the blocks that carry the Sun, on a Sophia GPU.

    ``measurement`` is ``inside``, ``units``, ``switches`` (which needs what
    ``units`` found, packed, as ``followed``) or ``ranking``. ``starts_every`` takes every
    nth single-step start in place of the measurement's own spacing, to make a call shorter.
    """
    working = _stall_clock()
    _with_our_code(code)
    from fcn3_interp import sun_unit_jobs as jobs

    blocks, hours = list(jobs.SUN_BLOCKS), jobs.SUN_MOVED_HOURS

    def starts(every: int) -> list[str]:
        return jobs.one_step_starts(starts_every or every)

    measurements = {
        "inside": lambda: jobs.look_inside_blocks(blocks, starts(3), hours, working),
        "units": lambda: jobs.follow_sun_units(blocks, starts(3), hours, 6, working),
        "switches": lambda: jobs.switch_followed_units(_unpacked(followed), starts(6), hours, working),
        "ranking": lambda: jobs.rank_units_by_what_they_write(blocks, starts(6), hours, working),
    }
    found = measurements[measurement]()
    return {"found": found, "lines": jobs.measurement_lines(measurement, found)}


@hog.function(endpoint="crux", walltime="00:10:00")
def stalled_job(minutes_allowed: float, seconds_stalled: float) -> str:
    """A job that stores nothing, to show that the stall clock ends it."""
    import time

    _stall_clock(first_minutes=minutes_allowed)
    time.sleep(seconds_stalled)
    return "The stall clock did NOT end the job"


def _records(cases_file: str, limit: int) -> list[dict]:
    """The cases in a file, or with a limit the first so many of each kind."""
    records = json.loads(Path(cases_file).read_text())
    if not limit:
        return records
    return [
        record
        for deepens in (True, False)
        for record in [each for each in records if each["deepens"] == deepens][:limit]
    ]


def _in_calls(records: list[dict], size: int) -> list[list[dict]]:
    return [records[first : first + size] for first in range(0, len(records), size)]


def _stalled(failure: Exception) -> bool:
    return STALLED in f"{failure} {getattr(failure, 'stderr', '')}"


def _trying_again(call, attempts: int = ATTEMPTS_PER_CALL):
    """The result of a call to the cluster, sent again if it stalled: what is already stored is skipped.

    Any other failure is the code's, and sending it again would only fail again.
    """
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except Exception as failure:
            if attempt == attempts or not _stalled(failure):
                raise
            print(f"Attempt {attempt} stalled and is being sent again.", flush=True)


def _call_bytes(arguments: tuple) -> int:
    """About how large a call's command is: this script, groundhog's template, and the arguments as groundhog sends them."""
    import base64
    import pickle

    payload = base64.b64encode(pickle.dumps((arguments, {})))
    return len(Path(__file__).read_bytes()) + TEMPLATE_BYTES + len(b"__PICKLE__:") + len(payload)


def _sent(function, *arguments, endpoint: str | None = None):
    """Run a cluster function, refusing a call too large to reach the node."""
    size = _call_bytes(arguments)
    if size > ONE_ARGUMENT:
        raise SystemExit(
            f"This call would be about {size / 1024:.0f} KB, over the {ONE_ARGUMENT / 1024:.0f} KB a command "
            "can carry. Send fewer records per call, or fewer modules."
        )
    where = {} if endpoint is None else {"endpoint": endpoint}
    return function.remote(*arguments, user_endpoint_config={"account": _project()}, **where)


def _hours(walltime: str) -> float:
    hours, minutes, seconds = (int(part) for part in walltime.split(":"))
    return hours + minutes / 60 + seconds / 3600


def _job_with_room(job_began: float, walltime: str) -> float:
    """When the job the next call will run in began: the current one, or a new one if the call might outlast it."""
    if time.monotonic() - job_began + LONGEST_CALL_MINUTES * 60 <= _hours(walltime) * 3600:
        return job_began
    print("Waiting for the GPU to be handed back, so the next call starts a job of its own.", flush=True)
    time.sleep(SECONDS_FOR_THE_GPU_TO_BE_RETURNED)
    return time.monotonic()


def _project() -> str:
    project = os.environ.get("ALCF_PROJECT")
    if not project:
        raise SystemExit("Set ALCF_PROJECT to the allocation to charge, e.g. ALCF_PROJECT=myproject hog run ...")
    return project


@hog.harness()
def crux_environment():
    """Build the model's environment in a CPU job on Crux, if it is not built yet, and report on it."""
    print(json.dumps(_sent(environment), indent=2))


@hog.harness()
def sophia_environment():
    """Report on the model's environment from a Sophia GPU node."""
    found = _sent(environment, endpoint="sophia")
    print(json.dumps(found, indent=2))


@hog.harness()
def crux_fetch():
    """Fetch the weights and one starting state in a CPU job on Crux."""
    print(json.dumps(_sent(fetched, _our_code()), indent=2))


@hog.harness()
def sophia_check():
    """Run the model check on one Sophia GPU."""
    print(json.dumps(_sent(model_check, _our_code()), indent=2))


@hog.harness()
def crux_observed(cases: str = "cases/tropical.json", limit: int = 0):
    """Store ERA5's own storms on Eagle, in CPU jobs on Crux."""
    code = _our_code()
    for records in _in_calls(_records(cases, limit), 12):
        new = _sent(observed_storms, code, _packed(records), STEPS)
        print(f"{new} of {len(records)} storms were new")


@hog.harness()
def crux_winter(out: str = "cases/winter.json", winters: str = "2021,2022,2023", count: int = 24):
    """Draw the winter cases in a CPU job on Crux and write them here.

    One winter holds too few explosive lows that already exist a day before
    they deepen, so several are pooled.
    """
    years = [int(year) for year in winters.split(",")]
    records = _sent(winter_storms, _our_code(), years, count)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(records, indent=2) + "\n")
    print(f"{len(records)} winter cases written to {out}")


@hog.harness()
def crux_report(cases: str = "cases/tropical.json", members: int = MEMBERS):
    """Print the check's verdict from what is stored on Eagle."""
    lines = _sent(storm_report, _our_code(), _packed(_records(cases, 0)), members, STEPS)
    print("\n".join(lines))


def _where_a_state_is(record: dict) -> dict:
    """What a job needs of a storm-state: where it is, and where its track puts it later."""
    return {key: value for key, value in record.items() if key in _WHERE or "_km_next_" in key}


def _states(states_file: str, limit: int) -> list[dict]:
    records = [_where_a_state_is(record) for record in json.loads(Path(states_file).read_text())]
    return records[:limit] if limit else records


@hog.harness()
def crux_winter_states(out: str = "cases/winter-states.json", first: int = 2005, last: int = 2022, count: int = 500):
    """Draw winter storm-states in CPU jobs on Crux, a few winters to a job, and write them here."""
    code = _our_code()
    winters = list(range(first, last + 1))
    records = []
    for chosen in _in_calls(winters, WINTERS_PER_CALL):
        share = round(count * len(chosen) / len(winters))
        records += _sent(winter_states, code, chosen, share, chosen[0])
        print(f"{len(records)} storm-states after the winters of {chosen[0]} to {chosen[-1]}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(records, indent=1) + "\n")
    print(f"{len(records)} winter storm-states written to {out}")


@hog.harness()
def sophia_record(states: str = "cases/tropical-states.json", limit: int = 0):
    """Record one step of the model from each storm-state on Sophia."""
    code, job_began = _our_code(), time.monotonic()
    for records in _in_calls(_states(states, limit), STATES_PER_CALL):
        job_began = _job_with_room(job_began, RECORDINGS_WALLTIME)
        new = _trying_again(lambda: _sent(storm_recordings, code, _packed(records)))
        print(f"{new} of {len(records)} recordings were new", flush=True)


@hog.harness()
def crux_observe(states: str = "cases/tropical-states.json", limit: int = 0):
    """Store what ERA5's own storms went on to do, in CPU jobs on Crux."""
    code = _our_code()
    for records in _in_calls(_states(states, limit), STATES_PER_CALL):
        new = _sent(observed_states, code, _packed(records))
        print(f"{new} of {len(records)} storm-states were new", flush=True)


@hog.harness()
def crux_gather(states: str = "cases/tropical-states.json", population: str = "tropical"):
    """Put a population's recordings on Eagle in one file, with what the model's own storm did.

    The states go a call's worth at a time into part files, which a last call joins.
    """
    code = _our_code()
    calls = _in_calls(_states(states, 0), STATES_PER_CALL)
    for part, records in enumerate(calls):
        _sent(gathered_recordings, code, _packed(records), population, part)
    count = _sent(merged_recordings, code, population, len(calls))
    print(f"{count} {population} recordings gathered in {RESULTS.format(user='$USER')}/storm_signals/{population}.npz")


def _pairs(pairs_file: str, limit: int) -> list[list[dict]]:
    pairs = [[_where_a_state_is(record) for record in pair] for pair in json.loads(Path(pairs_file).read_text())]
    return pairs[:limit] if limit else pairs


@hog.harness()
def sophia_swap(pairs: str = "cases/tropical-swaps.json", swaps: str = "each-group", limit: int = 0):
    """Make one set of swaps between paired storms on Sophia. Each pair is stored as it finishes."""
    code, job_began = _our_code(), time.monotonic()
    for chosen in _in_calls(_pairs(pairs, limit), PAIRS_PER_CALL):
        job_began = _job_with_room(job_began, SWAPS_WALLTIME)
        new = _trying_again(lambda: _sent(storm_swaps, code, _packed(chosen), swaps))
        print(f"{new} of {len(chosen)} pairs were new", flush=True)


def _swap_results_file(pairs_file: str, swaps: str) -> str:
    return f"results/storm_signals/{Path(pairs_file).stem}-{swaps}.json"


@hog.harness()
def crux_swaps(pairs: str = "cases/tropical-swaps.json", swaps: str = "each-group", out: str = ""):
    """Bring one set of swaps' results from Eagle and write them here."""
    out = out or _swap_results_file(pairs, swaps)
    code = _our_code()
    rows = [
        row
        for chosen in _in_calls(_pairs(pairs, 0), PAIRS_PER_CALL)
        for row in _sent(swap_results, code, _packed(chosen), swaps)
    ]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rows) + "\n")
    print(f"{len(rows)} steps from {len({row['pair'] for row in rows})} pairs written to {out}")


@hog.harness()
def crux_stall_drill():
    """Show that a job which stores nothing is ended: this is expected to fail, within a minute of starting."""
    print(_sent(stalled_job, 0.25, 300.0))


@hog.harness()
def sophia_storms(cases: str = "cases/tropical.json", limit: int = 0, members: int = MEMBERS):
    """Forecast the storms on Sophia. Each forecast is stored as it finishes, so a run can be started again."""
    code, job_began = _our_code(), time.monotonic()
    for records in _in_calls(_records(cases, limit), STORMS_PER_CALL):
        job_began = _job_with_room(job_began, STORM_FORECASTS_WALLTIME)
        new = _trying_again(lambda: _sent(storm_forecasts, code, _packed(records), members, STEPS))
        print(f"{new} new forecasts for {', '.join(record['name'] for record in records)}", flush=True)


@hog.harness()
def sophia_steps(cases: str = "cases/tropical.json", limit: int = 12):
    """Single steps from inside each window, for the first so many cases of each kind."""
    code, job_began = _our_code(), time.monotonic()
    for records in _in_calls(_records(cases, limit), STORMS_PER_CALL):
        job_began = _job_with_room(job_began, WINDOW_STEPS_WALLTIME)
        new = _trying_again(lambda: _sent(window_steps, code, _packed(records)))
        print(f"{new} new single steps for {', '.join(record['name'] for record in records)}", flush=True)


@hog.harness()
def crux_sun_reference(experiment: str = "smoke"):
    """Store the ERA5 an experiment is compared against, in a CPU job on Crux."""
    new = _sent(sun_reference, _our_code(SUN_JOB_MODULES), experiment)
    print(f"{experiment}: reference {'stored' if new else 'already stored, or taken from its paired experiment'}")


@hog.harness()
def sophia_sun(experiment: str = "smoke", minutes: float = SUN_MINUTES_PER_CALL):
    """Run an experiment's Sun forecasts on Sophia, a call at a time, until all are on Eagle."""
    code, job_began = _our_code(SUN_JOB_MODULES), time.monotonic()
    while True:
        job_began = _job_with_room(job_began, SUN_FORECASTS_WALLTIME)
        done = _trying_again(lambda: _sent(sun_forecasts, code, experiment, minutes))
        print(f"{experiment}: {done['new']} new forecasts, {done['remaining']} to go", flush=True)
        if done["remaining"] == 0:
            return
        if done["new"] == 0:
            raise SystemExit(
                "A call stored nothing: its --minutes, less the experiment's longest forecast, ran out before the "
                "first forecast. Raise --minutes, and check the call's stderr for a slow model build."
            )


@hog.harness()
def crux_sun_report(experiments: str = "smoke"):
    """Print what an experiment found; with several, comma-separated, compare their headline numbers."""
    lines = _sent(sun_report, _our_code(SUN_JOB_MODULES), experiments.split(","))
    print("\n".join(lines))


@hog.harness()
def sophia_sun_blocks_check():
    """Check on one forecast that handing chosen blocks a moved Sun works as the block experiment needs."""
    found = _sent(sun_block_check, _our_code(SUN_JOB_MODULES))
    print(json.dumps(found, indent=2))


def _sun_measurement_file(measurement: str) -> str:
    names = {"inside": "inside_blocks", "units": "sun_units", "switches": "unit_switches", "ranking": "unit_ranking"}
    return f"results/{names[measurement]}.json"


def _what_switches_needs(followed_file: str) -> bytes:
    """The followed units with only what choosing them needs, packed: a call has little room."""
    blocks = json.loads(Path(followed_file).read_text())["blocks"]
    needed = ("unit", "rises_with_sun", "activity")
    return _packed({"blocks": {block: [{key: unit[key] for key in needed} for unit in units] for block, units in blocks.items()}})


@hog.harness()
def sophia_sun_units(measurement: str = "inside", out: str = "", followed: str = "", starts_every: int = 0):
    """Measure inside the blocks that carry the Sun, on Sophia, and write what was found here.

    In order: ``inside``, ``units``, ``switches`` (reads what ``units`` wrote, or ``--followed``), ``ranking``.
    ``ranking`` is the slowest. If it runs out of time, ``--starts-every 12`` (or larger) measures
    on fewer starts.
    """
    out = out or _sun_measurement_file(measurement)
    followed = followed or _sun_measurement_file("units")
    chosen = _what_switches_needs(followed) if measurement == "switches" else None
    found = _trying_again(
        lambda: _sent(sun_unit_measurement, _our_code(SUN_UNIT_JOB_MODULES), measurement, chosen, starts_every)
    )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(found["found"], indent=2))
    print("\n".join([*found["lines"], f"Written to {out}"]))
