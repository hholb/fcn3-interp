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
# endpoint = "8d07224c-ceaa-4b7f-946d-fae3f7423d5b"
# queue = "by-gpu"
# ngpus = 1
# walltime = "01:00:00"
# scheduler_options = "#PBS -l filesystems=home:eagle"
# ///
"""Run the model on ALCF: the same packages as the Modal image, built once and kept on Eagle.

    GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=<project> hog run cluster_app.py crux_environment
    GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=<project> hog run cluster_app.py crux_fetch
    GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=<project> hog run cluster_app.py sophia_check
    GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=<project> hog run cluster_app.py crux_observed
    GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=<project> hog run cluster_app.py crux_report
    GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=<project> hog run cluster_app.py sophia_storms -- --limit 1 --members 2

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

import groundhog_hpc as hog

# Downloads are kept on Eagle, so a CPU job can fetch what a GPU job will use.
DOWNLOADS = "/lus/eagle/projects/Garden-Ai/{user}/earth2studio"
# Results are kept there too; a job returns only counts and the report's lines.
RESULTS = "/lus/eagle/projects/Garden-Ai/{user}/fcn3-results"
STEPS = 12
MEMBERS = 8
# Storms forecast in one call: about half an hour of one GPU at eight members each. The Sophia
# endpoint ends any call that has not returned in 50 minutes (its ``idle_heartbeats_hard``).
# Calls that follow each other share one job, so a job's time limit has to cover them all.
STORMS_PER_CALL = 8
# Storm-states recorded in one call. The trial took about 5 seconds each; at three times that
# a call would still return inside the endpoint's 50 minutes.
STATES_PER_CALL = 150
# Pairs of storms swapped in one call. The larger set of swaps takes about 90 seconds a pair;
# at twice that a call would still return inside the endpoint's 50 minutes.
PAIRS_PER_CALL = 15
# Winters followed in one call when drawing winter storm-states.
WINTERS_PER_CALL = 3
# The modules the jobs run; whatever they import from the package is sent with them.
JOB_MODULES = ("model", "storm_jobs", "signal_jobs")
# A GPU job that stores nothing for this long is ended, so that one stuck on its node cannot
# hold a GPU until the time limit. Building the model takes about six minutes and a forecast
# under one; the endpoint gives the GPU back about three minutes after its job's work ends.
# Now and then the model takes far longer to build, for a reason not yet found; such a call
# is ended and sent again.
MINUTES_TO_FIRST_RESULT = 12.0
MINUTES_BETWEEN_RESULTS = 10.0
ATTEMPTS_PER_CALL = 3
STALLED = "Nothing was stored"
PROCESSOR_THREADS = 8
_WHERE = ("name", "population", "time", "lat", "lon")
# Zipped bytes of our package that fit beside the rest of a call, with some to spare.
ROOM_FOR_OUR_CODE = 75_000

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


def _our_code() -> bytes:
    """This repository's package, zipped, read where the job is submitted from.

    Groundhog sends only this script, so the package travels with each call.
    The call is handed to the node as one command argument, which Linux caps
    at 128 KB, so the zip has to stay small.
    """
    import io
    import zipfile

    package = Path(__file__).parent / "src" / "fcn3_interp"
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for module in ("__init__", *_modules_needed_by(package, JOB_MODULES)):
            archive.write(package / f"{module}.py", f"fcn3_interp/{module}.py")
    if packed.tell() > ROOM_FOR_OUR_CODE:
        raise SystemExit(
            f"The package is {packed.tell() / 1024:.0f} KB zipped, over the {ROOM_FOR_OUR_CODE / 1024:.0f} KB "
            "that fits in one call. Send fewer modules, or keep the code on Eagle instead."
        )
    return packed.getvalue()


def _with_our_code(code: bytes) -> None:
    """Make the package importable on the node, and point downloads at Eagle."""
    import sys
    import tempfile

    archive = Path(tempfile.mkdtemp()) / "fcn3_interp.zip"
    archive.write_bytes(code)
    sys.path.insert(0, str(archive))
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
    """Download the model's weights and one ERA5 starting state to Eagle, and time both."""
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


@hog.function(endpoint="sophia", walltime="07:00:00")
def storm_forecasts(code: bytes, cases: bytes, members: int, steps: int) -> int:
    """Forecast each storm on a Sophia GPU, keeping the fields around it on Eagle."""
    stored = _stall_clock()
    _with_our_code(code)
    from fcn3_interp import storm_jobs

    return storm_jobs.forecast_storms(_unpacked(cases), _results(), members, steps, after_storing=stored)


@hog.function(endpoint="sophia", walltime="02:00:00")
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


@hog.function(endpoint="sophia", walltime="03:30:00")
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
def gathered_recordings(code: bytes, states: bytes, population: str) -> int:
    """Put a population's recordings on Eagle in one file; returns how many there were."""
    _with_our_code(code)
    from fcn3_interp import signal_jobs

    return signal_jobs.gather_recordings(_unpacked(states), _results(), population)


@hog.function(endpoint="sophia", walltime="02:00:00")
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


def _project() -> str:
    project = os.environ.get("ALCF_PROJECT")
    if not project:
        raise SystemExit("Set ALCF_PROJECT to the allocation to charge, e.g. ALCF_PROJECT=myproject hog run ...")
    return project


@hog.harness()
def crux_environment():
    """Build the model's environment in a CPU job on Crux, if it is not built yet, and report on it."""
    print(json.dumps(environment.remote(user_endpoint_config={"account": _project()}), indent=2))


@hog.harness()
def sophia_environment():
    """Report on the model's environment from a Sophia GPU node."""
    found = environment.remote(endpoint="sophia", user_endpoint_config={"account": _project()})
    print(json.dumps(found, indent=2))


@hog.harness()
def crux_fetch():
    """Fetch the weights and one starting state in a CPU job on Crux."""
    print(json.dumps(fetched.remote(_our_code(), user_endpoint_config={"account": _project()}), indent=2))


@hog.harness()
def sophia_check():
    """Run the model check on one Sophia GPU."""
    print(json.dumps(model_check.remote(_our_code(), user_endpoint_config={"account": _project()}), indent=2))


@hog.harness()
def crux_observed(cases: str = "cases/tropical.json", limit: int = 0):
    """Store ERA5's own storms on Eagle, in CPU jobs on Crux."""
    code, account = _our_code(), {"account": _project()}
    for records in _in_calls(_records(cases, limit), 12):
        new = observed_storms.remote(code, _packed(records), STEPS, user_endpoint_config=account)
        print(f"{new} of {len(records)} storms were new")


@hog.harness()
def crux_winter(out: str = "cases/winter.json", winters: str = "2021,2022,2023", count: int = 24):
    """Draw the winter cases in a CPU job on Crux and write them here.

    One winter holds too few explosive lows that already exist a day before
    they deepen, so several are pooled.
    """
    years = [int(year) for year in winters.split(",")]
    records = winter_storms.remote(_our_code(), years, count, user_endpoint_config={"account": _project()})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(records, indent=2) + "\n")
    print(f"{len(records)} winter cases written to {out}")


@hog.harness()
def crux_report(cases: str = "cases/tropical.json", members: int = MEMBERS):
    """Print the check's verdict from what is stored on Eagle."""
    lines = storm_report.remote(
        _our_code(), _packed(_records(cases, 0)), members, STEPS, user_endpoint_config={"account": _project()}
    )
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
    code, account = _our_code(), {"account": _project()}
    winters = list(range(first, last + 1))
    records = []
    for chosen in _in_calls(winters, WINTERS_PER_CALL):
        share = round(count * len(chosen) / len(winters))
        records += winter_states.remote(code, chosen, share, chosen[0], user_endpoint_config=account)
        print(f"{len(records)} storm-states after the winters of {chosen[0]} to {chosen[-1]}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(records, indent=1) + "\n")
    print(f"{len(records)} winter storm-states written to {out}")


@hog.harness()
def sophia_record(states: str = "cases/tropical-states.json", limit: int = 0):
    """Record one step of the model from each storm-state on Sophia."""
    code, account = _our_code(), {"account": _project()}
    for records in _in_calls(_states(states, limit), STATES_PER_CALL):
        new = _trying_again(lambda: storm_recordings.remote(code, _packed(records), user_endpoint_config=account))
        print(f"{new} of {len(records)} recordings were new", flush=True)


@hog.harness()
def crux_observe(states: str = "cases/tropical-states.json", limit: int = 0):
    """Store what ERA5's own storms went on to do, in CPU jobs on Crux."""
    code, account = _our_code(), {"account": _project()}
    for records in _in_calls(_states(states, limit), STATES_PER_CALL):
        new = observed_states.remote(code, _packed(records), user_endpoint_config=account)
        print(f"{new} of {len(records)} storm-states were new", flush=True)


@hog.harness()
def crux_gather(states: str = "cases/tropical-states.json", population: str = "tropical"):
    """Put a population's recordings on Eagle in one file, with what the model's own storm did."""
    count = gathered_recordings.remote(
        _our_code(), _packed(_states(states, 0)), population, user_endpoint_config={"account": _project()}
    )
    print(f"{count} {population} recordings gathered in {RESULTS.format(user='$USER')}/storm_signals/{population}.npz")


def _pairs(pairs_file: str, limit: int) -> list[list[dict]]:
    pairs = [[_where_a_state_is(record) for record in pair] for pair in json.loads(Path(pairs_file).read_text())]
    return pairs[:limit] if limit else pairs


@hog.harness()
def sophia_swap(pairs: str = "cases/tropical-swaps.json", swaps: str = "each-group", limit: int = 0):
    """Make one set of swaps between paired storms on Sophia. Each pair is stored as it finishes."""
    code, account = _our_code(), {"account": _project()}
    for chosen in _in_calls(_pairs(pairs, limit), PAIRS_PER_CALL):
        new = _trying_again(lambda: storm_swaps.remote(code, _packed(chosen), swaps, user_endpoint_config=account))
        print(f"{new} of {len(chosen)} pairs were new", flush=True)


def _swap_results_file(pairs_file: str, swaps: str) -> str:
    return f"results/storm_signals/{Path(pairs_file).stem}-{swaps}.json"


@hog.harness()
def crux_swaps(pairs: str = "cases/tropical-swaps.json", swaps: str = "each-group", out: str = ""):
    """Bring one set of swaps' results from Eagle and write them here."""
    out = out or _swap_results_file(pairs, swaps)
    rows = swap_results.remote(
        _our_code(), _packed(_pairs(pairs, 0)), swaps, user_endpoint_config={"account": _project()}
    )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rows) + "\n")
    print(f"{len(rows)} steps from {len({row['pair'] for row in rows})} pairs written to {out}")


@hog.harness()
def crux_stall_drill():
    """Show that a job which stores nothing is ended: this is expected to fail, within a minute of starting."""
    print(stalled_job.remote(0.25, 300.0, user_endpoint_config={"account": _project()}))


@hog.harness()
def sophia_storms(cases: str = "cases/tropical.json", limit: int = 0, members: int = MEMBERS):
    """Forecast the storms on Sophia. Each forecast is stored as it finishes, so a run can be started again."""
    code, account = _our_code(), {"account": _project()}
    for records in _in_calls(_records(cases, limit), STORMS_PER_CALL):
        new = _trying_again(
            lambda: storm_forecasts.remote(code, _packed(records), members, STEPS, user_endpoint_config=account)
        )
        print(f"{new} new forecasts for {', '.join(record['name'] for record in records)}", flush=True)


@hog.harness()
def sophia_steps(cases: str = "cases/tropical.json", limit: int = 12):
    """Single steps from inside each window, for the first so many cases of each kind."""
    code, account = _our_code(), {"account": _project()}
    for records in _in_calls(_records(cases, limit), STORMS_PER_CALL):
        new = _trying_again(lambda: window_steps.remote(code, _packed(records), user_endpoint_config=account))
        print(f"{new} new single steps for {', '.join(record['name'] for record in records)}", flush=True)
