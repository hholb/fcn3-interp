# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["gcsfs", "xarray", "zarr>=3", "numpy"]
#
# [tool.hog.crux]
# endpoint = "fd8b54bb-9452-411d-8e3a-09408156a886"
# queue = "debug"
# walltime = "00:10:00"
# scheduler_options = "#PBS -l filesystems=home:eagle"
#
# [tool.hog.sophia]
# endpoint = "fad4d968-8c9a-45ce-9fb4-60a9ab90be60"
# queue = "by-gpu"
# select_options = "ngpus=1"
# walltime = "00:20:00"
# scheduler_options = "#PBS -l filesystems=home:eagle"
# # This endpoint ignores ``worker_init``; see cluster_app.py for why ``config_key`` is set.
# config_key = 'export GROUNDHOG_CACHE_DIR=/lus/eagle/projects/Garden-Ai/$USER/groundhog; export PATH="$PATH:/opt/globus-compute-agent/venv-py313/bin"'
# ///
"""Find out what a cluster's compute nodes can do before any experiment is moved there.

    hog run cluster_probe.py here
    ALCF_PROJECT=<project> hog run cluster_probe.py crux
    ALCF_PROJECT=<project> hog run cluster_probe.py crux_era5

Both clusters are reached through ALCF's own Globus Compute endpoints:

    ALCF_PROJECT=<project> hog run cluster_probe.py sophia
"""

import os

import groundhog_hpc as hog

# What the experiments download: packages, ERA5, and the model's weights.
SERVICES = (
    "https://pypi.org/simple/",
    "https://github.com",
    "https://storage.googleapis.com/gcp-public-data-arco-era5/",
    "https://huggingface.co",
    "https://api.ngc.nvidia.com",
)
ALCF_PROXY = "http://proxy.alcf.anl.gov:3128"
_PROXY_SETTINGS = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")


def _answers(url: str, proxy: str | None) -> str:
    """Whether a service can be reached, directly or through a proxy; any HTTP reply counts."""
    import urllib.error
    import urllib.request

    route = urllib.request.ProxyHandler({"http": proxy, "https": proxy} if proxy else {})
    try:
        with urllib.request.build_opener(route).open(urllib.request.Request(url, method="HEAD"), timeout=20) as reply:
            return f"reached ({reply.status})"
    except urllib.error.HTTPError as refused:
        return f"reached ({refused.code})"
    except Exception as failure:
        return f"NOT reached: {type(failure).__name__}: {failure}"


def _said(command: list[str]) -> str:
    """A command's output, or why it could not be run."""
    import subprocess

    try:
        ran = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as failure:
        return f"unavailable: {type(failure).__name__}"
    return (ran.stdout or ran.stderr).strip()


def _room(path: str) -> str:
    """Whether a directory exists, can be written to, and how much space it has."""
    import shutil

    if not os.path.isdir(path):
        return "missing"
    writable = "writable" if os.access(path, os.W_OK) else "read-only"
    return f"{writable}, {shutil.disk_usage(path).free / 2**40:.1f} TiB free"


@hog.function(endpoint="crux")
def probe(project: str) -> dict:
    """What a compute node has: network reach, storage, processors and GPUs."""
    import platform
    import socket
    import sys

    return {
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "environment": sys.prefix,
        "groundhog cache": os.environ.get("GROUNDHOG_CACHE_DIR", "unset"),
        "uv": _said(["uv", "--version"]),
        "processors": os.cpu_count(),
        "gpus": _said(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
        ),
        "proxy already set": {name: os.environ.get(name, "unset") for name in _PROXY_SETTINGS},
        "network": {
            url: {"directly": _answers(url, None), "through the ALCF proxy": _answers(url, ALCF_PROXY)}
            for url in SERVICES
        },
        "storage": {
            path: _room(path)
            for path in (os.path.expanduser("~"), f"/lus/eagle/projects/{project}", f"/lus/grand/projects/{project}")
        },
    }


ARCO_ERA5 = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
# Hurricane Milton at its best-track peak wind, over the Gulf of Mexico.
_A_STORM = {"time": "2024-10-07T18", "latitude": slice(30, 15), "longitude": slice(260, 280)}
_GIVE_UP_AFTER_SECONDS = 180


def _era5_read(session: dict) -> str:
    """Read one field of ERA5 from the public bucket, with the given connection settings."""
    import signal
    import time

    import xarray as xr

    def give_up(*_):
        raise TimeoutError(f"no answer in {_GIVE_UP_AFTER_SECONDS} s")

    signal.signal(signal.SIGALRM, give_up)
    signal.alarm(_GIVE_UP_AFTER_SECONDS)
    began = time.monotonic()
    try:
        era5 = xr.open_zarr(ARCO_ERA5, chunks=None, storage_options={"token": "anon", **session})
        pressure = era5["mean_sea_level_pressure"].sel(**_A_STORM).values
        return (
            f"read a {pressure.shape} box in {time.monotonic() - began:.0f} s; lowest pressure "
            f"{pressure.min() / 100:.0f} hPa; ERA5 runs to {era5.attrs.get('valid_time_stop')}"
        )
    except Exception as failure:
        return f"FAILED after {time.monotonic() - began:.0f} s: {type(failure).__name__}: {str(failure)[:200]}"
    finally:
        signal.alarm(0)


@hog.function(endpoint="crux", walltime="00:20:00")
def era5_reach() -> dict:
    """Whether ERA5 can be read from a compute node, and whether that needs the proxy spelled out."""
    return {
        "told to use the proxy settings": _era5_read({"session_kwargs": {"trust_env": True}}),
        "left to its defaults": _era5_read({}),
    }


def _shown(found: dict, indent: str = "") -> list[str]:
    lines = []
    for name, value in found.items():
        if isinstance(value, dict):
            lines += [f"{indent}{name}:", *_shown(value, indent + "  ")]
        else:
            lines.append(f"{indent}{name}: {value}")
    return lines


def _project() -> str:
    project = os.environ.get("ALCF_PROJECT")
    if not project:
        raise SystemExit("Set ALCF_PROJECT to the allocation to charge, e.g. ALCF_PROJECT=myproject hog run ...")
    return project


@hog.harness()
def here():
    """Probe this machine, to check the script itself."""
    print("\n".join(_shown(probe.local("no-project"))))


@hog.harness()
def crux():
    """Probe a Crux compute node through ALCF's Globus Compute endpoint."""
    project = _project()
    print("\n".join(_shown(probe.remote(project, user_endpoint_config={"account": project}))))


@hog.harness()
def crux_era5():
    """Read a field of ERA5 from a Crux compute node."""
    project = _project()
    print("\n".join(_shown(era5_reach.remote(user_endpoint_config={"account": project}))))


@hog.harness()
def sophia():
    """Probe a Sophia GPU node through ALCF's endpoint there."""
    project = _project()
    print("\n".join(_shown(probe.remote(project, endpoint="sophia", user_endpoint_config={"account": project}))))
