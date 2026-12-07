"""Compile torch-harmonics for Sophia's GPU nodes, off the cluster.

    uv run modal run cluster/torch_harmonics_wheel.py

torch-harmonics compiles its fast convolutions against PyTorch and the CUDA
toolkit, and the result must match the machine that loads it. Sophia's nodes
run RHEL 9 with a CUDA 12 toolkit, and Crux's compiler is too old for
PyTorch's headers, so neither can build it for the CUDA 13 PyTorch the model
uses. This builds it on a RHEL 9 compatible system with the CUDA 13 toolkit
and no GPU, and writes the wheel to ``cluster/wheels`` to be copied to Eagle.
"""

from pathlib import Path
from zipfile import ZipFile

import modal

# The same PyTorch and torch-harmonics revision as modal_app.py and cluster_app.py.
TORCH = "torch==2.13.0"
TORCH_HARMONICS = "git+https://github.com/NVIDIA/torch-harmonics.git@a632ca748a12bd9f74dbc1e00653317810991f74"
LIKE_SOPHIA = "nvidia/cuda:13.0.3-devel-rockylinux9"
WHEELS = "/wheels"

image = (
    modal.Image.from_registry(LIKE_SOPHIA, add_python="3.12")
    # The image's NVIDIA package repository answers 404; the compiler comes from the system's own.
    .run_commands("dnf install -y --disablerepo=cuda git gcc gcc-c++ && dnf clean all")
    .uv_pip_install(TORCH, "numpy", "pip", "setuptools", "setuptools-scm", "wheel")
    # The image builder has no GPU, so the GPU kinds to compile for are named: A100 and H100.
    .env({"FORCE_CUDA_EXTENSION": "1", "TORCH_CUDA_ARCH_LIST": "8.0;9.0", "CC": "gcc", "CXX": "g++"})
    .run_commands(
        f"python -m pip wheel --no-deps --no-build-isolation --wheel-dir {WHEELS} 'torch-harmonics @ {TORCH_HARMONICS}'"
    )
)

app = modal.App("fcn3-torch-harmonics-wheel")


@app.function(image=image)
def compiled() -> dict[str, bytes]:
    """The wheels built into the image, by file name."""
    return {wheel.name: wheel.read_bytes() for wheel in Path(WHEELS).glob("*.whl")}


def _compiled_parts(wheel: Path) -> list[str]:
    with ZipFile(wheel) as contents:
        return [name for name in contents.namelist() if name.endswith(".so")]


@app.local_entrypoint()
def main(out: str = "cluster/wheels") -> None:
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, contents in compiled.remote().items():
        wheel = Path(out) / name
        wheel.write_bytes(contents)
        print(f"{wheel} ({len(contents) / 2**20:.1f} MB)")
        for part in _compiled_parts(wheel):
            print(f"  compiled: {part}")
