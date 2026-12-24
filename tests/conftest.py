"""Fixtures. Without IMLS_EXE the CPU sources are compiled with g++; GPU tests need IMLS_EXE=<CUDA build> and IMLS_TEST_GPU=1."""
import json
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def exe(tmp_path_factory):
    selected = os.environ.get("IMLS_EXE")
    if selected:
        path = Path(selected).resolve()
        if not path.is_file():
            raise ValueError(f"IMLS_EXE does not exist: {path}")
        return str(path)
    build = tmp_path_factory.mktemp("build")
    path = build/"imls_bench"
    flags = ["g++", "-O2", "-std=c++17", "-fopenmp", "-ffp-contract=off", "-I", str(ROOT/"include")]
    objects = []
    for src, extra in (("main", []), ("cpu", []), ("cpu_opt", []), ("cpu_simd", ["-mavx2", "-mfma"])):
        obj = build/f"{src}.o"
        objects.append(str(obj))
        subprocess.run(flags + extra + ["-c", str(ROOT/f"src/{src}.cpp"), "-o", str(obj)], check=True)
    subprocess.run(["g++", "-fopenmp", *objects, "-o", str(path)], check=True)
    return str(path)


@pytest.fixture(scope="session")
def gpu(exe):
    if os.environ.get("IMLS_TEST_GPU") != "1":
        pytest.skip("Set IMLS_TEST_GPU=1 and IMLS_EXE=<CUDA build> on an NVIDIA GPU")
    features = json.loads(subprocess.check_output([exe, "--features"], text=True))
    assert features["cuda"], "GPU tests require a CUDA-enabled executable"
    return exe
