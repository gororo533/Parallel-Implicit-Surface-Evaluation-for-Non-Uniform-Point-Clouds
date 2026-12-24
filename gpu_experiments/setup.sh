#!/usr/bin/env bash
# Build imls_bench and gpu_warm for the RTX 2080 Ti (sm_75) in build/gpu. Activate the conda environment first:
#   conda env create -f gpu_experiments/environment.yml && conda activate imls-2080ti
#   bash gpu_experiments/setup.sh          # TEST=1 also runs the GPU tests on the first visible GPU
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDACXX="${CUDACXX:-$(command -v nvcc || true)}"
[[ -n "$CUDACXX" ]] || { echo "nvcc not found: activate the conda environment or set CUDACXX" >&2; exit 1; }
HOST_CXX="${HOST_CXX:-/usr/bin/g++}"

cmake -S . -B build/gpu -DCMAKE_BUILD_TYPE=Release -DIMLS_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DCMAKE_CXX_COMPILER="$HOST_CXX" -DCMAKE_CUDA_HOST_COMPILER="$HOST_CXX"
cmake --build build/gpu --parallel
build/gpu/imls_bench --device-info

if [[ "${TEST:-0}" == 1 ]]; then
  IMLS_TEST_GPU=1 IMLS_EXE=build/gpu/imls_bench python -m pytest -q tests
fi
