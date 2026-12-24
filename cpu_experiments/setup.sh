#!/usr/bin/env bash
# Build imls_bench without CUDA in build/cpu. Activate the conda environment first:
#   conda env create -f cpu_experiments/environment.yml && conda activate imls-cpu
#   bash cpu_experiments/setup.sh          # TEST=1 also runs the CPU tests
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -DIMLS_CUDA=OFF
cmake --build build/cpu --parallel
build/cpu/imls_bench --features

if [[ "${TEST:-0}" == 1 ]]; then
  IMLS_EXE=build/cpu/imls_bench python -m pytest -q tests
fi
