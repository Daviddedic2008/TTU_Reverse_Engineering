#!/bin/bash
# build.sh: fetches the OptiX headers once and compiles bench (a few minutes). NVCC=/path/to/nvcc if it is not in PATH.
cd "$(dirname "$0")" || exit 1
NVCC=${NVCC:-$(command -v nvcc || ls -d /usr/local/cuda*/bin/nvcc /opt/cuda*/bin/nvcc 2>/dev/null | tail -1)}
[ -x "$NVCC" ] || { echo "nvcc not found: load a CUDA module, or NVCC=/path/to/nvcc ./build.sh"; exit 1; }
[ -f optix-dev/include/optix.h ] || timeout 300 git clone -q --depth 1 -b v9.1.0 https://github.com/NVIDIA/optix-dev.git || exit 1
timeout 1200 "$NVCC" -O3 -std=c++17 -arch=sm_89 -Ioptix-dev/include bench.cu builder/qploc.cu -o bench -lcuda -ldl && echo "built ./bench"
