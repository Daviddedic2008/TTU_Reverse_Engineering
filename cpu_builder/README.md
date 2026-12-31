# PLOC-CPU

The older BVH builder, on the CPU, with its encoder and checks. QPLOC does not use it.

```
bvh.hpp                   simple BVH format, BuildOptions, buildPLOC
ploc_build.cpp            PLOC-CPU
morton.*                  Morton codes + sort
binary_tree.hpp           binary node type PLOC-CPU builds
collapse.*                binary -> 12-wide, SAH-optimal DP
presplit.*                optional triangle pre-split (shadow-area fill rule)
encode.*                  encodeBVH: Bvh -> complets + leaf blocks
tlas.*                    constructTLAS: constant one-instance TLAS in front of a BLAS
device_blas.*             build + encode + upload in one call
dump_blas.cpp             write a PLOC-CPU BLAS to a file (for run_with_optix/bvh_sah.py)
bvh_check.*, encode_check.*, test_bvh.cpp, test_encode.cpp, test_device_blas.cpp   CPU checks
```

## How it works

1. **Build**. PLOC-CPU (`ploc_build.cpp`): Morton sort, PLOC clustering (radius 8), merge
   tree reordered depth-first, SAH-optimal collapse to 12-wide (Ylitie et al. 2017), optional
   triangle pre-split (`presplit.cpp`). Output: a simple format-independent tree (`Bvh`).
2. **Encode** (`encode.cpp`): complets breadth-first (internal children contiguous), one
   triangle stream (complets in order, leaf children in slot order), packed greedily into
   leaf blocks, then all offsets and end markers.

`constructTLAS` (one instance, identity transform) has not run on hardware yet.

## Build the checks

```
set BVH=ploc_build.cpp morton.cpp presplit.cpp collapse.cpp
nvcc -O2 -std=c++17 test_bvh.cpp %BVH% bvh_check.cpp -o test_bvh.exe
nvcc -O2 -std=c++17 test_encode.cpp encode.cpp encode_check.cpp ..\rt_format\blas.cpp %BVH% bvh_check.cpp -o test_encode.exe
```
