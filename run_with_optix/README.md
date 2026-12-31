# Running our BVH through OptiX

The project runs custom BVHs on the hardware through OptiX: `rt_trace` hands our encoded
BLAS to `optixTrace` through a traversable handle, and OptiX's own traversal code issues the TTU
instructions. This is the supported path. The OptiX code stays as-is, and the BVH builder,
encoder and format structs do not depend on it.

```
gas_dump.cpp              dump a driver GAS (and IAS with "ias")
gas_decode.py             print a dump's complets and leaf blocks
bvh_sah.py                SAH cost of two encoded BVHs
rt_device.cu, rt_trace.cpp   the run itself
```

`dumps/` holds driver BVHs of small test scenes, made by `gas_dump`. The memory format was decoded from them.

## How it works

OptiX's own traversal code does the TTU
calls. A driver GAS is built only to borrow its 0x280-byte header; our complets and blocks go
behind it in a new buffer (patched: size, leaf section offset, complet count, own address),
a traversable handle (`buffer + 0xc`) points at it, and `optixTrace` runs on 65,536 rays.
Results are compared with the driver's own GAS and with a CPU brute-force trace.

The BLAS header is still borrowed from a driver GAS of the same scene for the OptiX paths (most of it
is driver bookkeeping we have not decoded). The RT core itself does not read it: the raw TTU path
renders correctly with the header zeroed or filled with junk.

## Build

```
set SDK="C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0"
nvcc --optix-ir -arch=compute_89 -std=c++17 -I%SDK%\include rt_device.cu -o rt_device.optixir
nvcc -O2 -std=c++17 -I%SDK%\include rt_trace.cpp ..\cpu_builder\encode.cpp ..\cpu_builder\encode_check.cpp ..\rt_format\blas.cpp ..\cpu_builder\ploc_build.cpp ..\cpu_builder\morton.cpp ..\cpu_builder\presplit.cpp ..\cpu_builder\collapse.cpp ..\cpu_builder\bvh_check.cpp ..\cpu_builder\tlas.cpp -o rt_trace.exe -lcuda -ladvapi32
```

## Results (LBVH, 65,536 rays per scene)

| Scene | Triangles | Our BVH | Driver GAS | Ours vs driver |
|---|---|---|---|---|
| grid2 / grid8 / grid32 | 8 / 128 / 2,048 | 896 B / 3.3 KB / 37 KB | 2.3 / 9.3 / 138 KB | identical |
| grid128 / grid256 | 32,768 / 131,072 | 537 KB / 2.4 MB | 2.1 / 8.5 MB | identical |
| random 1k / 10k / 100k | 1,000 / 10,000 / 100,000 | 57 KB / 532 KB / 5.2 MB | 69 / 649 KB / 6.5 MB | identical |

The one CPU-vs-hardware difference (1 ray of 4,096 in random 100k) is the CPU reference's triangle
test on an edge case; the hardware gives the same answer for our BVH and the driver's.
Blocks with 16 triangles (the driver never uses more than 12) are accepted by the hardware.
