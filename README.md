# TTUPROFILER: custom BVHs for the NVIDIA RT core (SM89)

<img width="700" height="693" alt="image" src="https://github.com/user-attachments/assets/8075dcfc-3507-4680-8bfd-df7d2518b83a" />


Builds BVHs, encodes them in the RT core's own memory format, and traverses them on the RT core.
Two builders, compared against NVIDIA's own (OptiX fast build / fast trace):
the **H-PLOC builder** (GPU, `hploc/`) and **PLOC-CPU** (`bvh/ploc_build.cpp`). Target: RTX 4050 Laptop (SM89), driver 616.56, CUDA 12.5, OptiX SDK 9.1.

## Status

| Step | State |
|---|---|
| Decode the BLAS format (complets, child records, leaf blocks) | done, from driver dumps |
| BVH builders: H-PLOC (GPU), PLOC-CPU | done, same hits as OptiX on 3 scenes x 3 ray sets |
| Encoder (BVH -> complets + leaf blocks) | done, validated by a CPU walk of the encoded bytes |
| **Run our BVH on the RT core** | **done: identical hits to the driver's BVH, 8 scenes, up to 131k triangles** |
| TLAS boilerplate (`constructTLAS`) | written, not yet run on hardware |
| Hardware execution path | through OptiX (`ttu_run/rt_trace`), see "Running on the RT core" |

## How it was done

1. **Dump driver BVHs.** `ttu_run/gas_dump.exe` builds an OptiX GAS for a test scene (one
   triangle, grids, ...) and saves its bytes and device address.
2. **Decode the format** from those dumps, checking every rule against all of them:
   - *Complet* (128 B internal node): type 0x60, per-axis exponents + float origin (the child
     grid), leaf window (bytes to the first leaf block), slot word (slot in parent, first
     triangle), parent and child-group offsets (in complets), 12 child records.
   - *Child record* (8 B): 6 quantized bounds (rounded outward on the parent's grid), meta 0xff,
     end marker `endTriangle << 3 | blocksAdvanced` (0 = internal child).
   - *Leaf block* (128 B): one full-precision anchor vertex; other vertices bit-packed as windows
     `[shift, shift + k)` of the anchor's float bits; triangles as 14-bit entries (flags + three
     4-bit indices) growing down from bit 960; primitive IDs as w-bit fields replacing the low
     bits of triangle 0's ID; header word with k's, w, triangle count, shift, mode.
   - *Primitive word* (+0x78): `idClass << 29 | primId`. idClass is chosen once for the whole BLAS
     from its largest ID (4 = 12 bits, 3 = 16, 2 = 20, 1 = 24, 0 = 28). Found only when a
     4096+ triangle scene failed on the hardware: smaller dumps all use class 4.
   All structs and constants are in `bvh/blas.hpp`.
3. **Build**. PLOC-CPU (`bvh/ploc_build.cpp`): Morton sort, PLOC clustering (radius 8), merge
   tree reordered depth-first, SAH-optimal collapse to 12-wide (Ylitie et al. 2017), optional
   triangle pre-split (`bvh/presplit.cpp`). Output: a simple format-independent tree (`Bvh`).
   The H-PLOC builder (`hploc/`) does build, collapse and encode on the GPU, see below.
4. **Encode** (`bvh/encode.cpp`): complets breadth-first (internal children contiguous), one
   triangle stream (complets in order, leaf children in slot order), packed greedily into
   leaf blocks, then all offsets and end markers.
5. **Run on the RT core** (`ttu_run/rt_trace.exe`): OptiX's own traversal code does the TTU
   calls. A driver GAS is built only to borrow its 0x280-byte header; our complets and blocks go
   behind it in a new buffer (patched: size, leaf section offset, complet count, own address),
   a traversable handle (`buffer + 0xc`) points at it, and `optixTrace` runs on 65,536 rays.
   Results are compared with the driver's own GAS and with a CPU brute-force trace.

## Layout

```
hploc/
  hploc_builder.hpp / .cu   GPU build straight into the RT-core format (class HplocBuilder): host side
  kernels/                  the core pipeline: common, setup, hploc, collapse (.cuh)
  passes/                   optional passes: extended_morton, sah_leaves (fill slots lives in collapse)
  bench/bench.cu            H-PLOC vs OptiX fast build: build + trace times
  views/                    Power Plant camera suites (--views) and their table scripts
  ttu_trace.cubin           EOSS-patched trace kernel (ttu_bvh_trace) used by bench
bvh/
  blas.hpp / blas.cpp       format structs + constants; buildTriangleBlock (one leaf block)
  geometry.hpp              vec3, Triangle, Aabb
  bvh.hpp                   simple BVH format, BuildOptions, buildPLOC
  ploc_build.cpp            PLOC-CPU
  morton.*                  Morton codes + sort
  binary_tree.hpp           binary node type PLOC-CPU builds
  collapse.*                binary -> 12-wide, SAH-optimal DP
  presplit.*                optional triangle pre-split (shadow-area fill rule)
  encode.*                  encodeBVH: Bvh -> complets + leaf blocks
  tlas.*                    constructTLAS: constant one-instance TLAS in front of a BLAS
  device_blas.*             build + encode + upload in one call
  dump_blas.cpp             write a PLOC-CPU BLAS to a file (for ttu_run/bvh_sah.py)
  bvh_check.*, encode_check.*, test_bvh.cpp, test_encode.cpp, test_device_blas.cpp   CPU checks
ttu_run/
  gas_dump.cpp              dump a driver GAS (and IAS with "ias")
  gas_decode.py             print a dump's complets and leaf blocks
  bvh_sah.py                SAH cost of two encoded BVHs
  rt_device.cu, rt_trace.cpp   run our BVH on the RT core through OptiX
ttu_direct/                 raw-TTU harness experiments
```

## Build and run

```
set OPTIX="C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0\include"
set BVH=ploc_build.cpp morton.cpp presplit.cpp collapse.cpp

cd hploc
nvcc -O3 -std=c++17 -arch=sm_89 -I%OPTIX% bench\bench.cu hploc_builder.cu -o bench.exe -lcuda -ladvapi32
bench.exe scene.bin ttu_trace.cubin [rays] [--fill] [--sahleaf] [--extmorton] [--fasttrace] [--views views\powerplant_sweep.txt]

cd ..\bvh
nvcc -O2 -std=c++17 test_bvh.cpp %BVH% bvh_check.cpp -o test_bvh.exe
nvcc -O2 -std=c++17 test_encode.cpp encode.cpp encode_check.cpp blas.cpp %BVH% bvh_check.cpp -o test_encode.exe

cd ..\ttu_run
nvcc --optix-ir -arch=compute_89 -std=c++17 -I%OPTIX% rt_device.cu -o rt_device.optixir
nvcc -O2 -std=c++17 -I%OPTIX% rt_trace.cpp ..\bvh\encode.cpp ..\bvh\encode_check.cpp ..\bvh\blas.cpp ..\bvh\ploc_build.cpp ..\bvh\morton.cpp ..\bvh\presplit.cpp ..\bvh\collapse.cpp ..\bvh\bvh_check.cpp ..\bvh\tlas.cpp -o rt_trace.exe -lcuda -ladvapi32
```

## H-PLOC builder: GPU build, no data movement

```cpp
#include "hploc/hploc_builder.hpp"
ttu::HplocBuilder hb(maxTris);          // allocates all device buffers once
hb.build(dVerts, n, stream);            // dVerts: device float[9*n]; enqueues kernels only:
                                        // no host sync, no copies, nothing back to the CPU
// hb.bvh() = device pointer, root complet at offset 0: pass it to the patched trace kernel
// as (uint64)hb.bvh() | 0x10000000ull << 32
```

Core pipeline (all on `stream`, `hploc_builder.cu: build()`):
1. Setup (`kernels/setup.cuh`): one pass over the vertices (16-byte loads through shared memory)
   writes each triangle's leaf node and centroid and reduces the centroid bounds; a second pass
   turns the centroids into 30-bit Morton codes and resets the work arrays (no memsets).
2. CUB radix sort of (code, ID) pairs: 30 bits.
3. **H-PLOC** (`kernels/hploc.cuh`; Benthin, Meister et al., HPG 2024): one kernel climbs the
   implicit LBVH; wave-wide PLOC merges with threshold 16 and radius 8.
4. Collapse + encode (`kernels/collapse.cuh`), one persistent kernel. 16-lane groups take
   work-slot tickets in order; each opens the largest-area child with more than `kMaxLeaf` (8)
   triangles until it has 12 children, hands the internal children on, then packs the leaves'
   triangles into blocks (stream IDs in shared memory, vertices loaded through L1, vertex pool
   in registers, blocks assembled in shared memory, coalesced stores). Complets and blocks
   share one allocator: the output is one compact run.

Optional passes (`HplocOptions`). Each is a template switch of the kernels it touches, so with
all of them off the kernels compile to the same SASS as before the passes existed:

| Option | Pass | What it does |
|---|---|---|
| `extendedMorton` | `passes/extended_morton.cuh` | HIPRT's extended Morton code: leading bits on the longer scene axes |
| `sahLeaves` | `passes/sah_leaves.cuh` | H-PLOC costs each node; subtrees of <= `kMaxLeaf` stay leaves only where the SAH prefers it (PLOC's rule) |
| `fillSlots` | `collapse.cuh` | once nothing is left to open, free complet slots open leaf subtrees, largest first (HIPRT's collapse) |

**Leaf size** (`kMaxLeaf`, `kernels/common.cuh`; compile time, `-DHPLOC_MAX_LEAF=n`, 1..12):
the most triangles in one wide-tree leaf, and the main quality / build-time trade-off. Default
**8, the sweet spot**: most of the trace gain at almost no build cost. 10 is diminishing returns;
past 10 the small extra trace gain is not worth the slower builds. Full suite, 10 scenes, 1M rays,
geomean vs OptiX fast build (build times +-3 points run to run on this laptop):

| Leaf limit | Build | Size | Ortho | Camera | All rays | Power Plant, 60 views |
|---|---|---|---|---|---|---|
| 4 | -24.7% | -45.5% | -0.1% | -9.8% | -5.1% | -4.2% |
| **8** | **-24.0%** | **-56.7%** | **-3.2%** | **-12.7%** | **-8.1%** | **-9.0%** |
| 10 | -20.8% | -59.2% | -4.0% | -12.0% | -8.1% | -9.7% |
| 12 | -13.1% | -62.0% | -5.4% | -13.5% | -9.6% | -9.5% |
| 16 (earlier run) | +19.4% | -64.5% | -5.5% | -9.9% | -7.7% | |

The collapse loads each stream triangle's vertices from L1 as the packing reaches it (prefetched
when the stream is gathered). Holding the stream in registers (162 at leaf 8) or staging it in
shared memory (40 KB per block) both cut occupancy: 13% and 40% slower builds at leaf 8.

Also swept on Power Plant, San Miguel, Sponza and Dragon, none better than the defaults: H-PLOC
threshold 8 / 12 (16 is the most two lists in one warp allow), radius 4 / 16, and opening the
child with the largest area x triangle count instead of area (worse on Power Plant at every
leaf limit). The cap of 12: a block always holds >= 2 triangles, so a 12-triangle leaf spans
<= 7 blocks, the most a child record encodes.

`build` ends with `cudaStreamQuery` so the work is submitted at once: under Windows WDDM the
driver otherwise holds the launches back until the next synchronizing call.
`completCount()`, `blockCount()` and `usedBytes()` read sizes back for reporting only.

## Benchmark (`hploc/bench.exe`)

Method: every timed series starts after ~150 ms of GPU spinning (this laptop GPU drops clocks
when idle); each timed call follows a 256 MB L2 flush and is submitted at once. Builds: median of
10; traces: median of 20, interleaved, all through the same patched kernel. "differ" counts rays
whose hit or t differs from OptiX fast build's tree. Ray sets: ortho (parallel grid along the
longest axis), camera (pinhole, 70 deg FOV), or a `--views` file.

## Earlier validation (RT core through OptiX, LBVH, 65,536 rays per scene)

| Scene | Triangles | Our BVH | Driver GAS | Ours vs driver |
|---|---|---|---|---|
| grid2 / grid8 / grid32 | 8 / 128 / 2,048 | 896 B / 3.3 KB / 37 KB | 2.3 / 9.3 / 138 KB | identical |
| grid128 / grid256 | 32,768 / 131,072 | 537 KB / 2.4 MB | 2.1 / 8.5 MB | identical |
| random 1k / 10k / 100k | 1,000 / 10,000 / 100,000 | 57 KB / 532 KB / 5.2 MB | 69 / 649 KB / 6.5 MB | identical |

The one CPU-vs-hardware difference (1 ray of 4,096 in random 100k) is the CPU reference's triangle
test on an edge case; the hardware gives the same answer for our BVH and the driver's.
Blocks with 16 triangles (the driver never uses more than 12) are accepted by the hardware.

## Known gaps

- The BLAS header is still borrowed from a driver GAS of the same scene (most of it is driver
  bookkeeping we have not decoded). Whether the RT core reads any of it is untested.
- Triangle flag bits (non-opaque, no-cull) are always 0 (opaque); their meaning is not decoded.
- `constructTLAS` (one instance, identity transform) has not run on hardware yet.

## Running on the RT core

The project runs custom BVHs on the hardware through OptiX: `ttu_run/rt_trace` hands our encoded
BLAS to `optixTrace` through a traversable handle, and OptiX's own traversal code issues the TTU
instructions. This is the supported path. The OptiX code stays as-is, and the BVH builder,
encoder and format structs do not depend on it.

`hploc/bench` traces through the EOSS-patched kernel in `hploc/ttu_trace.cubin` instead, with no
OptiX pipeline in the way; OptiX is used there only to build the reference BVHs.
