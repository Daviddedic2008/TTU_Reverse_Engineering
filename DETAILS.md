# Details

Everything that does not fit in the [README](README.md).

Builds BVHs, encodes them in the RT core's own memory format, and traverses them on the RT core.
The main builder is **QPLOC** (GPU, `qploc/`), compared against NVIDIA's own (OptiX fast build / fast trace);
**PLOC-CPU** (`cpu_builder/ploc_build.cpp`) is the older CPU one. The `slim` branch holds only QPLOC and its benchmark, and also runs on Linux. Target: RTX 4050 Laptop (SM89), driver 616.56, CUDA 12.5, OptiX SDK 9.1.

## Status

| Step | State |
|---|---|
| Decode the BLAS format (complets, child records, leaf blocks) | done, from driver dumps |
| BVH builders: QPLOC (GPU), PLOC-CPU | done, same hits as OptiX on 3 scenes x 3 ray sets |
| Encoder (BVH -> complets + leaf blocks) | done, validated by a CPU walk of the encoded bytes |
| **Run our BVH on the RT core** | **done: identical hits to the driver's BVH, 8 scenes, up to 131k triangles** |
| TLAS boilerplate (`constructTLAS`) | written, not yet run on hardware |
| Hardware execution path | through OptiX (`run_with_optix/rt_trace`), see "Running on the RT core" |

## How it was done

1. **Dump driver BVHs.** `run_with_optix/gas_dump.exe` builds an OptiX GAS for a test scene (one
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
   All structs and constants are in `rt_format/blas.hpp`.
3. **Build**. PLOC-CPU (`cpu_builder/ploc_build.cpp`): Morton sort, PLOC clustering (radius 8), merge
   tree reordered depth-first, SAH-optimal collapse to 12-wide (Ylitie et al. 2017), optional
   triangle pre-split (`cpu_builder/presplit.cpp`). Output: a simple format-independent tree (`Bvh`).
   The QPLOC builder (`qploc/`) does build, collapse and encode on the GPU, see below.
4. **Encode** (`cpu_builder/encode.cpp`): complets breadth-first (internal children contiguous), one
   triangle stream (complets in order, leaf children in slot order), packed greedily into
   leaf blocks, then all offsets and end markers.
5. **Run on the RT core** (`run_with_optix/rt_trace.exe`): OptiX's own traversal code does the TTU
   calls. A driver GAS is built only to borrow its 0x280-byte header; our complets and blocks go
   behind it in a new buffer (patched: size, leaf section offset, complet count, own address),
   a traversable handle (`buffer + 0xc`) points at it, and `optixTrace` runs on 65,536 rays.
   Results are compared with the driver's own GAS and with a CPU brute-force trace.

## Layout

```
qploc/                      the QPLOC builder and what measures it
  qploc_builder.hpp / .cu   GPU build straight into the RT-core format (class QplocBuilder): host side
  kernels/                  the core pipeline: common, setup, binary_tree, collapse (.cuh); fploc, aploc: variants; refit
  bench/bench.cu            QPLOC vs OptiX fast build: build + trace times
  refit/                    refit_test (correctness), refit_anim (animated mesh against OptiX refits)
  prof/treeprof.cpp         decodes both builders' trees: SAH, shape, work per ray
  views/                    camera files for bench --views (final/: the 32 fixed cameras per scene)
  scenes/                   camera flight paths, and the big scenes (not in git)
  ttu_trace.cubin           EOSS-patched trace kernel (ttu_bvh_trace) used by bench
rt_format/                  the RT core's memory format
  blas.hpp / blas.cpp       format structs + constants; buildTriangleBlock (one leaf block)
  geometry.hpp              vec3, Triangle, Aabb
cpu_builder/                PLOC-CPU, the older CPU builder, and its encoder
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
optix_fastbuild_model/      our model of OptiX fast build's algorithm; verify.cu compares it with the real trees
demos/                      live path tracers, flythrough, scene generators
scenes/                     small files of the demo scenes (the meshes are generated)
rt_core_tests/              microbenchmarks: what a triangle block costs to decode
run_with_optix/             run our BVH on the RT core through OptiX
  gas_dump.cpp              dump a driver GAS (and IAS with "ias")
  gas_decode.py             print a dump's complets and leaf blocks
  bvh_sah.py                SAH cost of two encoded BVHs
  rt_device.cu, rt_trace.cpp   the run itself
run_without_optix/          the same with raw RT core instructions (ttu_direct.py)
kernel_patcher/             puts RT core instructions into a compiled CUDA kernel (uses EOSS_Base)
EOSS_Base/                  EOSS, the instruction encoder (vendored)
optix_dump/                 extracts OptiX's own traversal code; FINDINGS.md
reports/                    PDFs and the scripts that make them
```

## Build and run

```
set OPTIX="C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0\include"
set SDK="C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0"
set BVH=ploc_build.cpp morton.cpp presplit.cpp collapse.cpp

cd qploc
nvcc -O3 -std=c++17 -arch=sm_89 -I%OPTIX% -I%SDK%\SDK -I%SDK%\SDK\optixPathTracer bench\bench.cu qploc_builder.cu -o bench.exe -lcuda -ladvapi32
bench.exe scene.bin ttu_trace.cubin [rays] [--qploc | --fploc | --aploc] [--flat] [--fasttrace] [--views views\powerplant_sweep.txt]

cd ..\cpu_builder
nvcc -O2 -std=c++17 test_bvh.cpp %BVH% bvh_check.cpp -o test_bvh.exe
nvcc -O2 -std=c++17 test_encode.cpp encode.cpp encode_check.cpp ..\rt_format\blas.cpp %BVH% bvh_check.cpp -o test_encode.exe

cd ..\run_with_optix
nvcc --optix-ir -arch=compute_89 -std=c++17 -I%OPTIX% rt_device.cu -o rt_device.optixir
nvcc -O2 -std=c++17 -I%OPTIX% rt_trace.cpp ..\cpu_builder\encode.cpp ..\cpu_builder\encode_check.cpp ..\rt_format\blas.cpp ..\cpu_builder\ploc_build.cpp ..\cpu_builder\morton.cpp ..\cpu_builder\presplit.cpp ..\cpu_builder\collapse.cpp ..\cpu_builder\bvh_check.cpp ..\cpu_builder\tlas.cpp -o rt_trace.exe -lcuda -ladvapi32
```

## QPLOC builder: GPU build, no data movement

```cpp
#include "qploc/qploc_builder.hpp"
ttu::QplocBuilder hb(maxTris);          // allocates all device buffers once
hb.build(dVerts, n, stream);            // dVerts: device float[9*n]; enqueues kernels only:
                                        // no host sync, no copies, nothing back to the CPU
// hb.bvh() = device pointer, root complet at offset 0: pass it to the patched trace kernel
// as (uint64)hb.bvh() | 0x10000000ull << 32
```

Core pipeline (all on `stream`, `qploc_builder.cu: build()`):
1. Setup (`kernels/setup.cuh`): one pass over the vertices writes each triangle's centroid and reduces the
   centroid bounds; a second pass turns the centroids into 32-bit Morton codes and resets the work arrays.
2. Sort of (code, ID) pairs: CUB radix sort, or merge sort from 4,865 to 80,000 triangles.
3. **Binary tree** (`kernels/binary_tree.cuh`; the H-PLOC method, Benthin, Meister et al., HPG 2024): one kernel climbs the
   implicit LBVH; wave-wide PLOC merges with threshold 16 and radius 8. The binary tree stores merges
   only: a leaf's box is computed from its vertices when needed.
4. Collapse + encode (`kernels/collapse.cuh`), one persistent kernel. 16-lane groups take
   work-slot tickets in order; each opens the largest-area child with more than `kMaxLeaf` (10)
   triangles until it has 12 children, stores the internal children by triangle count (fewest
   first), hands them on, then packs the leaves' triangles into blocks, a block at a time: up to
   16 triangles are checked together (`WindowPacker`), and a leaf that fits one block is never cut. Complets and blocks share one allocator:
   the output is one compact run.

**Child order.** The RT core walks depth first, and a ray that starts inside several boxes seems to take
the lowest slot first. With small children first a wrong turn is cheap: Power Plant bounce rays -16%,
Bistro shadow rays +3.5%, other scenes about level, same tree otherwise.

**Indexed input** (`build(verts, n, stream, idx)`: 3 floats per vertex, 3 indices per triangle) is the
fastest way to run it and what `bench --qploc` uses (`--flat`: plain triangles): the packer compares
vertex IDs, not positions. Build 4-5% faster than flat.

**Refit** (`refit(verts, stream, idx)`, `kernels/refit.cuh`): same triangles, moved vertices, same tree.
Blocks that no longer fit are repacked. About 5% slower than OptiX fast build's refit on the dragon once
settled; the first moving frame is about 1.5x.

**Names.** QPLOC is our builder. H-PLOC is the published method its binary tree step uses. The default `QplocOptions` (no preset) are
plain H-PLOC, kept for comparison; `bench` without `--qploc` and the live demos use them.

QPLOC (`QplocOptions::qploc()`): the collapse picks the child to open by area plus its box's overlap
with the other children (`overlapWeight` 1), not by area alone. Against OptiX fast build (RTX 4050 Laptop, same indexed
input, no compaction; build times from separate runs, Dec 2026):

| Scene | Triangles | Build | Rays (7 kinds, average) | Tree size |
|---|---|---|---|---|
| Dragon | 871 K | -38% | -6.6% | -57% |
| Hairball | 2.88 M | -49% | -9.4% | -51% |
| Bistro | 2.84 M | -49% | -6.6% | -55% |
| San Miguel | 9.98 M | -52% | -7.3% | -59% |
| Power Plant | 12.76 M | -55% | -8.0% | -62% |

**Memory.** QPLOC's working memory is about 49 bytes per triangle (FPLOC and APLOC: 128). The output buffer comes on top:
`outputBytesPerTri` (the benchmark uses 54, as OptiX reserves; the default is the worst case, 256). The trees use 20 to 27.

FPLOC (`QplocOptions::fploc()`, `--fploc`): packs the triangle blocks from the Morton order first, then builds the
tree over blocks. Each block holds up to 4 runs of triangles with their own boxes. Against QPLOC (9 scenes, geomean):
(24 Dec, before QPLOC's new packer) build -22%, tree +15%, primary / bounce / shadow rays +8 / +5 / +6%. Against OptiX fast build: build -40%, tree -13%,
primary / bounce / shadow rays -1 / +5 / +4%. For trees rebuilt every frame; flat triangle lists only, and `build()`
waits once on the GPU for the block count.

APLOC (`QplocOptions::aploc()`, `--aploc`): FPLOC whose merges may join up to 12 clusters (`kernels/aploc.cuh`).
Slightly slower builds than FPLOC, faster bounce rays mainly on Power Plant.

Passes that measured no worthwhile gain were removed; they are in git history: spatial splits, pre-split, subdivision,
reinsertion, size bits, extended Morton, SAH leaves, fill slots at `8c7d91d`; absorb, groups, k-ary merges, dynamic radius,
re-sorting, and the exploration scripts behind the fast build model at `c6555ae`.

**Leaf size** (`kMaxLeaf`, `kernels/common.cuh`; compile time, `-DQPLOC_MAX_LEAF=n`, 1..12): the most triangles in one
wide-tree leaf. Default 10. With leaves kept whole in a block, rays take 3.5 to 3.7% less time than with cut leaves and a limit of 8
(limit 8: 3.2%, limit 12: 1.7%, where too many leaves no longer fit one block).

The collapse loads each stream triangle's vertices from L1 as the packing reaches it (prefetched
when the stream is gathered) and keeps a window of 16 triangles in registers. Holding the stream in registers (162 at leaf 8) or staging it in
shared memory (40 KB per block) both cut occupancy: 13% and 40% slower builds at leaf 8.

Also swept on Power Plant, San Miguel, Sponza and Dragon, none better than the defaults: binary tree
threshold 8 / 12 (16 is the most two lists in one warp allow), radius 4 / 16, and opening the
child with the largest area x triangle count instead of area (worse on Power Plant at every
leaf limit). The cap of 12: a block always holds >= 2 triangles, so a 12-triangle leaf spans
<= 7 blocks, the most a child record encodes.

`build` ends with `cudaStreamQuery` so the work is submitted at once: under Windows WDDM the
driver otherwise holds the launches back until the next synchronizing call.
`completCount()`, `blockCount()` and `usedBytes()` read sizes back for reporting only.

## Benchmark (`qploc/bench.exe`)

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

## Live path-tracing demos (H-PLOC rebuilt every frame, traced on the RT core)

`demos/`: `cornell_live.exe`, `dragon_live.exe`, `hairball_live.exe` (not in git, build them as below): the OptiX SDK path tracer, with the
scene's BVH rebuilt by H-PLOC every frame. Two tracers over the **same H-PLOC tree** (T toggles):

- **TTU patched** (default): the path tracer as a plain CUDA kernel (`demos/pt_ttu.cu`) whose single
  trace site is replaced by raw TTU instructions (`kernel_patcher/patch_ttu_inline.py` ->
  `demos/pt_ttu.patched.cubin`). This path uses no OptiX at all: the RT core does not read the GAS header
  (tested by zeroing it), so it gets only the root pointer and our tree.
- **OptiX**: `optixTrace` on the same tree (behind a copied GAS header). OptiX is only initialised
  when this mode is used.

| Scene (1280x720, 16 x 1 spp per frame) | Triangles | H-PLOC rebuild | TTU patched | OptiX |
|---|---|---|---|---|
| Glass dragon (`dragon_live`) | 871K | 4.8 ms | 22.9 ms | 28.7 ms |
| Procedural hairball (`hairball_live`) | 2.4M | 12.8 ms | 47.8 ms | 47.3 ms |

Keys: T tracer, Space pause (then progressive accumulation to 2048 launches), +/- spp, [ ] launches per
frame. Every launch is shown as it lands (running average). Each exe loads its scene from `..\scenes\`
and `pt_ttu.patched.cubin` / `pt_cube.optixir` from its own folder. Debug: `CORNELL_SHOT=out.ppm`
(`CORNELL_SHOT_T` seconds) saves a frame and prints timings; `CORNELL_OPTIX=1` starts in OptiX mode.

Scenes (not in git, regenerated by scripts; the dragon is downloaded once from the Stanford 3D Scanning
Repository into `scenes/downloads/`):

```
set CPP="C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0\SDK\optixPathTracer\optixPathTracer.cpp"
cd demos
python mkcornell_simple.py   %CPP% ..\scenes\cornell_simple.bin            (cornell_live)
python mkcornell_dragon.py   %CPP% ..\scenes\cornell_glassdragon.bin       (dragon_live)
python mkcornell_hairball.py %CPP% ..\scenes\cornell_hairball.bin          (hairball_live)
python mkcornell_dragons.py  %CPP% ..\scenes\cornell_dragons.bin           (bench --pathtrace)
```

Build (from `demos`, `SDK` = the OptiX SDK folder):

```
nvcc -cubin -O3 -arch=sm_89 -std=c++17 pt_ttu.cu -o pt_ttu.cubin
python ..\kernel_patcher\patch_ttu_inline.py pt_ttu.cubin pt_ttu.patched.cubin
nvcc --optix-ir -arch=compute_89 -DCUBE_LIGHT -DTOP_LIGHT -std=c++17 -use_fast_math -I%SDK%\include -I%SDK%\SDK ..\qploc\bench\pt_cornell.cu -o pt_cube.optixir
nvcc -O3 -std=c++17 -arch=sm_89 -I%SDK%\include -I%SDK%\SDK -I%SDK%\SDK\support -I%SDK%\SDK\optixPathTracer cornell_live.cu ..\qploc\qploc_builder.cu -o cornell_live.exe -lcuda -luser32 -lgdi32
  (add -DDEFAULT_SCENE=\"cornell_glassdragon.bin\" or \"cornell_hairball.bin\" for dragon_live / hairball_live)
```

`optix_dump/` holds the tool that extracts OptiX's own traversal code (`traversal_mttu`) at pipeline
creation and `FINDINGS.md`: how OptiX builds the TTU control words from the ray flags, and the
(so far negative) terminate-on-first-hit experiments.

## Known gaps

- The BLAS header is still borrowed from a driver GAS of the same scene for the OptiX paths (most of it
  is driver bookkeeping we have not decoded). The RT core itself does not read it: the raw TTU path
  renders correctly with the header zeroed or filled with junk.
- Terminate-on-first-hit: OptiX sets bit 7 of control word 2; setting it in our TTU query has had no
  visible effect yet (`optix_dump/FINDINGS.md`).
- Triangle flag bits (non-opaque, no-cull) are always 0 (opaque); their meaning is not decoded.
- `constructTLAS` (one instance, identity transform) has not run on hardware yet.

## Running on the RT core

The project runs custom BVHs on the hardware through OptiX: `run_with_optix/rt_trace` hands our encoded
BLAS to `optixTrace` through a traversable handle, and OptiX's own traversal code issues the TTU
instructions. This is the supported path. The OptiX code stays as-is, and the BVH builder,
encoder and format structs do not depend on it.

`qploc/bench` traces through the EOSS-patched kernel in `qploc/ttu_trace.cubin` instead, with no
OptiX pipeline in the way; OptiX is used there only to build the reference BVHs.
The bench loads its twin `ttu_trace_status.cubin`, which returns result slot 0x380 instead of u, v:
non-zero means the RT core stopped early (seen when another program uses the GPU), and those rays
are traced again before hits are compared. `BENCH_NORETRY=1` turns that off.
