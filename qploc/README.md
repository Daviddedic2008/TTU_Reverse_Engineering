# QPLOC

The GPU BVH builder, its benchmark and its tests. It writes the RT core's own memory format, and no data goes back to the CPU.

## Files

```
qploc_builder.hpp / .cu   GPU build straight into the RT-core format (class QplocBuilder): host side
kernels/                  the core pipeline: common, setup, binary_tree, collapse (.cuh); fploc: variant; refit
bench/bench.cu            QPLOC vs OptiX fast build: build + trace times
refit/                    refit_test (correctness), refit_anim (animated mesh against OptiX refits)
prof/treeprof.cpp         decodes both builders' trees: SAH, shape, work per ray
views/                    camera files for bench --views (final/: the 32 fixed cameras per scene)
scenes/                   camera flight paths, and the big scenes (not in git)
compiled/                 compiled trace kernels and OptiX programs that bench and the demos load
```

## Build and run the benchmark

Windows, CUDA 12.5, OptiX SDK 9.1, RTX 40 series:

```
set SDK="C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0"
nvcc -O3 -std=c++17 -arch=sm_89 -I%SDK%\include -I%SDK%\SDK -I%SDK%\SDK\optixPathTracer bench\bench.cu qploc_builder.cu -o bench.exe -lcuda -ladvapi32
bench.exe scene.bin compiled\ttu_trace.cubin [rays] [--qploc | --fploc] [--flat] [--fasttrace] [--views views\powerplant_sweep.txt]
```

Method: every timed series starts after ~150 ms of GPU spinning (this laptop GPU drops clocks
when idle); each timed call follows a 256 MB L2 flush and is submitted at once. Builds: median of
10; traces: median of 20, interleaved, all through the same patched kernel. "differ" counts rays
whose hit or t differs from OptiX fast build's tree. Ray sets: ortho (parallel grid along the
longest axis), camera (pinhole, 70 deg FOV), or a `--views` file.

The benchmark traces through the EOSS-patched kernel in `compiled/ttu_trace.cubin`, with no
OptiX pipeline in the way; OptiX is used there only to build the reference BVHs.
The bench loads its twin `ttu_trace_status.cubin`, which returns result slot 0x380 instead of u, v:
non-zero means the RT core stopped early (seen when another program uses the GPU), and those rays
are traced again before hits are compared. `BENCH_NORETRY=1` turns that off.

## How the builder works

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
Blocks that no longer fit are repacked. Once settled it is 2 to 4% faster than OptiX fast build's refit; the first
moving frame is 17 to 36% slower. RTX 4050 Laptop, average of 4 movements (bend, rotate, twist, translate):

| Scene | Refit | OptiX refit | First refit | OptiX first refit |
|---|---|---|---|---|
| Dragon | 0.54 ms | 0.55 ms | 0.63 ms | 0.54 ms |
| Bistro | 1.70 ms | 1.74 ms | 2.14 ms | 1.73 ms |
| Power Plant | 5.78 ms | 6.00 ms | 8.15 ms | 6.00 ms |

Rebuild when triangles move apart from their neighbours: refitted trees then trace many times slower, and a few rays per
million may never finish (`refit_test`'s "explode 1%" case fails now and then for this reason).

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

**Memory.** QPLOC's working memory is about 35 bytes per triangle (FPLOC: 96). The output buffer comes on top:
`outputBytesPerTri` (the default is the worst case, 256). The trees use 20 to 27.

| `outputBytesPerTri` | QPLOC in total | Use it for |
|---|---|---|
| 30 | 64 bytes per triangle (OptiX fast build: 62) | builds only: all 10 test scenes fit |
| 54 | 89 bytes per triangle | trees that are refitted (repacked blocks need spare room); what the benchmark uses, as OptiX reserves |

The sorted codes, cluster lists and parents lie where the finished tree goes, and the binary tree behind it in the same allocation.
The binary tree's merges keep their triangle counts in spare bits of the child IDs. If the output does not fit, `overflowed()` is set.

FPLOC (`QplocOptions::fploc()`, `--fploc`): cuts the leaves from the Morton order first, then builds the tree over them
(`kernels/fploc.cuh`). Neighbouring ranges of sorted triangles join while they still fit one triangle block; a range keeps one vertex and the
bits in which the others differ, so checking a join is a few bit operations. A join that would make rays test much more (a wall and a screw in
one leaf: `badJoin`, limit `kJoinLimit` = 0.1% of the scene's area) is refused, there and in the tree: rays -6.0% on Bistro, -4.5% on San Miguel,
about level elsewhere, builds +2 to +4%. The binary tree then has about 4 times fewer leaves.
Same input, refit and output size as QPLOC, faster builds, slower rays: for trees rebuilt every frame. RTX 4050 Laptop, 3 rounds:

| Scene | Build vs QPLOC | Rays vs QPLOC | Build vs fast build | Rays vs fast build |
|---|---|---|---|---|
| Dragon | -19% | +1.7% | -51% | -5.1% |
| Bistro | -17% | +6.5% | -58% | -1.5% |
| Power Plant | -19% | +5.3% | -64% | -3.1% |

Passes that measured no worthwhile gain were removed; they are in git history: spatial splits, pre-split, subdivision,
reinsertion, size bits, extended Morton, SAH leaves, fill slots at `8c7d91d`; absorb, groups, k-ary merges, dynamic radius,
re-sorting, and the exploration scripts behind the fast build model at `c6555ae`; the first FPLOC (blocks packed greedily) and
APLOC (merges of up to 12 clusters) at `fbbdea5`.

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
