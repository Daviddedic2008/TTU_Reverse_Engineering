# What this branch keeps

| File | What it is | Compared with the full repository |
|---|---|---|
| `run.py` | runs the benchmark, prints the table | `qploc/sweep_logs/suite.py`: same runs, order, seeds and ray counts |
| `bench.cu` | one run: builds, then rays | `qploc/bench/bench.cu`, only its `--qploc --suite` path |
| `builder/qploc.*` | builder, host side | `qploc/qploc_builder.*`, only indexed input |
| `builder/setup.cuh` | bounds, Morton codes | indexed input only |
| `builder/binary_tree.cuh` | binary tree | indexed input only |
| `builder/fploc.cuh` | FPLOC's leaves (`--fploc`) | indexed input only |
| `builder/collapse.cuh` | 12-wide nodes, triangle blocks | indexed input only |
| `builder/common.cuh` | constants, counters | unused ones removed |
| `builder/blas.hpp` | the RT core's memory format | `rt_format/blas.hpp` without the CPU packer |
| `sah.py` | SAH of both trees | the SAH part of `qploc/prof/treeprof.cpp`, in Python |
| `scenes.py` | downloads and converts the scenes | new; same conversion as before |
| `build.sh` | compiles on Linux | new |
| `views/` | the 32 cameras of each scene | unchanged |
| `eoss-cut/` | the part of EOSS we need | see `eoss-cut/README.md` |

## What the builder does beyond the first version here

The main branch has the same builder. In `collapse.cuh` and `common.cuh`:

- **Leaves stay whole.** A block that would end in the middle of a leaf ends before that leaf. Only leaves too big for one block are split.
- **Leaves hold up to 10 triangles**, not 8.

In `qploc.cu` and `binary_tree.cuh`:

- **Merge sort for small scenes**, from 4,865 to 80,000 triangles. Same order, so the same tree. The 5 scenes are all larger.
- **Less memory.** The binary tree stores merges only (a triangle's box comes from its vertices), arrays that are never needed together share memory, and the
  output buffer is 54 bytes per triangle, as OptiX fast build reserves. The sorted codes and cluster lists lie where the finished tree goes, and the merges keep
  their triangle counts in spare bits of the child IDs. Same trees. Power Plant: about 1.13 GB in total instead of 2.74.

In `fploc.cuh`:

- **FPLOC**, a second builder (`run.py --fploc`). Neighbouring ranges of sorted triangles join while they still fit one triangle block, and the tree is built over
  these leaves. A join that would make rays test much more (a wall and a screw in one leaf) is refused: `badJoin` in `common.cuh`. On the RTX 4050 Laptop (dragon, bistro, powerplant): builds 17 to 19% faster than QPLOC, rays 1.7 to 6.5% slower. It needs more memory.

On the RTX 4050 Laptop (these 5 scenes, 3 rounds each): the leaf changes make rays 4.3% faster on average, builds 0.8% slower and trees 1.9% bigger; the memory changes
make builds 4.4% faster. Against OptiX fast build, the lead in ray time went from 3.4% to 7.6%.

## Is it the same benchmark?

These checks were made before those changes, with the same builder on both sides.

- **Kernels**: the PTX of the bounds and binary tree kernels is identical, and the Morton one differs only in a label. The collapse kernel has the same instructions plus 3
  constants, in a fallback for vertex IDs above 2^26 that no scene here reaches. The counter reset clears 3 unused counters fewer.
- **Results**: old and new benchmark on the RTX 4050 Laptop, dragon and bistro (2 seeds each) and powerplant (1 seed): same trees, same SAH, no wrong hits, build times within
  1%, trace times within 0.8%. Camera, ambient occlusion, shadow 1 and bounce 1 batches have the same rays and hits. The later kinds vary slightly from run to run, in the old
  benchmark too, because the GPU appends rays in no fixed order. Hairball and San Miguel were not compared this way.
- **Linux**: compiled and run on an RTX 6000 Ada with driver 580 (before that change).
- **Scenes**: 5 instead of 10. The full suite's averages over 10 scenes are therefore not comparable with the average printed here; single scenes are.
- **Warm-up**: the clock warm-up launches 4 blocks per SM (at least 64) instead of always 64, so that a big card is busy too. It is not timed.

## Left out

- Other builders: plain H-PLOC, APLOC, the CPU builder, refit, and experiments. Flat triangle input.
- Other benchmark modes: flythroughs, path tracer, OptiX fast trace, OptiX pipelines, fan rays. Stage timers.
- The other 5 scenes, reports, papers, demos, profiling scripts, OptiX dumps and most of EOSS.

All of it is on the other branches. This branch has no shared history with them, so that cloning it stays small.
