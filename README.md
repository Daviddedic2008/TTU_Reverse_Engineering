# TTUPROFILER: custom BVHs for the NVIDIA RT core

<img width="700" height="693" alt="image" src="https://github.com/user-attachments/assets/8075dcfc-3507-4680-8bfd-df7d2518b83a" />

**QPLOC** is our GPU BVH builder. It writes the RT core's own memory format, and the RT core traces the result directly.
Against OptiX fast build on an RTX 4050 Laptop, over 5 scenes: builds 38 to 55% faster, rays 7 to 9% faster, trees 51 to 62% smaller.

| Folder | What it is |
|---|---|
| `qploc/` | the QPLOC builder, its benchmark and live demos |
| `bvh/` | format structs and the older CPU builder |
| `ttu_run/`, `ttu_direct/` | running our BVHs on the RT core, with and without OptiX |
| `Binary_Injector/`, `EOSS_Base/` | putting raw RT core instructions into a CUDA kernel |
| `optix_dump/` | notes on OptiX's own traversal code |
| `reports/` | PDFs and the scripts behind them |

Build and run the benchmark (Windows, CUDA 12.5, OptiX SDK 9.1, RTX 40 series):

```
set SDK="C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0"
cd qploc
nvcc -O3 -std=c++17 -arch=sm_89 -I%SDK%\include -I%SDK%\SDK -I%SDK%\SDK\optixPathTracer bench\bench.cu qploc_builder.cu -o bench.exe -lcuda -ladvapi32
bench.exe scene.bin ttu_trace.cubin --qploc
```

For only QPLOC and its benchmark, also on Linux, use the `slim` branch. Everything else is in [DETAILS.md](DETAILS.md).
