# Details

Everything that does not fit in the [README](README.md).

## Needs

- An Ada GPU (SM 8.9: RTX 40 series, RTX 6000 Ada, L40). The tree format and the trace kernel are for this generation only.
- A driver that supports OptiX 9.0 (Linux: 570 or newer), CUDA 12.x with `nvcc`, a C++17 compiler, Python 3.8+ (no packages), `git`.
- About 1.6 GB of disk and 6 GB of GPU memory. Downloads: about 790 MB.

## Run options

The repository is private: `git clone` asks for a GitHub user name and a personal access token (not the password).

`run.py [rounds=6] [scenes=all] [rays=1048576] [--fploc]`. It prints progress with an ETA, then a table; everything is saved in `results/`.
It uses GPU 0. For the second card: `CUDA_VISIBLE_DEVICES=1 python3 run.py`.
To keep it running after logging out: `nohup python3 run.py > run.out 2>&1 &`, then `tail -f run.out`.

A batch of 1M rays is very short on a big card. `python3 run.py 6 all 8388608` uses 8M-ray batches (needs about 1.5 GB more GPU memory). Results
with different ray counts should not be compared with each other.

`--fploc` runs FPLOC in place of QPLOC: our second builder, which cuts the leaves from the Morton order first. It builds faster and its rays are slower.
Example: `python3 run.py 1 dragon --fploc`.

## Run (Windows)

Same as in the README, but compile with:

```
git clone --depth 1 -b v9.0.0 https://github.com/NVIDIA/optix-dev.git
nvcc -O3 -std=c++17 -arch=sm_89 -Ioptix-dev/include bench.cu builder/qploc.cu -o bench.exe -lcuda -ladvapi32
```

## Scenes

| Scene | Triangles | Source |
|---|---|---|
| dragon | 0.87M | Stanford 3D Scanning Repository |
| hairball | 2.88M | McGuire Computer Graphics Archive |
| bistro (exterior) | 2.84M | McGuire archive |
| sanmiguel | 9.98M | McGuire archive |
| powerplant | 12.8M | McGuire archive |

`scenes.py` checks each converted file against the SHA-256 of the file our own numbers were measured with. One scene only: `python3 scenes.py dragon`.

## What is measured

- **Build**: median of 10 builds after a warm-up, L2 flushed before each. Both builders get the same vertices and indices.
  "OptiX ms" is the plain fast build. "+compact" compares QPLOC with fast build + size readback + compaction.
- **Rays**: 32 fixed cameras per scene. Each has 7 kinds of rays (camera, ambient occlusion, 2 shadow, 3 bounce), one batch of each. New rays every round.
- **Order**: which builder goes first, which tree is traced first and the scene order are all swapped regularly.
- **Wrong hits**: rays whose hit differs from OptiX's tree. Must be 0. Rays the RT core stopped early are traced again before comparing.
- **SAH**: cost terms of both trees, relative to fast build.
