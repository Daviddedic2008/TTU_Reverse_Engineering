# QPLOC benchmark

QPLOC is our GPU BVH builder. This branch builds BVHs with QPLOC and with OptiX fast build, then traces the same rays through both on the RT core.

Needs an Ada GPU (RTX 40 series, RTX 6000 Ada, L40), driver 570 or newer, CUDA 12.x and Python 3.8+.

```
git clone -b slim --single-branch https://github.com/Daviddedic2008/TTU_Reverse_Engineering.git qploc
cd qploc
python3 scenes.py       # download the 5 scenes (about 790 MB)
bash build.sh           # compile
python3 run.py 1 dragon # quick check: about a minute, "wrong hits 0"
python3 run.py          # full benchmark, saved in results/
```

[DETAILS.md](DETAILS.md): Windows, options, scenes, what is measured. [KEPT.md](KEPT.md): what this branch keeps from the full repository.
