"""Where the bytes of a BVH go: ours vs the driver's GAS, same SM89 format.

    python size_audit.py <triangles in the scene> A.bin [B.bin ...]

Files are bench dumps (BENCH_DUMP=prefix): OptiX GAS (header, root complet offset at +0x20) or our
tree (root complet at offset 0). Each tree is walked from the root (run_with_optix/bvh_sah.py): complets and
leaf blocks reached, triangles walked. The rest of the file is header (before the root) and bytes the
walk never reaches (other data OptiX keeps, padding, or holes in our buffer).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bvh_sah import analyze  # noqa: E402


def main():
    n = int(sys.argv[1])
    print(f"{'tree':28s} {'MB':>7s} {'B/tri':>6s} | {'header':>8s} {'complets':>9s} {'blocks':>9s} {'unreached':>10s} | "
          f"{'#complets':>9s} {'#blocks':>8s} {'tri/blk':>7s} {'tris walked':>11s} {'vs scene':>8s}")
    for path in sys.argv[2:]:
        _, kind, size, s = analyze(path, 1.0, 0.3)
        b = open(path, "rb").read()
        hdr = 0 if b[0] == 0x60 else int.from_bytes(b[0x20:0x24], "little")
        cpl, blk = 128 * s["complets"], 128 * s["blocks"]
        other = size - hdr - cpl - blk
        mb = lambda x: f"{x / 2**20:7.2f}M"
        print(f"{os.path.basename(path):28s} {size / 2**20:7.2f} {size / n:6.1f} | {mb(hdr):>8s} {mb(cpl):>9s} {mb(blk):>9s} "
              f"{mb(other):>9s}{'':1s} | {s['complets']:9d} {s['blocks']:8d} {s['tris'] / max(1, s['blocks']):7.2f} "
              f"{s['tris']:11d} {100 * (s['tris'] / n - 1):+7.1f}%")


if __name__ == "__main__":
    main()
