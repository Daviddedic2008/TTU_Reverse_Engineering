"""SAH cost of BVHs in the SM89 RT-core format (complets + mode-1 leaf blocks), side by side.

    python bvh_sah.py A.bin B.bin [more.bin ...] [--node-cost 1.0] [--tri-cost 0.3]

Each file is either a driver GAS dump (gas_dump.exe: header, root complet offset at +0x20) or our
encoder's output (dump_blas.exe: root complet at offset 0). Detected from the first byte (0x60 =
complet type, so offset 0 is already the root).

Cost model (same as test_bvh and the optimal collapse), relative to the root's surface area:
    every complet:     area(complet box)   * node cost
    every leaf child:  area(leaf child box) * tri cost * triangles in that leaf
Boxes are the 8-bit quantized child boxes decoded exactly as the hardware reads them
(step = 2^(e - 135); lo = origin + q_lo * step; hi = origin + (q_hi + 1) * step), so rounding
to the grid is included. A complet's box is its parent's child record; the root's is the union
of its own children. Triangle counts come from walking the leaf stream: each leaf child runs
from where the previous one ended to (blocks advanced, end triangle) in its byte 7.
"""
import argparse
import struct


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def i32(b, o):
    return struct.unpack_from("<i", b, o)[0]


def area(box):
    (x0, y0, z0), (x1, y1, z1) = box
    dx, dy, dz = max(0.0, x1 - x0), max(0.0, y1 - y0), max(0.0, z1 - z0)
    return 2.0 * (dx * dy + dy * dz + dz * dx)


def union(a, b):
    return (tuple(min(p, q) for p, q in zip(a[0], b[0])), tuple(max(p, q) for p, q in zip(a[1], b[1])))


def analyze(path, node_cost, tri_cost):
    b = open(path, "rb").read()
    root = 0 if b[0] == 0x60 else u32(b, 0x20)
    kind = "ours (no header)" if root == 0 else "driver dump"

    def block_tris(at):
        return ((u32(b, at + 0x7C) >> 20) & 0xF) + 1

    def leaf_window(at):
        lo = u32(b, at + 0x10)
        hi = u32(b, at + 0x14) & 0x1FFFF          # offset bits 32..48 (49-bit signed offset)
        off = lo | (hi << 32)
        if off & (1 << 48):
            off -= 1 << 49
        return at + off

    stats = dict(complets=0, leaves=0, tris=0, node=0.0, tri=0.0, blocks=set(), maxdepth=0)
    stack = [(root, None, 0)]                    # (complet offset, its box or None for root, depth)
    root_area = None
    while stack:
        at, box, depth = stack.pop()
        ex, ey, ez = b[at + 1], b[at + 2], b[at + 3]
        org = struct.unpack_from("<3f", b, at + 4)
        step = [2.0 ** (e - 135) if e else 0.0 for e in (ex, ey, ez)]
        kids = []
        for s in range(12):
            r = b[at + 0x20 + 8 * s: at + 0x28 + 8 * s]
            lo, hi = (r[0], r[2], r[4]), (r[1], r[3], r[5])
            if any(l > h for l, h in zip(lo, hi)):
                continue                         # empty slot
            cb = (tuple(org[a] + lo[a] * step[a] for a in range(3)),
                  tuple(org[a] + (hi[a] + 1) * step[a] for a in range(3)))
            kids.append((s, cb, r[7]))
        if box is None:                          # root: union of its children
            box = kids[0][1]
            for _, cb, _ in kids[1:]:
                box = union(box, cb)
            root_area = area(box)
        stats["complets"] += 1
        stats["maxdepth"] = max(stats["maxdepth"], depth)
        stats["node"] += area(box) * node_cost

        group = at + i32(b, at + 0x1C) * 128
        cur_block, cur_tri = None, None
        internal = 0
        for s, cb, meta7 in kids:
            if meta7 == 0:                       # internal child: next complet of the child group
                stack.append((group + internal * 128, cb, depth + 1))
                internal += 1
                continue
            if cur_block is None:
                cur_block, cur_tri = leaf_window(at), (u32(b, at + 0x14) >> 24) & 0xF
            adv, end = meta7 & 7, (meta7 >> 3) & 0xF
            if adv == 0:
                n = end - cur_tri
                stats["blocks"].add(cur_block)
            else:
                n = block_tris(cur_block) - cur_tri
                stats["blocks"].add(cur_block)
                for k in range(1, adv):
                    n += block_tris(cur_block + 128 * k)
                    stats["blocks"].add(cur_block + 128 * k)
                n += end
                if end:
                    stats["blocks"].add(cur_block + 128 * adv)
            cur_block, cur_tri = cur_block + 128 * adv, end
            stats["leaves"] += 1
            stats["tris"] += n
            stats["tri"] += area(cb) * tri_cost * n

    stats["node"] /= root_area
    stats["tri"] /= root_area
    stats["blocks"] = len(stats["blocks"])
    return path, kind, len(b), stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--node-cost", type=float, default=1.0)
    ap.add_argument("--tri-cost", type=float, default=0.3)
    a = ap.parse_args()
    rows = [analyze(f, a.node_cost, a.tri_cost) for f in a.files]
    base = rows[0][3]["node"] + rows[0][3]["tri"]
    print(f"cost model: {a.node_cost} per complet, {a.tri_cost} per triangle (relative to root area)\n")
    print(f"{'file':34s} {'kind':17s} {'SAH':>8s} {'nodes':>8s} {'tris':>8s} {'vs 1st':>8s} "
          f"{'complets':>9s} {'leaves':>8s} {'tri/leaf':>8s} {'blocks':>8s} {'depth':>5s} {'MB':>7s} {'triangles':>9s}")
    for path, kind, size, s in rows:
        tot = s["node"] + s["tri"]
        print(f"{path.replace(chr(92), '/').split('/')[-1]:34s} {kind:17s} {tot:8.3f} {s['node']:8.3f} {s['tri']:8.3f} "
              f"{(tot / base - 1) * 100:+7.1f}% {s['complets']:9d} {s['leaves']:8d} {s['tris'] / max(1, s['leaves']):8.2f} "
              f"{s['blocks']:8d} {s['maxdepth']:5d} {size / 2**20:7.2f} {s['tris']:9d}")


if __name__ == "__main__":
    main()
