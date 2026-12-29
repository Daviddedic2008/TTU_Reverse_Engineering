# sah.py tree.bin: SAH terms of a tree in the RT-core format (OptiX's or ours, dumped by bench with BENCH_DUMP). Areas are relative to the root's.
import math, struct

def sah(path):
    B = open(path, "rb").read(); at = struct.unpack_from; root = 0 if B[0] == 0x60 else at("<I", B, 0x20)[0] // 128
    R = nodes = leaves = blocks = tris = 0.0; nLeaf = 0; seen = set(); queue = [(root, 0.0)]
    area = lambda d: d[0] * d[1] + d[1] * d[2] + d[2] * d[0]
    for c, A in queue:  # grows while we walk it
        p = c * 128; step = [math.ldexp(1, e - 135) if e else 0.0 for e in B[p + 1:p + 4]]; window, = at("<i", B, p + 16); group, = at("<i", B, p + 28)
        block, pos, rank, lo, hi = c + window // 128, B[p + 23] & 15, 0, [math.inf] * 3, [-math.inf] * 3
        for k in range(p + 32, p + 128, 8):
            q = B[k:k + 8]
            if q[0] > q[1] + 1 or q[2] > q[3] + 1 or q[4] > q[5] + 1: continue  # empty slot
            a = area([(q[2 * x + 1] + 1 - q[2 * x]) * step[x] for x in range(3)]); covered, end = q[7] & 7, q[7] >> 3 & 15
            if c == root:
                for x in range(3): lo[x] = min(lo[x], q[2 * x] * step[x]); hi[x] = max(hi[x], (q[2 * x + 1] + 1) * step[x])
            if not covered and not end: queue.append((c + group + rank, a)); rank += 1; continue
            last, n, first, final = block + covered, 0, -1, -1  # a leaf: from where the previous one ended to its end marker
            while block != last or pos != end:
                if block > last: break
                size = (at("<I", B, block * 128 + 124)[0] >> 20 & 15) + 1; seen.add(block)
                if pos >= size: block += 1; pos = 0; continue
                take = (end if block == last and end < size else size) - pos
                if take <= 0: break
                first = block if first < 0 else first; final = block; n += take; pos += take
            leaves += a; nLeaf += 1; tris += a * n; blocks += a * (final - first + 1)
        if c == root: R = A = area([h - l for h, l in zip(hi, lo)])
        nodes += A
    return dict(nodes=nodes / R, leaves=leaves / R, blocks=blocks / R, tris=tris / R, nNode=len(queue), nLeaf=nLeaf, nBlock=len(seen))

if __name__ == "__main__":
    import sys
    for f in sys.argv[1:]: print(f, sah(f))
