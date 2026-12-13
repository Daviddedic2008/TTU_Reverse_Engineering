# flypath.py <scene.bin> <out views.txt> [frames=300] [voxels along longest side=110]   env FLY_TOP=0.5 FLY_NOFLOOR=1: a looping camera flight through open space
# inside a scene (y up), as a bench --views file. Voxelizes the scene's dense core, keeps open
# cells that are clear of geometry but still among it, joins far-apart waypoints by shortest paths
# through open space, smooths the loop (keeping clearance), and flies it at constant speed with
# the view swinging left/right and up/down around the direction of travel.
import sys, math, collections, numpy as np

src, out = sys.argv[1], sys.argv[2]
frames = int(sys.argv[3]) if len(sys.argv) > 3 else 300
t = np.fromfile(src, dtype=np.float32).reshape(-1, 3, 3)
v = t.reshape(-1, 3)
lo = np.percentile(v, 2, axis=0); hi = np.percentile(v, 98, axis=0)  # the dense core
pad = (hi - lo) * 0.1; lo -= pad; hi += pad; lo[1] = max(lo[1], v[:, 1].min())
res = int(sys.argv[4]) if len(sys.argv) > 4 else 110  # voxels along the longest side
cell = float((hi - lo).max() / res)
dims = np.ceil((hi - lo) / cell).astype(int) + 1
print("core", lo.round(0), hi.round(0), "cell", round(cell), "grid", dims)

# occupancy: barycentric samples, denser on bigger triangles (spacing <= cell / 2); cached
import os
cache = src + f".fly_occ{res}.npy"
occ = np.load(cache) if os.path.exists(cache) else None
if occ is None or occ.shape != tuple(dims):
    occ = np.zeros(dims, bool)
    edge = np.max(np.linalg.norm(t - np.roll(t, 1, axis=1), axis=2), axis=1)
    k = np.clip(np.ceil(edge / (cell / 2)).astype(int), 1, 48)
    for kk in np.unique(k):
        tri = t[k == kk]
        w = np.array([[a, b, kk - a - b] for a in range(kk + 1) for b in range(kk + 1 - a)], np.float32) / kk
        for i in range(0, len(tri), max(1, 4_000_000 // len(w))):
            p = np.einsum("kj,njc->nkc", w, tri[i:i + 4_000_000 // len(w)]).reshape(-1, 3)
            ix = np.floor((p - lo) / cell).astype(int)
            ok = np.all((ix >= 0) & (ix < dims), axis=1)
            occ[tuple(ix[ok].T)] = True
    np.save(cache, occ)

# clearance in cells (Chebyshev distance to the nearest occupied cell, capped)
CAP = 10
clear = np.full(dims, CAP, np.int16); clear[occ] = 0
cur = occ.copy()
for d in range(1, CAP):
    g = cur.copy()
    for ax in range(3):
        g |= np.roll(cur, 1, ax) | np.roll(cur, -1, ax)
    clear[g & ~cur] = d; cur = g
clear[:, 0, :] = 0  # never fly at the very bottom layer

# open space that is still "inside": clear of geometry, but not far out in the void
ok = (clear >= 3) & (clear < CAP)
if not os.environ.get("FLY_NOFLOOR"):  # something solid below: never under the floor
    ok &= np.roll(np.maximum.accumulate(occ, axis=1), 1, axis=1)
ok[:, int(dims[1] * float(os.environ.get("FLY_TOP", 0.5))):, :] = False  # stay low (FLY_TOP = height fraction): up high is mostly sky
# largest 6-connected component
lab = np.full(dims, -1, np.int32); best, comp = [], 0
for s in zip(*np.nonzero(ok)):
    if lab[s] >= 0: continue
    q, members = collections.deque([s]), []
    lab[s] = comp
    while q:
        c = q.popleft(); members.append(c)
        for d in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
            n = (c[0]+d[0], c[1]+d[1], c[2]+d[2])
            if all(0 <= n[i] < dims[i] for i in range(3)) and ok[n] and lab[n] < 0:
                lab[n] = comp; q.append(n)
    if len(members) > len(best): best = members
    comp += 1
B = np.array(best); inB = np.zeros(dims, bool); inB[tuple(B.T)] = True
print("open region", len(B), "cells")

# waypoints: farthest-point sampling (by position), preferring roomy cells
cl = clear[tuple(B.T)]
roomy = B[cl >= max(4, np.percentile(cl, 60))]
W = [roomy[np.argmax(roomy[:, 1] * 0 + clear[tuple(roomy.T)])]]
for _ in range(9):
    d = np.min(np.linalg.norm(roomy[:, None, :] - np.array(W)[None], axis=2), axis=1)
    W.append(roomy[np.argmax(d)])
W = np.array(W)
# order: greedy nearest-neighbour tour
order, left = [0], set(range(1, len(W)))
while left:
    j = min(left, key=lambda i: np.linalg.norm(W[i] - W[order[-1]])); order.append(j); left.remove(j)
W = W[order]

def bfs(a, b):  # shortest 26-connected path through the open region, favouring roomy cells
    import heapq
    a, b = tuple(a), tuple(b); dist = {a: 0.0}; prev = {}; h = [(0.0, a)]
    nb = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]
    while h:
        dc, c = heapq.heappop(h)
        if c == b: break
        if dc > dist[c]: continue
        for d in nb:
            n = (c[0]+d[0], c[1]+d[1], c[2]+d[2])
            if not all(0 <= n[i] < dims[i] for i in range(3)) or not inB[n]: continue
            nd = dc + math.sqrt(d[0]**2 + d[1]**2 + d[2]**2) * (1 + 2.0 / clear[n])
            if nd < dist.get(n, 1e30): dist[n] = nd; prev[n] = c; heapq.heappush(h, (nd, n))
    p = [b]
    while p[-1] != a: p.append(prev[p[-1]])
    return p[::-1]
path = []
for i in range(len(W)):
    seg = bfs(W[i], W[(i + 1) % len(W)])
    path += seg[:-1]
P = np.array(path, float)

# smooth (circular moving average), backing off wherever the result loses clearance
def smooth(P, r):
    k = np.ones(2 * r + 1) / (2 * r + 1)
    return np.stack([np.convolve(np.r_[P[-r:, a], P[:, a], P[:r, a]], k, "valid") for a in range(3)], 1)
for r in (12, 8, 5, 3, 1):
    S = smooth(P, r)
    c = clear[tuple(np.clip(np.round(S).astype(int), 0, dims - 1).T)]
    if c.min() >= 2: break
print("smoothing radius", r, "min clearance", int(c.min()), "cells")
X = lo + (S + 0.5) * cell

# resample at constant speed
seg = np.linalg.norm(np.diff(np.r_[X, X[:1]], axis=0), axis=1); s = np.r_[0, np.cumsum(seg)]
u = np.linspace(0, s[-1], frames, endpoint=False)
Xr = np.stack([np.interp(u, s, np.r_[X[:, a], X[0, a]]) for a in range(3)], 1)
ahead = np.roll(Xr, -4, axis=0) - Xr
lines = ["# flythrough: name eye forward up fovY(deg); looping path through open space, %d frames, length %.0f" % (frames, s[-1])]
for i, (e, f) in enumerate(zip(Xr, ahead)):
    f = f / np.linalg.norm(f)
    yaw = math.radians(40) * math.sin(2 * math.pi * 3 * i / frames)  # swing left / right
    pitch = math.radians(15) * math.sin(2 * math.pi * 2 * i / frames + 1.0)  # and up / down
    h = math.atan2(f[2], f[0]) + yaw; el = math.asin(max(-0.95, min(0.95, f[1]))) * 0.3 + pitch - math.radians(12)  # look slightly down
    d = (math.cos(el) * math.cos(h), math.sin(el), math.cos(el) * math.sin(h))
    lines.append(f"f{i:03d} {e[0]:.7g} {e[1]:.7g} {e[2]:.7g} {d[0]:.5f} {d[1]:.5f} {d[2]:.5f} 0 1 0 70")
open(out, "w").write("\n".join(lines) + "\n")
print("wrote", out, frames, "frames; path length", round(s[-1]))
