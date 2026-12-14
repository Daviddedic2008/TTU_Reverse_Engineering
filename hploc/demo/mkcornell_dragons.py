# Cornell box (walls + SDK light panel) with three mirror Stanford dragons: the scene of reports/pathtracer_bench
# (bench.exe --pathtrace). usage: python mkcornell_dragons.py <optixPathTracer.cpp> <out.bin> [dragon.ply | dragon.raw]
# Without a mesh argument the Stanford dragon is downloaded once (see meshes.py). writes <out>, <out>.mat, <out>.views
import sys, re, os, numpy as np
from meshes import fetch_dragon, load_mesh
cpp, out = sys.argv[1:3]
dragon = sys.argv[3] if len(sys.argv) > 3 else fetch_dragon(os.path.dirname(os.path.abspath(out)))
src = open(cpp).read(); body = src[src.index('g_vertices'):src.index('g_mat_indices')]
V = np.array([float(x) for x in re.findall(r'([-\d.]+)f', body)], np.float32).reshape(-1, 4)[:, :3].reshape(-1, 9)
mat = np.array([0] * 6 + [1, 1, 2, 2] + [0] * 20 + [3, 3], np.uint8)
keep = list(range(10)) + [30, 31]; V = V[keep]; mat = mat[keep]  # walls + light; the SDK's blocks are replaced by dragons
d = load_mesh(dragon).reshape(-1, 3); lo, hi = d.min(0), d.max(0)
s = 340 / (hi - lo).max(); d = (d - lo) * s; d[:, 0] -= (hi[0] - lo[0]) * s / 2; d[:, 2] -= (hi[2] - lo[2]) * s / 2
parts = [V]; mats = [mat]
for x, z, ang in ((150, 380, 30), (290, 190, -25), (410, 400, 200)):
    a = np.radians(ang); R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], np.float32)
    p = d @ R.T + np.array([x, 0, z], np.float32); parts.append(p.reshape(-1, 9)); mats.append(np.full(len(p) // 3, 4, np.uint8))
A = np.concatenate(parts).astype(np.float32); A.tofile(out); np.concatenate(mats).tofile(out + '.mat')
open(out + '.views', 'w').write('f000 278 273 -900 0 0 1 0 1 0 35\n')
print(len(A), 'triangles')
