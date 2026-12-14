# Cornell box with the SDK's overhead light panel and a purple glass Stanford dragon (spun by cornell_live).
# usage: python mkcornell_dragon.py <optixPathTracer.cpp> <out.bin> [dragon.ply | dragon.raw (text, 9 floats per line)]
# Without a mesh argument the Stanford dragon (dragon_vrip.ply, 871K triangles) is downloaded from the
# Stanford 3D Scanning Repository into scenes/downloads/dragon/ (once).
# writes <out>, <out>.mat, <out>.parts and <out>.anim (light quad + spin, read by cornell_live)
import sys, re, os, numpy as np
from meshes import fetch_dragon, load_mesh
cpp, out = sys.argv[1:3]
dragon = sys.argv[3] if len(sys.argv) > 3 else fetch_dragon(os.path.dirname(os.path.abspath(out)))
src = open(cpp).read(); body = src[src.index('g_vertices'):src.index('g_mat_indices')]
V = np.array([float(x) for x in re.findall(r'([-\d.]+)f', body)], np.float32).reshape(-1, 4)[:, :3].reshape(-1, 9)
walls = V[list(range(10)) + [30, 31]]; wmat = np.array([0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3], np.uint8)  # floor, ceiling, back, green, red, light panel
d = load_mesh(dragon)
lo, hi = d.reshape(-1, 3).min(0), d.reshape(-1, 3).max(0)
s = 380 / (hi - lo).max(); d = (d - lo) * s
d[..., 0] += 278 - (hi[0] - lo[0]) * s / 2; d[..., 2] += 280 - (hi[2] - lo[2]) * s / 2; d[..., 1] += 1
vol = np.einsum('ij,ij->i', d[:, 0], np.cross(d[:, 1], d[:, 2])).sum()  # signed volume: < 0 -> faces point inward
if vol < 0: d = d[:, ::-1]
A = np.concatenate([walls, d.reshape(-1, 9)]).astype(np.float32); A.tofile(out)
np.concatenate([wmat, np.full(len(d), 7, np.uint8)]).tofile(out + '.mat')
np.array([len(walls), len(d)], np.uint32).tofile(out + '.parts')
c = d.reshape(-1, 3).mean(0)
open(out + '.anim', 'w').write(f"light 343 548.5 227  0 0 105  -130 0 0  28\nspin 0 {c[0]:.2f} {c[2]:.2f} 0.5\n")
print(len(A), 'triangles, flipped' if vol < 0 else 'triangles')
