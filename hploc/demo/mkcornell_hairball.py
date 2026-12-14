# Cornell box with the SDK's overhead light panel and a procedural white "hairball": a dense tangle of thin
# tube strands (like the Hairball benchmark: almost every ray crosses many overlapping boxes). Spun by cornell_live.
# usage: python mkcornell_hairball.py <optixPathTracer.cpp> <out.bin> [strands=4000] [segments=100]
# writes <out>, <out>.mat, <out>.parts and <out>.anim
import sys, re, numpy as np
cpp, out = sys.argv[1:3]
S = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
K = int(sys.argv[4]) if len(sys.argv) > 4 else 100
src = open(cpp).read(); body = src[src.index('g_vertices'):src.index('g_mat_indices')]
V = np.array([float(x) for x in re.findall(r'([-\d.]+)f', body)], np.float32).reshape(-1, 4)[:, :3].reshape(-1, 9)
walls = V[list(range(10)) + [30, 31]]; wmat = np.array([0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3], np.uint8)

rng = np.random.default_rng(7)
R, rad = 170.0, 0.7                                   # ball radius, strand radius (scene units; box is ~550)
# strands: smooth random walks (momentum) kept inside the ball by steering back toward the centre
p = rng.normal(size=(S, 3)); p *= (R * rng.uniform(0.2, 0.9, (S, 1)) ** (1 / 3)) / np.linalg.norm(p, axis=1, keepdims=True)
v = rng.normal(size=(S, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
P = np.empty((S, K + 1, 3), np.float32); P[:, 0] = p
step = 2.2 * R / K
for k in range(K):
    v += 0.35 * rng.normal(size=(S, 3))
    r = np.linalg.norm(p, axis=1, keepdims=True)
    v -= np.clip((r - 0.8 * R) / (0.2 * R), 0, None) * p / r * 1.5   # steer inward near the shell
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    p = p + v * step; P[:, k + 1] = p
# sweep a 3-sided tube along each strand (parallel-transported frame)
T = np.diff(P, axis=1); T /= np.linalg.norm(T, axis=2, keepdims=True)
T = np.concatenate([T, T[:, -1:]], 1)
n = np.cross(T[:, 0], rng.normal(size=(S, 3))); n /= np.linalg.norm(n, axis=1, keepdims=True)
N = np.empty_like(P)
for k in range(K + 1):
    n = n - (n * T[:, k]).sum(1, keepdims=True) * T[:, k]; n /= np.linalg.norm(n, axis=1, keepdims=True); N[:, k] = n
B = np.cross(T, N)
ang = 2 * np.pi * np.arange(3) / 3
ring = P[:, :, None] + rad * (np.cos(ang)[:, None] * N[:, :, None] + np.sin(ang)[:, None] * B[:, :, None])  # S,K+1,3,3
a, b = ring[:, :-1], ring[:, 1:]; a2, b2 = np.roll(a, -1, 2), np.roll(b, -1, 2)
tris = np.stack([np.stack([a, b, b2], 3), np.stack([a, b2, a2], 3)], 3).reshape(-1, 3, 3)  # outward winding
tris[..., 0] += 278; tris[..., 1] += R + 30; tris[..., 2] += 280

A = np.concatenate([walls, tris.reshape(-1, 9)]).astype(np.float32); A.tofile(out)
np.concatenate([wmat, np.zeros(len(tris), np.uint8)]).tofile(out + '.mat')          # white diffuse
np.array([len(walls), len(tris)], np.uint32).tofile(out + '.parts')
open(out + '.anim', 'w').write(f"light 343 548.5 227  0 0 105  -130 0 0  28\nspin 0 278 280 0.3\n")
print(len(A), 'triangles')
