# Cornell box (walls from the OptiX SDK optixPathTracer sample) + mirror sphere and cube, glass torus.
# usage: python mkcornell_simple.py <optixPathTracer.cpp> <out.bin>   (also writes <out>.bin.mat)
import sys, re, numpy as np
cpp, out = sys.argv[1:3]
src = open(cpp).read(); body = src[src.index('g_vertices'):src.index('g_mat_indices')]
V = np.array([float(x) for x in re.findall(r'([-\d.]+)f', body)], np.float32).reshape(-1, 4)[:, :3].reshape(-1, 9)
walls = V[list(range(10)) + [30, 31]]; wmat = np.array([0]*6 + [1, 1, 2, 2] + [3, 3], np.uint8)  # ceiling light
def grid(f, nu, nv):  # parametric surface -> triangles
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing='ij'); P = f(u, v)
    a, b, c, d = P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]
    return np.concatenate([np.stack([a, b, c], 2), np.stack([a, c, d], 2)]).reshape(-1, 9)
def sphere(c, r):
    return grid(lambda u, v: np.stack([c[0] + r*np.sin(np.pi*v)*np.cos(2*np.pi*u), c[1] + r*np.cos(np.pi*v), c[2] + r*np.sin(np.pi*v)*np.sin(2*np.pi*u)], -1), 1024, 512)
def torus(c, R, r, tilt):  # outward-facing triangles (glass needs them)
    T = grid(lambda u, v: np.stack([(R + r*np.cos(2*np.pi*v))*np.cos(2*np.pi*u), (R + r*np.cos(2*np.pi*v))*np.sin(2*np.pi*u), r*np.sin(2*np.pi*v)], -1), 1024, 384).reshape(-1, 3, 3)
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); cen = T.mean(1)
    ring = cen.copy(); ring[:, 2] = 0; ring *= (R / np.maximum(np.linalg.norm(ring, axis=1), 1e-9))[:, None]  # nearest point on the core circle
    flip = (nrm * (cen - ring)).sum(1) < 0; T[flip] = T[flip][:, ::-1]
    t = np.radians(tilt); x, y, z = T[..., 0], T[..., 1], T[..., 2]
    return np.stack([c[0] + x*np.cos(t) + z*np.sin(t), c[1] + y, c[2] - x*np.sin(t) + z*np.cos(t)], -1).reshape(-1, 9)
def cube(c, h, ang):
    q = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], np.float32)*h
    f = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(3,7,6),(3,6,2),(0,4,7),(0,7,3),(1,2,6),(1,6,5)]
    a = np.radians(ang); R = np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]); q = q@R.T + c
    T = q[np.array(f)]; nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    flip = (nrm * (T.mean(1) - c)).sum(1) < 0; T[flip] = T[flip][:, ::-1]  # outward (glass needs it)
    return T.reshape(-1, 9)
objs = [sphere((150, 95, 360), 95), cube((410, 75, 330), 75, 28), torus((290, 95, 160), 70, 24, 35)]
A = np.concatenate([walls] + objs).astype(np.float32); A.tofile(out)
np.concatenate([wmat] + [np.full(len(o), m, np.uint8) for o, m in zip(objs, (4, 6, 5))]).tofile(out + '.mat')  # mirror sphere, slightly rough mirror cube, glass torus
np.array([len(walls)] + [len(o) for o in objs], np.uint32).tofile(out + '.parts')  # triangles: walls, then each object
print(len(A), 'triangles')
