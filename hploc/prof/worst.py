# worst.py <scene.bin> x y z half : the largest triangles whose box reaches into a cube, with size and direction of their longest edge
import sys, numpy as np
v = np.fromfile(sys.argv[1], np.float32).reshape(-1, 3, 3); c = np.array([float(x) for x in sys.argv[2:5]]); h = float(sys.argv[5]); lo, hi = v.min(1), v.max(1); ok = ((lo <= c + h) & (hi >= c - h)).all(1)
i = np.where(ok)[0]; t = v[i]; e = np.stack([t[:, 1] - t[:, 0], t[:, 2] - t[:, 1], t[:, 0] - t[:, 2]], 1); L = np.linalg.norm(e, axis=2); k = L.argmax(1); d = hi[i] - lo[i]; area = d[:, 0] * d[:, 1] + d[:, 1] * d[:, 2] + d[:, 2] * d[:, 0]; A = np.linalg.norm(np.cross(e[:, 0], e[:, 1]), axis=1) / 2
o = np.argsort(-area)[:10]; print(f"{len(i)} triangles reach in; the 10 largest boxes hold {100*area[o].sum()/area.sum():.0f}% of their box area")
for q in o[:6]: D = e[q, k[q]] / L[q, k[q]]; print(f"  id {i[q]}: longest edge {L[q].max():.0f}, width {2*A[q]/L[q].max():.1f}, box {d[q,0]:.0f} x {d[q,1]:.0f} x {d[q,2]:.0f}, direction {abs(D[0]):.2f} {abs(D[1]):.2f} {abs(D[2]):.2f}, fill {A[q]/max(area[q],1e-9):.4f}")
