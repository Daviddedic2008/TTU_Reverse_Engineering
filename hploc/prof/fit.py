# fit.py <ft_profile.log>: how long a complet, a block and a triangle test take, from the timed ray sets of all scenes and the counts of the same rays.
import re, sys, numpy as np
sc = None; T = {}; W = {}
for l in open(sys.argv[1]):
    if m := re.match(r"== (\w+)", l): sc = m[1]
    if m := re.match(r"TIME (\w+) (\w+) rays \d+ ns/ray qploc ([\d.]+) fasttrace ([\d.]+) fastbuild ([\d.]+)", l):
        for t, v in zip(("qploc", "fasttrace", "fastbuild"), m.groups()[2:]): T[m[1], m[2], t] = float(v)
    if m := re.match(r"WALK (\w+) (\w+)\s+rays (\d+) complets ([\d.]+) leaves ([\d.]+) blocks ([\d.]+) tris ([\d.]+)", l): W[sc, m[1], m[2]] = [float(x) for x in m.groups()[3:]]
def solve(keys, cols, name):
    # differences between two trees on the same rays: ray setup and coherence cancel; weighted by 1 / time
    A, b = [], []
    for s, a in sorted({k[:2] for k in keys}):
        for x, y in (("qploc", "fasttrace"), ("fastbuild", "fasttrace"), ("qploc", "fastbuild")):
            p, q = W[s, a, x], W[s, a, y]; t = T[s, a, y]; A.append([(p[c] - q[c]) / t for c in cols]); b.append((T[s, a, x] - T[s, a, y]) / t)
    A, b = np.array(A), np.array(b); w = np.linalg.lstsq(A, b, rcond=None)[0]; r = A @ w
    print(f"{name:12s} ns per " + ", ".join(f"{['complet', 'leaf', 'block', 'triangle'][c]} {v:.4f}" for c, v in zip(cols, w)) + f" | explains {100*(1-((b-r)**2).sum()/(b**2).sum()):.0f}% of the differences, rms error {100*np.sqrt(((b-r)**2).mean()):.1f}%")
for cols in ([0, 2, 3], [0, 2], [0, 3], [0, 1, 3]): solve(T, cols, "all scenes")
for s in dict.fromkeys(k[0] for k in T): solve([k for k in T if k[0] == s], [0, 2, 3], s)
