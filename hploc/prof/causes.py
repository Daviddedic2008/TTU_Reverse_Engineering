# causes.py <dir>: measured time against counted work per ray, from causes.txt (prof/causes.cpp) and the bench logs n*.txt (normal QPLOC) and g*.txt (grid rule)
import sys, re, glob, collections, statistics as S, numpy as np
d = sys.argv[1]; L = [l[4:].strip().split(",") for l in open(d + "/causes.txt") if l.startswith("CSV")]; H = L[0][3:]; W = {(int(r[0]), r[1], r[2]): dict(zip(H, map(float, r[3:]))) for r in L[1:]}
T = collections.defaultdict(list); V = []
for f in glob.glob(d + "/n?.txt") + glob.glob(d + "/g?.txt"):
    g = "grid" if re.search(r"[\\/]g\d\.txt$", f) else "qploc"
    for v, s, t, n, ms in re.findall(r"BOUNCE (\S+) (\S+) (\S+) rays (\d+) hits \d+ ms ([\d.]+)", open(f).read()):
        if v not in V: V.append(v)
        T[V.index(v), s, "fast" if t == "optix_fast_build" else g].append(float(ms) * 1e6)
        N = globals().setdefault("N", {}); N[V.index(v), s] = int(n)
TR = ["fast", "qploc", "grid"]; C = ["complets", "leaves", "blocks", "tris"]; M = ["round", "big", "loose", "thin", "shape"]
def tot(tr, sets, views, k): return sum(W[v, s, tr][k] / W[v, s, tr]["rays"] * N[v, s] for v in views for s in sets if (v, s, tr) in W) / sum(N[v, s] for v in views for s in sets if (v, s, tr) in W)
def ns(tr, sets, views): return sum(S.median(T[v, s, tr]) for v in views for s in sets if (v, s, tr) in W) / sum(N[v, s] for v in views for s in sets if (v, s, tr) in W)
A = range(len(V)); G = dict(camera=["primary"], bounce=["bounce1", "bounce2", "bounce3"], shadow=["shadow1", "shadow2", "shadow3"])
print("PER RAY, all views"); 
for g, s in G.items():
    for t in TR: x = {k: tot(t, s, A, k) for k in H}; mi = x["tris"] - x["hittests"]; print(f"{g:7s}{t:6s} ns {ns(t,s,A):.4f} " + " ".join(f"{k} {x[k]:.2f}" for k in C) + f" tris/leaf {x['tris']/x['leaves']:.2f} miss {100*mi/x['tris']:.1f}% behind {x['behind']:.2f} | misses " + " ".join(f"{k} {x[k]:.2f}" for k in M) + f" | p99 {x['p99complets']:.0f} {x['p99tris']:.0f}")
print("\nBOUNCE by view, change against fast build in %")
for t in TR[1:]:
    for v in A: print(f"{t:6s}{V[v]} time {100*(ns(t,G['bounce'],[v])/ns('fast',G['bounce'],[v])-1):+6.1f} | " + " ".join(f"{k} {100*(tot(t,G['bounce'],[v],k)/tot('fast',G['bounce'],[v],k)-1):+.1f}" for k in C + ["p99complets", "p99tris"]) + " | per ray " + " ".join(f"{k} {tot('fast',G['bounce'],[v],k):.1f}>{tot(t,G['bounce'],[v],k):.1f}" for k in C))
y, X = [], []
for (v, s, t), w in W.items():
    if t != "fast" and s.startswith("bounce"): f = W[v, s, "fast"]; y.append(S.median(T[v, s, t]) / S.median(T[v, s, "fast"]) - 1); X.append([w[k] / w["rays"] / (f[k] / f["rays"]) - 1 for k in C])
X, y = np.array(X), np.array(y); print("\ncorrelation of bounce time change with change in: " + " ".join(f"{k} {np.corrcoef(X[:,i], y)[0,1]:+.2f}" for i, k in enumerate(C)), f"({len(y)} points)")
