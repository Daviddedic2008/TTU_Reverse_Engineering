# tail.py <dir>: is the time of a batch set by its average work or by its worst rays? (causes_all.txt: every ray)
import sys, re, glob, collections, statistics as S, numpy as np
d = sys.argv[1]; L = [l[4:].strip().split(",") for l in open(d + "/causes_all.txt") if l.startswith("CSV")]; H = L[0][3:]; W = {(int(r[0]), r[1], r[2]): dict(zip(H, map(float, r[3:]))) for r in L[1:]}; T = collections.defaultdict(list); V = []
for f in glob.glob(d + "/n?.txt") + glob.glob(d + "/g?.txt"):
    g = "grid" if re.search(r"[\\/]g\d\.txt$", f) else "qploc"
    for v, s, t, ms in re.findall(r"BOUNCE (\S+) (\S+) (\S+) rays \d+ hits \d+ ms ([\d.]+)", open(f).read()):
        if v not in V: V.append(v)
        T[V.index(v), s, "fast" if t == "optix_fast_build" else g].append(float(ms) * 1000)
TR = ["fast", "qploc", "grid"]; print("us per batch | nodes per ray | p99.99 nodes | worst ray nodes | worst ray tris   (fast / qploc / grid)")
for v in range(len(V)):
    for s in ("primary", "bounce1", "bounce2", "bounce3"):
        w = [W[v, s, t] for t in TR]; print(f"{V[v]} {s:8s} " + " / ".join(f"{S.median(T[v,s,t]):6.0f}" for t in TR) + " | " + " / ".join(f"{x['complets']/x['rays']:5.1f}" for x in w) + " | " + " / ".join(f"{x['p9999complets']:4.0f}" for x in w) + " | " + " / ".join(f"{x['maxcomplets']:5.0f}" for x in w) + " | " + " / ".join(f"{x['maxtris']:5.0f}" for x in w))
K = [k for k in W if k in T]; y = np.array([S.median(T[k]) for k in K]); F = {k: np.array([W[q][k] for q in K]) for k in ("rays", "complets", "blocks", "tris", "maxcomplets", "maxtris", "p9999complets")}
def fit(n):
    A = np.stack([F[k] for k in n] + [np.ones(len(y))], 1); c = np.linalg.lstsq(A / y[:, None], np.ones(len(y)), rcond=None)[0]; r = A @ c / y - 1; print(f"model {'+'.join(n):45s} typical error {100*np.sqrt((r**2).mean()):.1f}%  coefficients " + " ".join(f"{x:.3g}" for x in c)); return A @ c
fit(["rays", "complets", "tris"]); fit(["rays", "complets", "tris", "maxcomplets"]); fit(["rays", "complets", "tris", "maxcomplets", "maxtris"]); fit(["maxcomplets", "maxtris"])
for a, b in (("qploc", "fast"), ("grid", "qploc"), ("grid", "fast")):
    q = [(v, s) for v, s, t in K if t == a and s != "primary"]; r = lambda k: np.array([W[v, s, a][k] / W[v, s, b][k] - 1 for v, s in q]); ty = np.array([S.median(T[v, s, a]) / S.median(T[v, s, b]) - 1 for v, s in q])
    print(f"{a} vs {b}: time change correlates with " + ", ".join(f"{k} {np.corrcoef(r(k), ty)[0,1]:+.2f}" for k in ("complets", "blocks", "tris", "p9999complets", "maxcomplets", "maxtris")))
