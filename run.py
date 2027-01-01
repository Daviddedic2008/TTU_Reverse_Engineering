# run.py [rounds=6] [scenes=all] [rays=1048576] [--fploc]: the main benchmark, QPLOC (--fploc: FPLOC) against OptiX fast build. Results in results/.
# Per round and scene one bench run: both builds (median of 10), then 32 fixed cameras (views/) x 7 kinds of rays, both trees on the same rays, new rays every
# round (seed = round). Swapped every round: which builder goes first, and the scene order. Last, the SAH of both trees.
# Uses GPU 0; another one: CUDA_VISIBLE_DEVICES=1 python3 run.py
import collections, json, math, os, re, statistics as S, subprocess, sys, time
from sah import sah
os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs("results", exist_ok=True)
SC = ["dragon", "hairball", "bistro", "sanmiguel", "powerplant"]; KIND = ["camera", "ao", "shadow1", "shadow2", "bounce1", "bounce2", "bounce3"]
OURS = "fploc" if "--fploc" in sys.argv else "qploc"; A = [a for a in sys.argv[1:] if a != "--fploc"]; ROUNDS = int(A[0]) if A else 6; RAYS = A[2] if len(A) > 2 else "1048576"
if len(A) > 1 and A[1] != "all": SC = [s for s in SC if s in A[1].split(",")]
LOG = "results/run_" + time.strftime("%m%d_%H%M%S"); EXE = os.path.abspath("bench.exe" if os.name == "nt" else "bench")
ENV = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0", **os.environ}
def out(s):
    print(s, flush=True)
    with open(LOG + ".log", "a") as f: f.write(s + "\n")
def bench(sc, views, seed, **env):
    p = subprocess.run([EXE, f"scenes/{sc}.bin", views, str(seed), RAYS, "--order", "PB" if seed % 2 else "BP"] + ["--fploc"] * (OURS == "fploc"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600, env={**ENV, **env})
    with open(LOG + "_raw.txt", "a") as f: f.write(f"##### {sc} seed {seed} exit {p.returncode}\n{p.stdout}\n")
    b = dict(re.findall(rf"^  (optix_uncompacted|{OURS}) +([\d.]+) ms", p.stdout, re.M)); full = re.search(r"BUILDCOMPACT optix_fast_build ([\d.]+)", p.stdout)
    if p.returncode or len(b) != 2 or not full: raise RuntimeError(f"exit {p.returncode}: {p.stdout[-400:]}")
    return p.stdout, float(b[OURS]), float(b["optix_uncompacted"]), float(full[1])
pct = lambda logs: 100 * (math.exp(S.mean(logs)) - 1)
jobs = [(r, sc, "full") for r in range(ROUNDS) for sc in (SC[::-1] if r % 2 else SC)] + [(1, sc, "sah") for sc in SC]
build = collections.defaultdict(list); ray = collections.defaultdict(dict); info = collections.defaultdict(dict); bad = []; notes = []; t0 = time.time()
try: gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.used,utilization.gpu", "--format=csv,noheader"], stdout=subprocess.PIPE, text=True, timeout=60).stdout.strip()
except Exception as e: gpu = repr(e)
out(f"{gpu}\nusing GPU {ENV['CUDA_VISIBLE_DEVICES']}; {len(jobs)} runs, {ROUNDS} rounds, {RAYS} rays per batch; log {LOG}.log")
for k, (r, sc, kind) in enumerate(jobs, 1):
    try:
        if kind == "sah":
            with open(f"views/{sc}.txt") as f, open("results/one.txt", "w") as g: g.writelines(f.readlines()[:2])  # one camera
            bench(sc, "results/one.txt", 1, BENCH_DUMP="results/tree"); q, f = sah(f"results/tree_{OURS}.bin"), sah("results/tree_fast.bin")
            info[sc]["sah"] = [q, f]; msg = "SAH against fast build: " + "  ".join(f"{n} {100 * (q[n] / f[n] - 1):+.1f}%" for n in ("nodes", "blocks", "tris"))
            for t in (OURS, "fast"): os.remove(f"results/tree_{t}.bin")
        else:
            txt, q, f, c = bench(sc, f"views/{sc}.txt", r); build[sc].append((q, f, c)); num = lambda p: float(re.search(p, txt)[1])
            info[sc].update(tris=int(num(r": (\d+) triangles")), fast=num(r"optix_uncompacted .*ms +([\d.]+) MB"), compacted=num(r"([\d.]+) MB compacted"), qploc=num(r"blocks, ([\d.]+) MB"))
            if num(r"MEM free (\d+) MB") < 256: notes.append((sc, r, "GPU memory nearly full"))
            rows = re.findall(r"SUITE (\S+) (\S+) (\S+) rays (\d+) passes \d+ hits \d+ ms ([\d.]+) differ (\d+)", txt); wrong = sum(int(x[5]) for x in rows); n = collections.defaultdict(list)
            if wrong: bad.append((sc, r, "wrong hits", wrong))
            m = {(v, a, t): float(ms) / int(nr) for v, a, t, nr, ms, _ in rows}
            for (v, a, t), x in m.items():
                if t == OURS: o = m[v, a, "optix_uncompacted"]; ray[f"{sc}|{a}|{v}"][r] = (x * 1e6, o * 1e6); n[a].append(math.log(x / o))
            if any(len(n[a]) != 32 for a in KIND): notes.append((sc, r, "batches", {a: len(n[a]) for a in KIND}))
            msg = f"build {q:7.3f} vs {f:7.3f} ms | " + "  ".join(f"{a} {pct(n[a]):+.1f}%" for a in KIND if n[a]) + f"  wrong hits {wrong}"
    except Exception as e: msg = f"FAILED {e!r}"; bad.append((sc, r, kind, repr(e)[:300]))
    el = time.time() - t0; out(f"[{k}/{len(jobs)}] {el / 60:4.1f} min, ETA {el / k * (len(jobs) - k) / 60:4.1f} min | {sc:10s} {msg}")
    with open(LOG + ".json", "w") as f: json.dump(dict(gpu=gpu, rounds=ROUNDS, rays=RAYS, build=build, ray=ray, info=info, bad=bad, notes=notes), f)
out(f"\n{OURS.upper()} against OptiX fast build. Negative: {OURS.upper()} is faster / smaller. Rays: mean over 32 cameras and {ROUNDS} rounds.")
out(f"{'scene':11s}{'triangles':>11s}{OURS.upper() + ' ms':>10s}{'OptiX ms':>10s}{'build':>8s}{'+compact':>10s}{'size':>8s} |" + "".join(f"{a:>9s}" for a in KIND)); total = collections.defaultdict(list)
for sc in SC:
    if not build[sc]: continue
    q, f, c = (S.median(x[i] for x in build[sc]) for i in range(3)); I = info[sc]; L = {"build": [math.log(q / f)], "compact": [math.log(q / c)], "size": [math.log(I["qploc"] / I["fast"])]}
    for a in KIND: L[a] = [math.log(x / o) for key, v in ray.items() if key.startswith(f"{sc}|{a}|") for x, o in v.values()]
    for a, v in L.items(): total[a].append(S.mean(v)) if v else None
    out(f"{sc:11s}{I['tris']:11d}{q:10.3f}{f:10.3f}{pct(L['build']):+7.1f}%{pct(L['compact']):+9.1f}%{pct(L['size']):+7.1f}% |" + "".join(f"{pct(L[a]):+8.1f}%" if L[a] else f"{'-':>9s}" for a in KIND))
if total: out(f"{'mean':42s}{pct(total['build']):+7.1f}%{pct(total['compact']):+9.1f}%{pct(total['size']):+7.1f}% |" + "".join(f"{pct(total[a]):+8.1f}%" if total[a] else f"{'-':>9s}" for a in KIND))
out(f"problems: {bad or 'none'}; notes: {notes or 'none'}; {(time.time() - t0) / 60:.1f} min")
