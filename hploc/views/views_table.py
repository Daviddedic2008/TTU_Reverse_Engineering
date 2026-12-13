# views_table.py run1.txt run2.txt ... : per-view metrics (from run 1) + mean trace ms over runs, PLOC vs reference.
import sys, re, collections
ms = collections.defaultdict(list); met = {}; differ = collections.Counter(); build = collections.defaultdict(list)
for i, path in enumerate(sys.argv[1:]):
    for line in open(path):
        m = re.match(r"\s*RESULT \S+ (\S+) (\S+) ([\d.]+) \+-[\d.]+ hits (\d+) differ (\d+)", line)
        if m: ms[(m[1], m[2])].append(float(m[3])); differ[m[2]] += int(m[5])
        m = re.match(r"\s*METRIC \S+ (\S+) rays \d+ hits (\d+) hitrate ([\d.]+)% uniquetris (\d+) p10t (\d+) p50t (\d+) p90t (\d+)", line)
        if m and i == 0: met[m[1]] = m.groups()[1:]
        m = re.match(r"BUILDRESULT \S+ (\S+) ([\d.]+)", line)
        if m: build[m[1]].append(float(m[2]))
names = sorted({b for _, b in ms}); ref = "optix_fast_build"; var = [b for b in names if b != ref][0]
print(f"build ms: " + ", ".join(f"{b} {sum(v)/len(v):.1f}" for b, v in build.items()) + f"; differ total: {dict(differ)}")
print(f"{'view':22} {'hit%':>6} {'uniqTris':>8} {'p50 t':>7} {ref[:10]:>10} {var[:12]:>12} {'delta':>7}")
rows = []
for v in dict.fromkeys(k[0] for k in ms):
    a = sum(ms[(v, ref)]) / len(ms[(v, ref)]); b = sum(ms[(v, var)]) / len(ms[(v, var)])
    h = met.get(v, ("?",) * 6)
    rows.append((v, b / a - 1))
    print(f"{v:22} {h[1]:>6} {h[2]:>8} {h[4]:>7} {a:10.4f} {b:12.4f} {100 * (b / a - 1):+6.1f}%")
import math
g = lambda xs: 100 * (math.exp(sum(math.log(1 + x) for x in xs) / len(xs)) - 1)
far = [d for v, d in rows if v.startswith("far")]; ins = [d for v, d in rows if v.startswith("in")]
print(f"geomean delta: far {g(far):+.1f}%  inside {g(ins):+.1f}%  all {g(far + ins):+.1f}%")
