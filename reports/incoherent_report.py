# incoherent_report.py <results dir> <out.html> scene=Title:views.png ...: bounce / shadow ray report from
# bench --bounces. Per run: each ray set's time summed over the views; then the median over the runs.
import sys, re, os, glob, base64, collections as C

D, OUT = sys.argv[1], sys.argv[2]
SCENES = [(a.split("=")[0], a.split("=")[1].split(":")[0], a.split(":", 1)[1]) for a in sys.argv[3:]]
FB, FT, HP = "optix_fast_build", "optix_fast_trace", "hploc"
ORDER = (FB, FT, HP)
NAME = {FB: "OptiX fast build", FT: "OptiX fast trace", HP: "PLOC (ours)"}
COL = {HP: "#257de0", FB: "#f47230", FT: "#00b894"}
PAIRS = [(HP, FB, "PLOC vs fast build"), (HP, FT, "PLOC vs fast trace"), (FT, FB, "Fast trace vs fast build")]
SETS = ["primary", "shadow1", "bounce1", "shadow2", "bounce2", "shadow3", "bounce3"]
LABEL = {"primary": "Primary (camera)", "shadow1": "Shadow, 1st hit", "bounce1": "Bounce 1", "shadow2": "Shadow, 2nd hit",
         "bounce2": "Bounce 2", "shadow3": "Shadow, 3rd hit", "bounce3": "Bounce 3"}
GROUPS = [("Primary rays", ["primary"]), ("Shadow rays", ["shadow1", "shadow2", "shadow3"]),
          ("Bounce rays", ["bounce1", "bounce2", "bounce3"]), ("Whole path (all rays)", SETS)]
def med(xs):
    xs = sorted(xs); n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2
def words(r):
    p = (1 - r) * 100 if r < 1 else (r - 1) * 100
    if p < 0.5: return '<span class="same">same</span>'
    return f'<span class="{"g" if r < 1 else "b"}">{p:.0f}% {"faster" if r < 1 else "slower"}</span>'

def load(scene):
    runs, builds, rays, hits, differ, tris, views, orders = [], C.defaultdict(list), C.Counter(), C.Counter(), C.Counter(), 0, set(), []
    for f in sorted(glob.glob(os.path.join(D, f"{scene}_*.txt"))):
        orders.append(f.rsplit("_", 1)[1][:-4])
        ms = C.Counter(); rr = C.Counter(); hh = C.Counter()
        for l in open(f):
            if m := re.match(r"scene .*: (\d+) triangles", l): tris = int(m[1])
            if m := re.match(r"\s+BOUNCE (\S+) (\S+) (\S+) rays (\d+) hits (\d+) ms ([\d.]+) differ (\d+)", l):
                v, s, t = m[1], m[2], m[3]; views.add(v)
                ms[(s, t)] += float(m[6]); differ[t] += int(m[7])
                if t == FB: rr[s] += int(m[4]); hh[s] += int(m[5])
            if m := re.match(r"BUILDRESULT \S+ (\S+) ([\d.]+)", l): builds[m[1]].append(float(m[2]))
        runs.append(ms); rays, hits = rr, hh
    T = {(s, t): med([r[(s, t)] for r in runs]) for s in SETS for t in ORDER}
    G = {(g, t): sum(T[(s, t)] for s in ss) for g, ss in GROUPS for t in ORDER}
    GR = {g: sum(rays[s] for s in ss) for g, ss in GROUPS}
    return dict(T=T, G=G, GR=GR, rays=rays, hits=hits, differ=differ, tris=tris, nv=len(views), runs=len(runs), orders=orders,
                build={t: med(builds[t]) for t in ORDER})

def bars(d):  # grouped horizontal bars per ray group: total trace time, one bar per BVH
    W, l, r, rowH = 760, 170, 80, 66
    H = 14 + rowH * len(GROUPS)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Trace time per ray group">']
    for k, (g, _) in enumerate(GROUPS):
        vmax = max(d["G"][(g, t)] for t in ORDER) * 1.05  # each group on its own scale (labelled values)
        X = lambda v: l + v / vmax * (W - l - r)
        y0 = 8 + k * rowH
        o.append(f'<text x="{l - 10}" y="{y0 + rowH / 2 - 6}" class="lab" text-anchor="end">{g}</text>'
                 f'<text x="{l - 10}" y="{y0 + rowH / 2 + 8}" class="tick" text-anchor="end">{d["GR"][g] / 1e6:.1f}M rays</text>')
        for j, t in enumerate(ORDER):
            y = y0 + 6 + j * 17; v = d["G"][(g, t)]
            o.append(f'<path d="M{l},{y} H{X(v) - 4:.1f} a4,4 0 0 1 4,4 v6 a4,4 0 0 1 -4,4 H{l} Z" fill="{COL[t]}"/>'
                     f'<text x="{X(v) + 6:.1f}" y="{y + 11}" class="val">{v:.2f} ms</text>')
    o.append(f'<line x1="{l}" x2="{l}" y1="4" y2="{H - 4}" class="axis"/></svg>')
    return "".join(o)

data = [(sc, title, png, load(sc)) for sc, title, png in SCENES]
legend = '<div class="legend">' + "".join(f'<span class="key"><i style="background:{COL[x]}"></i>{NAME[x]}</span>' for x in ORDER) + "</div>"
d0 = data[0][3]
P = ['''<h1>Incoherent rays: bounces and shadows</h1>
<p class="lead">Camera rays all leave one point in nearly the same direction, so neighbouring rays walk the same parts of the
tree; bounce rays scatter in random directions from wherever the last ray hit, which is where BVH quality matters most.
This test runs a path tracer's ray work: camera rays, then from every hit a <b>diffuse bounce</b> (random, cosine-weighted)
and a <b>shadow ray</b> toward the sun, for three bounces; all of it traced by the same RT-core kernel through each BVH.</p>
<h2>All scenes: whole-path trace time</h2><table class="pt"><tr><th></th>''' + "".join(f"<th>{nm}</th>" for _, _, nm in PAIRS) + "</tr>"]
for sc, title, _, d in data:
    for g, _ in GROUPS:
        P.append(f'<tr><td>{title}: {g[0].lower() + g[1:]}</td>' + "".join(f"<td>{words(d['G'][(g, a)] / d['G'][(g, b)])}</td>" for a, b, _ in PAIRS) + "</tr>")
P.append("</table>")
P.append(f'''<h2>How this was measured</h2><ul class="note">
<li>RTX 4050 Laptop GPU, CUDA 12.5, OptiX 9.1; OptiX BVHs compacted, PLOC leaf limit 8. 1024&times;1024 camera rays per view,
{d0["nv"]} views per scene.</li>
<li>Ray sets are made once, from fast build's hits: a GPU kernel takes each hit, finds the triangle's normal, and writes a
bounce ray (cosine-weighted about the normal) and, where the surface faces the sun, a shadow ray toward it, both starting
just off the surface. Rays that miss end their path, so sets shrink with depth. Every BVH traces exactly the same rays.</li>
<li>Shadow rays are traced closest-hit like every other ray (the kernel has no any-hit mode), so they cost a little more
than a renderer's early-out shadow test would.</li>
<li>Hot, as inside a render loop: per BVH, one untimed pass over all sets of a view, then 5 timed laps, each launch timed
with GPU events, no cache flushes; median per set. Times are summed over the views; then the median over
{d0["runs"]} runs with the BVHs in different orders ({", ".join(d0["orders"])}).</li>
<li>Correctness: every set's hits compared with fast build's. Differing rays over everything: ''' +
         "; ".join(f'{t}: fast trace {d["differ"][FT]}, PLOC {d["differ"][HP]}' for _, t, _, d in data) + ".</li></ul>")

for sc, title, png, d in data:
    T = d["T"]
    P.append(f'<section class="scene"><h2 class="big">{title} <span class="sub">{d["tris"] / 1e6:.2f}M triangles, {d["nv"]} views</span></h2>')
    P.append(f'{legend}{bars(d)}<p class="intro">Each group has its own scale; bars are total trace time over all {d["nv"]} views.</p>')
    P.append('<table class="pt"><tr><th></th>' + "".join(f"<th>{nm}</th>" for _, _, nm in PAIRS) + "</tr>")
    for g, _ in GROUPS:
        P.append(f"<tr><td>{g}</td>" + "".join(f"<td>{words(d['G'][(g, a)] / d['G'][(g, b)])}</td>" for a, b, _ in PAIRS) + "</tr>")
    P.append('</table><table class="st"><tr><th>Ray set</th><th>Rays</th><th>Hit</th>' +
             "".join(f'<th><i class="sw" style="background:{COL[t]}"></i>{NAME[t]}</th>' for t in ORDER) + "</tr>")
    for s in SETS:
        if not d["rays"][s]: continue
        n = d["rays"][s]
        P.append(f'<tr><td>{LABEL[s]}</td><td>{n / 1e6:.2f}M</td><td>{100 * d["hits"][s] / n:.0f}%</td>' +
                 "".join(f'<td>{T[(s, t)]:.3f} ms <span class="fr">{n / T[(s, t)] / 1e3:,.0f} Mrays/s</span></td>' for t in ORDER) + "</tr>")
    P.append('<tr class="tot"><td>Build</td><td></td><td></td>' + "".join(f'<td>{d["build"][t]:.1f} ms</td>' for t in ORDER) + "</tr></table>")
    img = base64.b64encode(open(png, "rb").read()).decode()
    P.append(f'<p class="intro">The {d["nv"]} camera views, as depth (near bright, far dark, sky blue).</p>'
             f'<img src="data:image/png;base64,{img}" style="width:100%"></section>')

CSS = '''body{font:12px/1.45 "Segoe UI",system-ui,sans-serif;color:#191919;margin:0 4px;max-width:760px}
h1{font-size:21px;margin:4px 0 8px}h2{font-size:15px;margin:16px 0 6px}h2.big{font-size:18px;margin-top:4px}.sub{font-size:12px;color:#666;font-weight:400}
.lead,.intro{color:#333;margin:0 0 8px}.scene{break-before:page}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin:4px 0 8px;break-inside:avoid}
th,td{padding:4px 7px;border-bottom:1px solid #eee;text-align:left}th{color:#555;font-weight:600;font-size:11px;background:#fafafa}
table td:not(:first-child),table th:not(:first-child){text-align:center}tr.tot td{border-top:1px solid #ccc}
.fr{color:#777;font-size:10px;display:block}.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.g{color:#0a7a2a;font-weight:600}.b{color:#c0392b;font-weight:600}.same{color:#666}
.legend{display:flex;gap:18px;font-size:11.5px;color:#333;margin:4px 0}.key i{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:6px;vertical-align:-1px}
svg text{font-family:"Segoe UI",system-ui,sans-serif}.tick{font-size:10px;fill:#666}.lab{font-size:12px;fill:#191919;font-weight:600}.val{font-size:10.5px;fill:#333}
.axis{stroke:#999}.note{color:#555;font-size:11px}img{break-inside:avoid;border-radius:4px}@page{size:A4;margin:12mm}'''
open(OUT, "w", encoding="utf-8").write(f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>Incoherent rays</title><style>{CSS}</style></head><body>{"".join(P)}</body></html>')
print("wrote", OUT)
for sc, title, _, d in data:
    print(title, {g: {NAME[t][:10]: round(d["G"][(g, t)], 3) for t in ORDER} for g, _ in GROUPS}, "differ", dict(d["differ"]))
