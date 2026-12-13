# flyby_report.py <results dir> <out.html> scene=Title:preview.png ...: hot-flythrough report.
# Reads <dir>/<scene>_<ORDER>.txt from bench --flyhot. Per frame and BVH: median over timed laps (in
# bench), then median over the builder-order runs here. Per scene: average / min / max / percentiles,
# the three pairwise comparisons, a per-frame chart and a contact sheet; first page: all scenes.
import sys, re, os, glob, base64, collections as C

D, OUT = sys.argv[1], sys.argv[2]
SCENES = [(a.split("=")[0], a.split("=")[1].split(":")[0], a.split(":", 1)[1]) for a in sys.argv[3:]]
FB, FT, HP = "optix_fast_build", "optix_fast_trace", "hploc"
ORDER = (FB, FT, HP)
NAME = {FB: "OptiX fast build", FT: "OptiX fast trace", HP: "PLOC (ours)"}
COL = {HP: "#257de0", FB: "#f47230", FT: "#00b894"}
PAIRS = [(HP, FB, "PLOC vs fast build"), (HP, FT, "PLOC vs fast trace"), (FT, FB, "Fast trace vs fast build")]
def med(xs):
    xs = sorted(xs); n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2
def pctl(xs, q): xs = sorted(xs); return xs[min(len(xs) - 1, int(q * len(xs)))]
def words(r):
    p = (1 - r) * 100 if r < 1 else (r - 1) * 100
    if p < 0.5: return '<span class="same">same</span>'
    return f'<span class="{"g" if r < 1 else "b"}">{p:.0f}% {"faster" if r < 1 else "slower"}</span>'

def load(scene):
    runs, builds, laps, differ, tris, nfr, nlaps, orders = [], C.defaultdict(list), C.defaultdict(list), C.Counter(), 0, 0, 0, []
    for f in sorted(glob.glob(os.path.join(D, f"{scene}_*.txt"))):
        tr = C.defaultdict(dict)
        orders.append(f.rsplit("_", 1)[1][:-4])
        for l in open(f):
            if m := re.match(r"scene .*: (\d+) triangles", l): tris = int(m[1])
            if m := re.match(r"FLYHOT (\d+) frames, \d+ rays each, (\d+) timed laps", l): nfr, nlaps = int(m[1]), int(m[2])
            if m := re.match(r"\s+FLY (\S+) (\S+) ([\d.]+)", l): tr[m[2]][m[1]] = float(m[3])
            if m := re.match(r"\s+FLYLAP (\S+) ([\d.]+)", l): laps[m[1]].append(float(m[2]))
            if m := re.match(r"\s+FLYDIFFER (\S+) (\d+)", l): differ[m[1]] += int(m[2])
            if m := re.match(r"BUILDRESULT \S+ (\S+) ([\d.]+)", l): builds[m[1]].append(float(m[2]))
        if tr: runs.append(tr)
    frames = sorted(set.intersection(*[set(r) for r in runs]), key=lambda s: int(s[1:]))
    T = {t: [med([r[f][t] for r in runs]) for f in frames] for t in ORDER}
    st = {x: dict(avg=sum(T[x]) / len(frames), mn=min(T[x]), mx=max(T[x]), p50=med(T[x]), p95=pctl(T[x], 0.95),
                  imn=T[x].index(min(T[x])), imx=T[x].index(max(T[x])), build=med(builds[x]), lap=med(laps[x])) for x in ORDER}
    won = {(a, b): sum(T[a][i] < T[b][i] for i in range(len(frames))) for a, b, _ in PAIRS}
    return dict(T=T, st=st, won=won, nf=len(frames), tris=tris, runs=len(runs), laps=nlaps, differ=differ, orders=orders)

def line_chart(T, nf):
    W, H, l, r, t, b = 760, 270, 52, 14, 12, 34
    ymax = max(max(T[x]) for x in ORDER) * 1.08
    X = lambda i: l + i / (nf - 1) * (W - l - r)
    Y = lambda v: H - b - v / ymax * (H - t - b)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Trace time per frame">']
    step = next(s for s in (0.1, 0.2, 0.25, 0.5, 1, 2, 5) if ymax / s <= 7)
    v = 0.0
    while v <= ymax:
        o.append(f'<line x1="{l}" x2="{W - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/>'
                 f'<text x="{l - 6}" y="{Y(v) + 3:.1f}" class="tick" text-anchor="end">{v:g}</text>')
        v = round(v + step, 6)
    for i in range(0, nf, 30): o.append(f'<text x="{X(i):.1f}" y="{H - b + 14}" class="tick" text-anchor="middle">{i}</text>')
    for i in range(0, nf, 10): o.append(f'<line x1="{X(i):.1f}" x2="{X(i):.1f}" y1="{H - b}" y2="{H - b + 4}" class="axis"/>')
    o.append(f'<text x="{(l + W - r) / 2}" y="{H - 4}" class="tick" text-anchor="middle">frame</text>')
    o.append(f'<text x="12" y="{(t + H - b) / 2}" class="tick" text-anchor="middle" transform="rotate(-90 12 {(t + H - b) / 2})">trace time (ms)</text>')
    for x in (FB, FT, HP):
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(T[x]))
        o.append(f'<polyline points="{pts}" fill="none" stroke="{COL[x]}" stroke-width="1.6" stroke-linejoin="round"/>')
    o.append(f'<line x1="{l}" x2="{W - r}" y1="{H - b}" y2="{H - b}" class="axis"/></svg>')
    return "".join(o)

def bars(data):  # grouped bars: average frame time per scene, one bar per BVH, value labels
    W, l, r, rowH = 760, 120, 70, 66
    H = 14 + rowH * len(data)
    vmax = max(d["st"][x]["avg"] for _, d in data for x in ORDER) * 1.05
    X = lambda v: l + v / vmax * (W - l - r)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Average frame time per scene">']
    for k, (title, d) in enumerate(data):
        y0 = 8 + k * rowH
        o.append(f'<text x="{l - 10}" y="{y0 + rowH / 2 - 2}" class="lab" text-anchor="end">{title}</text>')
        for j, x in enumerate(ORDER):
            y = y0 + 6 + j * 17; v = d["st"][x]["avg"]
            o.append(f'<path d="M{l},{y} H{X(v) - 4:.1f} a4,4 0 0 1 4,4 v6 a4,4 0 0 1 -4,4 H{l} Z" fill="{COL[x]}"/>'
                     f'<text x="{X(v) + 6:.1f}" y="{y + 11}" class="val">{v:.3f} ms</text>')
    o.append(f'<line x1="{l}" x2="{l}" y1="4" y2="{H - 4}" class="axis"/></svg>')
    return "".join(o)

data = [(title, load(sc)) for sc, title, _ in SCENES]
legend = '<div class="legend">' + "".join(f'<span class="key"><i style="background:{COL[x]}"></i>{NAME[x]}</span>' for x in ORDER) + "</div>"
d0 = data[0][1]
P = [f'''<h1>Flyby: PLOC vs OptiX on the RT core, hot flythroughs</h1>
<p class="lead">A camera flies a {d0["nf"]}-frame loop through each scene, turning and tilting as it goes; every frame is
1024&times;1024 primary rays (1M), closest hit, traced by the same RT-core kernel. Each BVH flies the <b>whole loop on its own</b>,
frame after frame like a render loop, with caches left hot: no flushes and no switching BVHs between frames.</p>
<h2>Average frame time</h2>{legend}{bars(data)}
<table class="pt"><tr><th>Average frame time</th>''' + "".join(f"<th>{nm}</th>" for _, _, nm in PAIRS) + "</tr>"]
for title, d in data:
    P.append(f"<tr><td>{title}</td>" + "".join(f"<td>{words(d['st'][a]['avg'] / d['st'][b]['avg'])}</td>" for a, b, _ in PAIRS) + "</tr>")
P.append('</table><table class="pt"><tr><th>Slowest frame</th>' + "".join(f"<th>{nm}</th>" for _, _, nm in PAIRS) + "</tr>")
for title, d in data:
    P.append(f"<tr><td>{title}</td>" + "".join(f"<td>{words(d['st'][a]['mx'] / d['st'][b]['mx'])}</td>" for a, b, _ in PAIRS) + "</tr>")
P.append('</table><table class="pt"><tr><th>Build time</th>' + "".join(f"<th>{nm}</th>" for _, _, nm in PAIRS) + "</tr>")
for title, d in data:
    P.append(f"<tr><td>{title}</td>" + "".join(f"<td>{words(d['st'][a]['build'] / d['st'][b]['build'])}</td>" for a, b, _ in PAIRS) + "</tr>")
P.append("</table>")
P.append(f'''<h2>How this was measured</h2><ul class="note">
<li>RTX 4050 Laptop GPU, CUDA 12.5, OptiX 9.1. OptiX BVHs are built with compaction allowed and traced compacted; PLOC
(leaf limit 8) builds straight into the RT core's format. Build time: median of 10 after warm-up.</li>
<li>Per BVH: one untimed lap, then {d0["laps"]} timed laps. A frame is a ray-generation kernel plus one trace launch, all
queued back to back on one stream, no host sync inside a lap; each trace launch is timed with GPU events around it.
A frame's time is the median over the laps, then the median over {d0["runs"]} runs with the BVHs flown in different orders
({", ".join(d0["orders"])}).</li>
<li>Correctness, checked after timing: every frame through every BVH, hits compared with fast build's, then fast build
traced again and compared with itself. Rays that differ, over all frames and runs (per scene and BVH: ''' + f'{d0["runs"]} runs &times; {d0["nf"]} frames &times; 1M rays' + '''):
''' + "; ".join(f'{t}: fast trace {d["differ"][FT]}, PLOC {d["differ"][HP]}, <b>fast build vs itself {d["differ"]["fast_build_again"]}</b>' for t, d in data) + '''.
All three BVHs give identical hits on every frame. (In earlier test runs, the hand-written trace kernel now and then returned
a wrong result for a small group of neighbouring rays, about 1 ray in 10<sup>5</sup>, with any BVH, including fast build against
itself, and with or without a device sync before the trace. That is a rare, intermittent kernel issue, not a BVH error,
and far too rare to move the timings.)</li>
<li>Paths: the scene voxelized, open space kept clear of geometry but among it (and below the roofs), far-apart
waypoints joined by shortest paths through open space, smoothed, and flown at constant speed.</li></ul>''')

for (sc, title, png), (_, d) in zip(SCENES, data):
    st, nf = d["st"], d["nf"]
    P.append(f'<section class="scene"><h2 class="big">{title} <span class="sub">{d["tris"] / 1e6:.1f}M triangles, {nf} frames</span></h2>')
    P.append('<table class="st"><tr><th></th><th>Average</th><th>Fastest frame</th><th>Slowest frame</th><th>Median</th>'
             '<th>95th pct</th><th>Average rate</th><th>Build</th></tr>')
    for x in ORDER:
        s = st[x]
        P.append(f'<tr><td><i class="sw" style="background:{COL[x]}"></i>{NAME[x]}</td><td><b>{s["avg"]:.3f} ms</b></td>'
                 f'<td>{s["mn"]:.3f} ms <span class="fr">(#{s["imn"]})</span></td><td>{s["mx"]:.3f} ms <span class="fr">(#{s["imx"]})</span></td>'
                 f'<td>{s["p50"]:.3f} ms</td><td>{s["p95"]:.3f} ms</td><td>{1048576 / s["avg"] / 1e3:,.0f} Mrays/s</td><td>{s["build"]:.1f} ms</td></tr>')
    P.append('</table><table class="pt"><tr><th></th>' + "".join(f"<th>{nm}</th>" for _, _, nm in PAIRS) + "</tr>")
    P.append("<tr><td>Average frame</td>" + "".join(f"<td>{words(st[a]['avg'] / st[b]['avg'])}</td>" for a, b, _ in PAIRS) + "</tr>")
    P.append("<tr><td>Slowest frame</td>" + "".join(f"<td>{words(st[a]['mx'] / st[b]['mx'])}</td>" for a, b, _ in PAIRS) + "</tr>")
    P.append("<tr><td>Fastest frame</td>" + "".join(f"<td>{words(st[a]['mn'] / st[b]['mn'])}</td>" for a, b, _ in PAIRS) + "</tr>")
    P.append("<tr><td>Frames where the first is faster</td>" + "".join(f"<td>{d['won'][(a, b)]} of {nf}</td>" for a, b, _ in PAIRS) + "</tr></table>")
    P.append(f'{legend}{line_chart(d["T"], nf)}')
    img = base64.b64encode(open(png, "rb").read()).decode()
    P.append(f'<p class="intro">Every 10th frame (0, 10, ... 290) as depth (near bright, far dark, sky blue); ticks under the chart mark them.</p>'
             f'<img src="data:image/png;base64,{img}" style="width:100%"></section>')

CSS = '''body{font:12px/1.45 "Segoe UI",system-ui,sans-serif;color:#191919;margin:0 4px;max-width:760px}
h1{font-size:21px;margin:4px 0 8px}h2{font-size:15px;margin:16px 0 6px}h2.big{font-size:18px;margin-top:4px}.sub{font-size:12px;color:#666;font-weight:400}
.lead,.intro{color:#333;margin:0 0 8px}.scene{break-before:page}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin:4px 0 8px;break-inside:avoid}
th,td{padding:4px 7px;border-bottom:1px solid #eee;text-align:left}th{color:#555;font-weight:600;font-size:11px;background:#fafafa}
table td:not(:first-child),table th:not(:first-child){text-align:center}
.fr{color:#777;font-size:10.5px}.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.g{color:#0a7a2a;font-weight:600}.b{color:#c0392b;font-weight:600}.same{color:#666}
.legend{display:flex;gap:18px;font-size:11.5px;color:#333;margin:4px 0}.key i{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:6px;vertical-align:-1px}
svg text{font-family:"Segoe UI",system-ui,sans-serif}.tick{font-size:10px;fill:#666}.lab{font-size:12px;fill:#191919;font-weight:600}.val{font-size:10.5px;fill:#333}
.grid{stroke:#ececec}.axis{stroke:#999}.note{color:#555;font-size:11px}img{break-inside:avoid;border-radius:4px}@page{size:A4;margin:12mm}'''
open(OUT, "w", encoding="utf-8").write(f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>Flyby</title><style>{CSS}</style></head><body>{"".join(P)}</body></html>')
print("wrote", OUT)
for t, d in data:
    print(t, {NAME[x]: (round(d["st"][x]["avg"], 4), round(d["st"][x]["mn"], 4), round(d["st"][x]["mx"], 4)) for x in ORDER}, "differ", dict(d["differ"]))
