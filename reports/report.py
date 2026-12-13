# report2.py <results dir> <out.html>: H-PLOC vs OptiX fast build and fast trace as an HTML page
# (printed to PDF by headless Edge). Absolute values, one small bar chart per scene with all three
# builders, and every pairwise comparison in words. Per-scene numbers: median over runs (ratios
# taken inside each run, where all three trees are timed together); summaries: geometric means.
import sys, re, os, glob, math, html, collections as C

D, OUT = sys.argv[1], sys.argv[2]
FB, FT, HP = "optix_fast_build", "optix_fast_trace", "hploc"
ORDER = (FB, FT, HP)
NAME = {FB: "OptiX fast build", FT: "OptiX fast trace", HP: "PLOC (ours)"}
SHORT = {FB: "Fast build", FT: "Fast trace", HP: "PLOC"}
COL = {HP: "#257de0", FB: "#f47230", FT: "#00b894"}
PAIRS = [(HP, FB), (HP, FT), (FT, FB)]
PAIRNAME = {(HP, FB): "PLOC vs fast build", (HP, FT): "PLOC vs fast trace", (FT, FB): "Fast trace vs fast build"}
SCENES = [("sibenik", "Sibenik"), ("conference", "Conference"), ("sponza", "Sponza"), ("dragon", "Dragon"),
          ("buddha", "Buddha"), ("hairball", "Hairball"), ("bistro", "Bistro"), ("city4e6", "City"),
          ("sanmiguel", "San Miguel"), ("powerplant", "Power Plant")]
gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
def med(xs):
    xs = sorted(xs); n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2

def parse(f):
    r = {"tris": 0, "build": {}, "size": {}, "trace": C.defaultdict(dict), "differ": C.Counter()}
    for l in open(f):
        m = re.match(r"scene .*: (\d+) triangles", l)
        if m: r["tris"] = int(m[1])
        m = re.match(r"\s+(\S+)\s+[\d.]+ ms\s+.*?([\d.]+) MB", l)
        if m: r["size"][m[1]] = float(m[2])  # OptiX: the compacted size (listed first)
        m = re.match(r"\s+RESULT \S+ (\S+) (\S+) ([\d.]+) \+-[\d.]+ hits \d+ differ (\d+)", l)
        if m: r["trace"][m[1]][m[2]] = float(m[3]); r["differ"][m[2]] += int(m[4])
        m = re.match(r"BUILDRESULT \S+ (\S+) ([\d.]+)", l)
        if m: r["build"][m[1]] = float(m[2])
    return r

runs = C.defaultdict(list)
for f in sorted(glob.glob(os.path.join(D, "*_*.txt"))):
    r = parse(f)
    if r["build"] and r["trace"]: runs[os.path.basename(f).rsplit("_", 1)[0]].append(r)

def metric(r, m):  # m: "build", "size", or a ray-set name
    return r["build"] if m == "build" else r["size"] if m == "size" else r["trace"][m]
def val(key, m, t): return med([metric(r, m)[t] for r in runs[key]])
def ratio(key, m, a, b): return med([metric(r, m)[a] / metric(r, m)[b] for r in runs[key]])

keys = [k for k, _ in SCENES if k in runs]
names = dict(SCENES)
PPV = list(runs["ppviews"][0]["trace"]) if "ppviews" in runs else []

def words(r, kind):
    """r = A / B. 'faster' means A takes that much less time (r = 0.74 -> 26% faster)."""
    good, bad = ("smaller", "larger") if kind == "size" else ("faster", "slower")
    p = (1 - r) * 100 if r < 1 else (r - 1) * 100
    if p < 0.5: return '<span class="same">same</span>'
    return f'<span class="{"g" if r < 1 else "b"}">{p:.0f}% {good if r < 1 else bad}</span>'
def words1(r, kind):
    good, bad = ("smaller", "larger") if kind == "size" else ("faster", "slower")
    p = (1 - r) * 100 if r < 1 else (r - 1) * 100
    if p < 0.05: return "same"
    return f"{p:.1f}% {good if r < 1 else bad}"
fmt = lambda v: f"{v:.3f}" if v < 1 else f"{v:.2f}" if v < 10 else f"{v:.1f}" if v < 100 else f"{v:.0f}"

# ---------------------------------------------------------------- one scene's three bars
def card(title, vals, unit, sub=""):
    W, H, top, bot = 150, 160, 40, 34
    mx = max(vals.values()) * 1.18
    bw, gap = 30, 12
    x0 = (W - (3 * bw + 2 * gap)) / 2
    Y = lambda v: H - bot - (v / mx) * (H - top - bot)
    o = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{html.escape(title)}">',
         f'<text x="{W / 2}" y="13" class="ct" text-anchor="middle">{html.escape(title)}</text>']
    if sub: o.append(f'<text x="{W / 2}" y="24" class="cs" text-anchor="middle">{html.escape(sub)}</text>')
    o.append(f'<line x1="6" x2="{W - 6}" y1="{H - bot}" y2="{H - bot}" class="axis"/>')
    for i, t in enumerate(ORDER):
        x, y = x0 + i * (bw + gap), Y(vals[t])
        h = H - bot - y
        # rounded top only: a rect plus a square-cornered patch at the baseline
        o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{h:.1f}" rx="3" fill="{COL[t]}"/>')
        if h > 4: o.append(f'<rect x="{x:.1f}" y="{H - bot - 4:.1f}" width="{bw}" height="4" fill="{COL[t]}"/>')
        o.append(f'<text x="{x + bw / 2:.1f}" y="{y - 4:.1f}" class="cv" text-anchor="middle">{fmt(vals[t])}</text>')
        o.append(f'<text x="{x + bw / 2:.1f}" y="{H - bot + 13}" class="cl" text-anchor="middle">{"FB" if t == FB else "FT" if t == FT else "PLOC"}</text>')
    o.append(f'<text x="{W / 2}" y="{H - 6}" class="cs" text-anchor="middle">{unit}</text></svg>')
    return "".join(o)

def legend():
    ab = {FB: " <span class=\"ab\">(FB)</span>", FT: " <span class=\"ab\">(FT)</span>", HP: ""}
    return '<div class="legend">' + "".join(f'<span class="key"><i style="background:{COL[t]}"></i>{NAME[t]}{ab[t]}</span>' for t in ORDER) + "</div>"

def pair_table(rows, kind, first="Scene"):
    """rows: [(label, {pair: ratio})] -> per-pair words, plus the geomean row."""
    o = [f'<table class="pt"><tr><th>{first}</th>' + "".join(f"<th>{PAIRNAME[p]}</th>" for p in PAIRS) + "</tr>"]
    for lab, rr in rows:
        o.append(f"<tr><td>{html.escape(lab)}</td>" + "".join(f"<td>{words(rr[p], kind)}</td>" for p in PAIRS) + "</tr>")
    o.append('<tr class="tot"><td>Average (geomean)</td>' + "".join(f"<td>{words(gm([rr[p] for _, rr in rows]), kind)}</td>" for p in PAIRS) + "</tr>")
    wins = lambda p: sum(rr[p] < 1 for _, rr in rows)
    o.append('<tr class="wins"><td>First one wins in</td>' + "".join(f"<td>{wins(p)} of {len(rows)}</td>" for p in PAIRS) + "</tr></table>")
    return "".join(o)

def section(title, intro, m, kind, unit):
    cards = "".join(card(names[k], {t: val(k, m, t) for t in ORDER}, unit, f"{runs[k][0]['tris'] / 1e6:.2f}M tris") for k in keys)
    rows = [(names[k], {p: ratio(k, m, *p) for p in PAIRS}) for k in keys]
    return (f'<section><h2>{title}</h2><p class="intro">{intro}</p>{legend()}<div class="grid">{cards}</div>'
            f'{pair_table(rows, kind)}</section>')

# ---------------------------------------------------------------- summary numbers
def overall(m_list, a, b):
    return gm([ratio(k, m, a, b) for k in keys for m in m_list])
METRICS = [("Build time", ["build"], "time"), ("BVH size", ["size"], "size"), ("Trace, camera rays", ["camera"], "time"),
           ("Trace, orthographic rays", ["ortho"], "time"), ("Trace, all rays", ["camera", "ortho"], "time")]
ppr = lambda a, b: gm([ratio("ppviews", v, a, b) for v in PPV])

P = [f'''<h1>PLOC vs OptiX on the RTX 4050 RT core</h1>
<p class="lead">Three BVH builders over the same triangles: <b>OptiX fast build</b> and <b>OptiX fast trace</b> (OptiX 9.1's two
build preferences), and <b>PLOC (ours)</b>, a GPU H-PLOC builder that writes the RT core's 12-wide format directly (leaf
limit 8). All three are traced by the same RT-core kernel. {len(keys)} scenes, 1M camera and 1M orthographic rays each,
plus 60 camera views inside and around Power Plant. Each scene was measured in all 6 orders of the three builders.</p>
<p class="lead">How to read the comparisons: <b>"PLOC vs fast build: 26% faster"</b> means PLOC takes 26% less time than fast
build. <b>Smaller</b> is less memory. Green is better for the first-named builder, red is worse.</p>''']

P.append('<h2>At a glance</h2><table class="pt big"><tr><th></th>' + "".join(f"<th>{PAIRNAME[p]}</th>" for p in PAIRS) + "</tr>")
for lab, ms, kind in METRICS:
    P.append(f"<tr><td>{lab}</td>" + "".join(f"<td>{words(overall(ms, *p), kind)}</td>" for p in PAIRS) + "</tr>")
if PPV:
    P.append('<tr><td>Trace, Power Plant 60 views</td>' + "".join(f"<td>{words(ppr(*p), 'time')}</td>" for p in PAIRS) + "</tr>")
P.append("</table><p class=\"note\">Averages are geometric means over the scenes (the trace rows over every scene and ray set).</p>")

# headline sentences
hb, hs, ht = overall(["build"], HP, FB), overall(["size"], HP, FB), overall(["camera", "ortho"], HP, FB)
tb, ts, tt = overall(["build"], HP, FT), overall(["size"], HP, FT), overall(["camera", "ortho"], HP, FT)
P.append(f'''<ul class="take">
<li><b>Against fast build</b>, PLOC builds {words1(hb, "time")}, is {words1(hs, "size")}, and traces {words1(ht, "time")} on average.</li>
<li><b>Against fast trace</b>, PLOC builds {words1(tb, "time")}, is {words1(ts, "size")}, and traces {words1(tt, "time")} on average:
about the same trace speed for much cheaper builds.</li>
<li><b>Fast trace vs fast build</b>: OptiX's fast trace builds {words1(overall(["build"], FT, FB), "time")} and traces
{words1(overall(["camera", "ortho"], FT, FB), "time")}.</li>
<li><b>Weak spot:</b> Power Plant, a scene that mixes huge and tiny triangles. There fast trace is
{words1(1 / ppr(HP, FT), "time")} than PLOC over the 60 views.</li></ul>''')

P.append(section("Build time", "Time to build the BVH (median of 10 builds). Lower is better.", "build", "time", "ms"))
P.append(section("BVH size", "Memory of the finished BVH. OptiX sizes are after compaction (compaction time not counted); "
                 "PLOC's output is compact as built. Lower is better.", "size", "size", "MB"))
P.append(section("Trace time: camera rays", "1M primary rays from a camera inside or in front of the scene, closest hit. Lower is better.",
                 "camera", "time", "ms"))
P.append(section("Trace time: orthographic rays", "1M parallel rays through the whole scene, closest hit. Lower is better.",
                 "ortho", "time", "ms"))

if PPV:
    groups = C.OrderedDict()
    for v in PPV: groups.setdefault(v.split("@")[0], []).append(v)
    gname = lambda g: g.replace("_fov", " fov ").replace("_", " ")
    cards = "".join(card(gname(g), {t: gm([val("ppviews", v, t) for v in vs]) for t in ORDER}, "ms",
                         f"{len(vs)} views") for g, vs in groups.items())
    rows = [(f"{gname(g)} ({len(vs)})", {p: gm([ratio("ppviews", v, *p) for v in vs]) for p in PAIRS}) for g, vs in groups.items()]
    P.append(f'''<section><h2>Power Plant: 60 camera views</h2><p class="intro">12.8M triangles. 26 views from outside ("far")
and 34 from inside the plant ("in"), 1M rays each, grouped by camera position; each chart shows a group's average trace time.
Lower is better.</p>{legend()}<div class="grid">{cards}</div>{pair_table(rows, "time", "View group")}</section>''')

# absolute table + method
P.append('<section><h2>All numbers</h2><table class="abs"><tr><th rowspan="2">Scene</th><th rowspan="2">Triangles</th>'
         '<th colspan="3">Build (ms)</th><th colspan="3">Size (MB)</th><th colspan="3">Camera trace (ms)</th><th colspan="3">Ortho trace (ms)</th></tr><tr>'
         + "<th>FB</th><th>FT</th><th>PLOC</th>" * 4 + "</tr>")
for k in keys:
    row = f"<tr><td>{names[k]}</td><td>{runs[k][0]['tris'] / 1e6:.2f}M</td>"
    for m in ("build", "size", "camera", "ortho"):
        v = {t: val(k, m, t) for t in ORDER}
        b = min(v, key=v.get)
        row += "".join(f'<td{" class=best" if t == b else ""}>{fmt(v[t])}</td>' for t in ORDER)
    P.append(row + "</tr>")
P.append('</table><p class="note">FB = OptiX fast build, FT = OptiX fast trace. Bold = lowest of the three. Medians over runs.</p>')
dif = {t: sum(r["differ"][t] for k in runs for r in runs[k]) for t in (FT, HP)}
nruns = len(runs[keys[0]])
P.append(f'''<h2>How this was measured</h2><ul class="note">
<li>RTX 4050 Laptop GPU (20 SMs, 6 GB), CUDA 12.5, OptiX 9.1. Every scene was run {nruns} times, once in each possible order of
the three builders (which one is built and traced first, second, third), so no builder is favored by its position.
Per-scene numbers are medians over those runs, and every comparison is taken inside a run, where the three trees are timed side by side.</li>
<li>Warm-up: before anything is timed, each builder builds once on a slice of the scene, which triggers one-time driver and
OptiX setup. Then each builder in turn does one full untimed build followed by 10 timed builds (median), each after a 256 MB L2
flush, with GPU clocks warmed first. Buffers are allocated outside the timing.</li>
<li>OptiX trees are built with compaction allowed and traced compacted, as an application would ship them. Compaction time
(0.2-7 ms) is not counted as build time. PLOC's output is compact as built.</li>
<li>One builder holds its working memory at a time. Each frees its temporary buffers before the next one starts, so the
6 GB card never fills up (at least 780 MB stayed free on the largest scene). When it did fill up in an earlier version of the
benchmark, Windows moved buffers to system memory and one tree's traces slowed down by 85%.</li>
<li>Traces: closest hit, 20 launches per tree interleaved in rotating order (median), one at a time on one stream, each after
an L2 flush. No top-level structure for any tree: each BVH is traced from its root by the same patched kernel.</li>
<li>Correctness, checked against fast build's hits on every ray: differing rays summed over all ray sets and runs: fast trace
{dif[FT]}, PLOC {dif[HP]}. All of them come from one Power Plant view in one run, where all three trees differed by the same 15 rays,
including fast build against itself: the reference trace was at fault (an intermittent trace-side glitch seen on every tree
type in this project). Every other ray set: 0.</li></ul></section>''')

CSS = '''body{font:12px/1.45 "Segoe UI",system-ui,sans-serif;color:#191919;margin:0 4px;max-width:760px}
h1{font-size:22px;margin:4px 0 8px}h2{font-size:16px;margin:4px 0 6px}.lead{color:#333;margin:0 0 8px}
section{break-before:page}.intro{color:#444;margin:0 0 6px}
.grid{display:grid;grid-template-columns:repeat(5,150px);gap:6px 4px;justify-content:space-between;margin:6px 0 10px}
.grid svg{border:1px solid #ececec;border-radius:6px}
.ct{font-size:11.5px;font-weight:600;fill:#191919}.cs{font-size:9.5px;fill:#666}.cv{font-size:10px;fill:#191919;font-variant-numeric:tabular-nums}
.cl{font-size:9.5px;fill:#444}.axis{stroke:#bbb;stroke-width:1}svg text{font-family:"Segoe UI",system-ui,sans-serif}
.legend{display:flex;gap:18px;font-size:11.5px;color:#333;margin:4px 0}.key i{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.ab{color:#777}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin:4px 0;break-inside:avoid}
th,td{padding:3.5px 7px;border-bottom:1px solid #eee;text-align:left}th{color:#555;font-weight:600;font-size:11px;background:#fafafa}
table.pt td:not(:first-child),table.pt th:not(:first-child){text-align:center}
table.big td{padding:6px 8px;font-size:12.5px}tr.tot td{font-weight:600;border-top:1.5px solid #ccc}tr.wins td{color:#666;font-size:10.5px}
.g{color:#0a7a2a;font-weight:600}.b{color:#c0392b;font-weight:600}.same{color:#666}
table.abs td,table.abs th{padding:3px 4px;font-size:10.5px;text-align:right}table.abs td:first-child,table.abs th:first-child{text-align:left}
table.abs th[colspan]{text-align:center;border-bottom:1px solid #ccc}td.best{font-weight:700}
ul.take{margin:8px 0 0 0;padding-left:18px}ul.take li{margin:4px 0}.note{color:#555;font-size:11px}
@page{size:A4;margin:13mm 12mm}'''
open(OUT, "w", encoding="utf-8").write(f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>PLOC vs OptiX</title><style>{CSS}</style></head><body>{"".join(P)}</body></html>')
print("wrote", OUT)
