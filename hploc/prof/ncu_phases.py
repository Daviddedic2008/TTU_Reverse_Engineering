# ncu_phases.py <report>...: collapseKernel's PC samples by phase. Inlined helpers (dedup, widths, shuffles...) count for the phase of the instruction before them.
import collections, sys
sys.path.insert(0, r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2024.3.2\extras\python")
import ncu_report
PH = [(0, "start"), (179, "wait for work"), (214, "choose children"), (268, "hand out work"), (301, "gather leaf triangles"), (336, "prefetch vertices"), (357, "load vertices"), (374, "assemble blocks"), (411, "fit check loop"), (451, "write blocks"), (470, "replay (rare)"), (499, "encode node"), (547, "write node"), (560, "?")]
HELP = {"dedup": (118, 141), "widths": (142, 149), "Packer.start": (102, 117), "bit writes": (82, 88), "Starts": (24, 71), "exponent": (90, 100), "shuffles": (73, 81)}
def helper(f, l):
    if f != "collapse.cuh": return f
    return next((h for h, (a, b) in HELP.items() if a <= l <= b), None) if l < 150 else None  # line 150 on: the kernel
def phase(l): return [p for a, p in PH if a <= l][-1]
P = "smsp__pcsamp_warps_issue_stalled_"
GRP = {"memory load": ("long_scoreboard", "lg_throttle"), "shared memory": ("short_scoreboard",), "issue / arithmetic": ("selected", "math_pipe_throttle", "not_selected", "wait", "dispatch_stall", "other_wait"), "sync": ("barrier", "membar", "sync_wait"), "tex": ("tex_throttle",), "branch / instr. fetch": ("branch_resolving", "no_instructions", "imc_miss"), "sleep": ("sleeping",)}
for path in sys.argv[1:]:
    a = ncu_report.load_report(path).range_by_idx(0).action_by_idx(0); A = collections.defaultdict(collections.Counter)
    for m in a.metric_names():
        if not (m in ("smsp__pcsamp_sample_count", "inst_executed") or m.startswith(P) and not m.endswith("_not_issued")): continue
        x = a.metric_by_name(m)
        if not x.has_correlation_ids(): continue
        c = x.correlation_ids()
        for i in range(x.num_instances()): A[c.as_uint64(i)][m.replace(P, "").replace("smsp__pcsamp_", "")] += x.as_uint64(i)
    T, H, cur = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter), "wait for work"; L = collections.defaultdict(collections.Counter)
    for ad in sorted(A):
        s = a.source_info(ad); f, l = (s.file_name().replace("\\", "/").split("/")[-1], s.line()) if s else ("?", 0); h = helper(f, l)
        if h is None: cur = phase(l)
        T[cur].update(A[ad]); H[cur, h or "own code"].update(A[ad]); L[f, l].update(A[ad])
    S = sum(t["sample_count"] for t in T.values()); I = sum(t["inst_executed"] for t in T.values()); allk = collections.Counter()
    for t in T.values(): allk.update(t)
    known = {k for g in GRP.values() for k in g}; other = {k: v for k, v in allk.items() if k not in known | {"sample_count", "inst_executed"} and v}
    print(f"\n== {path.split('/')[-1]}: {S} samples, {I/1e6:.1f} M warp instructions; unlisted {other}")
    print("   total: " + "  ".join(f"{g} {100*sum(allk[k] for k in ks)/S:.1f}%" for g, ks in GRP.items()))
    for p, t in sorted(T.items(), key=lambda x: -x[1]["sample_count"]):
        n = t["sample_count"] or 1
        print(f"{p:22s} time {100*n/S:5.1f}%  instr {100*t['inst_executed']/I:5.1f}% | " + "  ".join(f"{g} {100*sum(t[k] for k in ks)/n:.0f}%" for g, ks in GRP.items() if sum(t[k] for k in ks) > .05 * n) + " | " + ", ".join(f"{h} {100*v['sample_count']/S:.1f}" for (q, h), v in sorted(H.items(), key=lambda x: -x[1]["sample_count"]) if q == p and v["sample_count"] > .007 * S))
    print("   hottest lines: " + ", ".join(f"{f.split('.')[0]}:{l} {100*c['sample_count']/S:.1f}%" for (f, l), c in sorted(L.items(), key=lambda x: -x[1]["sample_count"])[:18]))
