# ncu_lines.py <report>...: PC samples of a kernel by source line and stall reason, from an Nsight Compute report -> <report>.json
import collections, json, sys
sys.path.insert(0, r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2024.3.2\extras\python")
import ncu_report
for path in sys.argv[1:]:
    a = ncu_report.load_report(path).range_by_idx(0).action_by_idx(0); R = collections.defaultdict(lambda: collections.Counter()); names = [m for m in a.metric_names()]
    st = [m for m in names if m.startswith("smsp__pcsamp_warps_issue_stalled") or m == "smsp__pcsamp_sample_count" or m == "inst_executed"]
    for m in st:
        x = a.metric_by_name(m)
        if not x.num_instances() or not x.has_correlation_ids(): continue
        ids = x.correlation_ids()
        for i in range(x.num_instances()):
            v = x.as_uint64(i)
            if not v: continue
            s = a.source_info(ids.as_uint64(i)); k = f"{s.file_name().replace(chr(92), '/').split('/')[-1]}:{s.line()}" if s else "?"
            R[k][m.replace("smsp__pcsamp_warps_issue_stalled_", "").replace("smsp__pcsamp_", "")] += v
    json.dump({"name": a.name(), "lines": R}, open(path + ".json", "w")); print(path, a.name(), sum(c["sample_count"] for c in R.values()), "samples", len(R), "lines", [m for m in st][:40])
