"""ttu_layouts: try TTUST word layouts and report which rays the TTU accepts.

For each layout it runs ttu_host once (patched cubin, enc7 root), then reports:
  - the 0x300 status histogram,
  - which rays leave the default 'e0000019' status, and the simplest sign rule that explains
    them (sign of each ray field, e.g. "oy>0 & dy>0"),
  - the usual metrics line (expected vs TTU hits, t/prim matches, cycles).
All output is appended to build/layouts.log.

  python ttu_layouts.py                    run the built-in experiment list
  python ttu_layouts.py "0x40=ox,oy,oz,tmin 0x50=dx,dy,dz,tmax" ...   run your own layouts
"""
import collections
import itertools
import json
import re
import struct
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
EXE, CUBIN = BUILD / "ttu_host.exe", BUILD / "ttu_kernel.cubin.patched"
FIELDS = ["ox", "oy", "oz", "dx", "dy", "dz"]
# 0x40/0x50 word 1 = tmin/tmax (found by the layout experiments, not word 3 as the slides say)
DEFAULT = {"0x0": "0,0,0,0", "0x40": "ox,0.0,oy,oz", "0x50": "dx,1.0e30,dy,dz", "0x80": "0,0,0,0",
           "0x100": "root", "0x180": "0,0,0,0"}

EXPERIMENTS = [
    "",                                              # baseline (slides' layout)
    "0x40=ox,1.0,oz,tmin",                           # force oy > 0
    "0x50=dx,1.0,dz,tmax",                           # force dy > 0
    "0x40=ox,1.0,oz,tmin 0x50=dx,1.0,dz,tmax",       # both
    "0x40=ox,-oy,oz,tmin",                           # flip oy sign
    "0x50=dx,-dy,dz,tmax",                           # flip dy sign
    "0x40=oy,ox,oz,tmin",                            # swap words 0/1 of origin
    "0x50=dy,dx,dz,tmax",                            # swap words 0/1 of direction
    "0x40=ox,oy,oz,tmax",                            # tmax in the origin slot
    "0x40=ox,oy,oz,tmin 0x50=dx,dy,dz,1.0",          # small tmax
]


def run(layout, rays=2048, scene="random1000"):
    slots = dict(DEFAULT)
    rtype = "0x03"
    for t in layout.split():
        k, v = t.split("=", 1)
        if k == "type":          # top byte of the root slot's word 3
            rtype = v
            continue
        slots[hex(int(k, 0))] = v
    cmd = [str(EXE), str(CUBIN), scene, "--rays", str(rays), "--root", "enc7", "--root-type", rtype, "--show", str(rays),
           "--dump-rays", str(BUILD / "rays.bin")]
    for k in sorted(slots, key=lambda x: int(x, 16)):
        cmd += ["--st", f"{k}={slots[k]}"]
    cmd += ["--ld", "0x300", "--ld", "0x310", "--ld", "0x380"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if p.returncode:
        return {"error": (p.stdout + p.stderr)[-400:]}
    status, summary = {}, None
    for line in p.stdout.splitlines():
        m = re.match(r"\s+ray\s+(\d+):\s+\[0x300\] (\w+) (\w+) (\w+) (\w+)", line)
        if m:
            status[int(m[1])] = " ".join(m.group(2, 3, 4, 5))
        if line.startswith("summary: "):
            summary = json.loads(line[9:])
    b = (BUILD / "rays.bin").read_bytes()
    R = [struct.unpack_from("<6f", b, 24 + 24 * i) for i in range(rays)]
    return {"status": status, "rays": R, "summary": summary}


def sign_rule(R, good):
    """Smallest conjunction of field-sign conditions that matches 'good' exactly (up to 3 terms)."""
    terms = [(f, s) for f in range(6) for s in (1, -1)]
    n = len(R)
    best = None
    for k in (1, 2, 3):
        for combo in itertools.combinations(terms, k):
            if len({f for f, _ in combo}) < k:
                continue
            pred = {i for i in range(n) if all(R[i][f] * s > 0 for f, s in combo)}
            err = len(pred ^ good)
            if best is None or err < best[0]:
                best = (err, " & ".join(f"{FIELDS[f]}{'>' if s > 0 else '<'}0" for f, s in combo))
        if best and best[0] == 0:
            break
    return best


def main():
    layouts = sys.argv[1:] or EXPERIMENTS
    log = open(BUILD / "layouts.log", "a")
    log.write(f"\n# {datetime.now():%Y-%m-%d %H:%M:%S}\n")
    for lay in layouts:
        r = run(lay)
        head = f"layout [{lay or 'baseline'}]"
        if "error" in r:
            out = f"{head}\n  ERROR {r['error']}"
        else:
            st, s = r["status"], r["summary"]
            hist = collections.Counter(st.values()).most_common(5)
            good = {i for i, v in st.items() if not v.endswith("e0000019")}
            rule = sign_rule(r["rays"], good)
            out = (f"{head}\n  0x300 statuses: {hist}\n"
                   f"  accepted (not e0000019): {len(good)} rays; best sign rule: {rule[1]} ({rule[0]} rays off)\n"
                   f"  expected hits {s['expected_hits']}  tp/fp/fn {s['tp']}/{s['fp']}/{s['fn']}  "
                   f"t_match {s['t_match']}  prim_match {s['prim_match']}  cyc mean {s['cyc_mean']} "
                   f"(hit {s['cyc_mean_hit']}, miss {s['cyc_mean_miss']})  0x380 {s.get('first_0x380', '-')}")
        print(out)
        log.write(out + "\n")
        log.flush()


if __name__ == "__main__":
    main()
