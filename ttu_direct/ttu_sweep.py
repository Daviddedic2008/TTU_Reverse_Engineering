"""ttu_sweep: sweep the unknown TTUST control bits and log what changes the RT core's behaviour.

Each candidate XORs a mask into the base value of one TTUST slot (base = ttu_direct defaults:
control slots 0, root in 0x100 words 0-1). All candidates run in one ttu_host process (fast); if a
candidate faults or trips the watchdog, it is logged and the host is restarted after it.

  python ttu_sweep.py bits                       every single bit of 0x0, 0x80, 0x180 and 0x100 w2-w3
  python ttu_sweep.py bits --slots 0x80          only one slot
  python ttu_sweep.py bytes --bytes 0x0:3,0x80:0 all 255 values of byte 3 of slot 0x0 and byte 0 of 0x80
  python ttu_sweep.py bytes --from-bits LOG      byte sweeps of every byte a bit sweep found interesting

Per run it logs (runs.jsonl): CPU-expected intersections, the TTU's hit guess (tp/fp/fn), rays whose
result word equals the CPU hit distance / primId, rays changed vs the baseline, kernel time (ms),
per-ray cycles before TTUOPEN -> first use of the results (mean, min, max, hit vs miss rays).
Node visits cannot be read directly; cycles are the proxy (EoSS paper: latency steps per tree level).
interesting.log gets every run that differs from the baseline in any way, plus faults/hangs.
"""

import argparse
import json
import subprocess
import sys
import threading
import queue
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
EXE = BUILD / "ttu_host.exe"
PATCHED = BUILD / "ttu_kernel.cubin.patched"

ST_DEFAULT = ["0x0=0,0,0,0", "0x40=ox,0.0,oy,oz", "0x50=dx,1.0e30,dy,dz", "0x80=0,0,0,0", "0x100=root", "0x180=0,0,0,0"]
LD_DEFAULT = ["0x300", "0x310", "0x380"]
# sweepable (slot, word) pairs: whole control slots + upper half of the root slot
SWEEP_WORDS = {0x0: [0, 1, 2, 3], 0x80: [0, 1, 2, 3], 0x180: [0, 1, 2, 3], 0x100: [2, 3]}


def mask(slot, word, value):
    w = [0, 0, 0, 0]
    w[word] = value
    return f"{slot:#x}=" + ",".join(f"{x:#x}" for x in w)


def bit_candidates(slots):
    for s in slots:
        for w in SWEEP_WORDS[s]:
            for b in range(32):
                yield f"s{s:x}_w{w}_b{b:02d}", mask(s, w, 1 << b)


def byte_candidates(pairs):
    for s, byte in pairs:
        w, sh = byte // 4, (byte % 4) * 8
        for v in range(1, 256):
            yield f"s{s:x}_B{byte:02d}_{v:02x}", mask(s, w, v << sh)


def device_addrs(a, out):
    """Run the host with an empty sweep to learn the BLAS addresses (cudaMalloc is deterministic
    in a fresh process; every later run re-checks them)."""
    empty = out / "empty.txt"
    empty.write_text("")
    r = subprocess.run(host_cmd(a, empty), capture_output=True, text=True, timeout=120)
    for line in r.stdout.splitlines():
        if line.startswith("ADDR "):
            return {k: int(v, 16) for k, v in (t.split("=") for t in line[5:].split())}
    sys.exit("could not read device addresses:\n" + r.stdout[-2000:] + r.stderr[-2000:])


def root_candidates(addr, types, shifts):
    """Absolute 0x100 slot values, expressed as XOR masks against the base (root in w0-1, w2=w3=0)."""
    base = [addr["root"] & 0xFFFFFFFF, addr["root"] >> 32, 0, 0]
    targets = {"complet": addr["complet"], "buf": addr["buf"], "leaf": addr["leaf"], "handle": addr["buf"] + 0xc}
    for ty in types:
        for tname, t in targets.items():
            for sh in shifts:
                v = t >> sh
                placements = {
                    "w01": [v & 0xFFFFFFFF, v >> 32, 0, ty << 24],
                    "w23": [0, 0, v & 0xFFFFFFFF, (ty << 24) | ((v >> 32) & 0xFFFFFF)],
                }
                for pname, w in placements.items():
                    m = [x ^ b for x, b in zip(w, base)]
                    yield (f"ty{ty:02x}_{tname}_sh{sh}_{pname}",
                           "0x100=" + ",".join(f"{x:#x}" for x in m), w)


def host_cmd(a, sweep_file):
    cmd = [EXE, PATCHED, a.scene, "--rays", a.rays, "--root", a.root, "--sweep", sweep_file]
    for s in ST_DEFAULT:
        cmd += ["--st", s]
    for s in LD_DEFAULT:
        cmd += ["--ld", s]
    return [str(c) for c in cmd]


def reader(proc, q):
    for line in proc.stdout:
        q.put(line.rstrip("\n"))
    q.put(None)


def interesting(r, base):
    """Reasons a run differs from the baseline (empty = boring)."""
    if r.get("status") != "ok":
        return [r.get("status", "?") + ": " + r.get("error", "")]
    why = []
    if r["changed_vs_base"]:
        why.append(f"{r['changed_vs_base']} rays changed ({r['changed_on_hit_rays']} on CPU-hit rays)")
    if r["t_match"]:
        why.append(f"t_match {r['t_match']}")
    if r["prim_match"]:
        why.append(f"prim_match {r['prim_match']}")
    if r["tp"] != base["tp"] or r["fp"] != base["fp"]:
        why.append(f"hit guess tp/fp/fn {r['tp']}/{r['fp']}/{r['fn']} (base {base['tp']}/{base['fp']}/{base['fn']})")
    for k in ("cyc_mean", "cyc_mean_hit", "cyc_mean_miss"):
        if base[k] and abs(r[k] - base[k]) > 0.10 * base[k]:
            why.append(f"{k} {r[k]} vs {base[k]}")
    if base["ms"] and abs(r["ms"] - base["ms"]) > max(0.5 * base["ms"], 0.05):
        why.append(f"ms {r['ms']:.3f} vs {base['ms']:.3f}")
    for k, v in r.items():
        if k.startswith("patterns_") and v != base.get(k):
            why.append(f"{k} {v} vs {base.get(k)}")
        if k.startswith("first_0x") and v != base.get(k):
            why.append(f"{k} = {v}")
    return why


def build(a):
    r = subprocess.run([sys.executable, str(HERE / "ttu_direct.py"), a.scene, "--build-only"]
                       + sum([["--st", s] for s in ST_DEFAULT], []) + sum([["--ld", s] for s in LD_DEFAULT], []),
                       capture_output=True, text=True)
    if r.returncode:
        print(r.stdout, r.stderr)
        sys.exit("build failed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["bits", "bytes", "root"])
    ap.add_argument("--types", default="0x03", help="root mode: values of 0x100 byte 15 to try")
    ap.add_argument("--shifts", default="0,3,4,5,6,7,8,12", help="root mode: right shifts of the address")
    ap.add_argument("--max-faults", type=int, default=10, help="stop after this many faults/crashes")
    ap.add_argument("--slots", default="0x0,0x80,0x180,0x100", help="bits mode: slots to sweep")
    ap.add_argument("--bytes", help="bytes mode: SLOT:BYTE,... (BYTE 0-15 within the 16-byte slot)")
    ap.add_argument("--from-bits", help="bytes mode: take the bytes from a bit sweep's runs.jsonl")
    ap.add_argument("--scene", default="random1000")
    ap.add_argument("--rays", type=int, default=2048)
    ap.add_argument("--root", default="enc7")
    ap.add_argument("--timeout", type=float, default=30, help="seconds without output = hang")
    ap.add_argument("--no-build", action="store_true")
    a = ap.parse_args()

    out = BUILD / "sweeps" / f"{datetime.now():%Y%m%d_%H%M%S}_{a.mode}"
    out.mkdir(parents=True)
    absolute = {}
    if a.mode == "bits":
        cands = list(bit_candidates([int(s, 0) for s in a.slots.split(",")]))
    elif a.mode == "root":
        if not a.no_build:
            build(a)
            a.no_build = True
        addr = device_addrs(a, out)
        print("device addresses:", {k: hex(v) for k, v in addr.items()})
        rc = list(root_candidates(addr, [int(t, 0) for t in a.types.split(",")], [int(s) for s in a.shifts.split(",")]))
        cands = [(i, m) for i, m, _ in rc]
        absolute = {i: ",".join(f"{x:#010x}" for x in w) for i, _, w in rc}
    else:
        pairs = []
        if a.bytes:
            for t in a.bytes.split(","):
                s, b = t.split(":")
                pairs.append((int(s, 0), int(b, 0)))
        if a.from_bits:
            for line in Path(a.from_bits).read_text().splitlines():
                r = json.loads(line)
                if r.get("interesting") and r["id"].startswith("s") and "_b" in r["id"]:
                    s, w, b = r["id"].split("_")
                    pairs.append((int(s[1:], 16), int(w[1:]) * 4 + int(b[1:]) // 8))
        pairs = sorted(set(pairs))
        if not pairs:
            sys.exit("bytes mode: give --bytes or --from-bits")
        print("byte sweeps:", ", ".join(f"{s:#x}:{b}" for s, b in pairs))
        cands = list(byte_candidates(pairs))

    if not a.no_build:
        build(a)

    runs_f = open(out / "runs.jsonl", "w")
    log_f = open(out / "interesting.log", "w")
    print(f"{len(cands)} candidates -> {out}")
    log_f.write(f"# {a.mode} sweep, scene {a.scene}, {a.rays} rays, root {a.root}, {len(cands)} candidates\n")
    masks = dict(cands)

    base = None
    todo = [c[0] for c in cands]
    n_int = n_fault = 0
    t_start = time.time()
    while todo and n_fault < a.max_faults:
        sweep_file = out / "pending.txt"
        sweep_file.write_text("".join(f"{i} {masks[i]}\n" for i in todo))
        proc = subprocess.Popen(host_cmd(a, sweep_file), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        q = queue.Queue()
        threading.Thread(target=reader, args=(proc, q), daemon=True).start()
        current, tail = None, []
        while True:
            try:
                line = q.get(timeout=a.timeout)
            except queue.Empty:
                proc.kill()
                line = None
                tail.append("TIMEOUT (no output)")
            if line is None:
                break
            if line.startswith("BEGIN "):
                current = line[6:]
            elif line.startswith("RESULT "):
                r = json.loads(line[7:])
                r["mask"] = masks.get(r["id"], "")
                if r["id"] in absolute:
                    r["value_0x100"] = absolute[r["id"]]
                if r["id"] == "base":
                    if base is None:
                        base = r
                        log_f.write(f"BASELINE {json.dumps(r)}\n")
                        print(f"baseline: expected hits {r.get('expected_hits')}, tp/fp/fn {r.get('tp')}/{r.get('fp')}/{r.get('fn')}, "
                              f"cyc mean {r.get('cyc_mean')}, {r.get('ms', 0):.3f} ms, top {r.get('top')}")
                        if r.get("status") != "ok":
                            sys.exit("baseline failed: " + r.get("error", ""))
                    current = None
                    continue
                why = interesting(r, base)
                r["interesting"] = why
                runs_f.write(json.dumps(r) + "\n"); runs_f.flush()
                if r.get("status") != "ok":
                    n_fault += 1
                if why:
                    n_int += 1
                    msg = f"{r['id']:16s} {r['mask']:42s} " + "; ".join(why)
                    log_f.write(msg + "\n"); log_f.flush()
                    print("  *", msg)
                todo.remove(r["id"])
                current = None
            elif line == "DONE":
                pass
            elif line.startswith("ADDR ") and a.mode == "root":
                now = {k: int(v, 16) for k, v in (t.split("=") for t in line[5:].split())}
                if now != addr:
                    proc.kill()
                    sys.exit(f"device addresses moved ({now} vs {addr}); root candidates are invalid")
            else:
                tail = (tail + [line])[-5:]
        proc.wait()
        if current is not None and current in todo:  # died inside a launch: hang / TDR / crash
            r = {"id": current, "mask": masks[current], "status": "crash", "error": " | ".join(tail[-3:]),
                 "interesting": ["host died during this launch"]}
            runs_f.write(json.dumps(r) + "\n"); runs_f.flush()
            log_f.write(f"{current:16s} {masks[current]:42s} CRASH/HANG: {r['error']}\n"); log_f.flush()
            print(f"  ! {current} crashed: {r['error']}")
            todo.remove(current)
            n_fault += 1
            time.sleep(3)  # let the driver recover after a TDR
        elif todo and proc.returncode not in (0, None):
            if base is None:
                sys.exit("host failed before the baseline: " + " | ".join(tail))
        done = len(cands) - len(todo)
        print(f"  progress {done}/{len(cands)}  ({time.time() - t_start:.0f} s)")

    (out / "pending.txt").unlink(missing_ok=True)
    if todo:
        print(f"STOPPED after {n_fault} faults (--max-faults); {len(todo)} candidates not run: {todo[:5]}...")
    summary = (f"done: {len(cands) - len(todo)}/{len(cands)} runs in {time.time() - t_start:.0f} s, {n_int} interesting, "
               f"{n_fault} faults/crashes\nlogs: {out / 'interesting.log'}\n      {out / 'runs.jsonl'}")
    log_f.write("# " + summary.replace("\n", "\n# ") + "\n")
    print(summary)


if __name__ == "__main__":
    main()
