"""ttu_direct: run a host-built BVH on the RT core with raw TTU instructions (no OptiX).

Pipeline (each step prints what it did):
  1. generate  ttu_kernel.cu   a compute kernel whose TTU sequence is written as MARKERS:
                               st/ld.volatile at unique offsets (0x1xxxx) on a dummy pointer,
                               so ptxas allocates real register quads for every TTU operand.
  2. compile   ttu_kernel.cubin            (nvcc -cubin -arch=sm_89)
  3. patch     ttu_kernel.cubin.patched    EOSS: the ISA JSON + Encoder build each TTU
                                           instruction; BinaryPatcher writes it over its marker.
       marker                                  -> TTU instruction
       STG      [Rk+0x1f000], RZ               -> TTUOPEN
       STG      [Rk+0x1f010], RZ               -> TTUMACROFUSE  n   (n = TTU instrs that follow)
       STG.128  [Rk+0x10000+OFF], Rq           -> TTUST [OFF], Rq, Rq+2     (Rq:Rq+1, Rq+2:Rq+3)
       STG      [Rk+0x1f020], RZ               -> TTUGO
       LDG.128  Rq, [Rk+0x10000+OFF]           -> TTULD Rq, Rq+2, [OFF]     (last one: .CLOSE)
     Scoreboards: every TTU instruction keeps its marker's wait mask; TTUST keeps the marker's
     read barrier and TTULD its write barrier, so the code around the sequence still waits
     correctly. Stall/yield come from EOSS's canonical sequence (data/encodings/ttu_sm120.json).
  4. build     ttu_host.exe     your cpu_builder/ builder + encoder; uploads the BLAS, fills the TTUST
                                slots per ray, launches the patched cubin, compares with a CPU
                                brute-force trace.
  5. run

Slot meanings (from "RTCore RE status"; SM120 assumed == SM89):
  TTUST 0x040  origin.xyz | tmin      TTUST 0x050  direction.xyz | tmax
  TTUST 0x100  BVH root pointer       TTUST 0x000 / 0x080 / 0x180  control words ("magic", unknown)
  TTULD 0x300  hit | primId, t        TTULD 0x310  barycentrics      TTULD 0x380  status word

usage:
  python ttu_direct.py [scene] [options]           scene = gridN | randomN   (default grid8)
  python ttu_direct.py grid8 --st 0x0=0x1,0,0,0 --st 0x80=0,0,0,0xff     set control words
  python ttu_direct.py grid8 --dry-run             generate + patch + print the sequence only
  python ttu_direct.py grid8 --no-patch            run the UNPATCHED marker kernel (plumbing test)

--st OFF=SRC  (repeatable; replaces the default store list when given)
     SRC = origin | direction | root | four 32-bit words "a,b,c,d" (hex or decimal)
--ld OFF      (repeatable; replaces the default load list; the last one gets .CLOSE)
"""

import argparse
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # repo root
EOSS_DIR = Path(os.environ.get("EOSS_DIR", str(ROOT / "EOSS_Base" / "eoss-framework")))

DEFAULT_ST = ["0x0=0,0,0,0", "0x40=ox,0.0,oy,oz", "0x50=dx,1.0e30,dy,dz", "0x80=0,0,0,0", "0x100=root", "0x180=0,0,0,0"]
DEFAULT_LD = ["0x300", "0x310", "0x380"]

MARK_BASE = 0x10000                       # TTUST/TTULD markers: MARK_BASE + slot offset
MARK_OPEN, MARK_FUSE, MARK_GO = 0x1F000, 0x1F010, 0x1F020
SINK_BYTES = 0x20000                      # dummy buffer the markers point into (valid unpatched)

BVH_SOURCES = ["encode.cpp", "encode_check.cpp", "blas.cpp", "ploc_build.cpp", "morton.cpp", "presplit.cpp",
               "collapse.cpp", "bvh_check.cpp"]


# --------------------------------------------------------------------------------------------
# EOSS import (repo root is the `eoss` package; the venv's editable install may be stale)
# --------------------------------------------------------------------------------------------
def import_eoss():
    try:
        import eoss  # noqa: F401
        return
    except ImportError:
        pass
    spec = importlib.util.spec_from_file_location(
        "eoss", EOSS_DIR / "__init__.py", submodule_search_locations=[str(EOSS_DIR)])
    if spec is None:
        sys.exit(f"cannot find eoss at {EOSS_DIR} (set EOSS_DIR)")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eoss"] = mod
    spec.loader.exec_module(mod)


# --------------------------------------------------------------------------------------------
# 1. kernel generation
# --------------------------------------------------------------------------------------------
def gen_kernel(st_offs, ld_offs):
    """One asm block = the whole marker sequence. Operands are 64-bit (v2.u64), so a slot is
    two register pairs = one aligned quad, exactly what TTUST/TTULD take."""
    ns, nl = len(st_offs), len(ld_offs)
    outs = [f'"=l"(r{k}.{c})' for k in range(nl) for c in "xy"] + ['"=l"(t0)']
    t0 = 2 * nl
    sink = t0 + 1
    zero = sink + 1
    ins = ['"l"(sink)', '"r"(z)'] + [f'"l"(s{k}.{c})' for k in range(ns) for c in "xy"]
    lines = [f"mov.u64 %{t0}, %%clock64;",  # CS2R before the sequence; the patcher gives it the input waits
             f"st.volatile.global.u32 [%{sink}+{MARK_OPEN:#x}], %{zero};",
             f"st.volatile.global.u32 [%{sink}+{MARK_FUSE:#x}], %{zero};"]
    for k, off in enumerate(st_offs):
        a = zero + 1 + 2 * k
        lines.append(f"st.volatile.global.v2.u64 [%{sink}+{MARK_BASE + off:#x}], {{%{a},%{a + 1}}};")
    lines.append(f"st.volatile.global.u32 [%{sink}+{MARK_GO:#x}], %{zero};")
    for k, off in enumerate(ld_offs):
        lines.append(f"ld.volatile.global.v2.u64 {{%{2 * k},%{2 * k + 1}}}, [%{sink}+{MARK_BASE + off:#x}];")
    asm = "\n".join(f'        "{l}\\n\\t"' for l in lines)
    loads = "\n".join(f"    const ulonglong2 s{k} = p[{k}];" for k in range(ns))
    stores = "\n".join(f"        out[(size_t)i * {nl} + {k}] = r{k};" for k in range(nl))
    dep = " ^ ".join(f"r{k}.x ^ r{k}.y" for k in range(nl))
    return f"""// GENERATED by ttu_direct.py -- do not edit. TTU marker kernel (see ttu_direct.py).
// in : per ray, {ns} x 16 B TTUST slot values, slots {', '.join(hex(o) for o in st_offs)}
// out: per ray, {nl} x 16 B TTULD results,     slots {', '.join(hex(o) for o in ld_offs)}
// cyc: per ray, clock cycles from just before TTUOPEN to the first use of the TTULD results
extern "C" __global__ void ttu_trace(const ulonglong2* __restrict__ in, ulonglong2* __restrict__ out,
                                     unsigned n, unsigned* sink, unsigned long long* cyc)
{{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned j = i < n ? i : n - 1;   // every lane runs the sequence (warp stays converged)
    const ulonglong2* p = in + (size_t)j * {ns};
{loads}
    ulonglong2 {', '.join(f'r{k}' for k in range(nl))};
    const unsigned z = 0;
    unsigned long long t0, t1;
    asm volatile(
{asm}
        : {', '.join(outs)}
        : {', '.join(ins)}
        : "memory");
    // second clock read: consumes every TTULD result, so it waits for the TTU
    const unsigned long long dep = {dep};
    asm volatile("{{ .reg .u64 c; mov.u64 c, %%clock64; add.u64 %0, c, %1; }}" : "=l"(t1) : "l"(dep) : "memory");
    if (i < n) {{
        cyc[i] = t1 - dep - t0;
{stores}
    }}
}}
"""


# --------------------------------------------------------------------------------------------
# 3. patching with EOSS
# --------------------------------------------------------------------------------------------
def patch_cubin(cubin, out_path, st_offs, ld_offs, sm):
    from eoss.binary.elf import find_cuda_text_sections, iter_instructions
    from eoss.binary.patcher import BinaryPatcher
    from eoss.enc.control import read_control, write_control
    from eoss.enc.generator import Encoder
    from eoss.enc.opcode import extract_opcode
    from eoss.isa.model import ISASpec
    from eoss import paths

    spec = ISASpec.load(sm=sm)
    enc = Encoder(spec)
    stg = spec.opcodes_for_mnemonic("STG")
    ldg = spec.opcodes_for_mnemonic("LDG")

    # canonical stall/yield per TTU class, from EOSS's packaged TTU sequence
    canon_seq = json.loads(paths.encoding_data("ttu_sm120.json").read_text())["sequences"]["canonical_traversal"]
    canon = {}
    for e in canon_seq["instructions"]:
        key = e["name"].split()[0].split("(")[0]          # TTUOPEN, TTUMACROFUSE, TTUST, TTUGO, TTULD, TTULD.CLOSE
        canon.setdefault(key, read_control(struct.pack("<QQ", int(e["lo"], 16), int(e["hi"], 16))))

    def reg_field(cls, *names):
        args = spec.get(cls).data["ARGUMENTS"]
        for n in names:
            if n in args:
                return n
        raise KeyError(f"{cls}: none of {names} in {sorted(args)}")

    def build(cls, **f):
        ins = enc.build(cls, **f)
        if not ins.valid:
            sys.exit(f"EOSS: {cls} {f} violates {ins.failed_conditions}")
        return ins.bytes

    p = BinaryPatcher(cubin)
    secs = [s for s in find_cuda_text_sections(p.data) if s[2].endswith("ttu_trace")]
    if len(secs) != 1:
        sys.exit(f"expected one .text.ttu_trace section, found {[s[2] for s in secs]}")

    # find the markers
    marks = []  # (file_off, kind, slot, reg, orig)
    for off, ins in iter_instructions(p.data, secs[0]):
        op = extract_opcode(ins)
        if op not in stg and op not in ldg:
            continue
        lo = int.from_bytes(ins[:8], "little")
        imm = (lo >> 40) & 0xFFFFFF
        if not MARK_BASE <= imm < MARK_BASE + 0x10000:
            continue
        if op in stg:
            kind = {MARK_OPEN: "open", MARK_FUSE: "fuse", MARK_GO: "go"}.get(imm, "st")
            marks.append((off, kind, imm - MARK_BASE, (lo >> 32) & 0xFF, ins))
        else:
            marks.append((off, "ld", imm - MARK_BASE, (lo >> 16) & 0xFF, ins))

    want = ["open", "fuse"] + ["st"] * len(st_offs) + ["go"] + ["ld"] * len(ld_offs)
    got = [m[1] for m in marks]
    if got != want:
        sys.exit(f"marker order {got} != expected {want}")
    offs = [m[0] for m in marks]
    if offs != list(range(offs[0], offs[0] + 16 * len(offs), 16)):
        sys.exit("markers are not contiguous: ptxas put other instructions inside the sequence "
                 f"(at {[hex(o - secs[0][0]) for o in offs]}); the fused TTU group must be unbroken")
    if [m[2] for m in marks if m[1] == "st"] != st_offs or [m[2] for m in marks if m[1] == "ld"] != ld_offs:
        sys.exit("marker slots do not match the requested slots")

    n_fused = len(marks) - 2  # everything after TTUMACROFUSE

    # Waits on scoreboards set BEFORE the sequence (input loads) all move to TTUOPEN, so nothing
    # inside the fused group stalls on memory. Waits on barriers set inside the sequence stay.
    inside = set()
    for m in marks:
        mc = read_control(m[4])
        inside |= {b for b in (mc["rd_bar"], mc["wr_bar"]) if b != 7}
    inside_mask = sum(1 << b for b in inside)
    hoisted = 0
    for m in marks:
        hoisted |= read_control(m[4])["wt_bar"] & ~inside_mask
    st_rc = reg_field("ttust_", "Rc", "Ra_URc")
    ld_rc = reg_field("ttuld__no_close", "Rc", "Ra_URc")
    listing = []
    for idx, (off, kind, slot, reg, orig) in enumerate(marks):
        oc = read_control(orig)
        last_ld = kind == "ld" and idx == len(marks) - 1
        if kind == "open":
            new, c, text = build("ttuopen_"), canon["TTUOPEN"], "TTUOPEN"
        elif kind == "fuse":
            new, c, text = build("ttumacrofuse_", Sb=n_fused), canon["TTUMACROFUSE"], f"TTUMACROFUSE {n_fused}"
        elif kind == "go":
            new, c, text = build("ttugo_"), canon["TTUGO"], "TTUGO"
        elif kind == "st":
            if reg % 4 or reg > 250:
                sys.exit(f"TTUST [{slot:#x}] marker source R{reg} is not an aligned register quad")
            new = build("ttust_", Ra_offset=slot, Rb=f"R{reg}", **{st_rc: f"R{reg + 2}"})
            c, text = canon["TTUST"], f"TTUST [{slot:#x}], R{reg}, R{reg + 2}"
        else:
            if reg % 4 or reg > 250:
                sys.exit(f"TTULD [{slot:#x}] marker destination R{reg} is not an aligned register quad")
            cls = "ttuld__close" if last_ld else "ttuld__no_close"
            new = build(cls, Rd=f"R{reg}", Ra_offset=slot, **{ld_rc: f"R{reg + 2}"})
            c = canon["TTULD.CLOSE" if last_ld else "TTULD"]
            text = f"TTULD{'.CLOSE' if last_ld else ''} R{reg}, R{reg + 2}, [{slot:#x}]"
        new = write_control(new, stall=c["stall"], yield_=c["yield_"],
                            wr_bar=oc["wr_bar"] if kind == "ld" else 7,
                            rd_bar=oc["rd_bar"] if kind == "st" else 7,
                            wt_bar=(oc["wt_bar"] & inside_mask) | (hoisted if kind == "open" else 0))
        p.data[off:off + 16] = new
        cc = read_control(new)
        bars = f"wait={cc['wt_bar']:06b} rd={cc['rd_bar']} wr={cc['wr_bar']} stall={cc['stall']}"
        listing.append(f"  /*{off - secs[0][0]:04x}*/  {text:34s} {new.hex()}  {bars}")
    # the t0 clock read (last CS2R before TTUOPEN) must also wait for the inputs
    cs2r = spec.opcodes_for_mnemonic("CS2R")
    t0_off = None
    for off in range(marks[0][0] - 16, max(secs[0][0], marks[0][0] - 16 * 12) - 1, -16):
        if extract_opcode(bytes(p.data[off:off + 16])) in cs2r:
            t0_off = off
            break
    if t0_off is None:
        sys.exit("no CS2R (t0 clock read) found before TTUOPEN")
    t0_ins = bytes(p.data[t0_off:t0_off + 16])
    t0_wait = read_control(t0_ins)["wt_bar"] | hoisted
    p.data[t0_off:t0_off + 16] = write_control(t0_ins, wt_bar=t0_wait)
    listing.insert(0, f"  /*{t0_off - secs[0][0]:04x}*/  CS2R t0 (clock)  now waits {t0_wait:06b}")
    p.save(out_path)
    return listing


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def run(cmd, cwd=None):
    print("  $", " ".join(str(c) for c in cmd))
    r = subprocess.run([str(c) for c in cmd], cwd=cwd)
    if r.returncode:
        sys.exit(f"command failed ({r.returncode})")


def parse_off(s):
    return int(s, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", nargs="?", default="grid8", help="gridN | randomN (default grid8)")
    ap.add_argument("--st", action="append", help="TTUST slot OFF=SRC (repeatable; replaces defaults)")
    ap.add_argument("--ld", action="append", help="TTULD slot OFF (repeatable; replaces defaults; last = .CLOSE)")
    ap.add_argument("--rays", type=int, default=4096)
    ap.add_argument("--tmin", type=float, default=0.0)
    ap.add_argument("--tmax", type=float, default=1e30)
    ap.add_argument("--root", choices=["complet", "buffer", "handle", "enc7"], default="enc7",
                    help="value written for SRC=root: root complet address (default), buffer start, or buffer+0xc")
    ap.add_argument("--header", help="prepend the 0x280-byte header of a gas_dump .bin (e.g. ..\\run_with_optix\\dumps\\grid8.bin)")
    ap.add_argument("--show", type=int, default=8, help="print raw results of the first N rays")
    ap.add_argument("--sm", type=int, default=89)
    ap.add_argument("--dry-run", action="store_true", help="generate + compile + patch only")
    ap.add_argument("--no-patch", action="store_true", help="run the unpatched marker kernel (plumbing test)")
    ap.add_argument("--rebuild", action="store_true", help="force rebuilding ttu_host.exe")
    ap.add_argument("--build-only", action="store_true", help="build kernel, patch and ttu_host.exe; do not run")
    a = ap.parse_args()

    st_specs = a.st or DEFAULT_ST
    st = []
    for s in st_specs:
        off, _, src = s.partition("=")
        if not src:
            sys.exit(f"--st {s}: expected OFF=SRC")
        st.append((parse_off(off), src))
    st.sort(key=lambda x: x[0])
    st_offs = [o for o, _ in st]
    ld_offs = sorted(parse_off(s) for s in (a.ld or DEFAULT_LD))
    if len(set(st_offs)) != len(st_offs) or len(set(ld_offs)) != len(ld_offs):
        sys.exit("duplicate slot offsets")
    if any(o % 16 or o >= 0xF000 for o in st_offs + ld_offs):
        sys.exit("slot offsets must be 16-byte aligned and < 0xF000")

    build = HERE / "build"
    build.mkdir(exist_ok=True)
    cu, cubin, patched = build / "ttu_kernel.cu", build / "ttu_kernel.cubin", build / "ttu_kernel.cubin.patched"

    print(f"[1] generate {cu.name}: TTUST {[hex(o) for o in st_offs]}  TTULD {[hex(o) for o in ld_offs]}")
    cu.write_text(gen_kernel(st_offs, ld_offs))

    print(f"[2] compile {cubin.name}")
    run(["nvcc", "-cubin", f"-arch=sm_{a.sm}", "-O3", "-o", cubin, cu])

    print(f"[3] patch with EOSS (SM{a.sm} ISA JSON) -> {patched.name}")
    import_eoss()
    for line in patch_cubin(cubin, patched, st_offs, ld_offs, a.sm):
        print(line)
    if a.dry_run:
        return

    exe = build / "ttu_host.exe"
    srcs = [HERE / "ttu_host.cpp"] + [ROOT / ("rt_format" if s == "blas.cpp" else "cpu_builder") / s for s in BVH_SOURCES]
    if a.rebuild or not exe.exists() or max(s.stat().st_mtime for s in srcs) > exe.stat().st_mtime:
        print(f"[4] build {exe.name}")
        run(["nvcc", "-O2", "-std=c++17", "-o", exe] + srcs + ["-lcuda"], cwd=build)
    else:
        print(f"[4] {exe.name} up to date")
    if a.build_only:
        return

    print("[5] run" + ("  (UNPATCHED marker kernel)" if a.no_patch else ""))
    cmd = [exe, cubin if a.no_patch else patched, a.scene, "--rays", a.rays, "--tmin", a.tmin, "--tmax", a.tmax,
           "--root", a.root, "--show", a.show, "--sink", SINK_BYTES]
    for o, src in st:
        cmd += ["--st", f"{o:#x}={src}"]
    for o in ld_offs:
        cmd += ["--ld", f"{o:#x}"]
    if a.header:
        cmd += ["--header", Path(a.header).resolve()]
    print("  $", " ".join(str(c) for c in cmd))
    sys.exit(subprocess.run([str(c) for c in cmd]).returncode)


if __name__ == "__main__":
    main()
