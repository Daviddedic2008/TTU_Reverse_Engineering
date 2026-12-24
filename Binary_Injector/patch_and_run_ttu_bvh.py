"""Build a CPU BVH, patch TTU instructions into a CUDA placeholder cubin via EOSS, and execute on GPU."""

import argparse
import ctypes
import glob
import importlib.util
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
EOSS_DIR = HERE.parent / "EOSS_Base" / "eoss-framework"
if importlib.util.find_spec("eoss") is None:
    pkg_spec = importlib.util.spec_from_file_location(
        "eoss", EOSS_DIR / "__init__.py", submodule_search_locations=[str(EOSS_DIR)]
    )
    assert pkg_spec and pkg_spec.loader
    pkg = importlib.util.module_from_spec(pkg_spec)
    sys.modules["eoss"] = pkg
    pkg_spec.loader.exec_module(pkg)

from eoss import ISASpec
from eoss.binary.cuobjdump import get_sass_dump, parse_sass_instructions
from eoss.binary.patcher import BinaryPatcher
from eoss.enc.control import PatchPolicy, read_control, write_control
from eoss.enc.generator import Encoder
from eoss.tui.elfview import parse_nvinfo_records, scan_images

from cpu_bvh import build_bvh, f2u, make_scene, moller_trumbore_closest, u2f

# CUDA Driver API bindings via nvcuda.dll (Windows).
nvcuda = ctypes.WinDLL("nvcuda.dll")
CUdevice = ctypes.c_int
CUcontext = ctypes.c_void_p
CUmodule = ctypes.c_void_p
CUfunction = ctypes.c_void_p
CUdeviceptr = ctypes.c_uint64

nvcuda.cuInit.argtypes = [ctypes.c_uint]
nvcuda.cuDeviceGet.argtypes = [ctypes.POINTER(CUdevice), ctypes.c_int]
nvcuda.cuCtxCreate_v2.argtypes = [ctypes.POINTER(CUcontext), ctypes.c_uint, CUdevice]
nvcuda.cuCtxDestroy_v2.argtypes = [CUcontext]
nvcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(CUmodule), ctypes.c_void_p]
nvcuda.cuModuleUnload.argtypes = [CUmodule]
nvcuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(CUfunction), CUmodule, ctypes.c_char_p]
nvcuda.cuMemAlloc_v2.argtypes = [ctypes.POINTER(CUdeviceptr), ctypes.c_size_t]
nvcuda.cuMemFree_v2.argtypes = [CUdeviceptr]
nvcuda.cuMemcpyHtoD_v2.argtypes = [CUdeviceptr, ctypes.c_void_p, ctypes.c_size_t]
nvcuda.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, CUdeviceptr, ctypes.c_size_t]
nvcuda.cuLaunchKernel.argtypes = [
    CUfunction,
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
    ctypes.c_uint, ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
]
nvcuda.cuCtxSynchronize.argtypes = []
nvcuda.cuGetErrorName.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
nvcuda.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]


def cu_check(res: int) -> None:
    if res != 0:
        name = ctypes.c_char_p()
        msg = ctypes.c_char_p()
        nvcuda.cuGetErrorName(res, ctypes.byref(name))
        nvcuda.cuGetErrorString(res, ctypes.byref(msg))
        n_str = name.value.decode() if name.value else "?"
        m_str = msg.value.decode() if msg.value else ""
        raise RuntimeError(f"CUDA error {res} ({n_str}): {m_str}")


def find_cl_bin(explicit: Optional[str]) -> Optional[str]:
    if explicit:
        return explicit
    cl = shutil.which("cl.exe")
    if cl:
        return str(Path(cl).parent)
    patterns = [
        r"C:\Program Files\Microsoft Visual Studio\*\*\VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe",
        r"C:\Program Files (x86)\Microsoft Visual Studio\*\*\VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe",
    ]
    matches: List[str] = []
    for pat in patterns:
        matches.extend(glob.glob(pat))
    if matches:
        return str(Path(sorted(matches)[-1]).parent)
    return None


def compile_placeholder(cu_path: Path, cubin_path: Path, sm: str, ccbin: Optional[str]) -> None:
    cmd = ["nvcc", f"-arch=sm_{sm}", "-cubin", str(cu_path), "-o", str(cubin_path)]
    cl_dir = find_cl_bin(ccbin)
    if cl_dir:
        cmd.insert(1, cl_dir)
        cmd.insert(1, "-ccbin")
    subprocess.run(cmd, check=True)


def _parse_reg(tok: str) -> int:
    clean = tok.strip().rstrip(",").split(".")[0]
    if clean in ("RZ", "URZ"):
        return 255
    if clean.startswith("UR"):
        return int(clean[2:])
    if clean.startswith("R"):
        return int(clean[1:])
    raise ValueError(f"Unexpected register token: {tok!r}")


def _update_regcount(data: bytearray, sec_name: str, target_regs: int) -> None:
    img = scan_images(bytes(data))[0]
    for rec in parse_nvinfo_records(bytes(data), img):
        if rec.attr == 0x2F and rec.scalar:
            struct.pack_into("<I", data, rec.scalar[1], target_regs)
    e_shoff = struct.unpack_from("<Q", data, img.base + 0x28)[0]
    e_shent = struct.unpack_from("<H", data, img.base + 0x3A)[0]
    for sec in img.sections:
        if sec.name == sec_name:
            hdr = img.base + e_shoff + sec.index * e_shent
            sh_info = struct.unpack_from("<I", data, hdr + 0x2C)[0]
            struct.pack_into("<I", data, hdr + 0x2C, (sh_info & 0x00FFFFFF) | (target_regs << 24))


def find_anchor_stores(instrs) -> List[int]:
    """Offsets of the placeholder's dead-code anchor store: if (acc == 0xDEADBEEF) sink[0] = acc.

    Once the markers are patched, acc is a sum of live registers and does hit 0xDEADBEEF (about once in
    2^32 rays), so the store must go: it overwrote ray 0's hit. The disassembler prints the constant as
    0xdeadbeef or as -0x21524111; the store is the first one predicated on that comparison."""
    out, pred = [], None
    for ins in instrs:
        t = ins.text.lower()
        if "isetp" in t and ("0xdeadbeef" in t or "-0x21524111" in t):
            pred = t.replace(",", " ").split()[1]
        elif pred and f"@!{pred} st" in t:
            out.append(ins.offset)
            pred = None
    if not out:
        raise RuntimeError("anchor store (acc == 0xDEADBEEF) not found: it would corrupt results if left in")
    return out


def patch_cubin_with_ttu(in_cubin: Path, out_cubin: Path, sm: str = "89",
                         export_regs: Tuple[int, int, int, int] = (32, 33, 34, 35)) -> Dict[str, int]:
    """Patch generated TTU traversal instructions into a placeholder cubin using EOSS.

    export_regs: the four registers copied to the kernel's outputs (hit, dist, u, v) after the TTULDs.
    Default = slot 0x300 (prim/flags, t, u, v); others expose the remaining result slots for diagnosis."""
    spec = ISASpec.load(sm=sm)
    enc = Encoder(spec)
    patcher = BinaryPatcher(in_cubin)
    if not patcher.sections:
        raise RuntimeError(f"No CUDA .text section found in {in_cubin}")
    sec_off, _, sec_name = patcher.sections[0]
    target_regs = 80
    _update_regcount(patcher.data, sec_name, target_regs)

    sass = get_sass_dump(str(in_cubin))
    instrs = parse_sass_instructions(sass)

    in_regs: Dict[int, Tuple[bool, int, int]] = {}
    out_regs: Dict[int, Tuple[int, int]] = {}
    membar_offs: List[int] = []
    dead_offs: List[int] = find_anchor_stores(instrs)

    for ins in instrs:
        text = ins.text
        for k in range(1, 11):
            if f"0x51{k:02x}0000" in text:
                src_tok = text.replace(",", " ").split()[2]
                in_regs[k] = (src_tok.startswith("UR"), _parse_reg(src_tok), ins.offset)
        for k in range(1, 5):
            if f"0x52{k:02x}0000" in text:
                dst_tok = text.replace(",", " ").split()[1]
                out_regs[k] = (_parse_reg(dst_tok), ins.offset)
        if "MEMBAR.SC.CTA" in text:
            membar_offs.append(ins.offset)

    if len(in_regs) != 10 or len(out_regs) != 4:
        raise RuntimeError(f"Marker mismatch: found {len(in_regs)}/10 inputs, {len(out_regs)}/4 outputs")

    # Find longest contiguous MEMBAR.SC.CTA sled
    sled_start, sled_len, cur_s, cur_l = 0, 0, None, 0
    for off in membar_offs:
        if cur_s is not None and off == cur_s + cur_l * 16:
            cur_l += 1
        else:
            cur_s, cur_l = off, 1
        if cur_l > sled_len:
            sled_start, sled_len = cur_s, cur_l

    def make_nop(stall: int = 4, wt_bar: int = 0) -> bytes:
        return write_control(
            enc.build("nop_", stall=stall).bytes,
            stall=stall, yield_=0, wr_bar=7, rd_bar=7, wt_bar=wt_bar,
        )

    def make_mov_rr(rd: int, rb: int, stall: int = 4, wt_bar: int = 0) -> bytes:
        return write_control(
            enc.build("mov__RR", Rd=f"R{rd}", Rb=f"R{rb}", PixMaskU04=0xF, stall=stall).bytes,
            stall=stall, yield_=0, wr_bar=7, rd_bar=7, wt_bar=wt_bar,
        )

    def make_mov_ru(rd: int, urb: int, stall: int = 6, wt_bar: int = 0) -> bytes:
        return write_control(
            enc.build("mov__RU", Rd=f"R{rd}", URb=f"UR{urb}", PixMaskU04=0xF, stall=stall).bytes,
            stall=stall, yield_=0, wr_bar=7, rd_bar=7, wt_bar=wt_bar,
        )

    def make_mov_ri(rd: int, imm: int, stall: int = 4) -> bytes:
        return write_control(
            enc.build("mov__RI", Rd=f"R{rd}", Sb=imm & 0xFFFFFFFF, PixMaskU04=0xF, stall=stall).bytes,
            stall=stall, yield_=0, wr_bar=7, rd_bar=7, wt_bar=0,
        )

    # Preserve each marker's wait barrier (and force full drain before first capture) so global ray loads finish.
    first_in = min(off for _, _, off in in_regs.values())
    for k, (is_ur, rnum, off) in in_regs.items():
        orig = read_control(bytes(patcher.data[sec_off + off : sec_off + off + 16]))
        wb = 0x3F if off == first_in else orig["wt_bar"]
        repl = make_nop(wt_bar=wb) if is_ur else make_mov_rr(35 + k, rnum, stall=4, wt_bar=wb)
        patcher.patch_at(sec_off + off, repl, PatchPolicy.REPLACE_FULL)

    for off in dead_offs:
        patcher.patch_at(sec_off + off, make_nop(), PatchPolicy.REPLACE_FULL)

    # Build sled stream: save R0..R17 -> R46..R63, prepare TTU registers, issue TTU macro, extract R64..R67, restore.
    stream: List[bytes] = [make_nop(stall=8, wt_bar=0x3F)]
    for r in range(18):
        stream.append(make_mov_rr(46 + r, r))

    # Map captured markers into TTU ABI registers:
    #   ox,oy,oz,tmin -> R10,R11,R12,R13 ; dx,dy,dz,tmax -> R14,R15,R16,R17
    for k, dst in [(1, 10), (2, 11), (3, 12), (4, 13), (5, 14), (6, 15), (7, 16), (8, 17), (9, 24), (10, 25)]:
        is_ur, rnum, _ = in_regs[k]
        stream.append(make_mov_ru(dst, rnum) if is_ur else make_mov_rr(dst, 35 + k))

    # Verified SM89 TTU query control words:
    #   slot 0x000: mask=0x00FF0000, ctrlA=(0xFF030207, 0x50454428) [opaque closest-hit, positive t]
    #   slot 0x080: mask=0x00FF0000, ctrlB=(0xFF030407, 0x50400408)
    for reg, val in [
        (18, 0x00FF0000), (19, 0x00000000),
        (20, 0xFF030207), (21, 0x50454428),
        (22, 0xFF030407), (23, 0x50400408),
        (26, 0), (27, 0), (28, 0), (29, 0), (30, 0), (31, 0),
    ]:
        stream.append(make_mov_ri(reg, val))
    stream.append(make_nop(stall=6))

    def ttu_st(slot: int, rb: int, rc: int) -> bytes:
        return write_control(
            enc.build("ttust_", ImmU16=slot, Rb=f"R{rb}", Rc=f"R{rc}", src_rel_sb=0).bytes,
            stall=1, yield_=1, wr_bar=7, rd_bar=0, wt_bar=0,
        )

    def ttu_ld(slot: int, rd: int, rd2: int, close: bool = False) -> bytes:
        cls = "ttuld__close" if close else "ttuld__no_close"
        return write_control(
            enc.build(cls, ImmU16=slot, Rd=f"R{rd}", Rd2=f"R{rd2}", dst_wr_sb=1).bytes,
            stall=(2 if close else 1), yield_=1, wr_bar=1, rd_bar=7, wt_bar=0,
        )

    stores = [
        ttu_st(slot, rb, rc)
        for slot, rb, rc in (
            (0x000, 18, 20),  # Ray 0 control & instance mask
            (0x040, 12, 10),  # Ray 0 [oz, tmin, ox, oy]
            (0x050, 16, 14),  # Ray 0 [dz, tmax, dx, dy]
            (0x080, 18, 22),  # Ray 1 control (dual mode)
            (0x200, 26, 24),  # Stack=0, tagged root BVH pointer
        )
    ]
    loads = [
        ttu_ld(slot, rd, rd2, close)
        for slot, rd, rd2, close in (
            (0x300, 32, 34, False),  # R32=prim/flags, R33=t, R34=u, R35=v
            (0x310, 14, 16, False),
            (0x320, 28, 30, False),
            (0x380, 18, 20, False),
            (0x3C0, 22, 24, False),
            (0x3D0, 26, 28, True),
        )
    ]
    macro_len = len(stores) + 1 + len(loads)
    stream.append(write_control(enc.build("ttuopen_", dual=1).bytes, stall=6, yield_=1, wr_bar=7, rd_bar=7, wt_bar=0))
    stream.append(write_control(enc.build("ttumacrofuse_", Sb=macro_len).bytes, stall=4, yield_=1, wr_bar=7, rd_bar=7, wt_bar=0))
    stream.extend(stores)
    stream.append(write_control(enc.build("ttugo_").bytes, stall=1, yield_=1, wr_bar=7, rd_bar=7, wt_bar=0))
    stream.extend(loads)

    # Wait on SB1 (dst_wr_sb=1) & all scoreboards before consuming TTULD results
    stream.append(make_nop(stall=6, wt_bar=0x3F))
    for i, r in enumerate(export_regs):
        stream.append(make_mov_rr(64 + i, r))
    for r in range(18):
        stream.append(make_mov_rr(r, 46 + r))

    if len(stream) > sled_len:
        raise RuntimeError(f"TTU patch stream ({len(stream)} insns) exceeds sled capacity ({sled_len})")
    while len(stream) < sled_len:
        stream.append(make_nop())

    for i, ins_bytes in enumerate(stream):
        patcher.patch_at(sec_off + sled_start + i * 16, ins_bytes, PatchPolicy.REPLACE_FULL)
    for k, (dst_r, off) in out_regs.items():
        patcher.patch_at(sec_off + off, make_mov_rr(dst_r, 63 + k), PatchPolicy.REPLACE_FULL)

    patcher.save(out_cubin)
    return {"sled_start": sled_start, "sled_len": sled_len, "patched_insns": len(stores) + 3 + len(loads)}


def run_bvh_on_gpu(
    cubin_path: Path,
    bvh_bytes: bytes,
    rays: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], float, float]],
) -> List[Tuple[int, int, float, float, float]]:
    """Upload CPU-built BVH and rays to GPU, launch patched TTU kernel, and return (raw_w0, prim_id, t, u, v)."""
    cu_check(nvcuda.cuInit(0))
    dev = CUdevice()
    cu_check(nvcuda.cuDeviceGet(ctypes.byref(dev), 0))
    ctx = CUcontext()
    cu_check(nvcuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev))
    mod = CUmodule()
    cu_check(nvcuda.cuModuleLoadData(ctypes.byref(mod), cubin_path.read_bytes()))
    fn = CUfunction()
    cu_check(nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"ttu_bvh_trace"))

    d_bvh = CUdeviceptr()
    cu_check(nvcuda.cuMemAlloc_v2(ctypes.byref(d_bvh), len(bvh_bytes)))
    cu_check(nvcuda.cuMemcpyHtoD_v2(d_bvh, bvh_bytes, len(bvh_bytes)))
    # SM89 hardware expects internal-node root tag 0x1 << 60 in the high word of the 64-bit BVH pointer.
    tagged_root = d_bvh.value | (0x10000000 << 32)

    n = len(rays)
    ray_words: List[int] = []
    for ro, rd, tmin, tmax in rays:
        ray_words.extend([f2u(ro[0]), f2u(ro[1]), f2u(ro[2]), f2u(tmin), f2u(rd[0]), f2u(rd[1]), f2u(rd[2]), f2u(tmax)])
    ray_buf = struct.pack(f"<{len(ray_words)}I", *ray_words)

    d_rays, d_hit, d_dist, d_u, d_v = (CUdeviceptr() for _ in range(5))
    for ptr, sz in ((d_rays, len(ray_buf)), (d_hit, n * 4), (d_dist, n * 4), (d_u, n * 4), (d_v, n * 4)):
        cu_check(nvcuda.cuMemAlloc_v2(ctypes.byref(ptr), sz))
    cu_check(nvcuda.cuMemcpyHtoD_v2(d_rays, ray_buf, len(ray_buf)))

    arg_vals = [
        ctypes.c_uint64(tagged_root),
        *(ctypes.c_uint64(p.value) for p in (d_rays, d_hit, d_dist, d_u, d_v)),
        ctypes.c_int32(n),
    ]
    params = (ctypes.c_void_p * 7)(*(ctypes.addressof(a) for a in arg_vals))

    block = 32
    grid = (n + block - 1) // block
    cu_check(nvcuda.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, None, params, None))
    cu_check(nvcuda.cuCtxSynchronize())

    oh, od, ou, ov = ((ctypes.c_uint32 * n)() for _ in range(4))
    for arr, ptr in ((oh, d_hit), (od, d_dist), (ou, d_u), (ov, d_v)):
        cu_check(nvcuda.cuMemcpyDtoH_v2(arr, ptr, n * 4))

    results: List[Tuple[int, int, float, float, float]] = []
    for i in range(n):
        w0 = oh[i]
        pid = -1 if w0 == 0xFFFFFFFF else (w0 & 0x7FFFFFFF)
        t_val = -1.0 if od[i] == 0xFFFFFFFF else u2f(od[i])
        u_val = 0.0 if ou[i] == 0xFFFFFFFF else abs(u2f(ou[i]))
        v_val = 0.0 if ov[i] == 0xFFFFFFFF else u2f(ov[i])
        results.append((w0, pid, t_val, u_val, v_val))

    for ptr in (d_bvh, d_rays, d_hit, d_dist, d_u, d_v):
        nvcuda.cuMemFree_v2(ptr)
    cu_check(nvcuda.cuModuleUnload(mod))
    cu_check(nvcuda.cuCtxDestroy_v2(ctx))
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Build CPU BVH, patch TTU instructions via EOSS, and trace on GPU.")
    ap.add_argument("--sm", default="89", help="Target SM architecture (default: 89)")
    ap.add_argument("--scene", choices=["demo", "unit"], default="demo", help="Test scene to trace")
    ap.add_argument("--num-tris", type=int, default=200, help="Base triangle count for 'demo' scene")
    ap.add_argument("--cu", default=str(HERE / "ttu_bvh_placeholder.cu"), help="Placeholder .cu file")
    ap.add_argument("--cubin", default=str(HERE / "ttu_bvh_placeholder.cubin"), help="Compiled placeholder .cubin")
    ap.add_argument("--out", default=str(HERE / "ttu_bvh_placeholder.cubin.patched"), help="Patched .cubin output")
    ap.add_argument("--ccbin", default=None, help="Optional MSVC cl.exe directory for nvcc -ccbin")
    ap.add_argument("--skip-compile", action="store_true", help="Reuse existing placeholder .cubin")
    ap.add_argument("--diff", action="store_true", help="Run sass_diff.py after patching")
    args = ap.parse_args()

    cu_path = Path(args.cu)
    cubin_path = Path(args.cubin)
    out_cubin = Path(args.out)

    # 1. Construct BVH on CPU
    triangles, rays = make_scene(args.scene, args.num_tris)
    bvh_bytes, stats = build_bvh(triangles)
    print(
        f"[1/4] CPU BVH built ({args.scene}): {stats['triangles']} tris -> "
        f"{stats['complets']} complets, {stats['leaves']} leaf blocks, "
        f"depth={stats['depth']}, size={stats['bytes']} bytes"
    )

    # 2. Compile placeholder kernel & patch TTU instructions via EOSS
    if not args.skip_compile or not cubin_path.exists():
        print(f"[2/4] Compiling {cu_path.name} for sm_{args.sm} ...")
        compile_placeholder(cu_path, cubin_path, args.sm, args.ccbin)
    else:
        print(f"[2/4] Reusing existing {cubin_path.name}")

    patch_info = patch_cubin_with_ttu(cubin_path, out_cubin, sm=args.sm)
    print(
        f"[3/4] EOSS patched {out_cubin.name}: sled=0x{patch_info['sled_start']:04x} "
        f"({patch_info['sled_len']} slots, {patch_info['patched_insns']} TTU insns)"
    )

    if args.diff:
        subprocess.run(
            [
                sys.executable, str(HERE / "sass_diff.py"),
                "--orig", str(cubin_path), "--sm", args.sm, "--only-changed", str(out_cubin),
            ],
            check=True,
        )

    # 3. Upload BVH + rays to GPU, launch patched cubin, verify against CPU reference
    print(f"[4/4] Tracing {len(rays)} rays on GPU via TTU hardware ...")
    gpu_results = run_bvh_on_gpu(out_cubin, bvh_bytes, rays)

    mismatches = 0
    for i, (ray, gpu) in enumerate(zip(rays, gpu_results)):
        ref_pid, ref_t, ref_u, ref_v = moller_trumbore_closest(triangles, ray)
        raw_w0, gpu_pid, gpu_t, gpu_u, gpu_v = gpu
        ok = (gpu_pid == ref_pid) and (ref_pid == -1 or abs(gpu_t - ref_t) < 1e-4)
        if not ok:
            mismatches += 1
        tag = "OK" if ok else "MISMATCH"
        print(
            f"  ray[{i:2d}] {tag:8s} | ref=(pid={ref_pid:3d}, t={ref_t:6.3f}, u={ref_u:.3f}, v={ref_v:.3f}) "
            f"| gpu=(pid={gpu_pid:3d}, t={gpu_t:6.3f}, u={gpu_u:.3f}, v={gpu_v:.3f}, raw=0x{raw_w0:08x})"
        )

    print(f"[done] Verified {len(rays) - mismatches}/{len(rays)} rays against CPU reference.")
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
