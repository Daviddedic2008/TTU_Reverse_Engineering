"""Makes ttu_trace_status.cubin, the ray tracing kernel of the benchmark: compiles nothing on the RT core's side, it writes raw TTU
instructions (encoded by the EOSS cut in eoss/) over the markers of the compiled placeholder kernel.

    python3 patch.py              rebuild it from placeholder.cubin and check it equals the shipped file
    python3 patch.py in out       patch another compiled placeholder.cu (nvcc -arch=sm_89 -cubin placeholder.cu -o in)

Needs cuobjdump (in the CUDA toolkit) in PATH. Same code as Binary_Injector/patch_and_run_ttu_bvh.py on the main branch, without its test runner."""
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eoss.binary.cuobjdump import get_sass_dump, parse_sass_instructions
from eoss.binary.patcher import BinaryPatcher
from eoss.enc.control import PatchPolicy, read_control, write_control
from eoss.enc.generator import Encoder
from eoss.isa.model import ISASpec
from eoss.tui.elfview import parse_nvinfo_records, scan_images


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


def patch_cubin_with_ttu(in_cubin: Path, out_cubin: Path,
                         export_regs: Tuple[int, int, int, int] = (32, 33, 18, 19)) -> Dict[str, int]:
    """Patch generated TTU traversal instructions into a placeholder cubin using EOSS.

    export_regs: the four registers copied to the kernel's outputs (hit, dist, u, v) after the TTULDs.
    Prim/flags and t from slot 0x300, then the two status words of slot 0x380 (non-zero: the RT core
    stopped early and the ray must be traced again)."""
    spec = ISASpec.load(sm="89", path=HERE / "isa_89.json")
    enc = Encoder(spec, validate=False)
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


if __name__ == "__main__":
    args = [Path(a) for a in sys.argv[1:]] or [HERE / "placeholder.cubin", HERE / "rebuilt.cubin"]
    patch_cubin_with_ttu(*args)
    if len(sys.argv) == 1:
        same = args[1].read_bytes() == (HERE / "ttu_trace_status.cubin").read_bytes()
        args[1].unlink()
        print("identical to ttu_trace_status.cubin" if same else "DIFFERS from ttu_trace_status.cubin")
        sys.exit(not same)
