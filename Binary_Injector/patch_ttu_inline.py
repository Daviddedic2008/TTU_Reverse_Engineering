"""Patch the TTU traversal into a full CUDA kernel (not just the fixed placeholder kernel).

The kernel contains one trace site written like ttu_bvh_placeholder.cu: input markers
(xor with 0x51k0000, k = 1..10: ox oy oz tmin dx dy dz tmax root_lo root_hi), a membar.cta
sled, and output markers (xor with 0x52k0000, k = 1..4: hit, t, status0, status1).

Unlike patch_cubin_with_ttu, every register the patch touches lies ABOVE the kernel's own
register count, so whatever the compiler keeps live across the site (a path tracer's state)
is left alone and nothing needs saving: the register count is raised to make room.

usage: python patch_ttu_inline.py <in.cubin> <out.cubin>
"""
import os
import struct
import sys
from pathlib import Path

from patch_and_run_ttu_bvh import (Encoder, ISASpec, BinaryPatcher, PatchPolicy, get_sass_dump,
                                   parse_nvinfo_records, parse_sass_instructions, read_control,
                                   scan_images, write_control, _parse_reg, _update_regcount)


def kernel_regcount(data: bytes) -> int:
    img = scan_images(data)[0]
    for rec in parse_nvinfo_records(data, img):
        if rec.attr == 0x2F and rec.scalar:
            return struct.unpack_from("<I", data, rec.scalar[1])[0]
    raise RuntimeError("no REGCOUNT record")


def patch(in_cubin: Path, out_cubin: Path, sm: str = "89") -> dict:
    enc = Encoder(ISASpec.load(sm=sm))
    patcher = BinaryPatcher(in_cubin)
    sec_off, _, sec_name = patcher.sections[0]

    used = kernel_regcount(bytes(patcher.data))
    B = (used + 7) // 8 * 8          # scratch base, 8-aligned so register pairs/quads keep their alignment
    M = lambda r: B + r - 8           # placeholder ABI register r (10..35) -> B+2 .. B+27 (same value mod 8)
    # inputs are captured straight into their TTU ABI registers: ox oy oz tmin dx dy dz tmax -> r10..17, root -> r24, r25
    cap = lambda k: M({1: 10, 2: 11, 3: 12, 4: 13, 5: 14, 6: 15, 7: 16, 8: 17, 9: 24, 10: 25, 11: 20, 12: 22}[k])  # 11, 12: control word 2 of slots 0x000/0x080
    target = B + 32  # register count must stay a multiple of 8 (92 -> illegal instruction)
    if target > 255:
        raise RuntimeError(f"kernel uses {used} registers; no room for the TTU scratch block")
    _update_regcount(patcher.data, sec_name, target)

    instrs = parse_sass_instructions(get_sass_dump(str(in_cubin)))
    ins_regs, out_regs, membar, dead = {}, {}, [], []
    for ins in instrs:
        t = ins.text
        for k in range(1, 13):
            if f"0x51{k:02x}0000" in t:
                if k in ins_regs:
                    raise RuntimeError("input marker found twice: the trace site was duplicated (keep one site, #pragma unroll 1)")
                tok = t.replace(",", " ").split()[2]
                ins_regs[k] = (tok.startswith("UR"), _parse_reg(tok), ins.offset)
        for k in range(1, 5):
            if f"0x52{k:02x}0000" in t:
                out_regs[k] = (_parse_reg(t.replace(",", " ").split()[1]), ins.offset)
        if "MEMBAR.SC.CTA" in t:
            membar.append(ins.offset)
        if "0xdeadbeef" in t.lower():
            dead.append(ins.offset)
    if len(ins_regs) not in (10, 12) or len(out_regs) != 4:
        raise RuntimeError(f"marker mismatch: {len(ins_regs)}/10 or 12 inputs, {len(out_regs)}/4 outputs")

    sled_start, sled_len, cs, cl = 0, 0, None, 0
    for off in membar:
        if cs is not None and off == cs + cl * 16:
            cl += 1
        else:
            cs, cl = off, 1
        if cl > sled_len:
            sled_start, sled_len = cs, cl

    def ctl(b, stall=4, wt=0, wr=7, rd=7, y=0):
        return write_control(b, stall=stall, yield_=y, wr_bar=wr, rd_bar=rd, wt_bar=wt)
    nop = lambda stall=4, wt=0: ctl(enc.build("nop_", stall=stall).bytes, stall, wt)
    mov_rr = lambda d, s, wt=0: ctl(enc.build("mov__RR", Rd=f"R{d}", Rb=f"R{s}", PixMaskU04=0xF, stall=4).bytes, 4, wt)
    mov_ru = lambda d, s, wt=0: ctl(enc.build("mov__RU", Rd=f"R{d}", URb=f"UR{s}", PixMaskU04=0xF, stall=6).bytes, 6, wt)
    mov_ri = lambda d, v: ctl(enc.build("mov__RI", Rd=f"R{d}", Sb=v & 0xFFFFFFFF, PixMaskU04=0xF, stall=4).bytes, 4)

    # inputs: copy each marker's source register into the scratch block where the marker was; each keeps its
    # own wait barrier (the compiler's, for that source) instead of a full drain
    for k, (is_ur, r, off) in ins_regs.items():
        wt = read_control(bytes(patcher.data[sec_off + off: sec_off + off + 16]))["wt_bar"]
        patcher.patch_at(sec_off + off, mov_ru(cap(k), r, wt) if is_ur else mov_rr(cap(k), r, wt), PatchPolicy.REPLACE_FULL)
    for off in dead:
        patcher.patch_at(sec_off + off, nop(), PatchPolicy.REPLACE_FULL)

    # sled: ray + root into the TTU ABI layout, query control words, TTUOPEN..TTULD (as patch_cubin_with_ttu)
    s = []
    for r, v in [(18, 0x00FF0000), (19, 0), (20, 0xFF030207), (21, int(os.environ.get("TTU_W3A", "0x50454428"), 0)), (22, 0xFF030407), (23, int(os.environ.get("TTU_W3B", "0x50400408"), 0)),
                 (26, 0), (27, 0)]:
        if (r == 20 and 11 in ins_regs) or (r == 22 and 12 in ins_regs):
            continue  # control word supplied by the kernel at run time
        s.append(mov_ri(M(r), v))
    s.append(nop(6))
    st = lambda slot, rb, rc: ctl(enc.build("ttust_", ImmU16=slot, Rb=f"R{M(rb)}", Rc=f"R{M(rc)}", src_rel_sb=0).bytes, 1, 0, 7, 0, 1)
    ld = lambda slot, rd, rd2, close=False: ctl(enc.build("ttuld__close" if close else "ttuld__no_close", ImmU16=slot,
                                                          Rd=f"R{M(rd)}", Rd2=f"R{M(rd2)}", dst_wr_sb=1).bytes,
                                                2 if close else 1, 0, 1, 7, 1)
    # as OptiX (optix_dump/FINDINGS.md): ray 1 (0x0c0/0x0d0) gets a copy of ray 0; a plain GAS root goes to 0x200
    stores = [st(0x000, 18, 20), st(0x040, 12, 10), st(0x050, 16, 14), st(0x080, 18, 22),
              st(0x0c0, 12, 10), st(0x0d0, 16, 14), st(0x200, 26, 24)]
    loads = [ld(0x300, 32, 34), ld(0x380, 18, 20, True)]  # only the slots read: hit/t/u/v and the early-stop status
    s.append(ctl(enc.build("ttuopen_", dual=1).bytes, 6, 0, 7, 7, 1))
    s.append(ctl(enc.build("ttumacrofuse_", Sb=len(stores) + 1 + len(loads)).bytes, 4, 0, 7, 7, 1))
    s += stores
    s.append(ctl(enc.build("ttugo_").bytes, 1, 0, 7, 7, 1))
    s += loads
    s.append(nop(6, 0x02))  # wait on the TTULD scoreboard (SB1) only; results in M(32..35) and M(18..19)
    if len(s) > sled_len:
        raise RuntimeError(f"patch stream {len(s)} > sled {sled_len}")
    s += [nop(1)] * (sled_len - len(s))  # any spare slots: 1-cycle nops
    for i, b in enumerate(s):
        patcher.patch_at(sec_off + sled_start + i * 16, b, PatchPolicy.REPLACE_FULL)

    # outputs: hit, t, status0, status1
    for k, src in [(1, 32), (2, 33), (3, 18), (4, 19)]:
        d, off = out_regs[k]
        patcher.patch_at(sec_off + off, mov_rr(d, M(src)), PatchPolicy.REPLACE_FULL)
    patcher.save(out_cubin)
    return {"kernel_regs": used, "scratch_base": B, "regcount": target, "sled_len": sled_len, "stream": len(s)}


if __name__ == "__main__":
    print(patch(Path(sys.argv[1]), Path(sys.argv[2])))
