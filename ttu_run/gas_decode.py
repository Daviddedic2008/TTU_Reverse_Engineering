"""Print the complets and leaf blocks of a GAS dumped by gas_dump.exe.

    python gas_decode.py FILE.bin [--raw]

Header fields used: +0x10 leaf section offset, +0x20 root complet offset, +0xd0 base address.
Complets are taken to be the 128-byte lines from the root up to the leaf section.
"""
import struct
import sys


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def f32(b, o):
    return struct.unpack_from("<f", b, o)[0]


def complet(b, at, raw):
    t, ex, ey, ez = b[at], b[at + 1], b[at + 2], b[at + 3]
    org = [f32(b, at + 4 + 4 * k) for k in range(3)]
    w10, w14, w18, w1c = (u32(b, at + o) for o in (0x10, 0x14, 0x18, 0x1c))
    step = [2.0 ** (e - 135) if e else 0.0 for e in (ex, ey, ez)]
    print(f"complet @0x{at:x}: type 0x{t:02x} exp ({ex},{ey},{ez}) origin ({org[0]:g},{org[1]:g},{org[2]:g})")
    print(f"   +0x10 0x{w10:08x}  +0x14 0x{w14:08x} (slot {w14 >> 28}, tri {(w14 >> 24) & 15}, low 0x{w14 & 0xffffff:06x})"
          f"  +0x18 0x{w18:08x}  +0x1c 0x{w1c:08x}")
    for s in range(12):
        r = b[at + 0x20 + 8 * s: at + 0x28 + 8 * s]
        lo = [r[0], r[2], r[4]]
        hi = [r[1], r[3], r[5]]
        if any(l > h for l, h in zip(lo, hi)):
            if raw:
                print(f"   slot {s:2d}: empty   {r.hex(' ')}")
            continue
        box = [(org[a] + lo[a] * step[a], org[a] + (hi[a] + 1) * step[a]) for a in range(3)]
        bs = " ".join(f"[{p:g},{q:g}]" for p, q in box)
        print(f"   slot {s:2d}: meta {r[6]:02x} {r[7]:02x} ({r[7]:08b})  q {lo}/{hi}  box {bs}")


def leaf(b, at):
    hdr = u32(b, at + 0x7c)
    kx, ky, kz = (hdr & 31) + 1, ((hdr >> 5) & 31) + 1, ((hdr >> 10) & 31) + 1
    print(f"leaf block @0x{at:x}: header 0x{hdr:08x} mode {hdr >> 29} shift {(hdr >> 24) & 31} "
          f"k ({kx},{ky},{kz}) bits15-23 0x{(hdr >> 15) & 0x1ff:03x}  +0x78 0x{u32(b, at + 0x78):08x}")
    anchor = [f32(b, at + 4 * k) for k in range(3)]
    print(f"   anchor ({anchor[0]:g},{anchor[1]:g},{anchor[2]:g})")
    words = [u32(b, at + o) for o in range(0, 0x80, 4)]
    print("   " + " ".join(f"{w:08x}" for w in words[:16]))
    print("   " + " ".join(f"{w:08x}" for w in words[16:]))


def main():
    path = sys.argv[1]
    raw = "--raw" in sys.argv
    b = open(path, "rb").read()
    leafsec, root, base = u32(b, 0x10), u32(b, 0x20), struct.unpack_from("<Q", b, 0xd0)[0]
    print(f"{path}: size 0x{len(b):x} magic 0x{u32(b, 0):08x} ver {u32(b, 4)} total 0x{u32(b, 8):x} "
          f"leaf section 0x{leafsec:x} root 0x{root:x} base 0x{base:x}")
    print("header words 0x00-0xff:")
    for o in range(0, 0x100, 16):
        print(f"   {o:03x}: " + " ".join(f"{u32(b, o + k):08x}" for k in range(0, 16, 4)))
    for at in range(root, leafsec, 128):
        complet(b, at, raw)
    at = leafsec
    while at + 128 <= len(b) and (u32(b, at + 0x7c) >> 29) == 1:
        leaf(b, at)
        at += 128


if __name__ == "__main__":
    main()
