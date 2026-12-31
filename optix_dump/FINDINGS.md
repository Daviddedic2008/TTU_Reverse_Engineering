# OptiX TTU control words (SM89, OptiX 9.1, driver traversal `traversal_mttu`)

How it was dumped: `optix_elfscan.exe ..\demos\pt_cube.optixir dump` builds the SDK path-tracer pipeline
with the disk cache off, then scans process memory for CUDA ELF images. `dump/pipe_02_42624.cubin`
holds `.text.traversal_mttu`, the traversal that `optixTrace` calls. The TTU instructions have no
mnemonic in nvdisasm; they are found by the opcode in the low 12 bits: 3d0 open, 9d4 macrofuse,
3d1 TTUST, 3d3 go, 3d2 TTULD. TTUST fields: rA = bits 32-39, slot = bits 40-55, rB = bits 64-71.

The control words are built at run time from one caller argument, R37:
`R37 = visMask | sbtStride<<8 | rayFlags<<16`. Raygen passes 0x101; closest-hit's shadow ray
passes 0x50101 (TERMINATE_ON_FIRST_HIT | DISABLE_ANYHIT).

Slot 0x000 (ray 0), words 0-3:
- w0 = visMask << 16
- w1 = a float derived from ray time (0 for us)
- w2 = byte1<<24 | 0x30207 | (flags & 0x30: cull back/front)
       | 0x80 if TERMINATE_ON_FIRST_HIT (4)
       | 0x800 if flags 4 and 8 (DISABLE_CLOSESTHIT) are both set
- w3 = 0x50000000 | (0x400408 + a + b [+0x5000 if flag/pipeline 0x100] [+0x50000 if 0x200])
       a = 0x20 if DISABLE_ANYHIT (1), 0x10 instead if CULL_ENFORCED_ANYHIT (0x80)
       b = 2 if ENFORCE_ANYHIT (2), 1 instead if CULL_DISABLED_ANYHIT (0x40)
       (+0x5000000 / 0xa000000 when pipeline const c[0x3][0x34] & 0x400, the opacity-micromap path)

Slot 0x080 (ray 1): w0/w1 as above, w2 = slot0.w2 + 0x200, w3 = slot0.w3 | 0x300000.

OptiX also stores slots 0x0c0, 0x0d0, 0x100, 0x180, 0x190 (we skip them) and loads
0x300, 0x310, 0x320, 0x380, 0x3c0, 0x3d0.

| word | ours (patch_ttu_inline.py) | OptiX radiance (flags 0) | OptiX shadow (flags 5) |
|---|---|---|---|
| slot0 w2 | 0xFF030207 | 0x01030207 | **0x01030287** |
| slot0 w3 | 0x50454428 | 0x50400408 | 0x50400428 |
| slot80 w2 | 0xFF030407 | 0x01030407 | **0x01030487** |
| slot80 w3 | 0x50400408 | 0x50700408 | 0x50700428 |

The top byte is the SBT stride from the caller (1 in the SDK, 0xFF in ours).
**OptiX sets bit 7 (0x80) of w2 in both control slots for TERMINATE_ON_FIRST_HIT.** On its own it had no visible effect in our query (see below).

## Test in the patched path tracer (2026-12-14)

`pt_ttu.cu` now passes control word 2 of both slots at run time (input markers 0x510B/0x510C;
`-DPT_FIRSTHIT=1` sets 0x80 on shadow rays, `=2` on every ray as a test). `patch_ttu_inline.py`
takes word 3 from `TTU_W3A` / `TTU_W3B` (defaults: our old 0x50454428 / 0x50400408).
Dragon scene, after 20 s:
- shadow rays only: 22.7 ms with or without the bit.
- all rays: still closest hits visually, with our word 3 (22.8 ms) and with OptiX's
  0x50400428 / 0x50700428 (24.9 ms, 1 reading).
So bit 7 alone does not give terminate-on-first-hit in our query. Open: the 5 slots OptiX writes
and we skip (0x0c0, 0x0d0, 0x100, 0x180, 0x190), or a per-ray t comparison to detect subtler effects.

## OptiX's extra stores (2026-12-14)

TTUST bits 12-15 are the predicate: OptiX stores 0x100, 0x180, 0x190 under @P0 and 0x200 under @!P0.
P0 = R31 != 0, set to 0 when the traversable handle is a plain GAS (type 0xd, root_hi |= 0x10000000:
our case) and to 1 for instance/transform roots. So for a single GAS the only extra stores are
0x0c0 = copy of 0x040 and 0x0d0 = copy of 0x050 (ray 1 = ray 0). The patcher now does these too
(22.9-23.0 ms, same as before).
With them, bit 7 on all rays, with either our or OptiX's word 3: still closest hits, no
structured image difference (only sampling noise) and no speed change. Terminate-on-first-hit
is therefore not reproduced; the remaining differences from OptiX are the SBT-stride byte of w2
(1 vs 0xFF) and the BVH format (our H-PLOC tree under a GAS header vs OptiX's own build).

## OptiX-built GAS + OptiX's exact words (2026-12-14)

`cornell_live.cu` test switch `CORNELL_OPTIX_GAS=1`: the TTU kernel traces an OptiX-built GAS
(fast-trace, rebuilt each frame) instead of the H-PLOC tree. `pt_ttu.cu -DPT_W2TOP=1u` sets the
SBT-stride byte as OptiX does. With w2 = 0x01030207/0x01030407 (+0x80), w3 = 0x50400428/0x50700428,
0x0c0/0x0d0 copies, bit 7 on all rays: image difference on the dragon 6.4 vs 9.6 between two runs
without the bit (time-based spin), walls 0.4 vs 0.6. Still no visible or timing effect.

Conclusion: with every TTUST that OptiX issues for a single GAS reproduced, the 0x80 bit does not
change what the query returns. Either the effect is only on traversal order/cost too small to show
here, or termination is carried out by the code after TTULD (OptiX's traversal loop re-issues
queries; 0x80 may only stop it from resuming after the first reported hit). Next check would be
the TTULD 0x380 status words with and without the bit (early-stop count per ray).

## Does the RT core read the GAS header? (2026-12-14)

No. `CORNELL_HDR=zero|junk` overwrites the copied OptiX header in front of our H-PLOC tree each frame
(root pointer unchanged). TTU renders stay correct (image means 56.05 / 56.05 / 56.04, no faults).
Only the root pointer (with 0x10000000 in the high word) and the tree itself are used; the header
matters only to OptiX's own traversal (the T-key comparison mode).
