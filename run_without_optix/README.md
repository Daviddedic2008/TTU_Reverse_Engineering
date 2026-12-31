# ttu_direct: our BVH on the RT core with raw TTU instructions (no OptiX)

`ttu_direct.py` takes the host-built BVH (`cpu_builder/` builder + encoder), puts it in device memory and
traverses it with a compute kernel that issues the TTU sequence itself. EOSS encodes the TTU
instructions (`eoss.enc.generator.Encoder` on the SM89 ISA JSON) and patches them into the cubin
(`eoss.binary.BinaryPatcher`). SM89 is assumed to use the same TTU protocol and slot layout as
SM120 (EoSS paper, "RTCore RE status").

```
python ttu_direct.py grid8 --dry-run      generate + compile + patch; print the TTU sequence
python ttu_direct.py grid8 --no-patch     plumbing test: run the UNPATCHED marker kernel (no TTU)
python ttu_direct.py grid8                the real run on the RT core
python ttu_direct.py random1000 --st 0x0=0x1,0,0,0 --st 0x40=origin --st 0x50=direction \
       --st 0x80=0,0,0,0xff --st 0x100=root --st 0x180=0,0,0,0      set the control words
```
Use the EOSS venv's Python (`..\EOSS_Base\eoss-framework\.venv\Scripts\python.exe`)
or any Python 3.10+ (the script loads EOSS from `EOSS_DIR`, default the path above).

## How it works

1. **Kernel with markers** (`build/ttu_kernel.cu`, generated). The TTU sequence is written as
   volatile global stores and loads at unique offsets (0x1xxxx) on a dummy pointer. ptxas then gives
   every TTUST/TTULD operand an aligned register quad and keeps the sequence in order.
2. **EOSS patch** (`build/ttu_kernel.cubin.patched`). Each marker is replaced in place:
   `TTUOPEN → TTUMACROFUSE n → TTUST [off], Rq, Rq+2 … → TTUGO → TTULD Rq, Rq+2, [off] … → TTULD.CLOSE`.
   `n` is the number of TTU instructions after the macro-fuse. The patch fails if ptxas put
   anything inside the sequence. Waits on the input loads are moved onto TTUOPEN, so nothing
   inside the fused group waits on memory. TTULD keeps its marker's write barrier, so the result
   stores still wait for it.
3. **Host** (`ttu_host.cpp`): builds and encodes the scene, uploads the BLAS, fills the TTUST
   slots for each ray, launches the kernel, dumps the raw TTULD words and compares every word with
   a CPU brute-force trace. That comparison shows which word holds t and which holds primId.

## Slots (defaults, as found by the sweeps on SM89; see build/sweeps/ and build/layouts.log)

| TTUST | value | | TTULD | seen |
|---|---|---|---|---|
| 0x000 | control word 1: unknown, default 0. w2 bits 0-2 / 19 force a fixed status | | 0x300 | w0-1: node address handed back, w3: status `e00000xx` |
| 0x040 | `ox, tmin, oy, oz` (**w1 = tmin**, not w3 as in the slides; must be >= 0) | | 0x310 | always 0 so far |
| 0x050 | `dx, tmax, dy, dz` (**w1 = tmax**; tmin > tmax -> status `e000001a`) | | 0x380 (.CLOSE) | echoes the 0x100 root value |
| 0x080 | control word: unknown, default 0 (no single bit has any effect) | | | |
| 0x100 | `0, 0, complet_addr >> 7, type << 24` (`--root enc7 --root-type 0x03`) | | | |
| 0x180 | control word 2: unknown, default 0 (no single bit has any effect) | | | |

The xyz order inside 0x40/0x50 is not confirmed yet: the TTU currently stops at the root
(status `e0000038`, root address returned) for every ray, so no triangle has been tested.

Statuses seen in 0x300 w3: `e0000019` tmin/tmax word negative, `e000001a` tmin > tmax,
`e0000038` + node address (root type 0x03/05/07/09), `e0000021` (type 0x0b/0d/0f),
`a0000000` (type 0x02/0x13), `e0000010/11/13/16` (0x0 w2 mode bits).

Tools: `ttu_sweep.py` (bit/byte/root sweeps, logs in `build/sweeps/<time>/`), `ttu_layouts.py`
(word layouts per slot, e.g. `"0x40=ox,0.0,oy,oz type=0x05"`, logs to `build/layouts.log`).

## Known unknowns

- The control words at 0x000, 0x080 and 0x180 are not public. The slides call them "magic values",
  copied from Vulkan/OptiX. With zeros the RT core may ignore the ray, fault, or hit the Windows
  GPU watchdog (TDR, a ~2 s display reset).
- What the root pointer must point at: the complet (default), or a BLAS with a header
  (`--header ..\run_with_optix\dumps\grid8.bin` prepends a driver header patched like `rt_trace` does).
- The TTULD.CLOSE close bit follows the ISA spec (bit 74). EOSS's `ttu_sm120.json` canonical
  sequence has bit 72 set instead.
