# Kernel patcher

Puts raw RT core instructions into compiled CUDA kernels. `patch_ttu_inline.py` patches a full kernel, such as the one in `demos/`; `run_patched.bat` shows
the patched instructions and runs a kernel. The rest of this page is the first pipeline, on a small test kernel.

## SM89 CPU-BVH to Hardware TTU Pipeline

Pipeline in `TTU_Reverse_Engineering\kernel_patcher\` that builds an SM89-compatible 12-wide BVH on the CPU, compiles a placeholder CUDA kernel, patches native Ada (`sm_89`) Tree Traversal Unit (TTU) instructions into the cubin via **EOSS** (`EOSS_Base/eoss-framework`), traces rays on the GPU via `nvcuda.dll`, and verifies results against a CPU Möller–Trumbore reference.

---

## 1. Files & Usage

| File | Responsibility |
| :--- | :--- |
| `cpu_bvh.py` | Test scenes (`make_scene`), top-down 12-ary BVH construction + BFS Complet/Mode-1 serialization (`build_bvh`), and reference intersector (`moller_trumbore_closest`). |
| `ttu_bvh_placeholder.cu` | Placeholder CUDA kernel (`ttu_bvh_trace`) with XOR input/output markers, dead-code anchor, and a 128-instruction `membar.cta` patch sled. |
| `patch_and_run_ttu_bvh.py` | End-to-end driver: builds BVH, compiles `.cu`, sets kernel regcount to `80`, patches SASS with EOSS, optionally diffs SASS, runs kernel via `nvcuda.dll`, and verifies outputs. |
| `sass_diff.py` | Invoked by `--diff`; diffs original vs. patched `.text` instructions via `cuobjdump` (with EOSS `Decoder` fallback for TTU opcodes). |

### Commands (run from `TTU_Reverse_Engineering\`)

```powershell
# Full build, EOSS patch, SASS diff, and GPU verification on the 202-triangle demo scene
EOSS_Base\eoss-framework\.venv\Scripts\python.exe kernel_patcher\patch_and_run_ttu_bvh.py --scene demo --diff

# Quick run on the 1-triangle unit scene reusing the existing placeholder .cubin
EOSS_Base\eoss-framework\.venv\Scripts\python.exe kernel_patcher\patch_and_run_ttu_bvh.py --scene unit --skip-compile
```

### CLI Options (`patch_and_run_ttu_bvh.py`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--sm` | `89` | Target SM passed to `nvcc`, `ISASpec.load`, and `sass_diff.py`. |
| `--scene` | `demo` | Scene preset: `demo` or `unit`. |
| `--num-tris` | `200` | Base grid triangles for `demo` (plus 2 overlapping triangles = `num_tris + 2`). |
| `--cu` | `ttu_bvh_placeholder.cu` | Input CUDA kernel source. |
| `--cubin` | `ttu_bvh_placeholder.cubin` | Compiled placeholder cubin path. |
| `--out` | `ttu_bvh_placeholder.cubin.patched` | Output EOSS-patched cubin path. |
| `--ccbin` | auto-detected | Optional MSVC `cl.exe` directory for `nvcc -ccbin`. |
| `--skip-compile` | `false` | Reuse `--cubin` instead of running `nvcc`. |
| `--diff` | `false` | Run `sass_diff.py --orig <cubin> --sm <sm> --only-changed <out>` after patching. |

---

## 2. End-to-End Flow

1. **CPU BVH Build (`cpu_bvh.py`)**: `make_scene` generates triangles and test rays; `build_bvh` partitions primitives into a <=12-wide hierarchy and serializes 128-byte **Complet** internal nodes + 128-byte **Mode-1** triangle leaves using relative offsets.
2. **Placeholder Compile (`nvcc`)**: Compiles `ttu_bvh_placeholder.cu` to ELF64 `.cubin` for `sm_<sm>`.
3. **EOSS Binary Patch (`patch_cubin_with_ttu`)**: Updates `.nv.info` and ELF `sh_info` regcount to `80`, locates compiler-assigned input/output registers and the 128-slot `MEMBAR.SC.CTA` sled from `cuobjdump`, replaces markers and sled instructions using `Encoder.build` + `write_control` + `BinaryPatcher.patch_at`, and saves `<out>`.
4. **GPU Trace & Check (`run_bvh_on_gpu`, `main`)**: Allocates and uploads the BVH and rays via `nvcuda.dll`, tags bit 60 (`0x10000000 << 32`) of the BVH root pointer, launches `ttu_bvh_trace`, decodes `(prim_id, t, u, v)`, and checks every ray against `moller_trumbore_closest`.

---

## 3. CPU BVH Builder (`cpu_bvh.py`)

### 3.1 Scene Presets (`make_scene`)

- **`unit`**: 1 triangle in `z = 0` and 3 axis-aligned rays (2 hits, 1 miss).
- **`demo`**: `num_tris` triangles on a 20-column jittered grid (`random.Random(42)`) plus 2 overlapping triangles at `z = 4.0` and `z = 1.5` (to test closest-hit occlusion). Test rays cover sampled centroids (`{0, num_tris//8, num_tris//3, num_tris//2, num_tris-1}`), the overlapping pair, an oblique diagonal ray at triangle 1, and 2 distant misses.

### 3.2 Tree Construction Algorithm (`_build_12wide_tree`)

`cpu_bvh.py` builds a **top-down longest-axis object-median 12-ary BVH** directly from `float32`-snapped triangle AABBs (`tri_aabb`) and AABB centroids:

1. If `len(prims) <= 12`, return one Complet node whose children are those `len(prims)` leaf triangles.
2. Otherwise, start with `groups = [prims]` and repeat while `len(groups) < 12 and any(len(g) > 12 for g in groups)`:
   - Pop the largest group `g`.
   - Find the centroid extent axis `max(range(3), key=lambda a: cmax[a] - cmin[a])`.
   - Sort `g` along that centroid axis and split at `mid = len(g) // 2` into `g[:mid]` and `g[mid:]`.
3. Convert groups of size `1` directly into leaf nodes and recurse with `_build_12wide_tree(g)` on groups with `> 1` primitives. Merge child AABBs bottom-up via `_merge_node_aabbs`.

**Fanout bounds**: Every Complet is guaranteed **at most 12 children** (`+1` group per loop iteration while `len(groups) < 12`), matching the 12 hardware slots. It is **not** guaranteed to fill all 12 slots: splitting stops as soon as all sub-groups have `<= 12` primitives:
- `N = 20`: splits once into `[10, 10]` -> 2-wide root above two 10-leaf Complets.
- `N = 96`: splits into `[12] * 8` -> 8-wide root with 4 unused slots.
- `demo` (`N = 202`): root is 12-wide, depth-1 Complets have widths `[3, 3, 3, 3, 2, 2, 2, 2, 12, 2, 12, 2]`, and depth-2 has 24 leaf-parent Complets (`1 + 12 + 24 = 37` Complets total).

### 3.3 BFS Serialization & Binary Layout (`build_bvh`)

`build_bvh` flattens `_BVHNode`s into a position-independent `bytes` blob made of 128-byte blocks:
- **Phase 1 (BFS internal queue)**: Assigns `block_idx = 0` to `root` and appends each Complet's internal children (`tri is None`) contiguously (`int_base_block`), recording `parent_block_idx` and `parent_slot`.
- **Phase 2 (leaves)**: Iterates Complets in BFS order and appends 128-byte Mode-1 leaf blocks (`leaf_base_block`) contiguously after `complets[0..C-1]`.

#### 128-Byte Complet Block (`+0x00 .. +0x7F`)

- **Header (`+0x00 .. +0x1F`, `<I3fIIiI`)**:
  - `+0x00` (`u32`): `ntype | (ex << 8) | (ey << 16) | (ez << 24)`. `ntype` is `0x60` if the Complet has leaf children, else `0x40`. `ex, ey, ez` are 8-bit IEEE exponents from `_compute_complet_grid` (`ceil(log2(ext)) + 127`, adjusted so `ldexp(1.0, e - 127) >= ext`, or `0` if `ext <= 0`).
  - `+0x04` (`f32[3]`): `orig[0..2]` = component-wise `min` corner of all child AABBs.
  - `+0x10` (`u32`): `leaf_rel` = relative **byte** offset `(leaf_base_block - block_idx) * 128` (`0` if no leaves).
  - `+0x14` (`u32`): `pword` = `0xF0000000` (root) or `parent_slot << 28`.
  - `+0x18` (`i32`): `prel` = `0` (root) or signed **block** offset `parent_block_idx - block_idx`.
  - `+0x1C` (`u32`): `int_rel` = relative **block** offset `int_base_block - block_idx` (`1` if no internal children).
- **12 Child Slots (`+0x20 .. +0x7F`, 8 bytes each `<2I`)**:
  `_quantize_bounds` maps each child AABB onto an 8-bit `[0..255]` grid (`step = ldexp(1.0, exp - 127) / 256.0`, or `(0, 0xFF)` when `exp == 0`):
  - `w_lo = qx_lo | (qx_hi << 8) | (qy_lo << 16) | (qy_hi << 24)`
  - `w_hi = qz_lo | (qz_hi << 8) | (b6 << 16) | (b7 << 24)` with `(b6, b7) = (0xFF, 0x81)` (leaf), `(0xFF, 0x00)` (internal), or `w_lo = 0, w_hi = 0x000000FF` (empty slot).

#### 128-Byte Mode-1 Triangle Leaf (`encode_mode1_triangle_block`)

Lossless `s = 0` IEEE-754 bit-replacement encoding for one opaque triangle `(v0, v1, v2)`:
- `+0x00 .. +0x0B` (`3 × f32`): anchor vertex `v0`.
- `+0x0C .. +0x73` (`26 × u32`): bit-packed low `widths[a]` bits (`px, py, pz`) of `v1` then `v2`, where `widths[a] = max(1, ((u1[a] ^ u0[a]) | (u2[a] ^ u0[a])).bit_length())`. At shift `s = 0`, replacing the low `widths[a]` bits of `v0` reconstructs exact `float32` vertices `v1, v2`.
- `+0x74` (`u32`): `0x80000000` (opaque flag).
- `+0x78` (`u32`): `0x80000000 | (prim_id & 0x7FFFFFFF)`.
- `+0x7C` (`u32`): `(px - 1) | ((py - 1) << 5) | ((pz - 1) << 10) | (0 << 24) | (1 << 29)`.

---

## 4. Placeholder Kernel (`ttu_bvh_placeholder.cu`)

`ttu_bvh_trace(bvh_root, rays, out_hit, out_dist, out_u, out_v, num_rays)` gives the compiler stable anchors that survive `-O3` optimization so EOSS can locate register assignments and inject TTU SASS without hardcoding register numbers:

1. **Input Markers (`0x51010000 .. 0x510A0000`)**: Ten PTX `xor.b32 tmp, %input, 0x510k0000; add.u32 acc, acc, tmp;` instructions plus `membar.cta` force `ptxas` to load `(ox, oy, oz, tmin, dx, dy, dz, tmax, root_lo, root_hi)` into live SASS registers (`R*` or `UR*`).
2. **Dead Anchor (`0xDEADBEEFU`)**: `if (acc == 0xDEADBEEFU) out_hit[0] = acc;` prevents dead-code elimination of the input block.
3. **128-Slot Patch Sled (`TTU_SLOT64` × 2)**: 128 back-to-back `membar.cta` statements compile into 128 contiguous 16-byte `MEMBAR.SC.CTA` instructions (`2048` bytes) to host the injected TTU sequence.
4. **`%clock` Barrier & Output Markers (`0x52010000 .. 0x52040000`)**: Reading `%%clock` prevents `ptxas` from hoisting the four output `xor.b32` instructions above the sled; each output marker exposes the compiler-allocated register for `(o_hit, o_dist, o_u, o_v)` before writing to global memory.

---

## 5. EOSS Binary Patching (`patch_and_run_ttu_bvh.py`)

`patch_cubin_with_ttu(in_cubin, out_cubin, sm="89")` executes these steps in order:

1. **Load EOSS & Cubin**: Loads `spec = ISASpec.load(sm=sm)`, `enc = Encoder(spec)`, and `patcher = BinaryPatcher(in_cubin)`, targeting the first CUDA text section `(sec_off, _, sec_name)`.
2. **Update Kernel Regcount (`_update_regcount`, `target_regs = 80`)**:
   - Scans ELF images via `scan_images()` and `parse_nvinfo_records()`, updating `EIATTR_REGCOUNT` (`attr == 0x2F`) scalar payload to `80`.
   - Updates the upper byte of `.text.<kernel>` ELF section header `sh_info` (`hdr + 0x2C`) to `80 << 24` so the CUDA driver allocates `R0..R79` (the injected code uses up to `R67`).
3. **Disassemble & Locate Targets**: Calls `get_sass_dump()` + `parse_sass_instructions()`, extracting:
   - `in_regs[1..10]`: `(is_ur, reg_num, offset)` from lines containing `0x51010000..0x510A0000`.
   - `out_regs[1..4]`: `(reg_num, offset)` from lines containing `0x52010000..0x52040000`.
   - `dead_offs`: offsets containing `0xdeadbeef`.
   - `(sled_start, sled_len)`: longest contiguous 16-byte run of `MEMBAR.SC.CTA`.
4. **Instruction Encoding & Control Words**:
   Every patched 16-byte instruction is assembled with `enc.build(...)` and finalized via `write_control(..., stall, yield_, wr_bar, rd_bar, wt_bar)`:
   - `nop_` (`stall`, `wr_bar=7`, `rd_bar=7`, `wt_bar`).
   - `mov__RR`, `mov__RU`, `mov__RI`: explicitly pass **`PixMaskU04=0xF`** so all 4 lanes mod-4 in a warp execute the register move.
   - `ttust_`: `(ImmU16=slot, Rb, Rc, src_rel_sb=0)`, `stall=1, yield_=1, wr_bar=7, rd_bar=0, wt_bar=0`.
   - `ttuld__no_close` / `ttuld__close`: `(ImmU16=slot, Rd, Rd2, dst_wr_sb=1)`, `stall=(2 if close else 1), yield_=1, wr_bar=1, rd_bar=7, wt_bar=0`.
5. **Patch Input Markers & Dead Branch (`PatchPolicy.REPLACE_FULL`)**:
   - Reads original scheduling via `read_control()`; forces `wt_bar=0x3F` on the earliest input marker (`first_in`) and preserves `orig["wt_bar"]` on the rest so prior global `LDG.E` ray loads complete before capture.
   - Regular `R*` inputs are copied into `R36..R45` (`35 + k`); uniform `UR*` inputs emit a `nop_` at the marker (and are read directly inside the sled via `mov__RU`).
   - All `dead_offs` instructions are replaced with `make_nop()`.
6. **Build & Write the 128-Slot TTU Sled**:
   - **Prolog**: `nop_(stall=8, wt_bar=0x3F)`, save compiler live registers `R0..R17 -> R46..R63`.
   - **Input & SM89 Control Setup**:
     - Ray -> `R10..R13` (`ox, oy, oz, tmin`), `R14..R17` (`dx, dy, dz, tmax`); tagged BVH root -> `R24..R25` (`root_lo, root_hi`).
     - Constants via `mov__RI`: `R18 = 0x00FF0000`, `R19 = 0`, `R20..R21 = (0xFF030207, 0x50454428)` (Ray 0 `ctrlA`: opaque closest-hit), `R22..R23 = (0xFF030407, 0x50400408)` (Ray 1 `ctrlB`), `R26..R31 = 0`, then `nop_(stall=6)`.
   - **TTU Macro Sequence**:
     - `ttuopen_(dual=1)` (`stall=6, yield_=1`), `ttumacrofuse_(Sb=12)` (`stall=4, yield_=1`)
     - 5 × `ttust_`: `0x000 (R18,R20)`, `0x040 (R12,R10)`, `0x050 (R16,R14)`, `0x080 (R18,R22)`, `0x200 (R26,R24)`
     - `ttugo_` (`stall=1, yield_=1`)
     - 6 × `ttuld_`: `0x300 -> (R32,R34)` (`R32=hit|prim_id, R33=t, R34=±u, R35=v`), `0x310 -> (R14,R16)`, `0x320 -> (R28,R30)`, `0x380 -> (R18,R20)`, `0x3C0 -> (R22,R24)`, `0x3D0 (close=True) -> (R26,R28)`
   - **Epilog & Padding**: `nop_(stall=6, wt_bar=0x3F)` waits for `SB1`, moves `(R32..R35) -> (R64..R67)`, restores `R46..R63 -> R0..R17`, pads to `sled_len` (128) with `make_nop()`, and writes each slot to `sec_off + sled_start + i * 16` via `PatchPolicy.REPLACE_FULL`.
7. **Patch Output Markers & Save**: Replaces `out_regs[1..4]` with `make_mov_rr(dst_r, 63 + k)` (`R64..R67` -> `o_hit, o_dist, o_u, o_v`) and calls `patcher.save(out_cubin)`.

---

## 6. GPU Execution & Verification (`run_bvh_on_gpu`, `main`)

1. Loads the patched cubin with `nvcuda.dll` (`cuInit`, `cuDeviceGet`, `cuCtxCreate_v2`, `cuModuleLoadData`, `cuModuleGetFunction`).
2. Allocates and uploads `bvh_bytes` to `d_bvh`, setting SM89 internal-node root tag bit 60: `tagged_root = d_bvh.value | (0x10000000 << 32)`.
3. Packs each ray as 8 `<I` float32 words `[ox, oy, oz, tmin, dx, dy, dz, tmax]`, uploads `d_rays`, allocates output buffers, and launches `ttu_bvh_trace` (`block = 32`, `grid = (n + 31) // 32`).
4. Decodes per-ray outputs: `0xFFFFFFFF` indicates a miss (`prim_id = -1`, `t = -1.0`, `u = 0.0`, `v = 0.0`); hits extract `prim_id = w0 & 0x7FFFFFFF`, `t = u2f(od[i])`, `u = abs(u2f(ou[i]))`, and `v = u2f(ov[i])`.
5. Compares against `moller_trumbore_closest`: every ray must satisfy `gpu_pid == ref_pid` and, on hits, `abs(gpu_t - ref_t) < 1e-4`.
