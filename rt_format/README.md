# RT core memory format

The structs and constants of the bottom level BVH (BLAS) the RT core reads, on SM 8.9 (RTX 40 series). QPLOC and the CPU builder both write it.

```
blas.hpp / blas.cpp       format structs + constants; buildTriangleBlock (one leaf block)
geometry.hpp              vec3, Triangle, Aabb
```

## The format

Decoded from BVHs that the driver built (`run_with_optix/dumps/`), checking every rule against all of them:

- *Complet* (128 B internal node): type 0x60, per-axis exponents + float origin (the child
  grid), leaf window (bytes to the first leaf block), slot word (slot in parent, first
  triangle), parent and child-group offsets (in complets), 12 child records.
- *Child record* (8 B): 6 quantized bounds (rounded outward on the parent's grid), meta 0xff,
  end marker `endTriangle << 3 | blocksAdvanced` (0 = internal child).
- *Leaf block* (128 B): one full-precision anchor vertex; other vertices bit-packed as windows
  `[shift, shift + k)` of the anchor's float bits; triangles as 14-bit entries (flags + three
  4-bit indices) growing down from bit 960; primitive IDs as w-bit fields replacing the low
  bits of triangle 0's ID; header word with k's, w, triangle count, shift, mode.
- *Primitive word* (+0x78): `idClass << 29 | primId`. idClass is chosen once for the whole BLAS
  from its largest ID (4 = 12 bits, 3 = 16, 2 = 20, 1 = 24, 0 = 28). Found only when a
  4096+ triangle scene failed on the hardware: smaller dumps all use class 4.

## Not decoded yet

- Triangle flag bits (non-opaque, no-cull) are always 0 (opaque); their meaning is not decoded.
