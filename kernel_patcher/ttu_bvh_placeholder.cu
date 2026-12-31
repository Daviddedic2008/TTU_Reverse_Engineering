#include <stdint.h>

// Placeholder CUDA kernel designed for EOSS binary patching with TTU instructions.
// Host patches:
//   1. Input marker instructions (0x51010000..0x510A0000) capture live registers for
//      (ox, oy, oz, tmin, dx, dy, dz, tmax, root_lo, root_hi).
//   2. Contiguous 128-instruction membar.cta sled is replaced by register save/restore,
//      TTU control/ray/root setup, TTUOPEN.DUAL -> TTUMACROFUSE -> TTUST -> TTUGO -> TTULD.
//   3. Output marker instructions (0x52010000..0x52040000) receive TTU result registers.
extern "C" __global__ void ttu_bvh_trace(
    uint64_t bvh_root,
    const float* rays,
    uint32_t* out_hit,
    float* out_dist,
    float* out_u,
    float* out_v,
    int num_rays
) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_rays) return;

    const float* r = rays + tid * 8;
    float ox = r[0], oy = r[1], oz = r[2], tmin = r[3];
    float dx = r[4], dy = r[5], dz = r[6], tmax = r[7];

    uint32_t root_lo = (uint32_t)(bvh_root & 0xFFFFFFFFULL);
    uint32_t root_hi = (uint32_t)(bvh_root >> 32);

    uint32_t acc = 0;
    asm volatile(
        "{\n\t"
        "  .reg .u32 tmp;\n\t"
        "  mov.u32 %0, 0;\n\t"
        "  xor.b32 tmp, %1, 0x51010000; add.u32 %0, %0, tmp;\n\t"
        "  xor.b32 tmp, %2, 0x51020000; add.u32 %0, %0, tmp;\n\t"
        "  xor.b32 tmp, %3, 0x51030000; add.u32 %0, %0, tmp;\n\t"
        "  xor.b32 tmp, %4, 0x51040000; add.u32 %0, %0, tmp;\n\t"
        "  xor.b32 tmp, %5, 0x51050000; add.u32 %0, %0, tmp;\n\t"
        "  xor.b32 tmp, %6, 0x51060000; add.u32 %0, %0, tmp;\n\t"
        "  xor.b32 tmp, %7, 0x51070000; add.u32 %0, %0, tmp;\n\t"
        "  xor.b32 tmp, %8, 0x51080000; add.u32 %0, %0, tmp;\n\t"
        "  xor.b32 tmp, %9, 0x51090000; add.u32 %0, %0, tmp;\n\t"
        "  xor.b32 tmp, %10, 0x510A0000; add.u32 %0, %0, tmp;\n\t"
        "  membar.cta;\n\t"
        "}\n\t"
        : "=r"(acc)
        : "r"(__float_as_uint(ox)), "r"(__float_as_uint(oy)),
          "r"(__float_as_uint(oz)), "r"(__float_as_uint(tmin)),
          "r"(__float_as_uint(dx)), "r"(__float_as_uint(dy)),
          "r"(__float_as_uint(dz)), "r"(__float_as_uint(tmax)),
          "r"(root_lo), "r"(root_hi)
        : "memory"
    );

    if (acc == 0xDEADBEEFU) {
        out_hit[0] = acc;
    }

#define TTU_SLOT1 asm volatile("membar.cta;" ::: "memory");
#define TTU_SLOT4 TTU_SLOT1 TTU_SLOT1 TTU_SLOT1 TTU_SLOT1
#define TTU_SLOT16 TTU_SLOT4 TTU_SLOT4 TTU_SLOT4 TTU_SLOT4
#define TTU_SLOT64 TTU_SLOT16 TTU_SLOT16 TTU_SLOT16 TTU_SLOT16
    TTU_SLOT64
    TTU_SLOT64

    // Prevent ptxas from hoisting output markers above the membar sled.
    uint32_t out_seed = 0;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(out_seed) :: "memory");

    uint32_t o_hit = 0, o_dist = 0, o_u = 0, o_v = 0;
    asm volatile(
        "{\n\t"
        "  xor.b32 %0, %4, 0x52010000;\n\t"
        "  xor.b32 %1, %4, 0x52020000;\n\t"
        "  xor.b32 %2, %4, 0x52030000;\n\t"
        "  xor.b32 %3, %4, 0x52040000;\n\t"
        "}\n\t"
        : "=r"(o_hit), "=r"(o_dist), "=r"(o_u), "=r"(o_v)
        : "r"(out_seed)
        : "memory"
    );

    out_hit[tid] = o_hit;
    out_dist[tid] = __uint_as_float(o_dist);
    out_u[tid] = __uint_as_float(o_u);
    out_v[tid] = __uint_as_float(o_v);
}
