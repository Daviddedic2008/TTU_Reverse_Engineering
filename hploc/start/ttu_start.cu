// Arbitrary-start traversal test (BMA-style): one TTU closest-hit query per ray, each from its own
// start complet (roots[i], tagged like the BVH root). The trace site is ttuTrace from demo/pt_ttu.cu,
// patched the same way:
//   nvcc -cubin -O3 -arch=sm_89 -std=c++17 start/ttu_start.cu -o start/ttu_start.cubin
//   python ../Binary_Injector/patch_ttu_inline.py start/ttu_start.cubin start/ttu_start.patched.cubin
#include <cstdint>
#include <cuda_runtime.h>

// ---- the TTU query site: closest hit of (o, d) in [0.01, tmax]. Retried from the root while the RT
// core reports an unfinished traversal (result slot 0x380 non-zero), as in demo/flyby.cu.
#ifndef PT_W2TOP
#define PT_W2TOP 0xFFu  // top byte of control word 2 (OptiX: the SBT stride, 1)
#endif
#ifndef PT_FIRSTHIT
#define PT_FIRSTHIT 0  // 1: set bit 7 on shadow rays (no measured effect yet, see optix_dump/FINDINGS.md)
#endif
__device__ float g_tmin = 0.01f;  // read through a volatile load: a literal tmin gets constant-folded past its marker
__device__ __forceinline__ void ttuTrace(unsigned long long root, uint32_t* sink, float3 o, float3 d, float tmax, uint32_t c0, uint32_t c1,
                                         uint32_t& hit, float& t) {
    const float tmin = *(volatile float*)&g_tmin;
    const uint32_t rlo = (uint32_t)(root & 0xFFFFFFFFull), rhi = (uint32_t)(root >> 32);
#pragma unroll 1
    for (int attempt = 0; attempt < 16; ++attempt) {
        uint32_t acc = 0;
        asm volatile(
            "{\n\t .reg .u32 tmp;\n\t mov.u32 %0, 0;\n\t"
            " xor.b32 tmp, %1, 0x51010000; add.u32 %0, %0, tmp;\n\t"
            " xor.b32 tmp, %2, 0x51020000; add.u32 %0, %0, tmp;\n\t"
            " xor.b32 tmp, %3, 0x51030000; add.u32 %0, %0, tmp;\n\t"
            " xor.b32 tmp, %4, 0x51040000; add.u32 %0, %0, tmp;\n\t"
            " xor.b32 tmp, %5, 0x51050000; add.u32 %0, %0, tmp;\n\t"
            " xor.b32 tmp, %6, 0x51060000; add.u32 %0, %0, tmp;\n\t"
            " xor.b32 tmp, %7, 0x51070000; add.u32 %0, %0, tmp;\n\t"
            " xor.b32 tmp, %8, 0x51080000; add.u32 %0, %0, tmp;\n\t"
            " xor.b32 tmp, %9, 0x51090000; add.u32 %0, %0, tmp;\n\t"
            " xor.b32 tmp, %10, 0x510A0000; add.u32 %0, %0, tmp;\n\t"
            " xor.b32 tmp, %11, 0x510B0000; add.u32 %0, %0, tmp;\n\t"   // control word 2, slot 0x000
            " xor.b32 tmp, %12, 0x510C0000; add.u32 %0, %0, tmp;\n\t"   // control word 2, slot 0x080
            " membar.cta;\n\t}\n\t"
            : "=r"(acc)
            : "r"(__float_as_uint(o.x)), "r"(__float_as_uint(o.y)), "r"(__float_as_uint(o.z)), "r"(__float_as_uint(tmin)),
              "r"(__float_as_uint(d.x)), "r"(__float_as_uint(d.y)), "r"(__float_as_uint(d.z)), "r"(__float_as_uint(tmax)),
              "r"(rlo), "r"(rhi), "r"(c0), "r"(c1)
            : "memory");
        if (acc == 0xDEADBEEFu) sink[0] = acc;
#define TTU_SLOT1 asm volatile("membar.cta;" ::: "memory");
#define TTU_SLOT4 TTU_SLOT1 TTU_SLOT1 TTU_SLOT1 TTU_SLOT1
#define TTU_SLOT16 TTU_SLOT4 TTU_SLOT4 TTU_SLOT4 TTU_SLOT4
#define TTU_SLOT64 TTU_SLOT16 TTU_SLOT16 TTU_SLOT16 TTU_SLOT16
        TTU_SLOT16 TTU_SLOT16  // 32-instruction sled: the patch sequence is 27
        uint32_t seed = 0;
        asm volatile("mov.u32 %0, %%clock;" : "=r"(seed) :: "memory");
        uint32_t h, dt, s0, s1;
        asm volatile(
            "{\n\t add.u32 %0, %4, 0x52010000;\n\t add.u32 %1, %4, 0x52020000;\n\t"   // add, not xor: xors get fused
            " add.u32 %2, %4, 0x52030000;\n\t add.u32 %3, %4, 0x52040000;\n\t}\n\t"   // into one LOP3 with the status test
            : "=r"(h), "=r"(dt), "=r"(s0), "=r"(s1) : "r"(seed) : "memory");
        hit = h; t = __uint_as_float(dt);
        if ((s0 | s1) == 0) break;  // finished traversal
    }
}


// rays: 8 floats each (origin, tmin unused, direction, tmax); hit = primitive or 0xffffffff, t
extern "C" __global__ void __launch_bounds__(64) ttu_start(const float4* __restrict__ rays, const unsigned long long* __restrict__ roots,
                                                         uint32_t* hit, float* dist, uint32_t n, uint32_t* sink) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 a = rays[2 * i], b = rays[2 * i + 1];
    uint32_t h; float t;
    ttuTrace(roots[i], sink, make_float3(a.x, a.y, a.z), make_float3(b.x, b.y, b.z), b.w, 0xFF030207u, 0xFF030407u, h, t);
    hit[i] = h; dist[i] = t;
}
