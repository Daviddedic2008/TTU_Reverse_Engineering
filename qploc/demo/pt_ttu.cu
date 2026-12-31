// The OptiX SDK optixPathTracer (as extended in bench/pt_cornell.cu with -DCUBE_LIGHT -DTOP_LIGHT:
// materials, ceiling light, capped roulette, per-frame accumulation) as one plain CUDA kernel. Each
// optixTrace is replaced by a direct RT-core (TTU) query: ttuTrace() below is a marker site that
// Binary_Injector/patch_ttu_inline.py fills with TTUOPEN..TTULD. Path rays and shadow rays share that
// one site (a small state machine), so the kernel holds exactly one patched sequence.
//
//   nvcc -cubin -O3 -arch=sm_89 -std=c++17 demo/pt_ttu.cu -o pt_ttu.cubin
//   python ../Binary_Injector/patch_ttu_inline.py pt_ttu.cubin pt_ttu.patched.cubin
#include <stdint.h>

struct TtuParams {
    float4* accum; uchar4* frame;
    unsigned width, height, spp, subframe, cycle;   // accumulation restarts every `cycle` launches
    float3 eye, U, V, W;
    float3 lCorner, lV1, lV2, lNormal, lEmission;   // parallelogram light
    unsigned long long root;                        // tagged BVH root
    const float4* verts;                            // 3 per triangle, w = material
    uint32_t primMask;
    uint32_t* sink;                                 // never written (keeps the input markers alive)
};

// ---- small vector helpers (sutil/vec_math.h subset)
__device__ __forceinline__ float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float3 operator-(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
__device__ __forceinline__ float3 operator*(float3 a, float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
__device__ __forceinline__ float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float3 operator*(float s, float3 a) { return a * s; }
__device__ __forceinline__ float3 operator/(float3 a, float s) { return a * (1.0f / s); }
__device__ __forceinline__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float3 cross(float3 a, float3 b) { return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
__device__ __forceinline__ float3 normalize(float3 a) { return a * rsqrtf(dot(a, a)); }
__device__ __forceinline__ float3 reflect(float3 i, float3 n) { return i - 2.0f * dot(n, i) * n; }
__device__ __forceinline__ float3 f3(float4 a) { return make_float3(a.x, a.y, a.z); }

// ---- SDK random.h / optixPathTracer.cu helpers
template <unsigned N> __device__ __forceinline__ unsigned tea(unsigned v0, unsigned v1) {
    unsigned s0 = 0;
    for (unsigned n = 0; n < N; n++) { s0 += 0x9e3779b9; v0 += ((v1 << 4) + 0xa341316c) ^ (v1 + s0) ^ ((v1 >> 5) + 0xc8013ea4); v1 += ((v0 << 4) + 0xad90777d) ^ (v0 + s0) ^ ((v0 >> 5) + 0x7e95761e); }
    return v0;
}
__device__ __forceinline__ float rnd(unsigned& s) { s = 1664525u * s + 1013904223u; return (float)(s & 0x00FFFFFF) / (float)0x01000000; }
__device__ __forceinline__ void cosineHemisphere(float u1, float u2, float3& p) {
    const float r = sqrtf(u1), phi = 2.0f * 3.14159265f * u2;
    p = make_float3(r * cosf(phi), r * sinf(phi), sqrtf(fmaxf(0.0f, 1.0f - u1)));
}
struct Onb {
    float3 t, b, n;
    __device__ Onb(float3 nn) : n(nn) {
        b = fabsf(n.x) > fabsf(n.z) ? make_float3(-n.y, n.x, 0.0f) : make_float3(0.0f, -n.z, n.y);
        b = normalize(b); t = cross(b, n);
    }
    __device__ float3 toWorld(float3 p) const { return p.x * t + p.y * b + p.z * n; }
};
__device__ __forceinline__ unsigned char quant(float c) {
    c = fminf(fmaxf(c, 0.0f), 1.0f);
    c = c < 0.0031308f ? 12.92f * c : 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
    return (unsigned char)(c * 255.99f);
}

// ---- the TTU query site: closest hit of (o, d) in [0.01, tmax]. Retried from the root while the RT
// core reports an unfinished traversal (result slot 0x380 non-zero), as in demo/flyby.cu.
#ifndef PT_W2TOP
#define PT_W2TOP 0xFFu  // top byte of control word 2 (OptiX: the SBT stride, 1)
#endif
#ifndef PT_FIRSTHIT
#define PT_FIRSTHIT 0  // 1: set bit 7 on shadow rays (no measured effect yet, see optix_dump/FINDINGS.md)
#endif
__device__ float g_tmin = 0.01f;  // read through a volatile load: a literal tmin gets constant-folded past its marker
__device__ __forceinline__ void ttuTrace(const TtuParams& P, float3 o, float3 d, float tmax, uint32_t c0, uint32_t c1,
                                         uint32_t& hit, float& t) {
    const float tmin = *(volatile float*)&g_tmin;
    const uint32_t rlo = (uint32_t)(P.root & 0xFFFFFFFFull), rhi = (uint32_t)(P.root >> 32);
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
        if (acc == 0xDEADBEEFu) P.sink[0] = acc;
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

extern "C" __global__ void __launch_bounds__(64) pt_ttu(TtuParams P) {
    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    const bool live = x < P.width && y < P.height;
    const unsigned image_index = y * P.width + x;
    unsigned seed = tea<4>(image_index, P.subframe);
    float3 result = make_float3(0.0f, 0.0f, 0.0f);
    const float3 Le = P.lEmission;
    const float3 seenE = Le / fmaxf(Le.x, fmaxf(Le.y, Le.z));

    // state machine around the single trace site: mode 0 = path ray, 1 = shadow ray of the last hit
    int samplesLeft = live ? (int)P.spp : 0, mode = 0;
    float3 ro = make_float3(0, 0, 0), rd = make_float3(0, 0, 1), att = make_float3(1, 1, 1);
    float3 shO = ro, shD = rd, shRad = make_float3(0, 0, 0);
    float shT = 0.0f;
    unsigned depth = 0;
    bool spec = false, newSample = true, diffuseSeen = false;  // diffuseSeen: light through glass/mirrors after a diffuse bounce is a caustic: skipped (fireflies)
#pragma unroll 1
    while (samplesLeft > 0) {
        if (newSample) {  // camera ray (raygen)
            const float jx = rnd(seed), jy = rnd(seed);
            const float dx = 2.0f * ((float)x + jx) / (float)P.width - 1.0f, dy = 2.0f * ((float)y + jy) / (float)P.height - 1.0f;
            ro = P.eye; rd = normalize(dx * P.U + dy * P.V + P.W);
            att = make_float3(1, 1, 1); depth = 0; spec = false; diffuseSeen = false; mode = 0; newSample = false;
        }
        uint32_t hit; float t;
        // shadow rays set bit 7 of control word 2 (OptiX's TERMINATE_ON_FIRST_HIT, optix_dump/FINDINGS.md)
        const uint32_t fh = (PT_FIRSTHIT == 2 || (mode && PT_FIRSTHIT)) ? 0x80u : 0u;  // 2: all rays (test only)
        ttuTrace(P, mode ? shO : ro, mode ? shD : rd, mode ? shT : 1e16f, (PT_W2TOP << 24) | 0x030207u | fh, (PT_W2TOP << 24) | 0x030407u | fh, hit, t);  // the one trace site

        bool cont = true;  // continue the path after this step (roulette decides)
        if (mode == 1) {   // shadow ray answered: add the light sample if unblocked
            if (hit == 0xffffffffu) result = result + shRad * att;
            mode = 0;
        } else if (hit == 0xffffffffu) {  // miss: black background, path ends
            cont = false;
        } else {           // closest hit
            const uint32_t prim = hit & P.primMask;
            const float4 v0 = P.verts[prim * 3], v1 = P.verts[prim * 3 + 1], v2 = P.verts[prim * 3 + 2];
            const int mat = (int)v0.w;
            const float3 N0 = normalize(cross(f3(v1) - f3(v0), f3(v2) - f3(v0)));
            const float3 N = dot(N0, rd) > 0.0f ? -N0 : N0;
            const float3 Ph = ro + t * rd;
            const bool seeEmit = depth == 0 || (spec && !diffuseSeen);
            if (mat == 3) {  // light: emitter only, path ends
                if (seeEmit) result = result + seenE * (spec ? att : make_float3(1, 1, 1));
                cont = false;
            } else {
                const bool glossyBase = mat == 6 && rnd(seed) < 0.65f;
                if (mat == 6 && !glossyBase) {  // purple rough mirror lobe
                    float3 j;
                    do { j = make_float3(rnd(seed), rnd(seed), rnd(seed)) * 2.0f - make_float3(1, 1, 1); } while (dot(j, j) > 1.0f);
                    float3 dn = normalize(reflect(rd, N) + 0.18f * j);
                    if (dot(dn, N) <= 0.0f) dn = reflect(rd, N);
                    ro = Ph; rd = dn; att = att * make_float3(0.62f, 0.40f, 0.85f); spec = true;
                } else if (mat == 5 || mat == 7) {  // glass (7: purple tint)
                    const bool entering = dot(rd, N0) < 0.0f;
                    const float3 n = entering ? N0 : -N0;
                    const float eta = entering ? 1.0f / 1.5f : 1.5f, c = -dot(rd, n), k = 1.0f - eta * eta * (1.0f - c * c);
                    const float F = k < 0.0f ? 1.0f : 0.04f + 0.96f * powf(1.0f - (entering ? c : sqrtf(k)), 5.0f);
                    rd = rnd(seed) < F ? reflect(rd, n) : normalize(eta * rd + (eta * c - sqrtf(fmaxf(k, 0.0f))) * n);
                    ro = Ph; att = att * (mat == 7 ? make_float3(0.86f, 0.62f, 0.96f) : make_float3(0.97f, 0.99f, 1.0f)); spec = true;
                } else if (mat == 4) {  // mirror
                    ro = Ph; rd = reflect(rd, N); att = att * make_float3(0.95f, 0.93f, 0.88f); spec = true;
                } else {  // diffuse (walls, purple base): cosine bounce + light sample through a shadow ray
                    const float3 diff = mat == 6 ? make_float3(0.48f, 0.16f, 0.70f) : mat == 1 ? make_float3(0.05f, 0.80f, 0.05f)
                                      : mat == 2 ? make_float3(0.80f, 0.05f, 0.05f) : make_float3(0.80f, 0.80f, 0.80f);
                    float3 w; cosineHemisphere(rnd(seed), rnd(seed), w);
                    ro = Ph; rd = Onb(N).toWorld(w); att = att * diff; spec = false; diffuseSeen = true;
                    const float z1 = rnd(seed), z2 = rnd(seed);
                    const float3 lp = P.lCorner + P.lV1 * z1 + P.lV2 * z2;
                    const float Ld = sqrtf(dot(lp - Ph, lp - Ph));
                    const float3 L = (lp - Ph) / Ld;
                    const float nDl = dot(N, L), LnDl = -dot(P.lNormal, L);
                    if (nDl > 0.0f && LnDl > 0.0f) {
                        const float A = sqrtf(dot(cross(P.lV1, P.lV2), cross(P.lV1, P.lV2)));
                        shRad = Le * (nDl * LnDl * A / (3.14159265f * Ld * Ld));
                        shO = Ph; shD = L; shT = Ld - 0.01f;
                        mode = 1;  // trace the shadow ray next, then continue the path
                        continue;
                    }
                }
            }
        }
        if (cont) {  // Russian roulette, survival capped at 0.85 (no depth limit)
            const float p = fminf(dot(att, make_float3(0.30f, 0.59f, 0.11f)), 0.85f);
            if (rnd(seed) > p) cont = false;
            else { att = att / p; ++depth; }
        }
        if (!cont) { --samplesLeft; newSample = true; }
    }
    if (!live) return;
    float3 c = result / (float)P.spp;
    const unsigned k = P.subframe % P.cycle;
    if (k != 0) c = f3(P.accum[image_index]) + (c - f3(P.accum[image_index])) * (1.0f / (float)(k + 1));
    P.accum[image_index] = make_float4(c.x, c.y, c.z, 1.0f);
    P.frame[image_index] = make_uchar4(quant(c.x), quant(c.y), quant(c.z), 255);
}
