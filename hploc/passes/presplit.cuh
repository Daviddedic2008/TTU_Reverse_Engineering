#pragma once
// Pass: pre-splitting by a crossing score (option presplit). Before the sort, triangles whose box
// straddles a cell boundary of the implicit Morton octree high up are cut into pieces, one per cell.
//
// For each triangle: L = the coarsest octree level (1..kPsMaxLevel) at which its box spans more than
// one cell; crossed = the cells it spans at L (<= 8, since at L-1 it sat inside one cell).
//   score = crossed / 8^L * k1 + L * k2
// score >= 1: the triangle is clipped against each of those cells and becomes one reference per
// non-empty piece (budget permitting); otherwise it stays one reference. The references then go
// through the same leaf / key / pad path as the spatial-split pass.
#include "../kernels/common.cuh"

namespace ttu::hploc {

constexpr int kPsMaxLevel = 10;   // 10 bits per axis, as the Morton codes
constexpr uint32_t kPsPadKey = (1u << 30) - 1;

struct PresplitParams { float k1, k2; uint32_t budget, cap; };

// scene box of the triangles (ordered-bit atomics into box[6]: min xyz, max xyz)
__global__ void __launch_bounds__(kBlock) psSceneKernel(const float* __restrict__ v, uint32_t n, uint32_t* box) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    float lo[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    if (i < n) for (int k = 0; k < 3; ++k) for (int a = 0; a < 3; ++a) {
        const float x = v[9 * (size_t)i + 3 * k + a]; lo[a] = fminf(lo[a], x); hi[a] = fmaxf(hi[a], x);
    }
    for (int a = 0; a < 3; ++a)
        for (int o = 16; o; o >>= 1) {
            lo[a] = fminf(lo[a], __shfl_xor_sync(kFull, lo[a], o));
            hi[a] = fmaxf(hi[a], __shfl_xor_sync(kFull, hi[a], o));
        }
    if ((threadIdx.x & 31) == 0)
        for (int a = 0; a < 3; ++a) { atomicMin(&box[a], orderedBits(lo[a])); atomicMax(&box[3 + a], orderedBits(hi[a])); }
}

// bounds of triangle t clipped to box [blo, bhi] (Sutherland-Hodgman, <= 9 vertices); false if empty
__device__ bool psClip(const float t[9], const float blo[3], const float bhi[3], float lo[3], float hi[3]) {
    float P[9][3], Q[9][3]; int np = 3;
    for (int k = 0; k < 3; ++k) for (int a = 0; a < 3; ++a) P[k][a] = t[3 * k + a];
    for (int a = 0; a < 3; ++a)
        for (int side = 0; side < 2; ++side) {
            const float pl = side ? bhi[a] : blo[a];
            int nq = 0;
            for (int i = 0; i < np; ++i) {
                const float *p = P[i], *q = P[(i + 1) % np];
                const bool ip = side ? p[a] <= pl : p[a] >= pl, iq = side ? q[a] <= pl : q[a] >= pl;
                if (ip && nq < 9) { for (int c = 0; c < 3; ++c) Q[nq][c] = p[c]; ++nq; }
                if (ip != iq && nq < 9) {
                    const float s = (pl - p[a]) / (q[a] - p[a]);
                    for (int c = 0; c < 3; ++c) Q[nq][c] = p[c] + (q[c] - p[c]) * s;
                    Q[nq][a] = pl; ++nq;
                }
            }
            np = nq;
            if (!np) return false;
            for (int i = 0; i < np; ++i) for (int c = 0; c < 3; ++c) P[i][c] = Q[i][c];
        }
    for (int a = 0; a < 3; ++a) { lo[a] = FLT_MAX; hi[a] = -FLT_MAX; }
    for (int i = 0; i < np; ++i) for (int a = 0; a < 3; ++a) { lo[a] = fminf(lo[a], P[i][a]); hi[a] = fmaxf(hi[a], P[i][a]); }
    for (int a = 0; a < 3; ++a) { lo[a] = fmaxf(lo[a], blo[a]); hi[a] = fminf(hi[a], bhi[a]); }  // clamp rounding
    return true;
}

// Scoring: the coarsest level whose cell grid the triangle's box straddles, and the cells it spans there.
struct PsTri { float t[9], lo[3], hi[3], S[3], E[3]; int L, c0[3], c1[3]; };
__device__ void psScore(const float* __restrict__ v, uint32_t i, const uint32_t* box, PsTri& q) {
    for (int k = 0; k < 9; ++k) q.t[k] = v[9 * (size_t)i + k];
    for (int a = 0; a < 3; ++a) {
        q.lo[a] = fminf(q.t[a], fminf(q.t[3 + a], q.t[6 + a])); q.hi[a] = fmaxf(q.t[a], fmaxf(q.t[3 + a], q.t[6 + a]));
        q.S[a] = fromOrdered(box[a]); q.E[a] = fmaxf(fromOrdered(box[3 + a]) - q.S[a], 1e-30f);
    }
    q.L = 0;
    for (int l = 1; l <= kPsMaxLevel && !q.L; ++l) {
        const float g = (float)(1 << l);
        bool cross = false;
        for (int a = 0; a < 3; ++a) {
            q.c0[a] = min((int)((q.lo[a] - q.S[a]) / q.E[a] * g), (1 << l) - 1);
            q.c1[a] = min((int)((q.hi[a] - q.S[a]) / q.E[a] * g), (1 << l) - 1);
            cross |= q.c1[a] > q.c0[a];
        }
        if (cross) q.L = l;
    }
}
// visits the non-empty pieces of a split triangle (cell boxes at level q.L)
template <class F> __device__ void psPieces(const PsTri& q, F f) {
    const float cw = 1.0f / (float)(1 << q.L);
    for (int x = q.c0[0]; x <= q.c1[0]; ++x)
        for (int y = q.c0[1]; y <= q.c1[1]; ++y)
            for (int z = q.c0[2]; z <= q.c1[2]; ++z) {
                const int c[3] = {x, y, z};
                float blo[3], bhi[3], plo[3], phi[3];
                for (int a = 0; a < 3; ++a) { blo[a] = q.S[a] + q.E[a] * c[a] * cw; bhi[a] = q.S[a] + q.E[a] * (c[a] + 1) * cw; }
                if (psClip(q.t, blo, bhi, plo, phi)) f(plo, phi);
            }
}

// pass 1: references per triangle (1, or its non-empty pieces when the score says split and the budget allows)
__global__ void __launch_bounds__(kBlock) psCountKernel(const float* __restrict__ v, uint32_t n, const uint32_t* box,
                                                        PresplitParams P, uint32_t* cnt, uint32_t* extra) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    PsTri q; psScore(v, i, box, q);
    uint32_t c = 1;
    if (q.L) {
        const uint32_t crossed = (q.c1[0] - q.c0[0] + 1) * (q.c1[1] - q.c0[1] + 1) * (q.c1[2] - q.c0[2] + 1);
        if ((float)crossed / exp2f(3.0f * q.L) * P.k1 + q.L * P.k2 >= 1.0f) {
            uint32_t k = 0; psPieces(q, [&](const float*, const float*) { ++k; });
            if (k > 1 && atomicAdd(extra, k - 1) + k - 1 <= P.budget) c = k;
        }
    }
    cnt[i] = c;
}
// pass 2 (after an exclusive scan of cnt into off): write each triangle's references at its offset,
// so the references keep the mesh order (H-PLOC breaks Morton-code ties by input order)
__global__ void __launch_bounds__(kBlock) psEmitKernel(const float* __restrict__ v, uint32_t n, const uint32_t* box,
                                                       const uint32_t* cnt, const uint32_t* off, float* rbox, uint32_t* rprim,
                                                       uint32_t* counters) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i == n - 1) counters[cRefs] = off[i] + cnt[i];
    uint32_t r = off[i];
    auto put = [&](const float* lo, const float* hi) {
        for (int a = 0; a < 3; ++a) { rbox[6 * (size_t)r + a] = lo[a]; rbox[6 * (size_t)r + 3 + a] = hi[a]; }
        rprim[r++] = i;
    };
    PsTri q; psScore(v, i, box, q);
    if (cnt[i] == 1) put(q.lo, q.hi);
    else psPieces(q, put);
}

// leaves from the references (i < count), centroid bounds; pads the rest of the cap
__global__ void __launch_bounds__(kBlock) psLeafKernel(const float* __restrict__ rbox, uint32_t cap, uint32_t* counters,
                                                       Node* nodes, float* cen) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, R = counters[cRefs];
    float c[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, C[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    if (i < R) {
        float lo[3], hi[3];
        for (int a = 0; a < 3; ++a) { lo[a] = rbox[6 * (size_t)i + a]; hi[a] = rbox[6 * (size_t)i + 3 + a]; }
        for (int a = 0; a < 3; ++a) c[a] = C[a] = 0.5f * (lo[a] + hi[a]);
        storeNode(nodes, i, lo, hi, i);
        for (int a = 0; a < 3; ++a) cen[3 * (size_t)i + a] = c[a];
    }
    for (int a = 0; a < 3; ++a)
        for (int o = 16; o; o >>= 1) {
            c[a] = fminf(c[a], __shfl_xor_sync(kFull, c[a], o));
            C[a] = fmaxf(C[a], __shfl_xor_sync(kFull, C[a], o));
        }
    if ((threadIdx.x & 31) == 0)
        for (int a = 0; a < 3; ++a) {
            atomicMin(&counters[cBounds + a], orderedBits(c[a]));
            atomicMax(&counters[cBounds + 3 + a], orderedBits(C[a]));
        }
}

// counters[cNodes] = reference count; padding keys sort last
__global__ void psPadKernel(uint32_t cap, uint32_t* counters, uint32_t* codes, uint32_t* ids, uint32_t* parent, uint64_t* slots) {
    const uint32_t R = counters[cRefs];
    for (uint32_t i = R + blockIdx.x * blockDim.x + threadIdx.x; i < cap; i += gridDim.x * blockDim.x) {
        codes[i] = kPsPadKey; ids[i] = i; parent[i] = kInvalid; slots[i] = kInvalid64;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) counters[cNodes] = R;
}

}  // namespace ttu::hploc
