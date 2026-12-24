#pragma once
// Pass: subdivision of big triangles (option subdivide). A triangle whose largest box extent is over
// subdivThreshold x the scene's largest extent is cut by edge midpoints into 4, recursively:
// L = ceil(log2(extent / threshold)) levels (capped at subdivMaxLevel) -> 4^L sub-triangles, each
// halving the extent per level. Unlike pre-split pieces, the sub-triangles are real triangles: each
// is stored once, with close vertices (narrow fields in the leaf blocks) and a tight box. They keep
// the original triangle's primitive ID (collapse idMap), so hits map back for free. Barycentrics
// are relative to the sub-triangle. The sub-triangles' shared lattice points are computed by one
// formula, so there are no cracks inside a triangle (T-junctions with unsplit neighbours remain).
// Extra triangles are capped by splitBudget; then leaves / keys / padding as the pre-split pass.
#include "presplit.cuh"

namespace ttu::hploc {

struct SubdivParams { float threshold; uint32_t maxLevel, budget; };

__device__ __forceinline__ uint32_t sdLevels(const float* __restrict__ v, uint32_t i, const uint32_t* box, const SubdivParams& P) {
    float ext = 0.0f, scene = 0.0f;
    for (int a = 0; a < 3; ++a) {
        const float x = v[9 * (size_t)i + a], y = v[9 * (size_t)i + 3 + a], z = v[9 * (size_t)i + 6 + a];
        ext = fmaxf(ext, fmaxf(x, fmaxf(y, z)) - fminf(x, fminf(y, z)));
        scene = fmaxf(scene, fromOrdered(box[3 + a]) - fromOrdered(box[a]));
    }
    const float thr = P.threshold * scene;
    if (!(ext > thr)) return 0;
    return min((uint32_t)ceilf(log2f(ext / thr)), P.maxLevel);
}

constexpr uint32_t kSdPiece = 0x80000000u;  // = collapse kSubPiece

// Work is per warp of 32 consecutive triangles, so the passes after the bounds pass skip whole
// warps without a big triangle (nearly all of them) and the scan is over warps, not triangles.
// mask: bit i = triangle i is split (the collapse's piece test; cached, n/8 bytes).

// pass 1, replacing the bounds kernel (the one full read of the vertices): every triangle's leaf
// node and centroid as the plain build writes them, the scene box (box[0..5]), and each warp's
// largest triangle extent (wmax)
__global__ void __launch_bounds__(kBlock) sdBoundsKernel(const float* __restrict__ v, uint32_t n, uint32_t* counters,
                                                         Node* nodes, float* cen, uint32_t* box, float* wmax) {
    __shared__ __align__(16) float sh[9 * kBlock];
    const float* t = stageTriangles(v, n, sh);
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    float c[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, C[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    float lo[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX}, e = 0.0f;
    if (i < n) {
        triBox(t, lo, hi);
        for (int a = 0; a < 3; ++a) c[a] = C[a] = 0.5f * (lo[a] + hi[a]);
        storeNode(nodes, i, lo, hi, i);
        for (int a = 0; a < 3; ++a) cen[3 * (size_t)i + a] = c[a];
        e = fmaxf(hi[0] - lo[0], fmaxf(hi[1] - lo[1], hi[2] - lo[2]));
    }
    for (int o = 16; o; o >>= 1) e = fmaxf(e, __shfl_xor_sync(kFull, e, o));
    for (int a = 0; a < 3; ++a)
        for (int o = 16; o; o >>= 1) {
            c[a] = fminf(c[a], __shfl_xor_sync(kFull, c[a], o));
            C[a] = fmaxf(C[a], __shfl_xor_sync(kFull, C[a], o));
            lo[a] = fminf(lo[a], __shfl_xor_sync(kFull, lo[a], o));
            hi[a] = fmaxf(hi[a], __shfl_xor_sync(kFull, hi[a], o));
        }
    if ((threadIdx.x & 31) == 0) {
        if (i < n) wmax[i >> 5] = e;
        for (int a = 0; a < 3; ++a) {
            atomicMin(&counters[cBounds + a], orderedBits(c[a]));
            atomicMax(&counters[cBounds + 3 + a], orderedBits(C[a]));
            atomicMin(&box[a], orderedBits(lo[a]));
            atomicMax(&box[3 + a], orderedBits(hi[a]));
        }
    }
}

__device__ __forceinline__ float sdExtent(const float* __restrict__ v, uint32_t i) {
    float p[9];
    for (int k = 0; k < 9; ++k) p[k] = v[9 * (size_t)i + k];
    float e = 0.0f;
    for (int a = 0; a < 3; ++a) e = fmaxf(e, fmaxf(p[a], fmaxf(p[3 + a], p[6 + a])) - fminf(p[a], fminf(p[3 + a], p[6 + a])));
    return e;
}

// pass 2: extra leaves per triangle (4^L - 1; 0 when small or over budget) into cnt (only for warps
// with a big triangle), their sum per warp (wcnt) and the split mask. L = the fewest midpoint rounds
// that bring the pieces under the threshold (each halves the extent: a piece still too big after
// one round is split again), at most maxLevel.
__global__ void __launch_bounds__(kBlock) sdCountKernel(const float* __restrict__ v, uint32_t n, const uint32_t* box,
                                                        SubdivParams P, const float* wmax, uint32_t* cnt, uint32_t* wcnt,
                                                        uint32_t* mask, uint32_t* extra) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, w = i >> 5;
    if (w * 32 >= n) return;  // (whole warps: n's last warp is partial, all its lanes stay)
    float scene = 0.0f;
    for (int a = 0; a < 3; ++a) scene = fmaxf(scene, fromOrdered(box[3 + a]) - fromOrdered(box[a]));
    const float thr = P.threshold * scene;
    const bool lane0 = (threadIdx.x & 31) == 0;
    if (!(wmax[w] > thr)) {  // warp-uniform
        if (lane0) { wcnt[w] = 0; mask[w] = 0; }
        return;
    }
    uint32_t c = 0;
    if (i < n) {
        const float e = sdExtent(v, i);
        if (e > thr) {
            const uint32_t L = min((uint32_t)ceilf(log2f(e / thr)), P.maxLevel), k = (1u << (2 * L)) - 1;
            if (L && atomicAdd(extra, k) + k <= P.budget) c = k;
        }
        cnt[i] = c;
    }
    const uint32_t b = __ballot_sync(kFull, c != 0);
    uint32_t sum = c;
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(kFull, sum, o);
    if (lane0) { wcnt[w] = sum; mask[w] = b; }
}

// pass 3 (after an exclusive scan of wcnt into woff), split triangles only: leaf i becomes piece 0,
// pieces 1.. go to leaves n + off ...; vertices in sv at the leaf index, refPrim = ID | kSdPiece.
// Pieces: the barycentric lattice with m = 2^L points per edge (m^2 = 4^L triangles, same winding);
// lattice points come from one formula, so pieces of one triangle meet without cracks.
__global__ void __launch_bounds__(kBlock) sdEmitKernel(const float* __restrict__ v, uint32_t n, const uint32_t* cnt,
                                                       const uint32_t* wcnt, const uint32_t* woff, float* sv,
                                                       uint32_t* refPrim, uint32_t* counters, Node* nodes, float* cen) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, w = i >> 5, W = (n + 31) / 32;
    if (w >= W) return;
    if (i == 0) counters[cRefs] = counters[cNodes] = n + woff[W - 1] + wcnt[W - 1];
    if (!wcnt[w]) return;  // warp-uniform
    const uint32_t c = i < n ? cnt[i] : 0u;
    uint32_t incl = c;  // in-warp inclusive prefix
    const uint32_t lane = threadIdx.x & 31;
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_up_sync(kFull, incl, o);
        if (lane >= (uint32_t)o) incl += y;
    }
    if (!c) return;
    const uint32_t base = n + woff[w] + incl - c;
    float A[3], B[3], C[3];
    for (int a = 0; a < 3; ++a) { A[a] = v[9 * (size_t)i + a]; B[a] = v[9 * (size_t)i + 3 + a]; C[a] = v[9 * (size_t)i + 6 + a]; }
    const int m = (int)sqrtf((float)(c + 1) + 0.5f);
    const float s = 1.0f / (float)m;
    uint32_t k = 0;
    float cl[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, ch[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    auto pt = [&](int u, int w2, float o[3]) {  // A + (B - A) u/m + (C - A) w/m
        for (int a = 0; a < 3; ++a) o[a] = A[a] + (B[a] - A[a]) * (u * s) + (C[a] - A[a]) * (w2 * s);
    };
    auto putTri = [&](const float* t) {
        const uint32_t r = k ? base + k - 1 : i;
        ++k;
        float p[3][3], lo[3], hi[3];
        for (int q = 0; q < 3; ++q) for (int a = 0; a < 3; ++a) p[q][a] = t[3 * q + a];
        for (int q = 0; q < 3; ++q) for (int a = 0; a < 3; ++a) sv[9 * (size_t)r + 3 * q + a] = p[q][a];
        for (int a = 0; a < 3; ++a) {
            lo[a] = fminf(p[0][a], fminf(p[1][a], p[2][a]));
            hi[a] = fmaxf(p[0][a], fmaxf(p[1][a], p[2][a]));
            const float cc = 0.5f * (lo[a] + hi[a]);
            cen[3 * (size_t)r + a] = cc;
            cl[a] = fminf(cl[a], cc); ch[a] = fmaxf(ch[a], cc);
        }
        storeNode(nodes, r, lo, hi, r);
        refPrim[r] = i | kSdPiece;
    };
    auto put = [&](int u0, int w0, int u1, int w1, int u2, int w2) {
        float t[9];
        pt(u0, w0, t); pt(u1, w1, t + 3); pt(u2, w2, t + 6);
        putTri(t);
    };
    for (int u = 0; u < m; ++u)
        for (int w2 = 0; w2 + u < m; ++w2) {
            put(u, w2, u + 1, w2, u, w2 + 1);                              // upward
            if (u + w2 + 1 < m) put(u + 1, w2, u + 1, w2 + 1, u, w2 + 1);  // downward
        }
    for (int a = 0; a < 3; ++a) {  // piece centroids can lie outside the triangles' centroid bounds
        atomicMin(&counters[cBounds + a], orderedBits(cl[a]));
        atomicMax(&counters[cBounds + 3 + a], orderedBits(ch[a]));
    }
}

}  // namespace ttu::hploc
