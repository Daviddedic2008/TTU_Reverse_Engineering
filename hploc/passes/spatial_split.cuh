#pragma once
// Pass: SAH-guided spatial split partitioning (Ganestam & Doggett 2016), before H-PLOC.
//
// A top-down binned SAH build over triangle references, one level per round (<= splitDepth
// rounds, no host synchronization: every kernel reads its work counts from device counters).
// At each node the best object split (binned centres) is found; where its two children overlap
// by more than alpha x the root's area, a spatial split is also binned (references straddling a
// plane are clipped into both sides, SBVH-style) and taken if its SAH is lower and the duplicate
// budget allows. Nodes of <= splitStop references (or at depth splitDepth) become partitions:
// their references go straight into H-PLOC's leaf arrays, each with a 30-bit key = the
// partition's path from the root (left 0, right 1) in the top bits, then the Morton code of the
// piece centre within the partition. H-PLOC's LBVH climb splits at the highest differing key bit,
// so the top of its tree is the SAH partition and Morton order holds only inside partitions.
//
// Big nodes are processed in tiles of kTile references (one block each): bins live in shared
// memory and are merged into the node's global bins with one atomic per bin field.
#include "../kernels/common.cuh"

namespace ttu::hploc {

#ifndef HPLOC_SPLIT_BINS
#define HPLOC_SPLIT_BINS 32
#endif
constexpr int kSB = HPLOC_SPLIT_BINS;  // bins per axis (object and spatial); warp evaluation needs <= 32
constexpr uint32_t kTile = 1024; // references per tile
constexpr int kObjF = 7;         // object bin: lo xyz, hi xyz (ordered bits), count
constexpr int kSpaF = 8;         // spatial bin: lo xyz, hi xyz, enter, exit
constexpr uint32_t kPadKey = (1u << 30) - 1;


struct SplitParams { uint32_t stop, maxNodes, maxFlags, maxExtra, depth, cap; float alpha; };

struct PNode {
    uint32_t start, count, path, depth;
    uint32_t nb[6], cb[6];        // node box / centre box, ordered bits (atomics)
    int type, axis, split, sslot; // type 0 object, 1 spatial, 2 halve the list
    float pos, objCost;
    float child[2][6];            // children's boxes (Morton frame of emitted partitions)
    uint32_t ccount[2], cstart[2], ccur[2];  // children: sizes (known from the bins), places, fill cursors
    int cnext[2];                     // child's index in the next level's list, -1 if emitted
};
struct PEmit { uint32_t start, count, path, depth, out; float box[6]; };
struct PTile { uint32_t node, begin, end; };
struct PCounters {
    uint32_t list[2];             // node-list sizes (ping-pong)
    uint32_t tiles, flags, emits, emitTiles, alloc, out, extra;
    float rootArea;
};

__device__ __forceinline__ float boxArea(const float lo[3], const float hi[3]) {
    const float x = hi[0] - lo[0], y = hi[1] - lo[1], z = hi[2] - lo[2];
    return (x < 0 || y < 0 || z < 0) ? 0.0f : 2.0f * (x * y + y * z + z * x);
}
__device__ __forceinline__ void loadRef(const float* boxes, uint32_t i, float lo[3], float hi[3]) {
    const float2* b = reinterpret_cast<const float2*>(boxes + 6 * (size_t)i);
    const float2 a = b[0], c = b[1], d = b[2];
    lo[0] = a.x; lo[1] = a.y; lo[2] = c.x; hi[0] = c.y; hi[1] = d.x; hi[2] = d.y;
}
__device__ __forceinline__ void storeRef(float* boxes, uint32_t* prims, uint32_t i, const float lo[3], const float hi[3], uint32_t prim) {
    float2* b = reinterpret_cast<float2*>(boxes + 6 * (size_t)i);
    b[0] = make_float2(lo[0], lo[1]); b[1] = make_float2(lo[2], hi[0]); b[2] = make_float2(hi[1], hi[2]);
    prims[i] = prim;
}
__device__ __forceinline__ void unpack6(const uint32_t* o, float lo[3], float hi[3]) {
    for (int a = 0; a < 3; ++a) { lo[a] = fromOrdered(o[a]); hi[a] = fromOrdered(o[3 + a]); }
}

// The two pieces of a reference cut at pos on axis (SBVH, Stich et al. 2009). Invalid piece: lo > hi.
// kAxis is a template parameter: with a runtime axis, x[axis] would put these small arrays in local memory.
template <int axis>
__device__ __forceinline__ void splitTri(const float p[3][3], const float rlo[3], const float rhi[3],
                                         float pos, float Llo[3], float Lhi[3], float Rlo[3], float Rhi[3]) {
    for (int a = 0; a < 3; ++a) { Llo[a] = Rlo[a] = FLT_MAX; Lhi[a] = Rhi[a] = -FLT_MAX; }
    auto grow = [](float lo[3], float hi[3], const float* x) {
        for (int a = 0; a < 3; ++a) { lo[a] = fminf(lo[a], x[a]); hi[a] = fmaxf(hi[a], x[a]); }
    };
#pragma unroll
    for (int e = 0; e < 3; ++e) {
        const float* a = p[e];
        const float* b = p[(e + 1) % 3];
        if (a[axis] <= pos) grow(Llo, Lhi, a);
        if (a[axis] >= pos) grow(Rlo, Rhi, a);
        if ((a[axis] < pos && b[axis] > pos) || (a[axis] > pos && b[axis] < pos)) {
            const float s = fminf(fmaxf((pos - a[axis]) / (b[axis] - a[axis]), 0.0f), 1.0f);
            float x[3];
            for (int k = 0; k < 3; ++k) x[k] = a[k] + (b[k] - a[k]) * s;
            x[axis] = pos;
            grow(Llo, Lhi, x); grow(Rlo, Rhi, x);
        }
    }
    Lhi[axis] = fminf(Lhi[axis], pos);
    Rlo[axis] = fmaxf(Rlo[axis], pos);
    for (int a = 0; a < 3; ++a) {
        Llo[a] = fmaxf(Llo[a], rlo[a]); Lhi[a] = fminf(Lhi[a], rhi[a]);
        Rlo[a] = fmaxf(Rlo[a], rlo[a]); Rhi[a] = fminf(Rhi[a], rhi[a]);
    }
}
__device__ __forceinline__ void loadTri(const float* __restrict__ v, uint32_t prim, float p[3][3]) {
    for (int k = 0; k < 9; ++k) p[k / 3][k % 3] = __ldg(v + 9 * (size_t)prim + k);
}
__device__ void splitRefDev(const float* __restrict__ v, uint32_t prim, const float rlo[3], const float rhi[3], int axis,
                            float pos, float Llo[3], float Lhi[3], float Rlo[3], float Rhi[3]) {
    float p[3][3];
    loadTri(v, prim, p);
    if (axis == 0) splitTri<0>(p, rlo, rhi, pos, Llo, Lhi, Rlo, Rhi);
    else if (axis == 1) splitTri<1>(p, rlo, rhi, pos, Llo, Lhi, Rlo, Rhi);
    else splitTri<2>(p, rlo, rhi, pos, Llo, Lhi, Rlo, Rhi);
}
__device__ __forceinline__ bool validBox(const float lo[3], const float hi[3]) { return lo[0] <= hi[0] && lo[1] <= hi[1] && lo[2] <= hi[2]; }

__device__ __forceinline__ int centreBin(const PNode& nd, int axis, float c) {
    const float lo = fromOrdered(nd.cb[axis]), hi = fromOrdered(nd.cb[3 + axis]);
    return min(kSB - 1, max(0, (int)((c - lo) * (kSB / (hi - lo)))));
}

// ---- setup: one reference per triangle, the root node
__global__ void splitInitKernel(const float* __restrict__ v, uint32_t n, float* boxes, uint32_t* prims, PNode* list0,
                                PCounters* pc) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float lo[3], hi[3];
        triBox(v + 9 * (size_t)i, lo, hi);
        storeRef(boxes, prims, i, lo, hi, i);
    }
    if (i == 0) {
        pc->list[0] = 1; pc->list[1] = 0; pc->out = 0; pc->extra = 0; pc->rootArea = 0;
        PNode r{};
        r.start = 0; r.count = n; r.path = 0; r.depth = 0;
        for (int a = 0; a < 3; ++a) { r.nb[a] = r.cb[a] = kInvalid; r.nb[3 + a] = r.cb[3 + a] = 0; }
        list0[0] = r;
    }
}

__global__ void levelBeginKernel(PCounters* pc, int nextList) {
    pc->tiles = 0; pc->flags = 0; pc->emits = 0; pc->emitTiles = 0; pc->alloc = 0; pc->list[nextList] = 0;
}

// per node: clear statistics, cut into tiles
__global__ void splitPrepKernel(PNode* nodes, const PCounters* pc, int cur, PTile* tiles, uint32_t* objBins) {
    const uint32_t cnt = pc->list[cur];
    for (uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; k < cnt; k += gridDim.x * blockDim.x) {
        const PNode& nd = nodes[k];
        const uint32_t t = (nd.count + kTile - 1) / kTile;
        const uint32_t base = atomicAdd(const_cast<uint32_t*>(&pc->tiles), t);
        for (uint32_t j = 0; j < t; ++j)
            tiles[base + j] = {k, nd.start + j * kTile, min(nd.start + (j + 1) * kTile, nd.start + nd.count)};
    }
    const size_t nb = (size_t)cnt * 3 * kSB * kObjF;
    for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < nb; e += (size_t)gridDim.x * blockDim.x)
        objBins[e] = (e % kObjF) < 3 ? kInvalid : 0u;
}

// per tile: node box and centre box
__global__ void __launch_bounds__(256) splitBoundsKernel(PNode* nodes, const PTile* tiles, const PCounters* pc, const float* boxes) {
    __shared__ uint32_t s[12];
    for (uint32_t t = blockIdx.x; t < pc->tiles; t += gridDim.x) {
        const PTile tl = tiles[t];
        if (threadIdx.x < 12) s[threadIdx.x] = (threadIdx.x % 6) < 3 ? kInvalid : 0u;
        __syncthreads();
        float b[6] = {FLT_MAX, FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX}, c[6] = {FLT_MAX, FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
        for (uint32_t i = tl.begin + threadIdx.x; i < tl.end; i += blockDim.x) {
            float lo[3], hi[3];
            loadRef(boxes, i, lo, hi);
            for (int a = 0; a < 3; ++a) {
                b[a] = fminf(b[a], lo[a]); b[3 + a] = fmaxf(b[3 + a], hi[a]);
                const float m = 0.5f * (lo[a] + hi[a]);
                c[a] = fminf(c[a], m); c[3 + a] = fmaxf(c[3 + a], m);
            }
        }
        for (int a = 0; a < 3; ++a)
            for (int o = 16; o; o >>= 1) {
                b[a] = fminf(b[a], __shfl_xor_sync(kFull, b[a], o)); b[3 + a] = fmaxf(b[3 + a], __shfl_xor_sync(kFull, b[3 + a], o));
                c[a] = fminf(c[a], __shfl_xor_sync(kFull, c[a], o)); c[3 + a] = fmaxf(c[3 + a], __shfl_xor_sync(kFull, c[3 + a], o));
            }
        if ((threadIdx.x & 31) == 0)
            for (int a = 0; a < 3; ++a) {
                atomicMin(&s[a], orderedBits(b[a])); atomicMax(&s[3 + a], orderedBits(b[3 + a]));
                atomicMin(&s[6 + a], orderedBits(c[a])); atomicMax(&s[9 + a], orderedBits(c[3 + a]));
            }
        __syncthreads();
        if (threadIdx.x < 12) {
            PNode& nd = nodes[tl.node];
            uint32_t* dst = threadIdx.x < 6 ? &nd.nb[threadIdx.x] : &nd.cb[threadIdx.x - 6];
            if ((threadIdx.x % 6) < 3) atomicMin(dst, s[threadIdx.x]); else atomicMax(dst, s[threadIdx.x]);
        }
        __syncthreads();
    }
}

// per tile: object bins (centres)
__global__ void __launch_bounds__(256) splitObjBinKernel(const PNode* nodes, const PTile* tiles, const PCounters* pc,
                                                         const float* boxes, uint32_t* objBins) {
    __shared__ uint32_t s[3 * kSB * kObjF];
    for (uint32_t t = blockIdx.x; t < pc->tiles; t += gridDim.x) {
        const PTile tl = tiles[t];
        const PNode& nd = nodes[tl.node];
        for (int e = threadIdx.x; e < 3 * kSB * kObjF; e += blockDim.x) s[e] = (e % kObjF) < 3 ? kInvalid : 0u;
        __syncthreads();
        bool ok[3];
        for (int a = 0; a < 3; ++a) ok[a] = fromOrdered(nd.cb[3 + a]) > fromOrdered(nd.cb[a]);
        for (uint32_t i = tl.begin + threadIdx.x; i < tl.end; i += blockDim.x) {
            float lo[3], hi[3];
            loadRef(boxes, i, lo, hi);
            for (int a = 0; a < 3; ++a) {
                if (!ok[a]) continue;
                uint32_t* bin = s + (a * kSB + centreBin(nd, a, 0.5f * (lo[a] + hi[a]))) * kObjF;
                for (int q = 0; q < 3; ++q) { atomicMin(&bin[q], orderedBits(lo[q])); atomicMax(&bin[3 + q], orderedBits(hi[q])); }
                atomicAdd(&bin[6], 1u);
            }
        }
        __syncthreads();
        uint32_t* g = objBins + (size_t)tl.node * 3 * kSB * kObjF;
        for (int e = threadIdx.x; e < 3 * kSB * kObjF; e += blockDim.x) {
            const int f = e % kObjF;
            if (s[e - f + 6] == 0) continue;
            if (f < 3) atomicMin(&g[e], s[e]); else if (f < 6) atomicMax(&g[e], s[e]); else atomicAdd(&g[e], s[e]);
        }
        __syncthreads();
    }
}


// Warp-wide split evaluation over kSB = 32 bins (lane = bin). Inputs per lane: its bin's box
// (empty: lo = FLT_MAX, hi = -FLT_MAX) and the counts entering on the left (cl) / leaving on the
// right (cr). Returns this lane's cost for a split after its bin (FLT_MAX if invalid) and the
// left / right boxes of that split.
__device__ __forceinline__ float warpSplitCost(const float lo[3], const float hi[3], uint32_t cl, uint32_t cr, uint32_t lane,
                                               float L[6], float R[6], uint32_t& nL, uint32_t& nR) {
    float l[6] = {lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]}, r[6] = {lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]};
    uint32_t lc = cl, rc = cr;
    for (int o = 1; o < 32; o <<= 1) {  // inclusive scans: l / lc from the left, r / rc from the right
        float u[6], d[6];
        for (int q = 0; q < 6; ++q) { u[q] = __shfl_up_sync(kFull, l[q], o); d[q] = __shfl_down_sync(kFull, r[q], o); }
        const uint32_t uc = __shfl_up_sync(kFull, lc, o), dc = __shfl_down_sync(kFull, rc, o);
        if (lane >= (uint32_t)o) { for (int q = 0; q < 3; ++q) { l[q] = fminf(l[q], u[q]); l[3 + q] = fmaxf(l[3 + q], u[3 + q]); } lc += uc; }
        if (lane + o < 32) { for (int q = 0; q < 3; ++q) { r[q] = fminf(r[q], d[q]); r[3 + q] = fmaxf(r[3 + q], d[3 + q]); } rc += dc; }
    }
    for (int q = 0; q < 6; ++q) { L[q] = l[q]; R[q] = __shfl_down_sync(kFull, r[q], 1); }  // right side starts at the next bin
    const uint32_t rn = __shfl_down_sync(kFull, rc, 1);
    nL = lc; nR = rn;
    if (lane == 31 || !lc || !rn) return FLT_MAX;
    return boxArea(L, L + 3) * lc + boxArea(R, R + 3) * rn;
}
// Warp argmin of (cost, tag); every lane gets the winner's lane.
__device__ __forceinline__ uint32_t warpArgMin(float cost, uint32_t lane) {
    float c = cost; uint32_t w = lane;
    for (int o = 16; o; o >>= 1) {
        const float oc = __shfl_xor_sync(kFull, c, o); const uint32_t ow = __shfl_xor_sync(kFull, w, o);
        if (oc < c || (oc == c && ow < w)) { c = oc; w = ow; }
    }
    return w;
}
// per node (one warp, lane = bin): best object split; flag nodes where a spatial split is worth binning
__global__ void splitObjEvalKernel(PNode* nodes, PCounters* pc, int cur, const uint32_t* objBins, uint32_t* spaBins, SplitParams P) {
    const uint32_t cnt = pc->list[cur], lane = threadIdx.x & 31;
    const uint32_t warps = gridDim.x * (blockDim.x >> 5);
    for (uint32_t k = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); k < cnt; k += warps) {
        PNode& nd = nodes[k];
        float nlo[3], nhi[3];
        unpack6(nd.nb, nlo, nhi);
        if (nd.depth == 0 && lane == 0) pc->rootArea = boxArea(nlo, nhi);
        float best = FLT_MAX, bL[6], bR[6];
        int bAxis = -1;
        uint32_t bnL = 0, bnR = 0;
        const uint32_t* g = objBins + (size_t)k * 3 * kSB * kObjF;
        for (int a = 0; a < 3; ++a) {
            if (!(fromOrdered(nd.cb[3 + a]) > fromOrdered(nd.cb[a]))) continue;  // uniform
            const uint32_t* b = g + (a * kSB + min(lane, (uint32_t)kSB - 1)) * kObjF;
            float lo[3], hi[3];
            const uint32_t c = lane < (uint32_t)kSB ? b[6] : 0u;
            for (int q = 0; q < 3; ++q) { lo[q] = c ? fromOrdered(b[q]) : FLT_MAX; hi[q] = c ? fromOrdered(b[3 + q]) : -FLT_MAX; }
            float L[6], R[6];
            uint32_t nL, nR;
            const float cost = warpSplitCost(lo, hi, c, c, lane, L, R, nL, nR);
            if (cost < best) { best = cost; bAxis = a; bnL = nL; bnR = nR; for (int q = 0; q < 6; ++q) { bL[q] = L[q]; bR[q] = R[q]; } }
        }
        const uint32_t w = warpArgMin(best, lane);
        best = __shfl_sync(kFull, best, w);
        bAxis = __shfl_sync(kFull, bAxis, w);
        bnL = __shfl_sync(kFull, bnL, w); bnR = __shfl_sync(kFull, bnR, w);
        for (int q = 0; q < 6; ++q) { bL[q] = __shfl_sync(kFull, bL[q], w); bR[q] = __shfl_sync(kFull, bR[q], w); }
        int slot = -1;
        if (lane == 0) {
            nd.objCost = best; nd.axis = bAxis; nd.split = (int)w;
            nd.ccount[0] = bnL; nd.ccount[1] = bnR;
            if (bAxis < 0 || best == FLT_MAX) {
                nd.type = 2; nd.axis = -1;
                nd.ccount[0] = nd.count / 2; nd.ccount[1] = nd.count - nd.count / 2;
                for (int c = 0; c < 2; ++c) for (int q = 0; q < 3; ++q) { nd.child[c][q] = nlo[q]; nd.child[c][3 + q] = nhi[q]; }
            } else {
                nd.type = 0;
                for (int q = 0; q < 6; ++q) { nd.child[0][q] = bL[q]; nd.child[1][q] = bR[q]; }
                float olo[3], ohi[3];
                for (int q = 0; q < 3; ++q) { olo[q] = fmaxf(bL[q], bR[q]); ohi[q] = fminf(bL[3 + q], bR[3 + q]); }
                if (boxArea(olo, ohi) > P.alpha * pc->rootArea && pc->extra < P.maxExtra) {
                    const uint32_t s = atomicAdd(&pc->flags, 1u);
                    if (s < P.maxFlags) slot = (int)s;
                }
            }
            nd.sslot = slot;
        }
        slot = __shfl_sync(kFull, slot, 0);
        if (slot >= 0) {
            uint32_t* sb = spaBins + (size_t)slot * 3 * kSB * kSpaF;
            for (int e = lane; e < 3 * kSB * kSpaF; e += 32) sb[e] = (e % kSpaF) < 3 ? kInvalid : 0u;
        }
    }
}

// One axis of a reference's spatial binning: chopped into every bin it spans, each piece clipped.
template <int a>
__device__ __forceinline__ void spaBinAxis(uint32_t* s, const float nlo[3], const float nhi[3], const float lo[3], const float hi[3],
                                           float p[3][3], bool& loaded, const float* __restrict__ v, uint32_t prim) {
    const float ext = nhi[a] - nlo[a];
    if (!(ext > 0)) return;
    const float w = ext / kSB, kk = kSB / ext;
    const int b0 = min(kSB - 1, max(0, (int)((lo[a] - nlo[a]) * kk)));
    const int b1 = min(kSB - 1, max(b0, (int)((hi[a] - nlo[a]) * kk)));
    atomicAdd(&s[(a * kSB + b0) * kSpaF + 6], 1u);
    atomicAdd(&s[(a * kSB + b1) * kSpaF + 7], 1u);
    if (b0 == b1) {
        uint32_t* bin = s + (a * kSB + b0) * kSpaF;
        for (int q = 0; q < 3; ++q) { atomicMin(&bin[q], orderedBits(lo[q])); atomicMax(&bin[3 + q], orderedBits(hi[q])); }
        return;
    }
    if (!loaded) { loadTri(v, prim, p); loaded = true; }
    float clo[3] = {lo[0], lo[1], lo[2]}, chi[3] = {hi[0], hi[1], hi[2]};
    for (int b = b0; b <= b1; ++b) {
        float Llo[3], Lhi[3], Rlo[3], Rhi[3];
        if (b < b1) splitTri<a>(p, clo, chi, nlo[a] + w * (b + 1), Llo, Lhi, Rlo, Rhi);
        else for (int q = 0; q < 3; ++q) { Llo[q] = clo[q]; Lhi[q] = chi[q]; }
        if (validBox(Llo, Lhi)) {
            uint32_t* bin = s + (a * kSB + b) * kSpaF;
            for (int q = 0; q < 3; ++q) { atomicMin(&bin[q], orderedBits(Llo[q])); atomicMax(&bin[3 + q], orderedBits(Lhi[q])); }
        }
        if (b < b1) for (int q = 0; q < 3; ++q) { clo[q] = Rlo[q]; chi[q] = Rhi[q]; }
        if (!validBox(clo, chi)) break;
    }
}

// per tile of a flagged node: spatial bins (each reference clipped into every bin it spans)
__global__ void __launch_bounds__(256) splitSpaBinKernel(const PNode* nodes, const PTile* tiles, const PCounters* pc,
                                                         const float* boxes, const uint32_t* prims, const float* __restrict__ v,
                                                         uint32_t* spaBins) {
    __shared__ uint32_t s[3 * kSB * kSpaF];
    for (uint32_t t = blockIdx.x; t < pc->tiles; t += gridDim.x) {
        const PTile tl = tiles[t];
        const PNode& nd = nodes[tl.node];
        if (nd.sslot < 0) continue;  // uniform across the block
        for (int e = threadIdx.x; e < 3 * kSB * kSpaF; e += blockDim.x) s[e] = (e % kSpaF) < 3 ? kInvalid : 0u;
        __syncthreads();
        float nlo[3], nhi[3];
        unpack6(nd.nb, nlo, nhi);
        for (uint32_t i = tl.begin + threadIdx.x; i < tl.end; i += blockDim.x) {
            float lo[3], hi[3];
            loadRef(boxes, i, lo, hi);
            float p[3][3];
            bool loaded = false;
#if !defined(HPLOC_SPLIT_ALLAXES)  // spatial bins on the object split's axis only: same quality, ~20% faster builds
            if (nd.axis == 0) spaBinAxis<0>(s, nlo, nhi, lo, hi, p, loaded, v, prims[i]);
            else if (nd.axis == 1) spaBinAxis<1>(s, nlo, nhi, lo, hi, p, loaded, v, prims[i]);
            else spaBinAxis<2>(s, nlo, nhi, lo, hi, p, loaded, v, prims[i]);
#else
            spaBinAxis<0>(s, nlo, nhi, lo, hi, p, loaded, v, prims[i]);
            spaBinAxis<1>(s, nlo, nhi, lo, hi, p, loaded, v, prims[i]);
            spaBinAxis<2>(s, nlo, nhi, lo, hi, p, loaded, v, prims[i]);
#endif
        }
        __syncthreads();
        uint32_t* g = spaBins + (size_t)nd.sslot * 3 * kSB * kSpaF;
        for (int e = threadIdx.x; e < 3 * kSB * kSpaF; e += blockDim.x) {
            const int f = e % kSpaF;
            if (f < 3) { if (s[e] != kInvalid) atomicMin(&g[e], s[e]); }
            else if (f < 6) { if (s[e]) atomicMax(&g[e], s[e]); }
            else if (s[e]) atomicAdd(&g[e], s[e]);
        }
        __syncthreads();
    }
}

// per node (one warp, lane = bin): spatial split evaluation and the final decision (duplicates
// reserved from the budget)
__global__ void splitDecideKernel(PNode* nodes, PCounters* pc, int cur, const uint32_t* spaBins, SplitParams P) {
    const uint32_t cnt = pc->list[cur], lane = threadIdx.x & 31;
    const uint32_t warps = gridDim.x * (blockDim.x >> 5);
    for (uint32_t k = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); k < cnt; k += warps) {
        PNode& nd = nodes[k];
        if (nd.sslot < 0) continue;  // uniform
        float nlo[3], nhi[3];
        unpack6(nd.nb, nlo, nhi);
        const uint32_t* g = spaBins + (size_t)nd.sslot * 3 * kSB * kSpaF;
        float best = FLT_MAX, bL[6], bR[6], bPos = 0;
        int bAxis = -1;
        uint32_t bDup, bnL, bnR;  // the winner's duplicates and child sizes: (entries <= split), (exits > split)
        for (int a = 0; a < 3; ++a) {
            const float ext = nhi[a] - nlo[a];
            if (!(ext > 0)) continue;  // uniform
            const uint32_t* b0p = g + (a * kSB + min(lane, (uint32_t)kSB - 1)) * kSpaF;
            const uint32_t emptyBin[kSpaF] = {kInvalid, kInvalid, kInvalid, 0, 0, 0, 0, 0};
            const uint32_t* b = lane < (uint32_t)kSB ? b0p : emptyBin;
            float lo[3], hi[3];
            for (int q = 0; q < 3; ++q) { lo[q] = b[0] != kInvalid ? fromOrdered(b[q]) : FLT_MAX; hi[q] = b[0] != kInvalid ? fromOrdered(b[3 + q]) : -FLT_MAX; }
            float L[6], R[6];
            uint32_t nL, nR;
            const float cost = warpSplitCost(lo, hi, b[6], b[7], lane, L, R, nL, nR);
            if (cost < best) {
                best = cost; bAxis = a; bPos = nlo[a] + (ext / kSB) * (lane + 1);
                for (int q = 0; q < 6; ++q) { bL[q] = L[q]; bR[q] = R[q]; }
            }
        }
        const uint32_t w = warpArgMin(best, lane);
        best = __shfl_sync(kFull, best, w); bAxis = __shfl_sync(kFull, bAxis, w); bPos = __shfl_sync(kFull, bPos, w);
        for (int q = 0; q < 6; ++q) { bL[q] = __shfl_sync(kFull, bL[q], w); bR[q] = __shfl_sync(kFull, bR[q], w); }
        if (bAxis < 0 || !(best < nd.objCost)) continue;  // uniform
        {
            const uint32_t* b = g + (bAxis * kSB + min(lane, (uint32_t)kSB - 1)) * kSpaF;
            uint32_t en = lane <= w && lane < (uint32_t)kSB ? b[6] : 0, ex = lane > w && lane < (uint32_t)kSB ? b[7] : 0;
            for (int o = 16; o; o >>= 1) { en += __shfl_xor_sync(kFull, en, o); ex += __shfl_xor_sync(kFull, ex, o); }
            bDup = en + ex > nd.count ? en + ex - nd.count : 0;
            bnL = en; bnR = ex;
        }
        if (lane == 0) {
            const uint32_t before = atomicAdd(&pc->extra, bDup);
            if (before + bDup > P.maxExtra) atomicSub(&pc->extra, bDup);
            else {
                nd.type = 1; nd.axis = bAxis; nd.pos = bPos; nd.split = (int)w;
                nd.ccount[0] = bnL; nd.ccount[1] = bnR;
                for (int q = 0; q < 6; ++q) { nd.child[0][q] = bL[q]; nd.child[1][q] = bR[q]; }
            }
        }
    }
}

// Where reference i of node nd goes: bit 0 left, bit 1 right; pieces for a straddling spatial split.
__device__ __forceinline__ uint32_t classify(const PNode& nd, uint32_t i, const float lo[3], const float hi[3], uint32_t prim,
                                             const float* __restrict__ v, float Llo[3], float Lhi[3], float Rlo[3], float Rhi[3]) {
    if (nd.type == 2) return (i - nd.start) < nd.count / 2 ? 1u : 2u;
    if (nd.type == 0) return centreBin(nd, nd.axis, 0.5f * (lo[nd.axis] + hi[nd.axis])) <= nd.split ? 1u : 2u;
    // spatial: by the same bin indices the spatial binning used, so the sides get exactly the
    // counted references; a straddling piece that clips to nothing keeps the box clamped at the plane
    const int a = nd.axis;
    const float nlo = fromOrdered(nd.nb[a]), ext = fromOrdered(nd.nb[3 + a]) - nlo, kk = kSB / ext;
    const int b0 = min(kSB - 1, max(0, (int)((lo[a] - nlo) * kk)));
    const int b1 = min(kSB - 1, max(b0, (int)((hi[a] - nlo) * kk)));
    const uint32_t m = (b0 <= nd.split ? 1u : 0u) | (b1 > nd.split ? 2u : 0u);
    if (m == 3u) {
        splitRefDev(v, prim, lo, hi, a, nd.pos, Llo, Lhi, Rlo, Rhi);
        if (!validBox(Llo, Lhi)) { for (int q = 0; q < 3; ++q) { Llo[q] = lo[q]; Lhi[q] = hi[q]; } Lhi[a] = fmaxf(fminf(hi[a], nd.pos), lo[a]); }
        if (!validBox(Rlo, Rhi)) { for (int q = 0; q < 3; ++q) { Rlo[q] = lo[q]; Rhi[q] = hi[q]; } Rlo[a] = fminf(fmaxf(lo[a], nd.pos), hi[a]); }
    }
    return m;
}

// per node: allocate the children in the next buffer; big ones go to the next level, small ones are emitted
__global__ void splitAllocKernel(PNode* nodes, PNode* next, PEmit* emits, PTile* emitTiles, PCounters* pc, int cur, SplitParams P,
                                 uint32_t* counters) {
    const uint32_t cnt = pc->list[cur];
    for (uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; k < cnt; k += gridDim.x * blockDim.x) {
        PNode& nd = nodes[k];
        for (int c = 0; c < 2; ++c) {
            uint32_t m = nd.ccount[c];
            nd.ccur[c] = 0;
            nd.cnext[c] = -1;
            if (!m) continue;
            const uint32_t start = atomicAdd(&pc->alloc, m);
            if (start + m > P.cap) { atomicExch(&counters[cOverflow], 1u); nd.ccount[c] = 0; continue; }  // never with the slack
            nd.cstart[c] = start;
            const uint32_t path = (nd.path << 1) | c, depth = nd.depth + 1;
            if (m > P.stop && depth < P.depth) {
                const uint32_t j = atomicAdd(&pc->list[cur ^ 1], 1u);
                PNode ch{};
                ch.start = start; ch.count = m; ch.path = path; ch.depth = depth;
                // bounds from the split's child box (exact box; centre bounds approximated by it)
                for (int q = 0; q < 6; ++q) ch.nb[q] = ch.cb[q] = orderedBits(nd.child[c][q]);
                next[j] = ch;
                nd.cnext[c] = (int)j;
            } else {
                const uint32_t j = atomicAdd(&pc->emits, 1u);
                PEmit e;
                e.start = start; e.count = m; e.path = path; e.depth = depth; e.out = atomicAdd(&pc->out, m);
                for (int q = 0; q < 6; ++q) e.box[q] = nd.child[c][q];
                emits[j] = e;
                const uint32_t t = (m + kTile - 1) / kTile;
                const uint32_t base = atomicAdd(&pc->emitTiles, t);
                for (uint32_t q = 0; q < t; ++q) emitTiles[base + q] = {j, start + q * kTile, min(start + (q + 1) * kTile, start + m)};
            }
        }
    }
}

constexpr bool kScatterBounds = false;  // children's bounds come from the split's child boxes
// per tile: move references into their children; also the children's box / centre bounds
__device__ __forceinline__ void acc6(float* b, const float lo[3], const float hi[3]) {
    for (int q = 0; q < 3; ++q) { b[q] = fminf(b[q], lo[q]); b[3 + q] = fmaxf(b[3 + q], hi[q]);
        const float c = 0.5f * (lo[q] + hi[q]); b[6 + q] = fminf(b[6 + q], c); b[9 + q] = fmaxf(b[9 + q], c); }
}
__global__ void __launch_bounds__(256) splitScatterKernel(PNode* nodes, PNode* next, const PTile* tiles, const PCounters* pc,
                                                          const float* boxes, const uint32_t* prims, const float* __restrict__ v,
                                                          float* nboxes, uint32_t* nprims) {
    __shared__ uint32_t s[2], base[2], sb[2][12];
    for (uint32_t t = blockIdx.x; t < pc->tiles; t += gridDim.x) {
        const PTile tl = tiles[t];
        PNode& nd = nodes[tl.node];
        if (threadIdx.x < 2) s[threadIdx.x] = 0;
        if (threadIdx.x < 24) sb[threadIdx.x / 12][threadIdx.x % 12] = ((threadIdx.x % 12) % 6) < 3 ? kInvalid : 0u;
        __syncthreads();
        constexpr int kPer = kTile / 256;
        uint32_t mm[kPer], o0[kPer], o1[kPer];
        for (int r = 0; r < kPer; ++r) {
            const uint32_t i = tl.begin + threadIdx.x + r * 256;
            mm[r] = 0;
            if (i >= tl.end) continue;
            float lo[3], hi[3], a[3], b[3], c[3], d[3];
            loadRef(boxes, i, lo, hi);
            mm[r] = nd.type == 1 ? classify(nd, i, lo, hi, prims[i], v, a, b, c, d) & 3u : classify(nd, i, lo, hi, 0, v, a, b, c, d);
            if (mm[r] & 1) o0[r] = atomicAdd(&s[0], 1u);
            if (mm[r] & 2) o1[r] = atomicAdd(&s[1], 1u);
        }
        __syncthreads();
        if (threadIdx.x < 2) base[threadIdx.x] = s[threadIdx.x] ? nd.cstart[threadIdx.x] + atomicAdd(&nd.ccur[threadIdx.x], s[threadIdx.x]) : 0;
        __syncthreads();
        float B[2][12];
        for (int c = 0; c < 2; ++c) for (int q = 0; q < 12; ++q) B[c][q] = ((q % 6) < 3) ? FLT_MAX : -FLT_MAX;
        for (int r = 0; r < kPer; ++r) {
            if (!mm[r]) continue;
            if ((mm[r] & 1 && !nd.ccount[0]) || (mm[r] & 2 && !nd.ccount[1])) continue;  // capacity guard dropped a child
            const uint32_t i = tl.begin + threadIdx.x + r * 256;
            float lo[3], hi[3], Llo[3], Lhi[3], Rlo[3], Rhi[3];
            loadRef(boxes, i, lo, hi);
            const uint32_t prim = prims[i];
            if (mm[r] == 3) {
                classify(nd, i, lo, hi, prim, v, Llo, Lhi, Rlo, Rhi);
                storeRef(nboxes, nprims, base[0] + o0[r], Llo, Lhi, prim); acc6(B[0], Llo, Lhi);
                storeRef(nboxes, nprims, base[1] + o1[r], Rlo, Rhi, prim); acc6(B[1], Rlo, Rhi);
            } else if (mm[r] == 1) { storeRef(nboxes, nprims, base[0] + o0[r], lo, hi, prim); acc6(B[0], lo, hi); }
            else { storeRef(nboxes, nprims, base[1] + o1[r], lo, hi, prim); acc6(B[1], lo, hi); }
        }
        for (int c = 0; c < 2 && kScatterBounds; ++c) {
            if (nd.cnext[c] < 0) continue;
            for (int q = 0; q < 12; ++q) {
                float x = B[c][q];
                const bool mn = (q % 6) < 3;
                for (int o = 16; o; o >>= 1) { const float y = __shfl_xor_sync(kFull, x, o); x = mn ? fminf(x, y) : fmaxf(x, y); }
                if ((threadIdx.x & 31) == 0 && (mn ? x < FLT_MAX : x > -FLT_MAX)) {
                    if (mn) atomicMin(&sb[c][q], orderedBits(x)); else atomicMax(&sb[c][q], orderedBits(x));
                }
            }
        }
        __syncthreads();
        if (threadIdx.x < 24) {
            const int c = threadIdx.x / 12, q = threadIdx.x % 12;
            if (kScatterBounds && nd.cnext[c] >= 0) {
                PNode& ch = next[nd.cnext[c]];
                uint32_t* dst = q < 6 ? &ch.nb[q] : &ch.cb[q - 6];
                if ((q % 6) < 3) { if (sb[c][q] != kInvalid) atomicMin(dst, sb[c][q]); } else if (sb[c][q]) atomicMax(dst, sb[c][q]);
            }
        }
        __syncthreads();
    }
}

// per emit tile: partition references into H-PLOC's leaf arrays, keyed by path + Morton in the partition
__global__ void __launch_bounds__(256) splitEmitKernel(const PEmit* emits, const PTile* emitTiles, const PCounters* pc,
                                                       const float* boxes, const uint32_t* prims, Node* leaves, uint32_t* codes,
                                                       uint32_t* ids, uint32_t* parent, uint64_t* slots, uint32_t* refPrim) {
    for (uint32_t t = blockIdx.x; t < pc->emitTiles; t += gridDim.x) {
        const PTile tl = emitTiles[t];
        const PEmit e = emits[tl.node];
        for (uint32_t i = tl.begin + threadIdx.x; i < tl.end; i += blockDim.x) {
            float lo[3], hi[3];
            loadRef(boxes, i, lo, hi);
            uint32_t m = 0;
            for (int a = 0; a < 3; ++a) {
                const float ext = e.box[3 + a] - e.box[a];
                const float u = ext > 0 ? (0.5f * (lo[a] + hi[a]) - e.box[a]) / ext : 0.5f;
                m |= spread10((uint32_t)fminf(fmaxf(u * 1024.0f, 0.0f), 1023.0f)) << (2 - a);
            }
            const uint32_t key = e.depth ? (e.path << (30 - e.depth)) | (m >> e.depth) : m;
            const uint32_t o = e.out + (i - e.start);
            storeNode(leaves, o, lo, hi, o);
            codes[o] = key;
            ids[o] = o;
            parent[o] = kInvalid;
            slots[o] = kInvalid64;
            refPrim[o] = prims[i];
        }
    }
}

// after the last level: unused capacity sorts last; H-PLOC and collapse see the real count
__global__ void splitFinishKernel(const PCounters* pc, uint32_t cap, uint32_t* counters, uint32_t* codes, uint32_t* ids,
                                  uint32_t* parent, uint64_t* slots) {
    const uint32_t R = pc->out;
    for (uint32_t i = R + blockIdx.x * blockDim.x + threadIdx.x; i < cap; i += gridDim.x * blockDim.x) {
        codes[i] = kPadKey; ids[i] = i; parent[i] = kInvalid; slots[i] = kInvalid64;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) { counters[cRefs] = R; counters[cNodes] = R; }
}

}  // namespace ttu::hploc
