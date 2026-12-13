#pragma once
// Pass: targeted reinsertion (option reinsertIterations > 0), a reduced form of parallel
// reinsertion (Meister & Bittner 2018b, "PRBVH") on the binary BVH, between H-PLOC and the
// collapse. H-PLOC (kReinsert, reinsert_setup.cuh) has recorded the parent links and the candidate
// list: nodes that dominate their sibling, the giant-triangle case. Each iteration:
//   1. search: each candidate x prices its removal exactly (its parent p disappears, the
//      ancestors' boxes shrink), then descends greedily from the root for the cheapest new sibling
//      y, measured by the SAH cost (sum of internal node areas). A gain locks every node the move
//      touches with (gain, x) by atomicMax.
//   2. apply: a move holding all its locks relinks: s takes p's place, p becomes (x, y) where y was.
//   3. mark: locks are cleared; applied moves mark the internal nodes above p and above g dirty.
//   4. refit: dirty nodes are refitted bottom-up (a node goes once all its dirty children are
//      done); then the dirty marks are cleared. Lock and dirty arrays stay zero between builds.
#include "reinsert_setup.cuh"

namespace ttu::hploc {

constexpr int kPathMax = 64;  // deeper nodes are not moved

struct Move {
    uint32_t x, y, p, s, g, q;  // y = kInvalid: no move
    unsigned long long key;     // gain bits << 32 | x
};

struct Box { float lo[3], hi[3]; };
__device__ __forceinline__ Box boxOf(const Node* nodes, uint32_t v) {
    const float4* s = reinterpret_cast<const float4*>(nodes + v);
    const float4 a = __ldcg(s), b = __ldcg(s + 1);
    return {{a.x, a.y, a.z}, {a.w, b.x, b.y}};
}
__device__ __forceinline__ float area(const Box& b) { return halfArea(b.lo, b.hi); }
__device__ __forceinline__ Box merge(const Box& a, const Box& b) {
    Box r;
    for (int k = 0; k < 3; ++k) { r.lo[k] = fminf(a.lo[k], b.lo[k]); r.hi[k] = fmaxf(a.hi[k], b.hi[k]); }
    return r;
}
__device__ __forceinline__ uint32_t otherChild(const Node* nodes, uint32_t a, uint32_t c) {
    const uint2 lr = childrenOf(nodes, a);
    return lr.x == c ? lr.y : lr.x;
}

__global__ void __launch_bounds__(kBlock) reinsertSearchKernel(const Node* nodes, const uint32_t* par, uint32_t n,
                                                               const uint32_t* counters, const uint32_t* cand, uint32_t cap,
                                                               Move* moves, unsigned long long* lock) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= min(__ldcg(&counters[cCand]), cap)) return;
    Move mv = {cand[j], kInvalid, 0, 0, 0, 0, 0};
    moves[j] = mv;
    const uint32_t x = mv.x, p = par[x];
    if (p == kInvalid) return;
    const uint32_t g = par[p];
    if (g == kInvalid) return;
    const uint32_t s = otherChild(nodes, p, x);
    const Box X = boxOf(nodes, x), S = boxOf(nodes, s);
    const float aX = area(X);

    // Removal: p goes, s takes its place; ancestors shrink. path[k] = k-th ancestor above p.
    uint32_t path[kPathMax];
    Box pb[kPathMax];
    int m = 0;
    Box cur = S;
    float gain = area(boxOf(nodes, p));
    for (uint32_t v = p, a; (a = par[v]) != kInvalid; v = a) {
        if (m == kPathMax) return;
        cur = merge(cur, boxOf(nodes, otherChild(nodes, a, v)));
        gain += area(boxOf(nodes, a)) - area(cur);
        path[m] = a;
        pb[m] = cur;
        ++m;
    }
    // Insertion: greedy descent from the root in the tree without x.
    int k = m - 1;  // index in path while on it, -1 once off
    uint32_t y = path[k], bestY = kInvalid;
    Box yb = pb[k];
    float c = 0.0f, best = FLT_MAX;
    for (;;) {
        const float ay = area(yb), ayx = area(merge(yb, X));
        if (c + ayx < best) { best = c + ayx; bestY = y; }
        if (y < n) break;
        c += ayx - ay;
        if (c + aX >= best) break;  // every deeper position costs at least c + area(x)
        const uint2 lr = childrenOf(nodes, y);
        uint32_t ch[2] = {lr.x, lr.y};
        Box cb[2];
        int onPath = -1;
        for (int t = 0; t < 2; ++t) {
            if (ch[t] == p) ch[t] = s;  // p is gone: s sits there
            if (k > 0 && ch[t] == path[k - 1]) { cb[t] = pb[k - 1]; onPath = t; }
            else cb[t] = boxOf(nodes, ch[t]);
        }
        const float d0 = area(merge(cb[0], X)) - area(cb[0]), d1 = area(merge(cb[1], X)) - area(cb[1]);
        const int t = d1 < d0 ? 1 : 0;
        k = t == onPath ? k - 1 : -1;
        y = ch[t];
        yb = cb[t];
    }
    const float benefit = gain - best;
    if (bestY == kInvalid || bestY == s || !(benefit > 1e-6f * gain)) return;
    mv = {x, bestY, p, s, g, par[bestY], ((unsigned long long)__float_as_uint(benefit) << 32) | x};
    moves[j] = mv;
    for (uint32_t v : {mv.x, mv.y, mv.p, mv.s, mv.g, mv.q})
        if (v != kInvalid) atomicMax(&lock[v], mv.key);
}

__device__ __forceinline__ void replaceChild(Node* nodes, uint32_t a, uint32_t from, uint32_t to) {
    if (nodes[a].left == from) nodes[a].left = to; else nodes[a].right = to;
}
__device__ __forceinline__ bool holdsLocks(const Move& mv, const unsigned long long* lock) {
    for (uint32_t v : {mv.x, mv.y, mv.p, mv.s, mv.g, mv.q})
        if (v != kInvalid && lock[v] != mv.key) return false;
    return true;
}

__global__ void __launch_bounds__(kBlock) reinsertApplyKernel(Node* nodes, uint32_t* par, uint64_t* slots, uint32_t* counters,
                                                              uint32_t cap, Move* moves, const unsigned long long* lock) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= min(__ldcg(&counters[cCand]), cap)) return;
    const Move mv = moves[j];
    if (mv.y == kInvalid) return;
    if (!holdsLocks(mv, lock)) { moves[j].y = kInvalid; return; }
    replaceChild(nodes, mv.g, mv.p, mv.s);  // remove: s takes p's place
    par[mv.s] = mv.g;
    nodes[mv.p].left = mv.x;                // insert: p = (x, y) where y was
    nodes[mv.p].right = mv.y;
    par[mv.y] = mv.p;
    par[mv.p] = mv.q;
    if (mv.q == kInvalid) slots[0] = (uint64_t)mv.p << 32;  // new root
    else replaceChild(nodes, mv.q, mv.y, mv.p);
    atomicAdd(&counters[cReinserted], 1);
}

__device__ __forceinline__ void markUp(const uint32_t* par, uint32_t n, uint32_t v, uint32_t* dirty, uint32_t* dirtyList,
                                       uint32_t* counters) {
    for (; v != kInvalid; v = par[v]) {
        if (atomicExch(&dirty[v - n], 1u)) return;  // marked before: so is everything above
        dirtyList[atomicAdd(&counters[cDirty], 1)] = v;
    }
}

__global__ void __launch_bounds__(kBlock) reinsertMarkKernel(const uint32_t* par, uint32_t n, uint32_t* counters, uint32_t cap,
                                                             const Move* moves, unsigned long long* lock, uint32_t* dirty,
                                                             uint32_t* dirtyList) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= min(__ldcg(&counters[cCand]), cap)) return;
    const Move mv = moves[j];
    if (mv.key == 0) return;  // searched without a gain: locked nothing
    for (uint32_t v : {mv.x, mv.y, mv.p, mv.s, mv.g, mv.q})
        if (v != kInvalid) lock[v] = 0;
    if (mv.y == kInvalid) return;
    markUp(par, n, mv.p, dirty, dirtyList, counters);
    markUp(par, n, mv.g, dirty, dirtyList, counters);
}

// Grid-stride over the dirty list: count each dirty node's dirty children.
__global__ void reinsertNeedKernel(const uint32_t* par, uint32_t n, const uint32_t* counters, const uint32_t* dirtyList,
                                   const uint32_t* dirty, uint32_t* need) {
    const uint32_t cnt = __ldcg(&counters[cDirty]);
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < cnt; j += gridDim.x * blockDim.x) {
        const uint32_t u = par[dirtyList[j]];
        if (u != kInvalid && dirty[u - n]) atomicAdd(&need[u - n], 1);
    }
}

// Starts at dirty nodes without dirty children; a parent goes once all its dirty children are done.
__global__ void reinsertRefitKernel(Node* nodes, uint32_t* cnt, const uint32_t* par, uint32_t n, const uint32_t* counters,
                                    const uint32_t* dirtyList, const uint32_t* dirty, const uint32_t* need, uint32_t* arrive) {
    const uint32_t total = __ldcg(&counters[cDirty]);
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < total; j += gridDim.x * blockDim.x) {
        uint32_t v = dirtyList[j];
        if (need[v - n]) continue;
        for (;;) {
            const uint2 lr = childrenOf(nodes, v);
            const Box b = merge(boxOf(nodes, lr.x), boxOf(nodes, lr.y));
            const uint32_t c = (lr.x < n ? 1 : __ldcg(&cnt[lr.x])) + (lr.y < n ? 1 : __ldcg(&cnt[lr.y]));
            float4* d = reinterpret_cast<float4*>(nodes + v);
            __stcg(d, make_float4(b.lo[0], b.lo[1], b.lo[2], b.hi[0]));
            __stcg(d + 1, make_float4(b.hi[1], b.hi[2], __uint_as_float(lr.x), __uint_as_float(lr.y)));
            __stcg(&cnt[v], c);
            const uint32_t u = par[v];
            if (u == kInvalid || !dirty[u - n]) break;
            __threadfence();
            if (atomicAdd(&arrive[u - n], 1) + 1 < need[u - n]) break;
            __threadfence();
            v = u;
        }
    }
}

__global__ void reinsertClearKernel(uint32_t n, uint32_t* counters, const uint32_t* dirtyList, uint32_t* dirty, uint32_t* need,
                                    uint32_t* arrive) {
    const uint32_t total = __ldcg(&counters[cDirty]);
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < total; j += gridDim.x * blockDim.x) {
        const uint32_t v = dirtyList[j] - n;
        dirty[v] = 0; need[v] = 0; arrive[v] = 0;
    }
}

}  // namespace ttu::hploc
