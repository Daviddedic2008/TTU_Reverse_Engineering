// Prototype (CPU): SAH-guided spatial split partitioning, after Ganestam & Doggett 2016, "SAH
// Guided Spatial Split Partitioning for Fast BVH Construction". A top-down binned SAH build that
// may split a node spatially (SBVH: references straddling the plane are clipped into both
// sides) wherever that beats the best object split. It stops at partitions of <= stopSize
// references (or pathBits levels); H-PLOC then builds everything below.
//
// Output: one reference per piece (clipped box + triangle ID) and a 30-bit sort key per piece:
// the partition's path from the root in the top bits (left 0 / right 1), then the Morton code
// of the piece centre within its partition. H-PLOC's LBVH climb splits ranges at the highest
// differing key bit, so the top of its tree follows the SAH partition exactly.
#pragma once
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

namespace ssplit {

struct Box {
    float lo[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    void grow(const float p[3]) { for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], p[a]); hi[a] = std::max(hi[a], p[a]); } }
    void grow(const Box& b) { for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], b.lo[a]); hi[a] = std::max(hi[a], b.hi[a]); } }
    void clip(const Box& b) { for (int a = 0; a < 3; ++a) { lo[a] = std::max(lo[a], b.lo[a]); hi[a] = std::min(hi[a], b.hi[a]); } }
    bool valid() const { return lo[0] <= hi[0] && lo[1] <= hi[1] && lo[2] <= hi[2]; }
    float area() const {
        if (!valid()) return 0;
        const float x = hi[0] - lo[0], y = hi[1] - lo[1], z = hi[2] - lo[2];
        return 2 * (x * y + y * z + z * x);
    }
    float c(int a) const { return 0.5f * (lo[a] + hi[a]); }
};
struct Ref { Box b; uint32_t prim; };

struct Params {
    int stopSize = 256;       // partitions of at most this many references go to H-PLOC whole
    int pathBits = 16;        // most partition levels (key bits spent on the path)
    float alpha = 1e-5f;      // try spatial splits only where the object split's children overlap > alpha x root area
    float budget = 0.3f;      // most extra references, as a fraction of the triangle count
    int bins = 32;
};
struct Result {
    std::vector<float> boxes;     // 6 per reference
    std::vector<uint32_t> prim, keys;
    size_t spatialSplits = 0, objectSplits = 0, partitions = 0;
};

// The two pieces of a reference cut at `pos` on `axis` (SBVH's split, Stich et al. 2009).
inline void splitRef(const Ref& r, const float* v, int axis, float pos, Box& L, Box& R) {
    L = Box(); R = Box();
    const float* t = v + 9 * (size_t)r.prim;
    for (int e = 0; e < 3; ++e) {
        const float* p = t + 3 * e;
        const float* q = t + 3 * ((e + 1) % 3);
        if (p[axis] <= pos) L.grow(p);
        if (p[axis] >= pos) R.grow(p);
        if ((p[axis] < pos && q[axis] > pos) || (p[axis] > pos && q[axis] < pos)) {
            const float s = std::min(std::max((pos - p[axis]) / (q[axis] - p[axis]), 0.0f), 1.0f);
            float x[3];
            for (int a = 0; a < 3; ++a) x[a] = p[a] + (q[a] - p[a]) * s;
            x[axis] = pos;
            L.grow(x); R.grow(x);
        }
    }
    L.hi[axis] = std::min(L.hi[axis], pos);
    R.lo[axis] = std::max(R.lo[axis], pos);
    L.clip(r.b); R.clip(r.b);
}

inline uint32_t spread10(uint32_t x) {
    x &= 1023;
    x = (x | (x << 16)) & 0x030000FF; x = (x | (x << 8)) & 0x0300F00F;
    x = (x | (x << 4)) & 0x030C30C3; x = (x | (x << 2)) & 0x09249249;
    return x;
}

inline Result partition(const float* v, uint32_t nTris, const Params& P) {
    std::vector<Ref> all(nTris);
    Box root;
    for (uint32_t i = 0; i < nTris; ++i) {
        Ref& r = all[i];
        r.prim = i;
        for (int k = 0; k < 3; ++k) r.b.grow(v + 9 * (size_t)i + 3 * k);
        root.grow(r.b);
    }
    const float rootArea = root.area();
    size_t extra = 0;
    const size_t maxExtra = (size_t)(P.budget * nTris);
    Result out;
    out.boxes.reserve(6 * (size_t)nTris * 13 / 10); out.prim.reserve((size_t)nTris * 13 / 10); out.keys.reserve((size_t)nTris * 13 / 10);

    struct Job { std::vector<Ref> refs; uint32_t path; int depth; };
    std::vector<Job> stack;
    stack.push_back({std::move(all), 0u, 0});
    const int B = P.bins;
    struct Bin { Box b; uint32_t n = 0; };
    std::vector<Bin> bins(B);
    std::vector<Box> rightAcc(B);
    std::vector<uint32_t> enter(B), exitc(B);
    std::vector<Box> sb(B);

    auto emit = [&](std::vector<Ref>& refs, uint32_t path, int depth) {
        Box cb;  // centre bounds of the partition
        for (const Ref& r : refs) { const float c[3] = {r.b.c(0), r.b.c(1), r.b.c(2)}; cb.grow(c); }
        const int mbits = 30 - depth;
        for (const Ref& r : refs) {
            uint32_t m = 0;
            for (int a = 0; a < 3; ++a) {
                const float ext = cb.hi[a] - cb.lo[a];
                const float u = ext > 0 ? (r.b.c(a) - cb.lo[a]) / ext : 0.5f;
                m |= spread10((uint32_t)std::min(std::max(u * 1024.0f, 0.0f), 1023.0f)) << (2 - a);
            }
            const uint32_t key = depth ? (path << mbits) | (m >> depth) : m;
            for (int a = 0; a < 3; ++a) out.boxes.push_back(r.b.lo[a]);
            for (int a = 0; a < 3; ++a) out.boxes.push_back(r.b.hi[a]);
            out.prim.push_back(r.prim);
            out.keys.push_back(key);
        }
        ++out.partitions;
    };

    while (!stack.empty()) {
        Job job = std::move(stack.back());
        stack.pop_back();
        std::vector<Ref>& refs = job.refs;
        const uint32_t N = (uint32_t)refs.size();
        if ((int)N <= P.stopSize || job.depth >= P.pathBits) { emit(refs, job.path, job.depth); continue; }
        Box nb, cb;
        for (const Ref& r : refs) { nb.grow(r.b); const float c[3] = {r.b.c(0), r.b.c(1), r.b.c(2)}; cb.grow(c); }

        // best object split (binned centres)
        float bestCost = FLT_MAX; int bestAxis = -1, bestSplit = -1;
        Box bestL, bestR;
        for (int a = 0; a < 3; ++a) {
            const float ext = cb.hi[a] - cb.lo[a];
            if (!(ext > 0)) continue;
            const float k = B / ext;
            for (auto& b : bins) b = Bin();
            for (const Ref& r : refs) {
                const int i = std::min(B - 1, (int)((r.b.c(a) - cb.lo[a]) * k));
                bins[i].b.grow(r.b); ++bins[i].n;
            }
            Box acc; uint32_t cnt = 0;
            std::vector<uint32_t> rc(B);
            for (int i = B - 1; i > 0; --i) { acc.grow(bins[i].b); cnt += bins[i].n; rightAcc[i] = acc; rc[i] = cnt; }
            Box lacc; uint32_t lc = 0;
            for (int i = 0; i < B - 1; ++i) {
                lacc.grow(bins[i].b); lc += bins[i].n;
                if (!lc || !rc[i + 1]) continue;
                const float cost = lacc.area() * lc + rightAcc[i + 1].area() * rc[i + 1];
                if (cost < bestCost) { bestCost = cost; bestAxis = a; bestSplit = i; bestL = lacc; bestR = rightAcc[i + 1]; }
            }
        }

        // best spatial split, where the object split's children overlap enough
        float sCost = FLT_MAX; int sAxis = -1; float sPos = 0;
        Box ov = bestL; ov.clip(bestR);
        if (bestAxis >= 0 && extra < maxExtra && ov.area() > P.alpha * rootArea) {
            for (int a = 0; a < 3; ++a) {
                const float ext = nb.hi[a] - nb.lo[a];
                if (!(ext > 0)) continue;
                const float w = ext / B, k = B / ext;
                for (int i = 0; i < B; ++i) { sb[i] = Box(); enter[i] = exitc[i] = 0; }
                for (const Ref& r : refs) {
                    const int b0 = std::min(B - 1, std::max(0, (int)((r.b.lo[a] - nb.lo[a]) * k)));
                    const int b1 = std::min(B - 1, std::max(b0, (int)((r.b.hi[a] - nb.lo[a]) * k)));
                    ++enter[b0]; ++exitc[b1];
                    Ref cur = r;
                    for (int i = b0; i < b1; ++i) {
                        Box L, R;
                        splitRef(cur, v, a, nb.lo[a] + w * (i + 1), L, R);
                        sb[i].grow(L);
                        cur.b = R;
                    }
                    if (cur.b.valid()) sb[b1].grow(cur.b);
                }
                Box acc; uint32_t cnt = 0;
                std::vector<uint32_t> rc(B);
                for (int i = B - 1; i > 0; --i) { acc.grow(sb[i]); cnt += exitc[i]; rightAcc[i] = acc; rc[i] = cnt; }
                Box lacc; uint32_t lc = 0;
                for (int i = 0; i < B - 1; ++i) {
                    lacc.grow(sb[i]); lc += enter[i];
                    if (!lc || !rc[i + 1]) continue;
                    const float cost = lacc.area() * lc + rightAcc[i + 1].area() * rc[i + 1];
                    if (cost < sCost) { sCost = cost; sAxis = a; sPos = nb.lo[a] + w * (i + 1); }
                }
            }
        }

        std::vector<Ref> L, R;
        L.reserve(N / 2 + 16); R.reserve(N / 2 + 16);
        if (sAxis >= 0 && sCost < bestCost) {
            for (const Ref& r : refs) {
                if (r.b.hi[sAxis] <= sPos) L.push_back(r);
                else if (r.b.lo[sAxis] >= sPos) R.push_back(r);
                else {
                    Box lb, rb;
                    splitRef(r, v, sAxis, sPos, lb, rb);
                    if (lb.valid() && rb.valid()) { L.push_back({lb, r.prim}); R.push_back({rb, r.prim}); ++extra; }
                    else if (lb.valid()) L.push_back(r);
                    else R.push_back(r);
                }
            }
            if (!L.empty() && !R.empty()) ++out.spatialSplits;
        }
        if (L.empty() || R.empty()) {
            L.clear(); R.clear();
            if (bestAxis >= 0) {
                const float k = B / (cb.hi[bestAxis] - cb.lo[bestAxis]);
                for (const Ref& r : refs)
                    (std::min(B - 1, (int)((r.b.c(bestAxis) - cb.lo[bestAxis]) * k)) <= bestSplit ? L : R).push_back(r);
            } else {  // all centres equal: split the list
                L.assign(refs.begin(), refs.begin() + N / 2);
                R.assign(refs.begin() + N / 2, refs.end());
            }
            ++out.objectSplits;
        }
        std::vector<Ref>().swap(refs);
        stack.push_back({std::move(R), (job.path << 1) | 1u, job.depth + 1});
        stack.push_back({std::move(L), job.path << 1, job.depth + 1});
    }
    return out;
}

}  // namespace ssplit
