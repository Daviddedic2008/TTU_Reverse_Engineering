// Speculative-decode test: does a block's cost depend on what is in it, or only on what is tested?
//
//   kspec <ttu_trace.cubin> [rays=1048576] [reps=25] [k=8]
//
// Tree (identical shape and byte size in every variant): root complet -> 12 child complets (boxes =
// whole scene) -> per child 12 leaf slots: slot 2j "visible" (box = whole scene, so every ray enters)
// covers triangles [0, m) of block 6c+j; slot 2j+1 "hidden" (box = one grid cell at the scene corner,
// which no ray reaches) covers triangles [m, nt) of the same block. So each ray tests exactly m
// triangles in each of 72 blocks, whatever else the block holds.
// Variants (all built and timed in one process, interleaved, shuffled per rep):
//   P1/P4: nt 16, m 1 or 4, vertex pool np = 6, 8, 12, 16   (does the untested vertex pool cost?)
//   T1/T4: np 6, m 1 or 4, triangles nt = 2|5, 4, 8, 16     (do untested triangles cost?)
//   M: nt 16, np 8, tested m = 1, 2, 4, 8, 15         (control: cost must follow tests)
// Every block starts with the same 6 vertices and 8 triangles in every variant (the tested ones are
// among them); only what follows changes. So P and T variants must
// give identical hits (differ vs the group's first variant); every variant is also checked against a
// CPU closest hit over its visible triangles on a subset (cpu-differ).
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "../rt_format/blas.hpp"
using namespace ttu::layout;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#define CU(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) { const char* s_; cuGetErrorString(e_, &s_); fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, s_); exit(1); } } while (0)

static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float bitsf(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static void setBits(uint8_t* p, uint32_t bit, uint32_t n, uint32_t v) {
    for (uint32_t i = 0; i < n; ++i) {
        const uint8_t m = uint8_t(1u << ((bit + i) & 7));
        if ((v >> i) & 1) p[(bit + i) >> 3] |= m; else p[(bit + i) >> 3] &= ~m;
    }
}
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

constexpr int kKmin = 6, kChild = 12, kPerChild = 6, kBlk = kChild * kPerChild;

struct Blk { uint32_t v[16][3]; uint8_t idx[16][3]; };
struct Variant { std::string group; int np, nt, m; std::vector<Blk> blk; std::vector<float> vis; };  // vis: 9 floats per visible tri

// Extends a prefix of triangles (pick, using vertices [0, next)) to nt triangles over np vertices:
// random distinct triples in pool order (a new vertex index first appears as exactly the next one),
// introducing new vertices fast enough that all np are used.
static bool extend(std::vector<std::array<int, 3>>& pick, int& next, int np, int nt, std::mt19937& rng) {
    for (int t = (int)pick.size(); t < nt; ++t) {
        bool placed = false;
        for (int tries = 0; tries < 5000 && !placed; ++tries) {
            const int remaining = np - next, slots = nt - t, lim = std::min(np, next + 3);
            std::array<int, 3> c;
            if (remaining > 0 && remaining >= 3 * slots - 2) {
                if (remaining >= 3) c = {next, next + 1, next + 2};
                else if (remaining == 2) c = {next, next + 1, (int)(rng() % next)};
                else c = {next, (int)(rng() % next), (int)(rng() % next)};
            } else c = {(int)(rng() % lim), (int)(rng() % lim), (int)(rng() % lim)};
            if (c[0] == c[1] || c[1] == c[2] || c[0] == c[2]) continue;
            int nn = next; bool ok = true;
            for (int q = 0; q < 3; ++q) { if (c[q] == nn) ++nn; else if (c[q] > nn) ok = false; }
            if (!ok || nn > np) continue;
            auto s = c; std::sort(s.begin(), s.end());
            bool dup = false;
            for (auto& p : pick) { auto r = p; std::sort(r.begin(), r.end()); dup |= r == s; }
            if (dup) continue;
            pick.push_back(c); next = nn; placed = true;
        }
        if (!placed) return false;
    }
    return next == np;
}

// Base block (shared by every variant): 6 vertices in one 2^kKmin-ulp cell, 8 triangles:
// 0 = (0,1,2), 1 = (3,4,5), 2..7 random distinct triples of 0..5.
struct Base { uint32_t v[6][3]; std::vector<std::array<int, 3>> tri; };

// Variant block: base vertices 0..5 + random vertices 6..np-1 in the same cell; base triangles
// 0..min(nt,8)-1, then random triangles up to nt that bring in the new vertices.
static bool fillBlock(Blk& B, const Base& base, int np, int nt, std::mt19937& rng) {
    const uint32_t cellMask = ~((1u << kKmin) - 1);
    for (int v = 0; v < 6; ++v) for (int a = 0; a < 3; ++a) B.v[v][a] = base.v[v][a];
    for (int v = 6; v < np; ++v) for (int a = 0; a < 3; ++a) B.v[v][a] = (base.v[0][a] & cellMask) | (rng() & ((1u << kKmin) - 1));
    std::vector<std::array<int, 3>> pick(base.tri.begin(), base.tri.begin() + std::min(nt, 8));
    int next = 0;
    for (auto& p : pick) for (int q : p) next = std::max(next, q + 1);
    if (np > 6 && nt <= 8) return false;
    if (!extend(pick, next, np, nt, rng)) return false;
    for (int t = 0; t < nt; ++t) for (int q = 0; q < 3; ++q) B.idx[t][q] = (uint8_t)pick[t][q];
    return true;
}

static void encodeBlock(const Blk& b, int np, int nt, int k, uint32_t prim0, TriangleBlock& out) {
    memset(&out, 0, sizeof out);
    out.vx = bitsf(b.v[0][0]); out.vy = bitsf(b.v[0][1]); out.vz = bitsf(b.v[0][2]);
    uint32_t bit = 0;
    for (int v = 1; v < np; ++v)
        for (int a = 0; a < 3; ++a) { setBits(out.payload, bit, k, b.v[v][a] & ((1u << k) - 1)); bit += k; }
    for (int t = 1; t < nt; ++t)
        setBits(out.payload, kPayloadTriTop - kTriEntryBits * t, kTriEntryBits,
                (b.idx[t][0] << kTriI0Shift) | (b.idx[t][1] << kTriI1Shift) | (b.idx[t][2] << kTriI2Shift));
    const uint32_t primTop = kPayloadTriTop - kTriEntryBits * (nt - 1);
    for (int t = 1; t < nt; ++t) setBits(out.payload, primTop - t * 4, 4, (prim0 + t) & 15);
    out.triangle0PrimId = prim0;
    out.primIdClass = 4;
    out.header.kxMinus1 = out.header.kyMinus1 = out.header.kzMinus1 = k - 1;
    out.header.primBitsMinus1 = 3;
    out.header.trianglesMinus1 = nt - 1;
    out.header.shift = 0;
    out.header.mode = kLeafModeTriangles;
}

static void fullBox(ChildRecord& r) { r.xlo = r.ylo = r.zlo = 0; r.xhi = r.yhi = r.zhi = 255; r.meta = kChildUsed; }
static void setGrid(InternalNode& n) { n.type = kCompletType; n.ex = n.ey = n.ez = 127; n.cx = n.cy = n.cz = 1.0f; }

static std::vector<uint8_t> makeTree(const Variant& V, int k) {
    const int nComp = 1 + kChild, leafSection = nComp * 128;
    std::vector<uint8_t> bytes((size_t)(nComp + kBlk) * 128, 0);
    InternalNode* n = reinterpret_cast<InternalNode*>(bytes.data());
    // root: 12 internal children (complets 1..12), no leaves
    setGrid(n[0]);
    n[0].slotInParent = kRootSlot;
    n[0].parentBackOffset = 0;
    n[0].childGroupOffset = 1;
    for (int s = 0; s < 12; ++s) fullBox(n[0].childRecords[s]);  // internal: end fields 0
    for (int c = 1; c <= kChild; ++c) {
        InternalNode& m = n[c];
        setGrid(m);
        m.slotInParent = (uint8_t)(c - 1);
        m.parentBackOffset = (uint32_t)(0 - c);
        m.childGroupOffset = kNoChildGroup;
        const int firstBlock = (c - 1) * kPerChild;
        m.leafWindowOffset = (uint32_t)(leafSection + firstBlock * 128 - c * 128);
        m.firstTriangleInLeaf = 0;
        for (int j = 0; j < kPerChild; ++j) {
            ChildRecord& vis = m.childRecords[2 * j];
            fullBox(vis);
            vis.triangleBlocksCovered = 0;  // [0, m) of this block
            vis.endTriangleIdx = V.m;
            ChildRecord& hid = m.childRecords[2 * j + 1];
            hid.xlo = hid.xhi = hid.ylo = hid.yhi = hid.zlo = hid.zhi = 0;  // corner cell [1, 1 + 2^-8)
            hid.meta = kChildUsed;
            hid.triangleBlocksCovered = 1;  // [m, nt): ends at triangle 0 of the next block
            hid.endTriangleIdx = 0;
        }
    }
    for (int b = 0; b < kBlk; ++b)
        encodeBlock(V.blk[b], V.np, V.nt, k, (uint32_t)b * 16, *reinterpret_cast<TriangleBlock*>(bytes.data() + (size_t)(nComp + b) * 128));
    return bytes;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: kspec <cubin> [rays] [reps] [k]\n"); return 1; }
    const int nrays = argc > 2 ? atoi(argv[2]) : 1048576, reps = argc > 3 ? atoi(argv[3]) : 25, k = argc > 4 ? atoi(argv[4]) : 8;

    // base blocks: a random cell of 2^kKmin ulps per axis, kept away from the corner (hidden boxes) and edges
    std::mt19937 rng(777);
    std::vector<Base> base(kBlk);
    const uint32_t lo = fbits(1.05f), hi = fbits(1.95f), cellMask = ~((1u << kKmin) - 1);
    for (auto& B : base) {
        for (int a = 0; a < 3; ++a) {
            const uint32_t cell = (lo + rng() % (hi - lo)) & cellMask;
            for (int v = 0; v < 6; ++v) B.v[v][a] = cell | (rng() & ((1u << kKmin) - 1));
        }
        for (;;) {
            B.tri = {{0, 1, 2}, {3, 4, 5}};
            int next = 6;
            if (extend(B.tri, next, 6, 8, rng)) break;
        }
    }

    std::vector<Variant> vars;
    for (int np : {6, 8, 12, 16}) vars.push_back({"P1", np, 16, 1});
    for (int nt : {2, 4, 8, 16}) vars.push_back({"T1", 6, nt, 1});
    for (int np : {6, 8, 12, 16}) vars.push_back({"P4", np, 16, 4});
    for (int nt : {5, 8, 16}) vars.push_back({"T4", 6, nt, 4});
    for (int m : {1, 2, 4, 8, 15}) vars.push_back({"M", 8, 16, m});
    for (auto& V : vars) {
        if ((V.np - 1) * 3 * k + 2 + (V.nt - 1) * 18 > 864) { fprintf(stderr, "np %d nt %d does not fit at k %d\n", V.np, V.nt, k); return 1; }
        V.blk.resize(kBlk);
        for (int b = 0; b < kBlk; ++b)
            while (!fillBlock(V.blk[b], base[b], V.np, V.nt, rng)) {}
        for (int b = 0; b < kBlk; ++b)
            for (int t = 0; t < V.m; ++t)
                for (int q = 0; q < 3; ++q) for (int a = 0; a < 3; ++a) V.vis.push_back(bitsf(V.blk[b].v[V.blk[b].idx[t][q]][a]));
    }

    // rays: odd = aimed at the centroid of a random block's triangle 0, even = random through [1.05, 1.95]^2
    const float dx = 0.013f, dy = 0.021f, dz = 1.0f, dl = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz);
    std::vector<float> rays((size_t)nrays * 8);
    for (int i = 0; i < nrays; ++i) {
        double p[3];
        if (i & 1) {
            const Base& B = base[rng() % kBlk];
            const auto& T = B.tri[rng() % 4];  // one of base triangles 0..3 (tested when m = 4)
            for (int a = 0; a < 3; ++a) p[a] = ((double)bitsf(B.v[T[0]][a]) + bitsf(B.v[T[1]][a]) + bitsf(B.v[T[2]][a])) / 3.0;
        } else
            for (int a = 0; a < 3; ++a) p[a] = 1.05 + 0.9 * (rng() >> 8) / 16777216.0;
        float* r = &rays[(size_t)i * 8];
        r[4] = dx * dl; r[5] = dy * dl; r[6] = dz * dl;
        for (int a = 0; a < 3; ++a) r[a] = (float)(p[a] - 2.0 * r[4 + a]);
        r[3] = 0.0f; r[7] = 10.0f;
    }

    CK(cudaFree(0));
    std::ifstream cf(argv[1], std::ios::binary);
    std::vector<char> cubin((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    if (cubin.empty()) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    CUmodule mod; CUfunction fn;
    CU(cuModuleLoadData(&mod, cubin.data()));
    CU(cuModuleGetFunction(&fn, mod, "ttu_bvh_trace"));
    std::vector<CUdeviceptr> dTree(vars.size());
    for (size_t i = 0; i < vars.size(); ++i) {
        auto t = makeTree(vars[i], k);
        CK(cudaMalloc((void**)&dTree[i], t.size()));
        CK(cudaMemcpy((void*)dTree[i], t.data(), t.size(), cudaMemcpyHostToDevice));
    }
    float *dRays, *dDist, *dU, *dV; uint32_t* dHit;
    CK(cudaMalloc((void**)&dRays, rays.size() * 4));
    CK(cudaMemcpy(dRays, rays.data(), rays.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc((void**)&dHit, nrays * 4)); CK(cudaMalloc((void**)&dDist, nrays * 4));
    CK(cudaMalloc((void**)&dU, nrays * 4)); CK(cudaMalloc((void**)&dV, nrays * 4));
    auto launch = [&](CUdeviceptr root) {
        unsigned long long r = (unsigned long long)root | (0x10000000ull << 32);
        unsigned long long a1 = (unsigned long long)dRays, a2 = (unsigned long long)dHit, a3 = (unsigned long long)dDist,
                           a4 = (unsigned long long)dU, a5 = (unsigned long long)dV;
        int cnt = nrays;
        void* params[] = {&r, &a1, &a2, &a3, &a4, &a5, &cnt};
        CU(cuLaunchKernel(fn, (nrays + 31) / 32, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr));
    };

    // correctness
    printf("CONFIG rays %d reps %d k %d complets %d blocks %d bytes %d (2-level: root -> 12 complets -> 6 visible + 6 hidden leaves)\n",
           nrays, reps, k, 1 + kChild, kBlk, (1 + kChild + kBlk) * 128);
    std::vector<std::vector<uint32_t>> hits(vars.size(), std::vector<uint32_t>(nrays));
    std::vector<std::vector<float>> ts(vars.size(), std::vector<float>(nrays));
    std::vector<int> differ(vars.size(), 0), cpuDiff(vars.size(), 0), nhit(vars.size(), 0);
    const int nCpu = std::min(nrays, 4096);
    for (size_t i = 0; i < vars.size(); ++i) {
        launch(dTree[i]); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hits[i].data(), dHit, nrays * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ts[i].data(), dDist, nrays * 4, cudaMemcpyDeviceToHost));
        size_t ref = i; while (ref > 0 && vars[ref - 1].group == vars[i].group) --ref;
        for (int q = 0; q < nrays; ++q) {
            nhit[i] += hits[i][q] != 0xffffffffu;
            if (vars[i].group != "M") differ[i] += hits[i][q] != hits[ref][q] || (hits[i][q] != 0xffffffffu && ts[i][q] != ts[ref][q]);
        }
        const Variant& V = vars[i];
        for (int q = 0; q < nCpu; ++q) {
            const float* r = &rays[(size_t)q * 8];
            double best = 1e30; uint32_t bp = 0xffffffffu;
            for (int b = 0; b < kBlk; ++b)
                for (int t = 0; t < V.m; ++t) {
                    const float* T = &V.vis[(size_t)(b * V.m + t) * 9];
                    double e1[3], e2[3], s[3], pv[3], qv[3];
                    for (int a = 0; a < 3; ++a) { e1[a] = T[3 + a] - T[a]; e2[a] = T[6 + a] - T[a]; s[a] = r[a] - T[a]; }
                    pv[0] = r[5] * e2[2] - r[6] * e2[1]; pv[1] = r[6] * e2[0] - r[4] * e2[2]; pv[2] = r[4] * e2[1] - r[5] * e2[0];
                    const double det = e1[0] * pv[0] + e1[1] * pv[1] + e1[2] * pv[2];
                    if (det == 0) continue;
                    const double u = (s[0] * pv[0] + s[1] * pv[1] + s[2] * pv[2]) / det;
                    if (u < 0 || u > 1) continue;
                    qv[0] = s[1] * e1[2] - s[2] * e1[1]; qv[1] = s[2] * e1[0] - s[0] * e1[2]; qv[2] = s[0] * e1[1] - s[1] * e1[0];
                    const double v = (r[4] * qv[0] + r[5] * qv[1] + r[6] * qv[2]) / det;
                    if (v < 0 || u + v > 1) continue;
                    const double tt = (e2[0] * qv[0] + e2[1] * qv[1] + e2[2] * qv[2]) / det;
                    if (tt >= r[3] && tt <= r[7] && tt < best) { best = tt; bp = (uint32_t)(b * 16 + t); }
                }
            const uint32_t g = hits[i][q] == 0xffffffffu ? hits[i][q] : hits[i][q] & 0x7fffffffu;
            cpuDiff[i] += bp != g;
        }
    }

    // timing: all variants interleaved, order shuffled per rep
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int w = 0; w < 3; ++w) for (auto d : dTree) launch(d);
    CK(cudaDeviceSynchronize());
    std::vector<std::vector<double>> ms(vars.size());
    std::vector<size_t> order(vars.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    const auto start = std::chrono::steady_clock::now();
    for (int rep = 0; rep < reps; ++rep) {
        std::shuffle(order.begin(), order.end(), rng);
        for (size_t i : order) {
            CK(cudaEventRecord(e0)); launch(dTree[i]); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float m; CK(cudaEventElapsedTime(&m, e0, e1)); ms[i].push_back(m);
        }
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        printf("  rep %d/%d  %.1fs elapsed, ETA %.1fs\n", rep + 1, reps, el, el / (rep + 1) * (reps - rep - 1));
        fflush(stdout);
    }
    double base0 = 0;
    for (size_t i = 0; i < vars.size(); ++i) {
        const Variant& V = vars[i];
        if (i == 0 || vars[i - 1].group != V.group) base0 = median(ms[i]);
        const double m = median(ms[i]), mn = *std::min_element(ms[i].begin(), ms[i].end());
        printf("V %s np %2d nt %2d tested %2d  ms %.4f  min %.4f  ns/ray %.3f  vs-group-first %+.2f%%  hits %d  differ %s  cpu-differ %d/%d\n",
               V.group.c_str(), V.np, V.nt, V.m, m, mn, m * 1e6 / nrays, 100.0 * (m / base0 - 1), nhit[i],
               V.group == "M" ? "-" : std::to_string(differ[i]).c_str(), cpuDiff[i], nCpu);
    }
    return 0;
}
