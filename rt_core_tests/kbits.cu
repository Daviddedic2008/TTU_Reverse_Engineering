// k-sweep: does the TTU's triangle-block decode cost depend on the vertex bit width k?
//
//   kbits <ttu_trace.cubin> <np> <nt> <kmin> <kmax> <xyz|x> [rays=1048576] [reps=15] [blocksPerLeaf=6] [launches=1] [levels=1]
// launches > 1: each timed sample is that many back-to-back launches between two events, divided by
// the count (for small ray counts, where one launch is a few microseconds).
//
// One tree per k, all identical except the per-block k: one root complet, 12 leaf children whose
// boxes are the whole scene, each leaf covering blocksPerLeaf full blocks (nt triangles over np
// vertices each). Every ray therefore enters all 12 leaves and tests every triangle, whatever k.
// Vertices differ from their block's anchor only in mantissa bits [0, kmin), so any k >= kmin with
// shift 0 encodes them losslessly: only header k fields and the payload bit packing change.
// Axis mode "x" forces kx = k and keeps ky = kz = kmin.
// Timing: all k trees uploaded first; per rep the k order is shuffled, each trace launch is
// event-timed; median over reps. Hits must match the kmin tree's exactly (differ), and a subset is
// checked against a CPU closest-hit reference (cpu-differ, informational: edge rounding).
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <string>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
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

struct Blk { uint32_t v[16][3]; uint8_t idx[16][3]; };  // vertex bits per axis; triangle corners (pool indices)

// Encodes one block with forced per-axis widths k[3] and shift 0 (prim IDs b*16 + t, w = 4).
static void encode(const Blk& b, int np, int nt, const int k[3], uint32_t prim0, TriangleBlock& out) {
    memset(&out, 0, sizeof out);
    out.vx = bitsf(b.v[0][0]); out.vy = bitsf(b.v[0][1]); out.vz = bitsf(b.v[0][2]);
    uint32_t bit = 0;
    for (int v = 1; v < np; ++v)
        for (int a = 0; a < 3; ++a) {
            const uint32_t mask = k[a] >= 32 ? ~0u : (1u << k[a]) - 1;
            setBits(out.payload, bit, k[a], b.v[v][a] & mask);
            bit += k[a];
        }
    const uint32_t w = 4;
    for (int t = 1; t < nt; ++t)
        setBits(out.payload, kPayloadTriTop - kTriEntryBits * t, kTriEntryBits,
                (b.idx[t][0] << kTriI0Shift) | (b.idx[t][1] << kTriI1Shift) | (b.idx[t][2] << kTriI2Shift));
    const uint32_t primTop = kPayloadTriTop - kTriEntryBits * (nt - 1);
    for (int t = 1; t < nt; ++t) setBits(out.payload, primTop - t * w, w, (prim0 + t) & 15);
    out.triangle0PrimId = prim0;
    out.primIdClass = 4;  // 12-bit IDs
    out.header.kxMinus1 = k[0] - 1; out.header.kyMinus1 = k[1] - 1; out.header.kzMinus1 = k[2] - 1;
    out.header.primBitsMinus1 = w - 1;
    out.header.trianglesMinus1 = nt - 1;
    out.header.shift = 0;
    out.header.mode = kLeafModeTriangles;
}

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char** argv) {
    if (argc < 7) { fprintf(stderr, "usage: kbits <cubin> <np> <nt> <kmin> <kmax> <xyz|x> [rays] [reps] [blocksPerLeaf]\n"); return 1; }
    const int np = atoi(argv[2]), nt = atoi(argv[3]), kmin = atoi(argv[4]), kmax = atoi(argv[5]);
    const bool xOnly = std::string(argv[6]) == "x";
    const int nrays = argc > 7 ? atoi(argv[7]) : 1048576, reps = argc > 8 ? atoi(argv[8]) : 15, bpl = argc > 9 ? atoi(argv[9]) : 6, nl = argc > 10 ? atoi(argv[10]) : 1, levels = argc > 11 ? atoi(argv[11]) : 1;
    const int nLeaf = 12, nBlk = nLeaf * bpl;
    if (np < 3 || np > 16 || nt < 1 || nt > 16 || bpl < 1 || bpl > 7) { fprintf(stderr, "bad np/nt/bpl\n"); return 1; }
    if (np > 3 * nt) { fprintf(stderr, "np > 3 nt: some vertex would be unused\n"); return 1; }
    for (int k = kmin; k <= kmax; ++k) {
        const int kk[3] = {k, xOnly ? kmin : k, xOnly ? kmin : k};
        if ((np - 1) * (kk[0] + kk[1] + kk[2]) + 2 + (nt - 1) * (14 + 4) > 864 || k > 32) { fprintf(stderr, "k=%d does not fit\n", k); return 1; }
    }

    // ---- geometry: per block a random cell of 2^kmin ulps per axis in [1,2)^3
    std::mt19937 rng(12345);
    const uint32_t one = fbits(1.0f), cellMask = ~((1u << kmin) - 1);
    std::vector<Blk> blks(nBlk);
    std::vector<float> tri;  // 9 floats per triangle, prim ID = b*16 + t at index b*nt + t
    for (int b = 0; b < nBlk; ++b) {
        Blk& B = blks[b];
        for (;;) {
            uint32_t cell[3];
            for (int a = 0; a < 3; ++a) cell[a] = (one + (rng() % ((1u << 23) - (1u << kmin)))) & cellMask;
            for (int v = 0; v < np; ++v)
                for (int a = 0; a < 3; ++a) B.v[v][a] = cell[a] | (rng() & ((1u << kmin) - 1));
            // triangles: 0 = (0,1,2); the rest distinct triples, every vertex used
            std::vector<std::array<int, 3>> pick = {{0, 1, 2}};
            int nextNew = 3;
            bool ok = true;
            for (int t = 1; t < nt && ok; ++t) {
                for (int tries = 0;; ++tries) {
                    if (tries > 1000) { ok = false; break; }
                    std::array<int, 3> c;
                    const int remaining = np - nextNew, slots = nt - t;
                    c[0] = remaining > 0 && remaining >= slots ? nextNew : (int)(rng() % std::min(np, nextNew + (remaining > 0)));
                    c[1] = (int)(rng() % std::min(np, nextNew + (remaining > 0)));
                    c[2] = (int)(rng() % std::min(np, nextNew + (remaining > 0)));
                    if (c[0] == c[1] || c[1] == c[2] || c[0] == c[2]) continue;
                    // pool order: a new vertex index must equal nextNew when first used
                    int nn = nextNew; bool valid = true;
                    for (int q = 0; q < 3; ++q) { if (c[q] == nn) ++nn; else if (c[q] > nn) valid = false; }
                    if (!valid) continue;
                    std::array<int, 3> s = c; std::sort(s.begin(), s.end());
                    bool dup = false;
                    for (auto& p : pick) { auto r = p; std::sort(r.begin(), r.end()); if (r == s) dup = true; }
                    if (dup) continue;
                    pick.push_back(c); nextNew = nn; break;
                }
            }
            if (!ok || nextNew != np) continue;
            for (int t = 0; t < nt; ++t) for (int q = 0; q < 3; ++q) B.idx[t][q] = (uint8_t)pick[t][q];
            break;
        }
        for (int t = 0; t < nt; ++t)
            for (int q = 0; q < 3; ++q) for (int a = 0; a < 3; ++a) tri.push_back(bitsf(B.v[B.idx[t][q]][a]));
    }

    // ---- trees: root complet + nBlk blocks, one per k
    // levels = 1: the root holds the 12 leaves. levels > 1: complets in breadth-first order, each
    // internal complet with 12 internal children (boxes = whole scene), the last level's complets
    // each holding the 12 leaves; every leaf complet points at the SAME nBlk blocks (only blocks are
    // shared; each complet keeps its unique parent / slot), so a ray tests nLeafComplets x nBlk blocks.
    int nComp = 0, firstLeafComp = 0;
    for (int l = 0, w = 1; l < levels; ++l, w *= 12) { if (l == levels - 1) firstLeafComp = nComp; nComp += w; }
    const int nLeafComp = nComp - firstLeafComp;
    auto makeTree = [&](int k) {
        std::vector<uint8_t> bytes((size_t)(nComp + nBlk) * 128, 0);
        InternalNode* nodes = reinterpret_cast<InternalNode*>(bytes.data());
        const int leafSection = nComp * 128;
        for (int c = 0; c < nComp; ++c) {
            InternalNode& n = nodes[c];
            n.type = kCompletType;
            n.ex = n.ey = n.ez = 127;  // grid [1, 2) per axis: step 2^-8
            n.cx = n.cy = n.cz = 1.0f;
            const int parent = c == 0 ? -1 : (c - 1) / 12;  // breadth-first, 12 children each
            n.slotInParent = c == 0 ? kRootSlot : (uint8_t)((c - 1) % 12);
            n.parentBackOffset = (uint32_t)(parent < 0 ? 0 : parent - c);
            const bool leafComp = c >= firstLeafComp;
            n.childGroupOffset = leafComp ? kNoChildGroup : (uint32_t)(12 * c + 1 - c);
            if (leafComp) { n.leafWindowOffset = (uint32_t)(leafSection - c * 128); n.firstTriangleInLeaf = 0; }
            for (int s = 0; s < 12; ++s) {
                ChildRecord& r = n.childRecords[s];
                r.xlo = r.ylo = r.zlo = 0; r.xhi = r.yhi = r.zhi = 255;
                r.meta = kChildUsed;
                if (leafComp) { r.endTriangleIdx = 0; r.triangleBlocksCovered = bpl; }
            }
        }
        const int kk[3] = {k, xOnly ? kmin : k, xOnly ? kmin : k};
        for (int b = 0; b < nBlk; ++b) encode(blks[b], np, nt, kk, (uint32_t)b * 16, *reinterpret_cast<TriangleBlock*>(bytes.data() + leafSection + 128 * b));
        return bytes;
    };

    // ---- rays: half aimed at a random triangle's centroid, half random through the box
    const float dx = 0.013f, dy = 0.021f, dz = 1.0f, dl = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz);
    std::vector<float> rays((size_t)nrays * 8);
    for (int i = 0; i < nrays; ++i) {
        double p[3];
        if (i & 1) {
            const int t = rng() % (nBlk * nt);
            for (int a = 0; a < 3; ++a) p[a] = ((double)tri[t * 9 + a] + tri[t * 9 + 3 + a] + tri[t * 9 + 6 + a]) / 3.0;
        } else
            for (int a = 0; a < 3; ++a) p[a] = 1.0 + (rng() >> 8) / 16777216.0;
        float* r = &rays[(size_t)i * 8];
        r[4] = dx * dl; r[5] = dy * dl; r[6] = dz * dl;
        r[0] = (float)(p[0] - 2.0 * r[4]); r[1] = (float)(p[1] - 2.0 * r[5]); r[2] = (float)(p[2] - 2.0 * r[6]);
        r[3] = 0.0f; r[7] = 10.0f;
    }

    // ---- device
    CK(cudaFree(0));
    std::ifstream cf(argv[1], std::ios::binary);
    std::vector<char> cubin((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    if (cubin.empty()) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    CUmodule mod; CUfunction fn;
    CU(cuModuleLoadData(&mod, cubin.data()));
    CU(cuModuleGetFunction(&fn, mod, "ttu_bvh_trace"));

    std::vector<int> ks;
    for (int k = kmin; k <= kmax; ++k) ks.push_back(k);
    std::vector<CUdeviceptr> dTree(ks.size());
    for (size_t i = 0; i < ks.size(); ++i) {
        auto t = makeTree(ks[i]);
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

    // ---- correctness: every k vs kmin, and kmin vs CPU on a subset
    std::vector<uint32_t> refHit(nrays), h(nrays);
    std::vector<float> refT(nrays), t(nrays);
    launch(dTree[0]); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(refHit.data(), dHit, nrays * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(refT.data(), dDist, nrays * 4, cudaMemcpyDeviceToHost));
    int hits = 0;
    for (int i = 0; i < nrays; ++i) hits += refHit[i] != 0xffffffffu;
    int cpuDiff = 0; const int nCpu = std::min(nrays, 4096);
    for (int i = 0; i < nCpu; ++i) {
        const float* r = &rays[(size_t)i * 8];
        double best = 1e30; uint32_t bp = 0xffffffffu;
        for (int b = 0; b < nBlk; ++b)
            for (int q = 0; q < nt; ++q) {
                const float* T = &tri[(size_t)(b * nt + q) * 9];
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
                if (tt >= r[3] && tt <= r[7] && tt < best) { best = tt; bp = (uint32_t)(b * 16 + q); }
            }
        const uint32_t g = refHit[i] == 0xffffffffu ? refHit[i] : refHit[i] & 0x7fffffffu;  // bit 31: facing flag
        cpuDiff += bp != g;
    }
    printf("CONFIG launches/sample %d np %d nt %d k %d..%d axes %s rays %d reps %d levels %d complets %d leaves/complet %d blocks %d block-visits/ray %d tris/ray %d bytes %d\n",
           nl, np, nt, kmin, kmax, xOnly ? "x" : "xyz", nrays, reps, levels, nComp, nLeaf, nBlk, nLeafComp * nBlk, nLeafComp * nBlk * nt, (nComp + nBlk) * 128);
    printf("HITS %d of %d (kmin tree), cpu-differ %d of %d\n", hits, nrays, cpuDiff, nCpu);
    std::vector<int> differ(ks.size(), 0);
    for (size_t i = 0; i < ks.size(); ++i) {
        launch(dTree[i]); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h.data(), dHit, nrays * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(t.data(), dDist, nrays * 4, cudaMemcpyDeviceToHost));
        for (int q = 0; q < nrays; ++q) differ[i] += h[q] != refHit[q] || (h[q] != 0xffffffffu && t[q] != refT[q]);
    }

    // ---- timing
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int w = 0; w < 3; ++w) for (auto d : dTree) launch(d);  // warm clocks
    CK(cudaDeviceSynchronize());
    std::vector<std::vector<double>> ms(ks.size());
    std::vector<size_t> order(ks.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    const auto start = std::chrono::steady_clock::now();
    for (int rep = 0; rep < reps; ++rep) {
        std::shuffle(order.begin(), order.end(), rng);
        for (size_t i : order) {
            CK(cudaEventRecord(e0)); for (int l = 0; l < nl; ++l) launch(dTree[i]); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float m; CK(cudaEventElapsedTime(&m, e0, e1)); ms[i].push_back(m / nl);
        }
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        printf("  rep %d/%d  %.1fs elapsed, ETA %.1fs\n", rep + 1, reps, el, el / (rep + 1) * (reps - rep - 1));
        fflush(stdout);
    }
    const double base = median(ms[0]);
    for (size_t i = 0; i < ks.size(); ++i) {
        const double m = median(ms[i]);
        const double lo = *std::min_element(ms[i].begin(), ms[i].end());
        printf("K %2d  bits/block %4d  ms %.5f  min %.5f  ns/ray %.3f  ps/tri %.3f  vs-kmin %+.2f%%  differ %d\n", ks[i],
               (np - 1) * (xOnly ? ks[i] + 2 * kmin : 3 * ks[i]) + 2 + (nt - 1) * 18, m, lo, m * 1e6 / nrays,
               m * 1e9 / ((double)nrays * nLeafComp * nBlk * nt), 100.0 * (m / base - 1), differ[i]);
    }
    return 0;
}
