// kcold: does triangle-block packing cost more when the blocks come from DRAM instead of cache?
//
//   kcold <ttu_trace.cubin> <np> <nt> <bpl> [depth=5] [rays=1048576] [reps=25] [kmin=6]
//
// One tree: every complet splits its cell into 2x2x2 octants (8 of its 12 slots used) down to
// `depth`; each of the 8^depth leaf complets holds 12 leaves whose boxes are its whole cell, each
// leaf covering bpl full blocks of nt triangles over np vertices, and every leaf complet has its
// OWN blocks (8^5 x 12 x bpl x 128 B = 50-300 MB, several times the 24 MB L2).
// Each ray is a segment clipped to one target leaf complet's cell, so it walks one root-to-leaf
// path (depth + 1 complets) and tests all 12 x bpl x nt triangles of that complet. Footprints: the
// targets are drawn from F leaf complets (F = 1, 64, 1024, all), so the SAME tree is traced with a
// block working set from L1 size to DRAM size; only the ray buffer changes. Per rep the footprint
// order is shuffled; median of event-timed launches. Hits are checked against a CPU closest-hit
// reference on a subset (cpu-differ: informational, edge rounding).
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

struct Tpl { uint32_t lo[16][3]; uint8_t idx[16][3]; };  // block template: vertex low bits, triangle corners

// Block b = template + base: vertex v = base | lo[v] (base aligned to 2^kmin ulps).
static void vertexOf(const Tpl& T, const uint32_t base[3], int v, float out[3]) {
    for (int a = 0; a < 3; ++a) out[a] = bitsf(base[a] | T.lo[v][a]);
}

// Encodes one block with widths k = kmin, shift 0, prim IDs b*16 + t (w = 4).
static void encode(const Tpl& T, const uint32_t base[3], int np, int nt, int k, uint32_t prim0, uint32_t cls, TriangleBlock& out) {
    memset(&out, 0, sizeof out);
    out.vx = bitsf(base[0] | T.lo[0][0]); out.vy = bitsf(base[1] | T.lo[0][1]); out.vz = bitsf(base[2] | T.lo[0][2]);
    uint32_t bit = 0;
    for (int v = 1; v < np; ++v)
        for (int a = 0; a < 3; ++a) { setBits(out.payload, bit, k, T.lo[v][a]); bit += k; }
    const uint32_t w = 4;
    for (int t = 1; t < nt; ++t)
        setBits(out.payload, kPayloadTriTop - kTriEntryBits * t, kTriEntryBits,
                (T.idx[t][0] << kTriI0Shift) | (T.idx[t][1] << kTriI1Shift) | (T.idx[t][2] << kTriI2Shift));
    const uint32_t primTop = kPayloadTriTop - kTriEntryBits * (nt - 1);
    for (int t = 1; t < nt; ++t) setBits(out.payload, primTop - t * w, w, (prim0 + t) & 15);
    out.triangle0PrimId = prim0 & ((1u << primIdBits(cls)) - 1);
    out.primIdClass = cls;
    out.header.kxMinus1 = out.header.kyMinus1 = out.header.kzMinus1 = k - 1;
    out.header.primBitsMinus1 = w - 1;
    out.header.trianglesMinus1 = nt - 1;
    out.header.shift = 0;
    out.header.mode = kLeafModeTriangles;
}

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: kcold <cubin> <np> <nt> <bpl> [depth=5] [rays] [reps] [kmin]\n"); return 1; }
    const int np = atoi(argv[2]), nt = atoi(argv[3]), bpl = atoi(argv[4]);
    const int depth = argc > 5 ? atoi(argv[5]) : 5, nrays = argc > 6 ? atoi(argv[6]) : 1048576;
    const int reps = argc > 7 ? atoi(argv[7]) : 25, kmin = argc > 8 ? atoi(argv[8]) : 6;
    if (np < 3 || np > 16 || nt < 1 || nt > 16 || bpl < 1 || bpl > 7 || depth < 1 || depth > 6) { fprintf(stderr, "bad np/nt/bpl/depth\n"); return 1; }
    if (np > 3 * nt) { fprintf(stderr, "np > 3 nt: some vertex would be unused\n"); return 1; }
    if ((np - 1) * 3 * kmin + 2 + (nt - 1) * (14 + 4) > 864) { fprintf(stderr, "kmin=%d does not fit\n", kmin); return 1; }
    if (23 - depth <= kmin + 1) { fprintf(stderr, "cells too small for kmin\n"); return 1; }

    // ---- templates (topology + vertex low bits), as kbits: triangle 0 = (0,1,2), distinct triples, all vertices used
    std::mt19937 rng(12345);
    const int nTpl = 512;
    const int maxNew = nt > 1 ? (np - 3 + nt - 2) / (nt - 1) : 0;  // most new vertices one triangle may add
    int attempts = 0;
    std::vector<Tpl> tpl(nTpl);
    for (auto& T : tpl) {
        for (;;) {
            if (++attempts > 1000000) { fprintf(stderr, "template generation failed for np %d nt %d\n", np, nt); return 1; }
            for (int v = 0; v < np; ++v) for (int a = 0; a < 3; ++a) T.lo[v][a] = rng() & ((1u << kmin) - 1);
            std::vector<std::array<int, 3>> pick = {{0, 1, 2}};
            int nextNew = 3; bool ok = true;
            for (int t = 1; t < nt && ok; ++t) {
                for (int tries = 0;; ++tries) {
                    if (tries > 1000) { ok = false; break; }
                    std::array<int, 3> c;
                    const int remaining = np - nextNew, slots = nt - t, lim = std::min(np, nextNew + maxNew);
                    c[0] = remaining > maxNew * (slots - 1) ? nextNew : (int)(rng() % lim);
                    c[1] = (int)(rng() % lim); c[2] = (int)(rng() % lim);
                    if (c[0] == c[1] || c[1] == c[2] || c[0] == c[2]) continue;
                    int nn = nextNew; bool valid = true;
                    for (int q = 0; q < 3; ++q) { if (c[q] == nn) ++nn; else if (c[q] > nn) valid = false; }
                    if (!valid || np - nn > maxNew * (slots - 1)) continue;  // the rest must still fit the remaining triangles
                    std::array<int, 3> s = c; std::sort(s.begin(), s.end());
                    bool dup = false;
                    for (auto& p : pick) { auto r = p; std::sort(r.begin(), r.end()); if (r == s) dup = true; }
                    if (dup) continue;
                    pick.push_back(c); nextNew = nn; break;
                }
            }
            if (!ok || nextNew != np) continue;
            for (int t = 0; t < nt; ++t) for (int q = 0; q < 3; ++q) T.idx[t][q] = (uint8_t)pick[t][q];
            break;
        }
    }

    // ---- complets, breadth-first: complet c's 8 children are 8c+1 .. 8c+8 (octant o: bit a = upper half on axis a)
    int nComp = 0, firstLeaf = 0;
    for (int l = 0, w = 1; l <= depth; ++l, w *= 8) { if (l == depth) firstLeaf = nComp; nComp += w; }
    const int nLeafComp = nComp - firstLeaf, blkPerComp = 12 * bpl;
    const size_t nBlk = (size_t)nLeafComp * blkPerComp;
    std::vector<std::array<float, 3>> org(nComp);
    std::vector<int> lvl(nComp);
    org[0] = {1.0f, 1.0f, 1.0f}; lvl[0] = 0;
    for (int c = 0; c < firstLeaf; ++c)
        for (int o = 0; o < 8; ++o) {
            const int ch = 8 * c + 1 + o;
            lvl[ch] = lvl[c] + 1;
            const float half = ldexpf(1.0f, -lvl[ch]);
            for (int a = 0; a < 3; ++a) org[ch][a] = org[c][a] + (((o >> a) & 1) ? half : 0.0f);
        }
    const float cell = ldexpf(1.0f, -depth);
    const uint32_t cls = primIdClassFor((uint32_t)(nBlk * 16));

    std::vector<uint8_t> bytes(((size_t)nComp + nBlk) * 128, 0);
    std::vector<uint16_t> blkTpl(nBlk);
    std::vector<std::array<uint32_t, 3>> blkBase(nBlk);
    const size_t leafSection = (size_t)nComp * 128;
    for (int c = 0; c < nComp; ++c) {
        InternalNode& n = *reinterpret_cast<InternalNode*>(bytes.data() + (size_t)c * 128);
        n.type = kCompletType;
        n.ex = n.ey = n.ez = (uint8_t)(127 - lvl[c]);
        n.cx = org[c][0]; n.cy = org[c][1]; n.cz = org[c][2];
        n.slotInParent = c == 0 ? kRootSlot : (uint8_t)((c - 1) % 8);
        n.parentBackOffset = (uint32_t)(c == 0 ? 0 : (c - 1) / 8 - c);
        const bool leafComp = c >= firstLeaf;
        n.childGroupOffset = leafComp ? (uint32_t)kNoChildGroup : (uint32_t)(8 * c + 1 - c);
        if (leafComp) {
            const size_t bs = (size_t)(c - firstLeaf) * blkPerComp;
            n.leafWindowOffset = (uint32_t)(int64_t)(leafSection + bs * 128 - (size_t)c * 128);
            n.firstTriangleInLeaf = 0;
        }
        for (int s = 0; s < 12; ++s) {
            ChildRecord& r = n.childRecords[s];
            if (leafComp) {
                r.xlo = r.ylo = r.zlo = 0; r.xhi = r.yhi = r.zhi = 255; r.meta = kChildUsed;
                r.endTriangleIdx = 0; r.triangleBlocksCovered = bpl;
            } else if (s < 8) {
                const uint8_t lx = (s & 1) ? 128 : 0, ly = (s & 2) ? 128 : 0, lz = (s & 4) ? 128 : 0;
                r.xlo = lx; r.xhi = lx + 127; r.ylo = ly; r.yhi = ly + 127; r.zlo = lz; r.zhi = lz + 127;
                r.meta = kChildUsed;
            } else {
                r.zlo = kEmptySlotZlo;  // empty: all 0 except zlo
            }
        }
    }
    // blocks: a random 2^kmin-ulp sub-cell of the leaf complet's cell per block
    const uint32_t span = 1u << (23 - depth), align = ~((1u << kmin) - 1);
    for (int j = 0; j < nLeafComp; ++j) {
        const auto& O = org[firstLeaf + j];
        for (int q = 0; q < blkPerComp; ++q) {
            const size_t b = (size_t)j * blkPerComp + q;
            blkTpl[b] = (uint16_t)(rng() % nTpl);
            for (int a = 0; a < 3; ++a) blkBase[b][a] = (fbits(O[a]) + (rng() % (span - (1u << kmin)))) & align;
            encode(tpl[blkTpl[b]], blkBase[b].data(), np, nt, kmin, (uint32_t)(b * 16), cls,
                   *reinterpret_cast<TriangleBlock*>(bytes.data() + leafSection + b * 128));
        }
    }

    // ---- rays per footprint: target = random one of F leaf complets; segment clipped (slightly inside) to its cell
    std::vector<int> perm(nLeafComp);
    for (int j = 0; j < nLeafComp; ++j) perm[j] = j;
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int> foot;
    for (int F : {1, 64, 1024}) if (F < nLeafComp) foot.push_back(F);
    foot.push_back(nLeafComp);
    const float dx = 0.013f, dy = 0.021f, dz = 1.0f, dl = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz);
    const float dir[3] = {dx * dl, dy * dl, dz * dl};
    std::vector<std::vector<float>> rays(foot.size(), std::vector<float>((size_t)nrays * 8));
    std::vector<std::vector<int>> target(foot.size(), std::vector<int>(nrays));
    for (size_t f = 0; f < foot.size(); ++f)
        for (int i = 0; i < nrays; ++i) {
            const int j = perm[rng() % foot[f]];
            target[f][i] = j;
            const auto& O = org[firstLeaf + j];
            double p[3];
            if (i & 1) {  // a random triangle's centroid
                const size_t b = (size_t)j * blkPerComp + rng() % blkPerComp;
                const int t = rng() % nt;
                for (int a = 0; a < 3; ++a) p[a] = 0;
                for (int q = 0; q < 3; ++q) { float v[3]; vertexOf(tpl[blkTpl[b]], blkBase[b].data(), tpl[blkTpl[b]].idx[t][q], v); for (int a = 0; a < 3; ++a) p[a] += v[a] / 3.0; }
            } else
                for (int a = 0; a < 3; ++a) p[a] = O[a] + cell * (0.001 + 0.998 * ((rng() >> 8) / 16777216.0));
            double t0 = -1e30, t1 = 1e30;
            for (int a = 0; a < 3; ++a) {
                const double u = (O[a] - p[a]) / dir[a], v = (O[a] + cell - p[a]) / dir[a];
                t0 = std::max(t0, std::min(u, v)); t1 = std::min(t1, std::max(u, v));
            }
            const double m = 1e-4 * (t1 - t0);
            t0 += m; t1 -= m;
            float* r = &rays[f][(size_t)i * 8];
            for (int a = 0; a < 3; ++a) { r[4 + a] = dir[a]; r[a] = (float)(p[a] + t0 * dir[a]); }
            r[3] = 0.0f; r[7] = (float)(t1 - t0);
        }

    // ---- device
    CK(cudaFree(0));
    std::ifstream cf(argv[1], std::ios::binary);
    std::vector<char> cubin((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    if (cubin.empty()) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    CUmodule mod; CUfunction fn;
    CU(cuModuleLoadData(&mod, cubin.data()));
    CU(cuModuleGetFunction(&fn, mod, "ttu_bvh_trace"));
    CUdeviceptr dTree;
    CK(cudaMalloc((void**)&dTree, bytes.size()));
    CK(cudaMemcpy((void*)dTree, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    std::vector<float*> dRays(foot.size());
    for (size_t f = 0; f < foot.size(); ++f) {
        CK(cudaMalloc((void**)&dRays[f], rays[f].size() * 4));
        CK(cudaMemcpy(dRays[f], rays[f].data(), rays[f].size() * 4, cudaMemcpyHostToDevice));
    }
    float *dDist, *dU, *dV; uint32_t* dHit;
    CK(cudaMalloc((void**)&dHit, nrays * 4)); CK(cudaMalloc((void**)&dDist, nrays * 4));
    CK(cudaMalloc((void**)&dU, nrays * 4)); CK(cudaMalloc((void**)&dV, nrays * 4));
    auto launch = [&](float* rb) {
        unsigned long long r = (unsigned long long)dTree | (0x10000000ull << 32);
        unsigned long long a1 = (unsigned long long)rb, a2 = (unsigned long long)dHit, a3 = (unsigned long long)dDist,
                           a4 = (unsigned long long)dU, a5 = (unsigned long long)dV;
        int cnt = nrays;
        void* params[] = {&r, &a1, &a2, &a3, &a4, &a5, &cnt};
        CU(cuLaunchKernel(fn, (nrays + 31) / 32, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr));
    };

    printf("CONFIG np %d nt %d bpl %d tris/leaf %d depth %d complets %d leaf-complets %d blocks/ray %d tris/ray %d tree %.1f MB rays %d reps %d\n",
           np, nt, bpl, nt * bpl, depth, nComp, nLeafComp, blkPerComp, blkPerComp * nt, bytes.size() / 1e6, nrays, reps);

    // ---- correctness per footprint: hits, and CPU closest hit (target complet's triangles) on a subset
    std::vector<uint32_t> h(nrays);
    for (size_t f = 0; f < foot.size(); ++f) {
        launch(dRays[f]); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h.data(), dHit, nrays * 4, cudaMemcpyDeviceToHost));
        int hits = 0;
        for (int i = 0; i < nrays; ++i) hits += h[i] != 0xffffffffu;
        int cpuDiff = 0; const int nCpu = std::min(nrays, 2048);
        for (int i = 0; i < nCpu; ++i) {
            const float* r = &rays[f][(size_t)i * 8];
            const int j = target[f][i];
            double best = 1e30; uint32_t bp = 0xffffffffu;
            for (int q = 0; q < blkPerComp; ++q) {
                const size_t b = (size_t)j * blkPerComp + q;
                const Tpl& T = tpl[blkTpl[b]];
                for (int t = 0; t < nt; ++t) {
                    float V[3][3];
                    for (int c = 0; c < 3; ++c) vertexOf(T, blkBase[b].data(), T.idx[t][c], V[c]);
                    double e1[3], e2[3], s[3], pv[3], qv[3];
                    for (int a = 0; a < 3; ++a) { e1[a] = V[1][a] - V[0][a]; e2[a] = V[2][a] - V[0][a]; s[a] = r[a] - V[0][a]; }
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
            }
            const uint32_t g = h[i] == 0xffffffffu ? h[i] : h[i] & 0x0fffffffu;  // flag bits above the 28-bit ID
            cpuDiff += bp != g;
        }
        printf("CHECK footprint %d hits %d of %d cpu-differ %d of %d\n", foot[f], hits, nrays, cpuDiff, nCpu);
    }

    // ---- timing
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int w = 0; w < 3; ++w) for (auto d : dRays) launch(d);
    CK(cudaDeviceSynchronize());
    std::vector<std::vector<double>> ms(foot.size());
    std::vector<size_t> order(foot.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    const auto start = std::chrono::steady_clock::now();
    for (int rep = 0; rep < reps; ++rep) {
        std::shuffle(order.begin(), order.end(), rng);
        for (size_t i : order) {
            CK(cudaEventRecord(e0)); launch(dRays[i]); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float m; CK(cudaEventElapsedTime(&m, e0, e1)); ms[i].push_back(m);
        }
        if ((rep + 1) % 5 == 0 || rep + 1 == reps) {
            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            printf("  rep %d/%d  %.1fs elapsed, ETA %.1fs\n", rep + 1, reps, el, el / (rep + 1) * (reps - rep - 1));
            fflush(stdout);
        }
    }
    for (size_t i = 0; i < foot.size(); ++i) {
        const double m = median(ms[i]);
        printf("FOOT %6d  blockMB %8.2f  ms %.4f  min %.4f  ns/ray %.3f  ps/tri %.3f  ns/block %.4f\n", foot[i],
               (double)foot[i] * blkPerComp * 128 / 1e6, m, *std::min_element(ms[i].begin(), ms[i].end()), m * 1e6 / nrays,
               m * 1e9 / ((double)nrays * blkPerComp * nt), m * 1e6 / ((double)nrays * blkPerComp));
    }
    return 0;
}
