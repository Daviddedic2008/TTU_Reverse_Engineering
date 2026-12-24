// Tree memory-layout test: the H-PLOC tree rewritten on the CPU in a different unit order, traced on
// the RT core against the original. Only the order of the 128-byte units (complets, leaf blocks)
// changes; offsets are rewritten, every other byte is copied.
//   orig       as the collapse kernel allocates (one atomic counter, parallel arrival order)
//   dfs        depth-first over child groups: complet's leaf blocks, then its child group, then
//              each child's subtree in slot order
//   dfs-split  same order, complets packed first, all leaf blocks after (in the same DFS order)
//   bfs        breadth-first (level order), leaf blocks with their complet
// Exactness: a parallel walk of both trees compares every complet (all bytes but the 3 offset words)
// and every leaf block byte for byte; on the GPU every ray's hit primitive and distance must match
// the original bit for bit. Rays: primary (coherent) and one secondary per pixel (uniform random
// direction from the primary hit: incoherent). Timing: medians of 9 rotated launches, summed.
//   nvcc -O3 -std=c++17 -arch=sm_89 layout/layout_test.cu hploc_builder.cu -o layout/layout_test.exe -lcuda
//   layout_test <scene.bin> <views.txt> <ttu_start.patched.cubin> [views=30] [side=1024]
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "../hploc_builder.hpp"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
#define CU(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_; cuGetErrorString(r_, &s_); fprintf(stderr, "%s: %s\n", #x, s_); exit(1); } } while (0)

#pragma pack(push, 1)
struct Child { uint8_t q[6]; uint8_t meta; uint8_t blocks : 3, endTri : 4, isLeaf : 1; };
struct Complet {
    uint8_t type, ex[3]; float c[3]; int32_t leafWindowOffset; uint8_t und[3]; uint8_t firstTri : 4, slot : 4;
    int32_t parentBackOffset; int32_t childGroupOffset; Child ch[12];
};
#pragma pack(pop)
static_assert(sizeof(Complet) == 128, "complet");
using Unit = Complet;  // a leaf block is also 128 bytes; only its bytes are copied

struct Info { uint32_t nInt = 0, group = 0, nBlk = 0, blk = 0, parent = ~0u; };

static bool emptySlot(const Child& r) { return r.q[0] > r.q[1] || r.q[2] > r.q[3] || r.q[4] > r.q[5]; }
static bool leafSlot(const Child& r) { return r.endTri != 0 || r.blocks != 0; }

// complet info (internal child group, leaf block run) for every complet reachable from the root
static std::vector<Info> analyse(const std::vector<Unit>& U, std::vector<char>& isComplet) {
    std::vector<Info> I(U.size());
    isComplet.assign(U.size(), 0);
    std::vector<uint32_t> st = {0};
    isComplet[0] = 1;
    while (!st.empty()) {
        const uint32_t c = st.back(); st.pop_back();
        const Complet& n = U[c];
        Info& f = I[c];
        uint32_t pos = 0, tri = n.firstTri;
        for (int s = 0; s < 12; ++s) {
            const Child& r = n.ch[s];
            if (emptySlot(r)) continue;
            if (leafSlot(r)) { pos += r.blocks; tri = r.endTri; } else ++f.nInt;
        }
        f.nBlk = pos + (tri ? 1 : 0);
        if (n.firstTri) { fprintf(stderr, "complet %u: firstTri %u != 0 (shared block) unsupported\n", c, n.firstTri); exit(3); }
        if (f.nBlk) f.blk = (uint32_t)((int64_t)c + n.leafWindowOffset / 128);
        if (f.nInt) {
            f.group = (uint32_t)((int64_t)c + n.childGroupOffset);
            for (uint32_t k = 0; k < f.nInt; ++k) {
                const uint32_t ch = f.group + k;
                if (ch >= U.size() || isComplet[ch]) { fprintf(stderr, "bad child %u of %u\n", ch, c); exit(3); }
                isComplet[ch] = 1; I[ch].parent = c; st.push_back(ch);
            }
        }
    }
    return I;
}

// new unit order; mode 0 dfs, 1 dfs-split, 2 bfs. Returns old index per new position.
static std::vector<uint32_t> order(const std::vector<Unit>& U, const std::vector<Info>& I, int mode) {
    std::vector<uint32_t> out, blocks;
    out.reserve(U.size());
    out.push_back(0);
    auto expand = [&](uint32_t c) {
        const Info& f = I[c];
        for (uint32_t k = 0; k < f.nBlk; ++k) (mode == 1 ? blocks : out).push_back(f.blk + k);
        for (uint32_t k = 0; k < f.nInt; ++k) out.push_back(f.group + k);
    };
    if (mode == 2) {
        std::vector<uint32_t> q = {0};
        for (size_t h = 0; h < q.size(); ++h) {
            expand(q[h]);
            for (uint32_t k = 0; k < I[q[h]].nInt; ++k) q.push_back(I[q[h]].group + k);
        }
    } else {
        std::vector<uint32_t> st = {0};
        while (!st.empty()) {
            const uint32_t c = st.back(); st.pop_back();
            expand(c);
            for (uint32_t k = I[c].nInt; k-- > 0;) st.push_back(I[c].group + k);  // first child expanded next
        }
    }
    out.insert(out.end(), blocks.begin(), blocks.end());
    return out;
}

// rewrite: copy units in the new order, recompute the 3 offsets of every complet
static std::vector<Unit> rewrite(const std::vector<Unit>& U, const std::vector<Info>& I, const std::vector<char>& isC,
                                 const std::vector<uint32_t>& ord, std::vector<uint32_t>& nw) {
    nw.assign(U.size(), ~0u);
    for (uint32_t p = 0; p < ord.size(); ++p) {
        if (nw[ord[p]] != ~0u) { fprintf(stderr, "unit %u placed twice\n", ord[p]); exit(3); }
        nw[ord[p]] = p;
    }
    std::vector<Unit> V(ord.size());
    for (uint32_t p = 0; p < ord.size(); ++p) {
        const uint32_t o = ord[p];
        V[p] = U[o];
        if (!isC[o]) continue;
        const Info& f = I[o];
        Complet& n = V[p];
        n.leafWindowOffset = f.nBlk ? (int32_t)(((int64_t)nw[f.blk] - p) * 128) : 0;
        n.parentBackOffset = f.parent == ~0u ? 0 : (int32_t)((int64_t)nw[f.parent] - p);
        n.childGroupOffset = f.nInt ? (int32_t)((int64_t)nw[f.group] - p) : 1;
    }
    return V;
}

// exactness: walk both trees together; every complet equal except the offset words, every leaf block
// equal, every child group / block run contiguous where the offsets say. Returns complets compared.
static size_t verify(const std::vector<Unit>& A, const std::vector<Unit>& B) {
    std::vector<char> ca, cb;
    const std::vector<Info> IA = analyse(A, ca), IB = analyse(B, cb);
    std::vector<std::pair<uint32_t, uint32_t>> st = {{0, 0}};
    size_t n = 0, blk = 0;
    while (!st.empty()) {
        auto [a, b] = st.back(); st.pop_back();
        Complet x = A[a], y = B[b];
        if (IB[b].parent != ~0u && (int64_t)b + y.parentBackOffset != (int64_t)IB[b].parent) { fprintf(stderr, "parent offset wrong at %u\n", b); exit(4); }
        x.leafWindowOffset = y.leafWindowOffset = 0; x.parentBackOffset = y.parentBackOffset = 0; x.childGroupOffset = y.childGroupOffset = 0;
        if (memcmp(&x, &y, 128)) { fprintf(stderr, "complet differs: old %u new %u\n", a, b); exit(4); }
        const Info &fa = IA[a], &fb = IB[b];
        if (fa.nBlk != fb.nBlk || fa.nInt != fb.nInt) { fprintf(stderr, "structure differs at %u\n", a); exit(4); }
        for (uint32_t k = 0; k < fa.nBlk; ++k)
            if (memcmp(&A[fa.blk + k], &B[fb.blk + k], 128)) { fprintf(stderr, "leaf block differs under %u\n", a); exit(4); }
        blk += fa.nBlk;
        for (uint32_t k = 0; k < fa.nInt; ++k) st.push_back({fa.group + k, fb.group + k});
        ++n;
    }
    if (n + blk != B.size()) { fprintf(stderr, "units: %zu complets + %zu blocks != %zu\n", n, blk, B.size()); exit(4); }
    return n;
}

struct V3 { float x, y, z; };
static V3 add(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static V3 mul(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static V3 norm(V3 a) { const float l = 1.0f / std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); return mul(a, l); }

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "layout_test <scene.bin> <views.txt> <ttu_start.patched.cubin> [views=30] [side=1024]\n"); return 2; }
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int nViews = argc > 4 ? atoi(argv[4]) : 30, side = argc > 5 ? atoi(argv[5]) : 1024;
    std::ifstream fs(argv[1], std::ios::binary | std::ios::ate);
    const size_t bytes = (size_t)fs.tellg(); fs.seekg(0);
    std::vector<float> verts(bytes / 4);
    fs.read((char*)verts.data(), bytes);
    const uint32_t n = (uint32_t)(verts.size() / 9);
    struct View { V3 eye, fwd, up; float fov; };
    std::vector<View> views;
    { std::ifstream fv(argv[2]); std::string line;
      while (std::getline(fv, line) && (int)views.size() < nViews) {
          if (line.empty() || line[0] == '#') continue;
          std::istringstream ss(line); std::string name; View v;
          ss >> name >> v.eye.x >> v.eye.y >> v.eye.z >> v.fwd.x >> v.fwd.y >> v.fwd.z >> v.up.x >> v.up.y >> v.up.z >> v.fov;
          views.push_back(v);
      } }
    printf("scene %s: %u triangles, %zu views, %dx%d rays per view (primary + secondary)\n", argv[1], n, views.size(), side, side);

    CK(cudaFree(0));
    float* dV; CK(cudaMalloc((void**)&dV, verts.size() * 4)); CK(cudaMemcpy(dV, verts.data(), verts.size() * 4, cudaMemcpyHostToDevice));
    ttu::HplocBuilder hb(n, ttu::HplocOptions{});
    hb.build(dV, n); CK(cudaDeviceSynchronize());
    const size_t tb = hb.usedBytes();
    std::vector<Unit> U(tb / 128);
    CK(cudaMemcpy(U.data(), hb.bvh(), U.size() * 128, cudaMemcpyDeviceToHost));
    CK(cudaFree(dV));

    // layouts
    constexpr int L = 5;
    const char* names[L] = {"orig", "dfs", "dfs-split", "bfs", "orig-copy"};
    std::vector<char> isC;
    const std::vector<Info> I = analyse(U, isC);
    size_t nC = 0; for (char c : isC) nC += c;
    printf("tree: %zu units (%zu complets, %zu leaf blocks), %.1f MB\n", U.size(), nC, U.size() - nC, tb / 1048576.0);
    std::vector<std::vector<Unit>> T(L);
    T[0] = U;
    T[4] = U;  // control: the original bytes at another address
    for (int l = 1; l < 4; ++l) {
        std::vector<uint32_t> nw;
        T[l] = rewrite(U, I, isC, order(U, I, l - 1), nw);
        printf("  %-9s exact: %zu complets + leaf blocks identical, offsets consistent\n", names[l], verify(U, T[l]));
    }
    for (int l = 0; l < L; ++l) {  // offset ranges per layout (in 128-byte units)
        std::vector<char> ic; const std::vector<Info> J = analyse(T[l], ic);
        int64_t lw[2] = {INT64_MAX, INT64_MIN}, cg[2] = {INT64_MAX, INT64_MIN}, pb[2] = {INT64_MAX, INT64_MIN};
        for (size_t u = 0; u < T[l].size(); ++u) {
            if (!ic[u]) continue;
            const Complet& c = T[l][u];
            if (J[u].nBlk) { lw[0] = std::min<int64_t>(lw[0], c.leafWindowOffset / 128); lw[1] = std::max<int64_t>(lw[1], c.leafWindowOffset / 128); }
            if (J[u].nInt) { cg[0] = std::min<int64_t>(cg[0], c.childGroupOffset); cg[1] = std::max<int64_t>(cg[1], c.childGroupOffset); }
            if (u) { pb[0] = std::min<int64_t>(pb[0], c.parentBackOffset); pb[1] = std::max<int64_t>(pb[1], c.parentBackOffset); }
        }
        printf("  %-9s offsets (units): leaf window [%lld, %lld]  child group [%lld, %lld]  parent [%lld, %lld]\n", names[l],
               (long long)lw[0], (long long)lw[1], (long long)cg[0], (long long)cg[1], (long long)pb[0], (long long)pb[1]);
    }
    unsigned char* dTree[L];
    for (int l = 0; l < L; ++l) {
        CK(cudaMalloc((void**)&dTree[l], tb)); CK(cudaMemcpy(dTree[l], T[l].data(), tb, cudaMemcpyHostToDevice));
        const unsigned long long a0 = (unsigned long long)dTree[l], a1 = a0 + tb - 1;
        printf("  %-9s at 0x%llx..0x%llx%s%s\n", names[l], a0, a1, (a0 >> 32) != (a1 >> 32) ? "  CROSSES 4 GB" : "",
               (a0 >> 31) != (a1 >> 31) ? "  crosses 2 GB" : "");
    }

    CU(cuInit(0));
    CUmodule mod; CUfunction fn;
    CU(cuModuleLoad(&mod, argv[3])); CU(cuModuleGetFunction(&fn, mod, "ttu_start"));
    const uint32_t nr = (uint32_t)side * side;
    float* dRays; unsigned long long* dRoots[L]; uint32_t *dHit[L], *dSink; float* dT[L];
    CK(cudaMalloc((void**)&dRays, (size_t)nr * 32)); CK(cudaMalloc((void**)&dSink, 4));
    const unsigned long long tag = 0x10000000ull << 32;
    for (int l = 0; l < L; ++l) {
        CK(cudaMalloc((void**)&dRoots[l], (size_t)nr * 8)); CK(cudaMalloc((void**)&dHit[l], nr * 4)); CK(cudaMalloc((void**)&dT[l], nr * 4));
        std::vector<unsigned long long> roots(nr, (unsigned long long)dTree[l] | tag);
        CK(cudaMemcpy(dRoots[l], roots.data(), (size_t)nr * 8, cudaMemcpyHostToDevice));
    }
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    double total[2][L] = {};
    long long wrongP[2][L] = {}, wrongT[2][L] = {}, ties[2][L] = {};
    double maxRel[L] = {};
    std::vector<uint32_t> lost[L], warm[L];
    long long selfDiff[L] = {};
    std::vector<float> rays((size_t)nr * 8), t0v(nr), tm(nr);
    std::vector<uint32_t> h0(nr), hm(nr);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> U01(0.0f, 1.0f);
    const int tiles = side / 8;
    const auto tStart = std::chrono::steady_clock::now();
    auto launch = [&](int l) {
        void* params[] = {&dRays, &dRoots[l], &dHit[l], &dT[l], (void*)&nr, &dSink};
        CU(cuLaunchKernel(fn, (nr + 63) / 64, 1, 1, 64, 1, 1, 0, nullptr, params, nullptr));
    };
    for (size_t vi = 0; vi < views.size(); ++vi) {
        const View& v = views[vi];
        const V3 f = norm(v.fwd), r = norm(cross(f, v.up)), u = cross(r, f);
        const float th = std::tan(0.5f * v.fov * 3.14159265f / 180.0f);
        for (int ty = 0; ty < tiles; ++ty) for (int tx = 0; tx < tiles; ++tx)
            for (int k = 0; k < 64; ++k) {
                const size_t i = ((size_t)ty * tiles + tx) * 64 + k;
                const float sx = (2.0f * (tx * 8 + k % 8 + 0.5f) / side - 1.0f) * th, sy = (1.0f - 2.0f * (ty * 8 + k / 8 + 0.5f) / side) * th;
                const V3 d = norm(add(f, add(mul(r, sx), mul(u, sy))));
                float* p = &rays[8 * i];
                p[0] = v.eye.x; p[1] = v.eye.y; p[2] = v.eye.z; p[3] = 0; p[4] = d.x; p[5] = d.y; p[6] = d.z; p[7] = 1e16f;
            }
        double med[2][L];
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) {  // secondary: from each primary hit, uniform random direction (misses repeat the primary)
                for (uint32_t i = 0; i < nr; ++i) {
                    if (h0[i] == 0xffffffffu) continue;
                    float* p = &rays[8 * i];
                    const float t = t0v[i] * 0.9999f;
                    const V3 o = {p[0] + p[4] * t, p[1] + p[5] * t, p[2] + p[6] * t};
                    const float z = 2.0f * U01(rng) - 1.0f, a = 6.2831853f * U01(rng), s = std::sqrt(std::max(0.0f, 1.0f - z * z));
                    p[0] = o.x; p[1] = o.y; p[2] = o.z; p[3] = 0; p[4] = s * std::cos(a); p[5] = s * std::sin(a); p[6] = z;
                }
            }
            CK(cudaMemcpy(dRays, rays.data(), rays.size() * 4, cudaMemcpyHostToDevice));
            for (int l = 0; l < L; ++l) launch(l);  // warm-up
            CK(cudaDeviceSynchronize());
            for (int l = 0; l < L; ++l) { warm[l].resize(nr); CK(cudaMemcpy(warm[l].data(), dHit[l], nr * 4, cudaMemcpyDeviceToHost)); }
            CK(cudaMemcpy(h0.data(), dHit[0], nr * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(t0v.data(), dT[0], nr * 4, cudaMemcpyDeviceToHost));
            for (int l = 1; l < L; ++l) {  // exactness on the GPU: hit primitive and distance bit for bit
                CK(cudaMemcpy(hm.data(), dHit[l], nr * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(tm.data(), dT[l], nr * 4, cudaMemcpyDeviceToHost));
                for (uint32_t i = 0; i < nr; ++i) {
                    const bool dp = hm[i] != h0[i], dt = (h0[i] != 0xffffffffu || hm[i] != 0xffffffffu) && memcmp(&tm[i], &t0v[i], 4) != 0;
                    wrongP[pass][l] += dp; wrongT[pass][l] += dt; ties[pass][l] += dp && !dt;
                    if (dp && h0[i] != 0xffffffffu && lost[l].size() < 4000) lost[l].push_back(h0[i] & 0x1fffffffu);
                    if (dt && h0[i] != 0xffffffffu && hm[i] != 0xffffffffu) maxRel[l] = std::max(maxRel[l], (double)std::fabs(tm[i] - t0v[i]) / t0v[i]);
                    if (dp && getenv("LT_DUMP")) printf("  diff %s pass %d ray %u: prim %u t %.9g vs prim %u t %.9g\n", names[l], pass, i, h0[i], t0v[i], hm[i], tm[i]);
                }
            }
            std::vector<float> ms[L];
            for (int rep = 0; rep < 9; ++rep)
                for (int l0 = 0; l0 < L; ++l0) {
                    const int l = (l0 + rep) % L;
                    CK(cudaEventRecord(e0)); launch(l); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                    float t; CK(cudaEventElapsedTime(&t, e0, e1)); ms[l].push_back(t);
                }
            for (int l = 0; l < L; ++l) { std::sort(ms[l].begin(), ms[l].end()); med[pass][l] = ms[l][4]; total[pass][l] += med[pass][l]; }
            for (int l = 0; l < L; ++l) {  // self-consistency: last timed launch vs the warm-up result of the same layout
                CK(cudaMemcpy(hm.data(), dHit[l], nr * 4, cudaMemcpyDeviceToHost));
                for (uint32_t i = 0; i < nr; ++i) selfDiff[l] += hm[i] != warm[l][i];
            }
            if (pass == 0) {  // keep the primary hits for the secondary rays (h0/t0v hold them now)
            }
        }
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
        printf("[%2zu/%zu] %5.1f s, ETA %5.1f s | primary orig %.3f ms", vi + 1, views.size(), el, el / (vi + 1) * (views.size() - vi - 1), med[0][0]);
        for (int l = 1; l < L; ++l) printf(" %s %+.1f%%", names[l], 100 * (med[0][l] / med[0][0] - 1));
        printf(" | secondary orig %.3f ms", med[1][0]);
        for (int l = 1; l < L; ++l) printf(" %s %+.1f%%", names[l], 100 * (med[1][l] / med[1][0] - 1));
        printf("\n");
    }
    // where are the lost hits? find the leaf block holding each lost primitive, print its complet path
    std::vector<char> icO; const std::vector<Info> IO = analyse(U, icO);
    std::vector<uint32_t> owner(U.size(), ~0u);  // block unit -> owning complet (original layout)
    for (size_t c = 0; c < U.size(); ++c) if (icO[c]) for (uint32_t k = 0; k < IO[c].nBlk; ++k) owner[IO[c].blk + k] = (uint32_t)c;
    auto blockPrims = [&](const Unit& u, std::vector<uint32_t>& out) {
        const uint8_t* B = (const uint8_t*)&u;
        uint32_t hdr, p0; memcpy(&hdr, B + 124, 4); memcpy(&p0, B + 120, 4);
        const uint32_t w = ((hdr >> 15) & 31) + 1, nt = ((hdr >> 20) & 15) + 1, base = p0 & 0x1fffffffu;
        auto bit = [&](uint32_t pb) { const uint32_t b = 96 + pb; return (B[b >> 3] >> (b & 7)) & 1u; };
        out.clear(); out.push_back(base);
        for (uint32_t k = 1; k < nt; ++k) {
            const uint32_t at = 862 - 14 * (nt - 1) - k * w;
            uint32_t f = 0; for (uint32_t j = 0; j < w; ++j) f |= bit(at + j) << j;
            out.push_back((base & ~((1u << w) - 1)) | f);
        }
    };
    std::vector<uint32_t> tmp;
    for (int l = 1; l < L; ++l) {
        if (lost[l].empty()) continue;
        std::sort(lost[l].begin(), lost[l].end()); lost[l].erase(std::unique(lost[l].begin(), lost[l].end()), lost[l].end());
        std::vector<uint32_t> nw;
        if (l < 4) { const std::vector<uint32_t> o = order(U, I, l - 1); nw.assign(U.size(), 0); for (uint32_t q = 0; q < o.size(); ++q) nw[o[q]] = q; }
        std::vector<char> seen(U.size(), 0);
        printf("\n%s: %zu distinct lost primitives; their complets (original index -> new index, offsets in units in the new layout):\n", names[l], lost[l].size());
        int shown = 0;
        for (size_t u = 0; u < U.size() && shown < 12; ++u) {
            if (icO[u]) continue;
            blockPrims(U[u], tmp);
            bool has = false; for (uint32_t pr : tmp) has |= std::binary_search(lost[l].begin(), lost[l].end(), pr);
            if (!has || owner[u] == ~0u || seen[owner[u]]) continue;
            seen[owner[u]] = 1; ++shown;
            printf("  block %u (new %u) owner chain:", (unsigned)u, l < 4 ? nw[u] : (unsigned)u);
            for (uint32_t c = owner[u]; c != ~0u; c = IO[c].parent) {
                const uint32_t q = l < 4 ? nw[c] : c; const Complet& x = T[l][q];
                printf(" [c%u->%u lw %d cg %d pb %d nI %u nB %u]", c, q, x.leafWindowOffset / 128, x.childGroupOffset, x.parentBackOffset, IO[c].nInt, IO[c].nBlk);
                if (getenv("LT_SHORT")) break;
            }
            printf("\n");
        }
    }
    const double nRays = 2.0 * views.size() * nr;
    printf("\n== %zu views, %u primary + %u secondary rays each\n", views.size(), nr, nr);
    printf("%-10s %12s %8s %12s %8s | prim diffs (equal-t ties) / dist diffs: primary, secondary | max rel dt\n", "layout", "primary ms", "", "secondary ms", "");
    for (int l = 0; l < L; ++l)
        printf("%-10s %12.3f %+7.1f%% %12.3f %+7.1f%% | %lld (%lld) / %lld,  %lld (%lld) / %lld | %.2g\n", names[l], total[0][l], 100 * (total[0][l] / total[0][0] - 1),
               total[1][l], 100 * (total[1][l] / total[1][0] - 1), wrongP[0][l], ties[0][l], wrongT[0][l], wrongP[1][l], ties[1][l], wrongT[1][l], maxRel[l]);
    printf("self-consistency (same layout, two launches, hit primitive differs):");
    for (int l = 0; l < L; ++l) printf("  %s %lld", names[l], selfDiff[l]);
    printf("\n");
    printf("(over %.0f rays)\n", nRays);
    return 0;
}
