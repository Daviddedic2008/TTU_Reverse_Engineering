// Arbitrary-start traversal test (BMA-style, Chen et al. 2026): rays in an 8x8 screen tile all start
// at one complet below the root instead of at the root. The start complet comes from a CPU walk of
// the encoded tree with 5 probe rays per tile (4 corners + centre). Modes:
//   root   every ray from the root (the reference: exact)
//   strict descend while exactly one child box is hit by any probe, it is a complet, and all 5 hit it
//   loose  descend into the only complet child hit by all 5 probes (other children may be clipped)
//   +t     the same, with the box tests cut at the tile's farthest probe hit x 1.05 (BMA's idea of
//          using where the sample rays actually hit; probes = 5 real rays of the tile: in a renderer
//          they would be traced first, ~8% extra rays, not counted in the times)
//   hit-path  descend into the one complet child whose box holds all 5 probes' hit points (the path
//          to where the tile's geometry is; BMA's sampled path, deterministic). Tiles where a probe
//          misses start at the root.
// Rays outside the start complet's subtree are never tested, so a mode can lose hits: counted
// against "root" (hit primitive differs). Timing: medians of interleaved launches, summed over views.
//   nvcc -O3 -std=c++17 -arch=sm_89 start/start_test.cu hploc_builder.cu -o start/start_test.exe -lcuda
//   start_test <scene.bin> <views.txt> <ttu_start.patched.cubin> [views=30] [side=1024]
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "../hploc_builder.hpp"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
#define CU(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_; cuGetErrorString(r_, &s_); fprintf(stderr, "%s: %s\n", #x, s_); exit(1); } } while (0)

#pragma pack(push, 1)
struct Child { uint8_t q[6]; uint8_t meta; uint8_t blocks : 3, endTri : 4, isLeaf : 1; };
struct Complet {
    uint8_t type, ex[3]; float c[3]; uint32_t leafWindowOffset; uint8_t und[3]; uint8_t firstTri : 4, slot : 4;
    uint32_t parentBackOffset; int32_t childGroupOffset; Child ch[12];
};
#pragma pack(pop)
static_assert(sizeof(Complet) == 128, "complet");

struct V3 { float x, y, z; };
static V3 add(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static V3 mul(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static V3 norm(V3 a) { const float l = 1.0f / std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); return mul(a, l); }

static bool hitBox(const float lo[3], const float hi[3], V3 o, V3 d, float tmin, float tmax) {
    const float O[3] = {o.x, o.y, o.z}, D[3] = {d.x, d.y, d.z};
    for (int a = 0; a < 3; ++a) {
        const float inv = 1.0f / D[a];
        float t0 = (lo[a] - O[a]) * inv, t1 = (hi[a] - O[a]) * inv;
        if (t0 > t1) std::swap(t0, t1);
        tmin = std::max(tmin, t0); tmax = std::min(tmax, t1);
        if (tmin > tmax) return false;
    }
    return true;
}

// hit-path mode (BMA's idea, deterministic): descend into the complet child whose box holds all the
// probes' hit points, while there is exactly one; returns the start complet
static uint32_t pickHitPath(const std::vector<Complet>& C, const V3* hp, int np, int& depth) {
    uint32_t c = 0;
    depth = 0;
    for (;;) {
        const Complet& n = C[c];
        float step[3];
        for (int a = 0; a < 3; ++a) step[a] = n.ex[a] ? std::ldexp(1.0f, n.ex[a] - 135) : 0.0f;
        uint32_t rank = 0, next = 0;
        int found = 0;
        for (int s = 0; s < 12; ++s) {
            const Child& r = n.ch[s];
            if (r.q[0] > r.q[1] || r.q[2] > r.q[3] || r.q[4] > r.q[5]) continue;
            const bool leaf = r.endTri != 0 || r.blocks != 0;
            const uint32_t idx = leaf ? 0 : c + n.childGroupOffset + rank++;
            if (leaf) continue;
            float lo[3], hi[3];
            for (int a = 0; a < 3; ++a) { lo[a] = n.c[a] + r.q[2 * a] * step[a]; hi[a] = n.c[a] + (r.q[2 * a + 1] + 1) * step[a]; }
            bool all = true;
            for (int k = 0; k < np && all; ++k) {
                const float P[3] = {hp[k].x, hp[k].y, hp[k].z};
                for (int a = 0; a < 3; ++a) all = all && P[a] >= lo[a] && P[a] <= hi[a];
            }
            if (all) { ++found; next = idx; }
        }
        if (found != 1) return c;
        if (next >= C.size()) { fprintf(stderr, "child unit %u out of range\n", next); exit(3); }
        c = next;
        ++depth;
    }
}

// start complet index for a tile's probe rays (mode 1 strict, 2 loose); depth = levels descended
static uint32_t pickStart(const std::vector<Complet>& C, const V3* po, const V3* pd, int np, int mode, float tmax, int& depth) {
    uint32_t c = 0;
    depth = 0;
    for (;;) {
        const Complet& n = C[c];
        float step[3];
        for (int a = 0; a < 3; ++a) step[a] = n.ex[a] ? std::ldexp(1.0f, n.ex[a] - 135) : 0.0f;
        int anyHit = 0, allComplet = -1, allCount = 0;
        uint32_t rank = 0, cand = 0;
        bool candIsComplet = false;
        int candCount = 0;
        for (int s = 0; s < 12; ++s) {
            const Child& r = n.ch[s];
            if (r.q[0] > r.q[1] || r.q[2] > r.q[3] || r.q[4] > r.q[5]) continue;
            const bool leaf = r.endTri != 0 || r.blocks != 0;
            const uint32_t idx = leaf ? 0 : c + n.childGroupOffset + rank++;
            float lo[3], hi[3];
            for (int a = 0; a < 3; ++a) { lo[a] = n.c[a] + r.q[2 * a] * step[a]; hi[a] = n.c[a] + (r.q[2 * a + 1] + 1) * step[a]; }
            int h = 0;
            for (int k = 0; k < np; ++k) h += hitBox(lo, hi, po[k], pd[k], 0.0f, tmax);
            if (h) { ++anyHit; cand = idx; candIsComplet = !leaf; candCount = h; }
            if (h == np && !leaf) { ++allCount; allComplet = (int)idx; }
        }
        uint32_t next;
        if (mode == 1) { if (anyHit != 1 || !candIsComplet || candCount != np) return c; next = cand; }
        else { if (allCount != 1) return c; next = (uint32_t)allComplet; }
        if (next >= C.size()) { fprintf(stderr, "child unit %u out of range\n", next); exit(3); }
        c = next;
        ++depth;
    }
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "start_test <scene.bin> <views.txt> <ttu_start.patched.cubin> [views=30] [side=1024]\n"); return 2; }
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
    constexpr int M = 6;  // root, strict, loose, strict+t, loose+t, hit-path
    printf("scene %s: %u triangles, %zu views, %dx%d rays per view, 8x8 tiles\n", argv[1], n, views.size(), side, side);

    // H-PLOC tree
    CK(cudaFree(0));
    float* dV; CK(cudaMalloc((void**)&dV, verts.size() * 4)); CK(cudaMemcpy(dV, verts.data(), verts.size() * 4, cudaMemcpyHostToDevice));
    ttu::HplocBuilder hb(n, ttu::HplocOptions{});
    hb.build(dV, n); CK(cudaDeviceSynchronize());
    const size_t tb = hb.usedBytes();
    unsigned char* dTree; CK(cudaMalloc((void**)&dTree, tb)); CK(cudaMemcpy(dTree, hb.bvh(), tb, cudaMemcpyDeviceToDevice));
    std::vector<Complet> C(tb / 128);  // the whole output as 128-byte units: complets and leaf blocks interleave,
    CK(cudaMemcpy(C.data(), dTree, C.size() * 128, cudaMemcpyDeviceToHost));  // child offsets count units
    printf("H-PLOC tree: %zu complets, %.1f MB\n", C.size(), tb / 1048576.0);

    CU(cuInit(0));
    CUmodule mod; CUfunction fn;
    CU(cuModuleLoad(&mod, argv[3])); CU(cuModuleGetFunction(&fn, mod, "ttu_start"));
    const uint32_t nr = (uint32_t)side * side;
    float* dRays; unsigned long long* dRoots[M]; uint32_t *dHit[M], *dSink; float* dT[M];
    CK(cudaMalloc((void**)&dRays, (size_t)nr * 32)); CK(cudaMalloc((void**)&dSink, 4));
    for (int m = 0; m < M; ++m) { CK(cudaMalloc((void**)&dRoots[m], (size_t)nr * 8)); CK(cudaMalloc((void**)&dHit[m], nr * 4)); CK(cudaMalloc((void**)&dT[m], nr * 4)); }
    const unsigned long long base = (unsigned long long)dTree, tag = 0x10000000ull << 32;
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const char* names[M] = {"root", "strict", "loose", "strict+t", "loose+t", "hit-path"};
    double total[M] = {}, depthSum[M] = {};
    long long wrong[M] = {}, hits = 0;
    std::vector<float> tref(nr);
    std::vector<float> rays((size_t)nr * 8);
    std::vector<unsigned long long> roots((size_t)nr);
    std::vector<uint32_t> h0(nr), hm(nr);
    const int tiles = side / 8;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t vi = 0; vi < views.size(); ++vi) {
        const View& v = views[vi];
        const V3 f = norm(v.fwd), r = norm(cross(f, v.up)), u = cross(r, f);
        const float th = std::tan(0.5f * v.fov * 3.14159265f / 180.0f);
        auto dirAt = [&](float px, float py) {  // pixel coordinates (continuous)
            const float sx = (2.0f * px / side - 1.0f) * th, sy = (1.0f - 2.0f * py / side) * th;
            return norm(add(f, add(mul(r, sx), mul(u, sy))));
        };
        // rays in tile order: ray index = tile * 64 + (y % 8) * 8 + x % 8
        for (int ty = 0; ty < tiles; ++ty) for (int tx = 0; tx < tiles; ++tx)
            for (int k = 0; k < 64; ++k) {
                const size_t i = ((size_t)ty * tiles + tx) * 64 + k;
                const V3 d = dirAt(tx * 8 + (k % 8) + 0.5f, ty * 8 + (k / 8) + 0.5f);
                float* p = &rays[8 * i];
                p[0] = v.eye.x; p[1] = v.eye.y; p[2] = v.eye.z; p[3] = 0; p[4] = d.x; p[5] = d.y; p[6] = d.z; p[7] = 1e16f;
            }
        CK(cudaMemcpy(dRays, rays.data(), rays.size() * 4, cudaMemcpyHostToDevice));
        auto launch = [&](int m) {
            void* params[] = {&dRays, &dRoots[m], &dHit[m], &dT[m], (void*)&nr, &dSink};
            CU(cuLaunchKernel(fn, (nr + 63) / 64, 1, 1, 64, 1, 1, 0, nullptr, params, nullptr));
        };
        // reference first: its hit distances at the 5 probe pixels drive the "+t" modes
        std::fill(roots.begin(), roots.end(), base | tag);
        CK(cudaMemcpy(dRoots[0], roots.data(), roots.size() * 8, cudaMemcpyHostToDevice));
        launch(0); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h0.data(), dHit[0], nr * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(tref.data(), dT[0], nr * 4, cudaMemcpyDeviceToHost));
        for (int m = 1; m < M; ++m) {
            for (int ty = 0; ty < tiles; ++ty) for (int tx = 0; tx < tiles; ++tx) {
                uint32_t start = 0; int depth = 0;
                if (m) {
                    V3 po[5], pd[5];
                    const int px[5] = {0, 7, 0, 7, 4}, py[5] = {0, 0, 7, 7, 4};  // probe pixels (real rays of the tile)
                    const size_t tile = (size_t)ty * tiles + tx;
                    float tmax = 1e30f;
                    if (m >= 3) {  // the farthest probe hit (+5%); a missed probe keeps it unbounded
                        float far = 0.0f;
                        for (int k = 0; k < 5; ++k) {
                            const size_t i = tile * 64 + py[k] * 8 + px[k];
                            far = h0[i] == 0xffffffffu ? 1e30f : std::max(far, tref[i]);
                        }
                        tmax = far >= 1e30f ? 1e30f : far * 1.05f;
                    }
                    for (int k = 0; k < 5; ++k) { po[k] = v.eye; pd[k] = dirAt(tx * 8 + px[k] + 0.5f, ty * 8 + py[k] + 0.5f); }
                    if (m == 5) {  // all 5 probes must hit (a miss has no hit point): else the root
                        V3 hp[5];
                        bool ok = true;
                        for (int k = 0; k < 5; ++k) {
                            const size_t i = tile * 64 + py[k] * 8 + px[k];
                            ok = ok && h0[i] != 0xffffffffu;
                            hp[k] = add(po[k], mul(pd[k], tref[i]));
                        }
                        if (ok) start = pickHitPath(C, hp, 5, depth);
                    } else
                        start = pickStart(C, po, pd, 5, m >= 3 ? m - 2 : m, tmax, depth);
                }
                depthSum[m] += depth;
                const unsigned long long rt = (base + (unsigned long long)start * 128) | tag;
                const size_t t = (size_t)ty * tiles + tx;
                for (int k = 0; k < 64; ++k) roots[t * 64 + k] = rt;
            }
            CK(cudaMemcpy(dRoots[m], roots.data(), roots.size() * 8, cudaMemcpyHostToDevice));
        }
        for (int m = 0; m < M; ++m) launch(m);  // warm-up
        CK(cudaDeviceSynchronize());
        std::vector<float> ms[M];
        for (int rep = 0; rep < 9; ++rep)
            for (int m0 = 0; m0 < M; ++m0) {
                const int m = (m0 + rep) % M;  // rotate the order
                CK(cudaEventRecord(e0)); launch(m); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                float t; CK(cudaEventElapsedTime(&t, e0, e1)); ms[m].push_back(t);
            }
        for (uint32_t i = 0; i < nr; ++i) hits += h0[i] != 0xffffffffu;
        double med[M];
        for (int m = 0; m < M; ++m) {
            std::sort(ms[m].begin(), ms[m].end()); med[m] = ms[m][ms[m].size() / 2]; total[m] += med[m];
            if (m) { CK(cudaMemcpy(hm.data(), dHit[m], nr * 4, cudaMemcpyDeviceToHost)); for (uint32_t i = 0; i < nr; ++i) wrong[m] += hm[i] != h0[i]; }
        }
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[%2zu/%zu] %5.1f s, ETA %5.1f s | root %.4f ms", vi + 1, views.size(), el, el / (vi + 1) * (views.size() - vi - 1), med[0]);
        for (int m = 1; m < M; ++m) printf("  %s %+.1f%%", names[m], 100 * (med[m] / med[0] - 1));
        printf("\n");
        fflush(stdout);
    }
    const double nt = (double)views.size() * tiles * tiles, nRays = (double)views.size() * nr;
    printf("\n== %zu views x %u rays (hit rate %.1f%%)\n", views.size(), nr, 100.0 * hits / nRays);
    for (int m = 0; m < M; ++m)
        printf("%-8s total %8.3f ms (%+5.1f%%)  mean start depth %.2f  wrong hits %lld (%.4f%% of rays)\n", names[m], total[m],
               100 * (total[m] / total[0] - 1), depthSum[m] / nt, wrong[m], 100.0 * wrong[m] / nRays);
    return 0;
}
