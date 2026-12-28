// refit_test <scene.raw|scene.bin> <ttu_trace_status.cubin> [rays]: checks HplocBuilder::refit and gives rough times.
// Unmoved vertices: the refitted tree must equal the built one byte for byte. Then a chain of deformations, each applied to the
// original vertices and refitted into the SAME tree: hits must match a tree built fresh on the moved triangles.
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <vector>
#include "../hploc_builder.hpp"
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
#define CU(x) do { CUresult e = (x); if (e != CUDA_SUCCESS) { printf("%s: cuda error %d\n", #x, (int)e); exit(1); } } while (0)
using Verts = std::vector<float>;

static Verts load(const std::string& f) {
    Verts v;
    if (f.size() > 4 && f.substr(f.size() - 4) == ".bin") {
        FILE* fb = fopen(f.c_str(), "rb"); if (!fb) { printf("cannot open %s\n", f.c_str()); exit(1); }
        _fseeki64(fb, 0, SEEK_END); v.resize((size_t)(_ftelli64(fb) / 36) * 9); _fseeki64(fb, 0, SEEK_SET);
        if (fread(v.data(), 4, v.size(), fb) != v.size()) { printf("short read\n"); exit(1); }
        fclose(fb);
    } else { std::ifstream in(f); float x; while (in >> x) v.push_back(x); v.resize(v.size() / 9 * 9); }
    return v;
}
template <class F> static float ms(F&& f) {  // median of 7, first call apart
    std::vector<float> t; cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int i = 0; i < 7; ++i) { CK(cudaEventRecord(a)); f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float m; CK(cudaEventElapsedTime(&m, a, b)); t.push_back(m); }
    cudaEventDestroy(a); cudaEventDestroy(b); std::sort(t.begin(), t.end()); return t[3];
}
template <class F> static float ms1(F&& f) {  // one call
    cudaEvent_t a, b; float m; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(a)); f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&m, a, b)); cudaEventDestroy(a); cudaEventDestroy(b); return m;
}
static CUfunction g_fn;
struct Hits { std::vector<uint32_t> id; std::vector<float> t; float ms; };
static Hits trace(void* bvh, float* rays, int n) {
    static void* o[4] = {}; if (!o[0]) for (auto& p : o) CK(cudaMalloc(&p, (size_t)n * 4));
    unsigned long long R = (unsigned long long)bvh | (0x10000000ull << 32); void* prm[] = {&R, &rays, &o[0], &o[1], &o[2], &o[3], &n};
    auto go = [&] { CU(cuLaunchKernel(g_fn, (n + 31) / 32, 1, 1, 32, 1, 1, 0, nullptr, prm, nullptr)); };
    Hits h; h.id.resize(n); h.t.resize(n); h.ms = ms(go); std::vector<uint32_t> s0(n), s1(n);
    for (int tries = 0; ; ++tries) {  // the RT core can stop early when the GPU is shared: trace again
        CK(cudaMemcpy(h.id.data(), o[0], (size_t)n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h.t.data(), o[1], (size_t)n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s0.data(), o[2], (size_t)n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(s1.data(), o[3], (size_t)n * 4, cudaMemcpyDeviceToHost));
        long long open = 0; for (int i = 0; i < n; ++i) open += (s0[i] | s1[i]) != 0;
        if (!open) return h;
        if (tries == 16) { printf("  %lld rays never finished\n", open); return h; }
        go();
    }
}

int main(int argc, char** argv) {
    if (argc < 3) { printf("refit_test <scene> <ttu_trace_status.cubin> [rays]\n"); return 1; }
    const Verts base = load(argv[1]); const uint32_t n = (uint32_t)(base.size() / 9); const int nr = argc > 3 ? atoi(argv[3]) : 1000000;
    float *dV, *dU, *dR; uint32_t* dI; CK(cudaMalloc((void**)&dV, base.size() * 4)); CK(cudaMalloc((void**)&dR, (size_t)nr * 32));
    std::ifstream cf(argv[2], std::ios::binary); std::vector<char> cub((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    CUmodule mod; CU(cuModuleLoadData(&mod, cub.data())); CU(cuModuleGetFunction(&g_fn, mod, "ttu_bvh_trace"));
    // indexed form: vertices merged by position
    std::vector<uint32_t> idx(n * 3ull); std::vector<uint32_t> uniq; { std::map<std::tuple<float, float, float>, uint32_t> m;
        if (n <= 1000000) for (uint32_t i = 0; i < n * 3; ++i) { auto r = m.emplace(std::make_tuple(base[3 * i], base[3 * i + 1], base[3 * i + 2]), (uint32_t)uniq.size()); if (r.second) uniq.push_back(i); idx[i] = r.first->second; } }
    if (!uniq.empty()) { CK(cudaMalloc((void**)&dU, uniq.size() * 12)); CK(cudaMalloc((void**)&dI, idx.size() * 4)); CK(cudaMemcpy(dI, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice)); }
    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f}; for (size_t i = 0; i < base.size(); ++i) { lo[i % 3] = std::min(lo[i % 3], base[i]); hi[i % 3] = std::max(hi[i % 3], base[i]); }
    float c[3], D = 0; for (int a = 0; a < 3; ++a) { c[a] = 0.5f * (lo[a] + hi[a]); D += (hi[a] - lo[a]) * (hi[a] - lo[a]); } D = std::sqrt(D);
    // deformations: a function of the position, so shared vertices stay shared; except explode, one offset per triangle
    struct Def { const char* name; int kind; float amp; };
    const Def defs[] = {{"unmoved", 0, 0}, {"wobble 0.1%", 1, 0.001f}, {"wobble 1%", 1, 0.01f}, {"twist 30 deg", 2, 0.52f}, {"rotate 45 deg", 3, 0.785f}, {"explode 1%", 4, 0.01f}, {"unmoved again", 0, 0}};
    auto deform = [&](const Def& d) {
        Verts v = base; std::mt19937 g(7); std::uniform_real_distribution<float> u(-1, 1); float off[3] = {};
        for (size_t i = 0; i < v.size(); i += 3) {
            if (i % 9 == 0) for (float& o : off) o = u(g);
            const float x = base[i] - c[0], y = base[i + 1] - c[1], z = base[i + 2] - c[2], f = 25.0f / D;
            if (d.kind == 1) { v[i] += d.amp * D * std::sin(f * y); v[i + 1] += d.amp * D * std::sin(f * z + 1); v[i + 2] += d.amp * D * std::sin(f * x + 2); }
            if (d.kind == 2 || d.kind == 3) { const float th = d.kind == 3 ? d.amp : d.amp * y / D * 2; v[i] = c[0] + std::cos(th) * x - std::sin(th) * z; v[i + 2] = c[2] + std::sin(th) * x + std::cos(th) * z; }
            if (d.kind == 4) for (int a = 0; a < 3; ++a) v[i + a] += d.amp * D * off[a];
        }
        return v;
    };
    std::vector<float> rays; std::mt19937 g(1); std::uniform_real_distribution<float> u(0, 1);  // random chords of the scene's box
    for (int i = 0; i < nr; ++i) { float o[3], d[3], l = 0; for (int a = 0; a < 3; ++a) { o[a] = lo[a] + u(g) * (hi[a] - lo[a]); d[a] = lo[a] + u(g) * (hi[a] - lo[a]) - o[a]; l += d[a] * d[a]; } l = 1 / std::sqrt(l + 1e-30f);
        rays.insert(rays.end(), {o[0], o[1], o[2], 0.0f, d[0] * l, d[1] * l, d[2] * l, 4 * D}); }
    CK(cudaMemcpy(dR, rays.data(), rays.size() * 4, cudaMemcpyHostToDevice));
    int failed = 0;
    for (int mode = 0; mode < 3; ++mode) {
        if (mode == 2 && uniq.empty()) continue;
        const bool ix = mode == 2; const auto opt = mode == 1 ? ttu::HplocOptions::fploc() : ttu::HplocOptions::qploc();
        auto put = [&](const Verts& v) { if (!ix) { CK(cudaMemcpy(dV, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); return; }
            std::vector<float> w; for (uint32_t i : uniq) w.insert(w.end(), {v[3 * i], v[3 * i + 1], v[3 * i + 2]}); CK(cudaMemcpy(dU, w.data(), w.size() * 4, cudaMemcpyHostToDevice)); };
        const float* src = ix ? dU : dV; const uint32_t* di = ix ? dI : nullptr;
        ttu::HplocBuilder hb(n, opt); put(base); hb.build(src, n, 0, di); hb.build(src, n, 0, di); CK(cudaDeviceSynchronize());
        const uint32_t complets = hb.completCount(); const size_t bytes = hb.usedBytes();
        printf("%s %s: %u triangles, %u complets, %.1f MB\n", argv[1], mode == 0 ? "QPLOC" : mode == 1 ? "FPLOC" : "QPLOC indexed", n, complets, bytes / 1e6);
        std::vector<uint32_t> A(bytes / 4), B(bytes / 4); CK(cudaMemcpy(A.data(), hb.bvh(), bytes, cudaMemcpyDeviceToHost));
        for (const Def& d : defs) {
            if (ix && d.kind == 4) continue;  // moves triangles apart: not expressible with shared vertices
            put(deform(d)); const float t1 = ms1([&] { hb.refit(src, 0, di); }); const uint32_t rep = hb.repackedCount();
            if (d.name == defs[0].name) { CK(cudaMemcpy(B.data(), hb.bvh(), bytes, cudaMemcpyDeviceToHost)); size_t df = 0; for (size_t i = 0; i < A.size(); ++i) df += A[i] != B[i] && !((A[i] | B[i]) == 0x80000000u);  // -0 = 0
                printf("  unmoved: %zu of %zu words differ from the build%s\n", df, A.size(), df ? "  <-- FAIL" : ""); failed += df != 0; }
            const float tr = ms([&] { hb.refit(src, 0, di); }); const bool ov = hb.overflowed();
            Hits h = trace(hb.bvh(), dR, nr), r; float tb;
            { ttu::HplocBuilder fresh(n, d.kind == 4 ? ttu::HplocOptions::qploc() : opt);  // FPLOC refuses the exploded mesh: blocks too empty
              fresh.build(src, n, 0, di); tb = ms([&] { fresh.build(src, n, 0, di); }); r = trace(fresh.bvh(), dR, nr); }
            long long diff = 0, hit = 0; for (int i = 0; i < nr; ++i) { const bool a = h.id[i] != ~0u, b = r.id[i] != ~0u; hit += b; diff += a != b || (a && std::fabs(h.t[i] - r.t[i]) > 1e-5f * D); }
            printf("  %-14s refit first %7.3f, repeated %7.3f ms, rebuild %7.3f ms | trace refit %6.3f ms, rebuilt %6.3f ms | repacked %u (%.1f%%), %.1f MB | hits %lld, differ %lld%s\n", d.name, t1, tr, tb, h.ms, r.ms, rep, 100.0 * rep / complets, hb.usedBytes() / 1e6, hit, diff, diff || ov ? "  <-- FAIL" : "");
            failed += diff != 0 || ov; fflush(stdout);
        }
    }
    printf(failed ? "FAILED: %d\n" : "ALL OK\n", failed);
    return failed != 0;
}
