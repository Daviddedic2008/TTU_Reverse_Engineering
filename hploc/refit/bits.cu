// verify <scene> : the finished model of OptiX fast build (fixed settings) against the real tree, with plain H-PLOC for comparison.
#define ALGO_LIB
#include "algo.cu"
#include "hier.hpp"
#include <thread>
#include <atomic>
#include <map>
int main(int ac, char** av) {
    std::vector<float> A, V; const std::string s = av[1]; if (s.substr(s.size() - 4) == ".bin") { FILE* f = fopen(av[1], "rb"); _fseeki64(f, 0, SEEK_END); A.resize(_ftelli64(f) / 4); rewind(f); fread(A.data(), 4, A.size(), f); fclose(f); } else { FILE* f = fopen(av[1], "r"); float x; while (fscanf(f, "%f", &x) == 1) A.push_back(x); fclose(f); }
    for (size_t i = 0; i + 9 <= A.size(); i += 9) { const float* p = &A[i]; const ttu::vec3 c = ttu::cross({p[3] - p[0], p[4] - p[1], p[5] - p[2]}, {p[6] - p[0], p[7] - p[1], p[8] - p[2]}); if (c.x || c.y || c.z) V.insert(V.end(), p, p + 9); }
    const u32 n = (u32)(V.size() / 9); std::vector<Bx> T(n); for (u32 i = 0; i < n; ++i) for (int c = 0; c < 9; ++c) { T[i].l[c % 3] = std::min(T[i].l[c % 3], V[9 * (size_t)i + c]); T[i].h[c % 3] = std::max(T[i].h[c % 3], V[9 * (size_t)i + c]); }
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); Wide W; const auto S = optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); u32 lost = 0; for (int a : W.at) lost += a < 0;
    setGrid(T); int N = 0; for (auto& q : S) N += q.n >= 2; gStop = 1; gPlace = 7; gCond = 5; gTie = 1; gLsrc = 1; gTsrc = 2; gEval = 3;
    { const auto o = keys(T, 21, 6); size_t eq = 0, run = 1, big = 0, inbig = 0; for (size_t i = 1; i <= n; ++i) if (i < n && o[i].first == o[i - 1].first) { ++eq; ++run; } else { if (run > 8) { ++big; inbig += run; } run = 1; } printf("%s: groups %d, equal neighbours %zu, runs of over 8 equal keys %zu holding %zu triangles\n", av[1], N, eq, big, inbig); fflush(stdout); }
    struct Va { int bits, eq; }; const Va va[] = {{21, 0}, {21, 1}, {21, 2}, {21, 3}, {20, 0}, {20, 1}, {19, 1}, {18, 1}, {17, 1}, {16, 1}, {10, 1}}; const int nv = 11; int out[11]; std::vector<std::thread> th; std::atomic<int> next{0};
    for (int w = 0; w < (n > 5000000 ? 3 : 6); ++w) th.emplace_back([&] { for (int i; (i = next++) < nv;) { gEq = va[i].eq; const auto x = hier(T, keys(T, va[i].bits, 6), {8, 8, 16, 6, 0, 0, false, 0, 0, 21}).sets(); int m = 0; for (auto& q : S) if (q.n >= 2) m += !x.count(q.h); out[i] = m; } }); for (auto& t : th) t.join();
    for (int i = 0; i < nv; ++i) printf("   bits %d, equal-key split %d: missed %d\n", va[i].bits, va[i].eq, out[i]);
}
