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
    std::vector<std::array<int, 3>> va; for (int l : {0, 1}) { for (int t : {0, 1, 2}) va.push_back({l, t, 3}); for (int t = 10; t < 30; ++t) va.push_back({l, t, 3}); } for (int l : {1, 120, 121}) for (int t : {120, 121, 122, 123, 220, 221, 222, 223}) va.push_back({l, t, 3}); for (int l : {120, 121, 122}) for (int t : {0, 1, 2, 10}) va.push_back({l, t, 3});
    const auto o = keys(T, 20, 6); std::vector<std::pair<int, int>> out(va.size()); std::vector<std::thread> th; std::atomic<int> next{0}; for (int w = 0; w < 14; ++w) th.emplace_back([&] { for (int i; (i = next++) < (int)va.size();) { gLsrc = va[i][0]; gTsrc = va[i][1]; gEval = va[i][2]; const auto x = hier(T, o, {8, 8, 16, 6, 0, 0, false, 0, 0, 21}).sets(); int m = 0; for (auto& q : S) if (q.n >= 2) m += !x.count(q.h); out[i] = {m, i}; } }); for (auto& t : th) t.join(); std::sort(out.begin(), out.end()); printf("%s, %d groups\n", av[1], N); for (int i = 0; i < (int)out.size() && i < 40; ++i) printf("  cell %d distance %d: %d\n", va[out[i].second][0], va[out[i].second][1], out[i].first);
}
