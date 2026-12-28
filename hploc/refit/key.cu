// key <scene...> : which single-precision formula turns a box centre into a Morton grid coordinate? Misses of the full model for each candidate.
#define ALGO_LIB
#include "algo.cu"
#include "hier.hpp"
#include <map>
#include <thread>
#include <atomic>
struct Sc { std::vector<Bx> T; std::vector<Set> S; };
static float kLo[3], kHi[3], kSz;
static float key1(float l, float h, int k, int cf, int lf, int mf) {
    const float e = kHi[k] - kLo[k], inv = 1.0f / kSz, mid = 0.5f * (kLo[k] + kHi[k]); const float lo = lf == 0 ? mid - 0.5f * kSz : lf == 1 ? kLo[k] - 0.5f * (kSz - e) : lf == 2 ? (float)(0.5 * ((double)kLo[k] + kHi[k]) - 0.5 * kSz) : 0.5f * ((kLo[k] + kHi[k]) - kSz);
    const float c = cf == 0 ? 0.5f * (l + h) : cf == 1 ? 0.5f * l + 0.5f * h : cf == 2 ? l + 0.5f * (h - l) : l + h;  // 3: twice the centre
    const float s = cf == 3 ? 0.5f * inv : inv;
    switch (mf) { case 0: return cf == 3 ? (c - 2 * lo) * s : (c - lo) * inv; case 1: return cf == 3 ? (c - 2 * lo) / (2 * kSz) : (c - lo) / kSz; case 2: return c * s + -(lo * inv); case 3: return fmaf(c, s, -(lo * inv)); case 4: return (cf == 3 ? c - (kLo[k] + kHi[k]) : c - mid) * s + 0.5f; case 5: return c * s + (0.5f - mid * inv); case 6: return fmaf(c, s, 0.5f - mid * inv); case 7: return fmaf(c, s, fmaf(-mid, inv, 0.5f)); case 8: return 0.5f * ((l - lo) * inv + (h - lo) * inv); case 9: return 0.5f * (fmaf(l, inv, -(lo * inv)) + fmaf(h, inv, -(lo * inv))); case 10: return 0.5f * (fmaf(l, inv, 0.5f - mid * inv) + fmaf(h, inv, 0.5f - mid * inv)); default: return fmaf(cf == 3 ? c - (kLo[k] + kHi[k]) : c - mid, s, 0.5f); }
}
static std::vector<std::pair<u64, u32>> mk(const std::vector<Bx>& T, int bits, int cf, int lf, int mf) { std::vector<std::pair<u64, u32>> o(T.size()); const double R = (double)(1u << bits); for (u32 i = 0; i < T.size(); ++i) { u32 g[3]; for (int k = 0; k < 3; ++k) g[k] = (u32)std::min(R - 1, std::max(0.0, key1(T[i].l[k], T[i].h[k], k, cf, lf, mf) * R)); o[i] = {sp(g[0]) << 2 | sp(g[1]) << 1 | sp(g[2]), i}; } std::sort(o.begin(), o.end()); return o; }
int main(int ac, char** av) {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); gStop = 1; gPlace = 7; gCond = 5; std::vector<std::vector<int>> res(4 * 4 * 12); std::vector<int> tot;
    for (int a = 1; a < ac; ++a) { std::vector<float> A, V; const std::string s = av[a]; if (s.substr(s.size() - 4) == ".bin") { FILE* f = fopen(av[a], "rb"); _fseeki64(f, 0, SEEK_END); A.resize(_ftelli64(f) / 4); rewind(f); fread(A.data(), 4, A.size(), f); fclose(f); } else { FILE* f = fopen(av[a], "r"); float x; while (fscanf(f, "%f", &x) == 1) A.push_back(x); fclose(f); }
        for (size_t i = 0; i + 9 <= A.size(); i += 9) { const float* p = &A[i]; const ttu::vec3 c = ttu::cross({p[3] - p[0], p[4] - p[1], p[5] - p[2]}, {p[6] - p[0], p[7] - p[1], p[8] - p[2]}); if (c.x || c.y || c.z) V.insert(V.end(), p, p + 9); }
        const u32 n = (u32)(V.size() / 9); std::vector<Bx> T(n); for (u32 i = 0; i < n; ++i) for (int c = 0; c < 9; ++c) { T[i].l[c % 3] = std::min(T[i].l[c % 3], V[9 * (size_t)i + c]); T[i].h[c % 3] = std::max(T[i].h[c % 3], V[9 * (size_t)i + c]); }
        const auto S = optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD); setGrid(T); Bx b; for (auto& t : T) b.add(t); kSz = 0; for (int k = 0; k < 3; ++k) { kLo[k] = b.l[k]; kHi[k] = b.h[k]; kSz = std::max(kSz, b.h[k] - b.l[k]); } int N = 0; for (auto& e : S) N += e.n >= 2; tot.push_back(N);
        std::vector<std::thread> th; std::atomic<int> next{0}; for (auto& r : res) r.push_back(-1); for (int w = 0; w < 12; ++w) th.emplace_back([&] { for (int i; (i = next++) < (int)res.size();) { const int cf = i / 48, lf = i / 12 % 4, mf = i % 12; if (mf >= 8 && mf <= 10 && cf) continue; const auto x = hier(T, mk(T, 21, cf, lf, mf), {8, 8, 16, 6, 0, 0, false, 0, 0, 21}).sets(); int M = 0; for (auto& e : S) if (e.n >= 2) M += !x.count(e.h); res[i].back() = M; } }); for (auto& t : th) t.join(); }
    std::vector<std::pair<int, int>> o; for (int i = 0; i < (int)res.size(); ++i) { int s = 0; for (int x : res[i]) s += x; if (res[i][0] >= 0) o.push_back({s, i}); } std::sort(o.begin(), o.end()); printf("groups per scene:"); for (int t : tot) printf(" %d", t); printf("\ncentre lo map : misses\n"); for (size_t j = 0; j < o.size() && j < 30; ++j) { const int i = o[j].second; printf("  %d %d %2d :", i / 48, i / 12 % 4, i % 12); for (int x : res[i]) printf(" %d", x); printf("\n"); }
}
