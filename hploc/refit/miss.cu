// miss: random scenes of 256 triangles; for each group our model misses, the LBVH range it comes from and what each side has.
#define ALGO_LIB
#include "algo.cu"
#include "hier.hpp"
#include <random>
#include <map>
int main(int ac, char** av) {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); gStop = 1; gPlace = 5; int shown = 0, tot = 0, miss = 0; std::map<int, std::array<int, 2>> by;
    for (int seed = 0; seed < 200; ++seed) { const int n = 256; std::mt19937 g(seed + 7); std::uniform_real_distribution<float> U(0, 1); std::vector<float> V; const float sz = 0.3f / cbrtf((float)n); for (int i = 0; i < n; ++i) { const float p[3] = {U(g), U(g), U(g)}; for (int v = 0; v < 9; ++v) V.push_back(p[v % 3] + sz * (U(g) - 0.5f)); }
        std::vector<Bx> T(n); for (int i = 0; i < n; ++i) for (int c = 0; c < 9; ++c) { T[i].l[c % 3] = std::min(T[i].l[c % 3], V[9 * i + c]); T[i].h[c % 3] = std::max(T[i].h[c % 3], V[9 * i + c]); }
        Wide W; const auto S = optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); setGrid(T); const auto o = order(V, T, Key{false, 2, false, 0, 20, false}); std::vector<int> rk(n); for (int i = 0; i < n; ++i) rk[o[i].second] = i; const Tree t = hier(T, o, {8, 8, 16, 6, 0, 0, false, 0, 0, 20}); auto t2 = t; const auto x = t2.sets();
        std::vector<std::vector<int>> mem(W.par.size()); for (int i = 0; i < n; ++i) for (int a = W.at[i]; a >= 0; a = W.par[a]) mem[a].push_back(rk[i]);
        for (auto& m : mem) { if (m.size() < 2 || m.size() >= (size_t)n) continue; ++tot; u64 h = 0; for (int r : m) h += mixh(o[r].second); const bool ok = x.count(h) > 0; ++by[(int)m.size()][ok]; if (ok) continue; ++miss; if (shown < 14 && m.size() <= 6) { ++shown; std::sort(m.begin(), m.end()); printf("seed %d group of ranks:", seed); for (int r : m) printf(" %d", r); printf("\n"); for (int r : m) { std::function<bool(int, std::vector<int>&)> path = [&](int i, std::vector<int>& p) -> bool { if (i == (int)o[r].second) return true; if (t.N[i].l < 0) return false; if (path(t.N[i].l, p) || path(t.N[i].r, p)) { p.push_back(i); return true; } return false; }; std::vector<int> p; path(t.root, p); printf("    rank %d, our parents:", r); for (size_t k = 0; k < p.size() && k < 3; ++k) { std::vector<int> q; std::function<void(int)> w = [&](int i) { if (t.N[i].l < 0) q.push_back(rk[i]); else { w(t.N[i].l); w(t.N[i].r); } }; w(p[k]); std::sort(q.begin(), q.end()); printf(" {"); for (int a : q) printf(" %d", a); printf(" }"); } printf("\n"); } } } }
    printf("missed %d of %d\n", miss, tot); for (auto& e : by) if (e.second[0]) printf(" size %d: %d of %d\n", e.first, e.second[0], e.second[0] + e.second[1]);
}
