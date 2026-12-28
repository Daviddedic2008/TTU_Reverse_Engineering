// exact: random scenes; how many of them our model reproduces completely, for many variants of the small details.
#define ALGO_LIB
#include "algo.cu"
#include "hier.hpp"
#include <unordered_map>
#include <map>
#include <random>
struct Sc { std::vector<float> V; std::vector<Bx> T; std::vector<Set> S; std::vector<std::pair<u64, u32>> o; Wide W; };
static std::vector<Sc> scenes(int count, int n, int base = 7) { std::vector<Sc> r(count); for (int seed = 0; seed < count; ++seed) { Sc& s = r[seed]; std::mt19937 g(seed + base); std::uniform_real_distribution<float> U(0, 1); const float sz = 0.3f / cbrtf((float)n); for (int i = 0; i < n; ++i) { const float p[3] = {U(g), U(g), U(g)}; for (int v = 0; v < 9; ++v) s.V.push_back(p[v % 3] + sz * (U(g) - 0.5f)); }
        s.T.resize(n); for (int i = 0; i < n; ++i) for (int c = 0; c < 9; ++c) { s.T[i].l[c % 3] = std::min(s.T[i].l[c % 3], s.V[9 * i + c]); s.T[i].h[c % 3] = std::max(s.T[i].h[c % 3], s.V[9 * i + c]); } s.S = optixSets(s.V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &s.W); setGrid(s.T); s.o = keys(s.T, 21, 6); } return r; }
static void rateModel(const char* nm, std::vector<Sc>& C) { int perfect = 0, whole = 0; long long miss = 0, tot = 0, sh = 0, so = 0, nn = 0, no = 0; for (auto& s : C) { Tree t = fastBuildModel(s.T); const auto x = t.sets(); int m = 0; for (auto& q : s.S) if (q.n >= 2) { ++tot; m += !x.count(q.h); } perfect += !m; miss += m; const WCheck c = compareWide(s.S, s.W, t); whole += c.same(); sh += c.shared; so += c.sharedOk; nn += c.nodes; no += c.nodesOk; } printf("%-30s perfect scenes %d of %zu, groups missed %lld of %lld, identical wide trees %d, wide nodes %lld same %lld, shared %lld same %lld\n", nm, perfect, C.size(), miss, tot, whole, nn, no, sh, so); fflush(stdout); }
static void rate(const char* nm, std::vector<Sc>& C, const Cfg& g) { int perfect = 0, miss = 0, tot = 0; for (auto& s : C) { setGrid(s.T); const auto x = hier(s.T, s.o, g).sets(); int m = 0; for (auto& q : s.S) if (q.n >= 2) { ++tot; m += !x.count(q.h); } perfect += !m; miss += m; } printf("%-46s perfect scenes %d of %zu, groups missed %d of %d\n", nm, perfect, C.size(), miss, tot); fflush(stdout); }
#ifndef EXACT_LIB
int main() {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); const char* nm[] = {"to 8, then 1", "straight to 1", "straight, area only", "to 8, then area only", "straight, cheapest pair", "to 8, cheapest pair"};
    for (int n : {193, 300, 1000, 5000, 50000}) { auto F = scenes(n < 1000 ? 200 : n < 50000 ? 60 : 10, n, 333000 + 7 * n); for (int m = 0; m < 6; ++m) { gRoot = m; long long miss = 0, nn = 0, ok = 0; int whole = 0; for (auto& s : F) { Tree t = fastBuildModel(s.T); const auto x = t.sets(); for (auto& q : s.S) if (q.n >= 2) miss += !x.count(q.h); const WCheck c = compareWide(s.S, s.W, t); whole += c.same(); nn += c.nodes; ok += c.nodesOk; } printf("n %d, root %-24s groups missed %lld, identical trees %d of %zu, wide nodes %.3f%% (%lld wrong)\n", n, nm[m], miss, whole, F.size(), 100.0 * ok / nn, nn - ok); fflush(stdout); } }
}
#endif
