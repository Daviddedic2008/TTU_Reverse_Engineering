// exact: random scenes; how many of them our model reproduces completely, for many variants of the small details.
#define ALGO_LIB
#include "algo.cu"
#include "hier.hpp"
#include <unordered_map>
#include <map>
#include <string>
#include <set>
#include <random>
struct Sc { std::vector<float> V; std::vector<Bx> T; std::vector<Set> S; std::vector<std::pair<u64, u32>> o; Wide W; };
static std::vector<Sc> scenes(int count, int n, int base = 7) { std::vector<Sc> r(count); for (int seed = 0; seed < count; ++seed) { Sc& s = r[seed]; std::mt19937 g(seed + base); std::uniform_real_distribution<float> U(0, 1); const float sz = 0.3f / cbrtf((float)n); for (int i = 0; i < n; ++i) { const float p[3] = {U(g), U(g), U(g)}; for (int v = 0; v < 9; ++v) s.V.push_back(p[v % 3] + sz * (U(g) - 0.5f)); }
        s.T.resize(n); for (int i = 0; i < n; ++i) for (int c = 0; c < 9; ++c) { s.T[i].l[c % 3] = std::min(s.T[i].l[c % 3], s.V[9 * i + c]); s.T[i].h[c % 3] = std::max(s.T[i].h[c % 3], s.V[9 * i + c]); } s.S = optixSets(s.V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &s.W); setGrid(s.T); s.o = keys(s.T, 21, 6); } return r; }
static void rateModel(const char* nm, std::vector<Sc>& C) { int perfect = 0, whole = 0; long long miss = 0, tot = 0, sh = 0, so = 0, nn = 0, no = 0; for (auto& s : C) { Tree t = fastBuildModel(s.T); const auto x = t.sets(); int m = 0; for (auto& q : s.S) if (q.n >= 2) { ++tot; m += !x.count(q.h); } perfect += !m; miss += m; const WCheck c = compareWide(s.S, s.W, t); whole += c.same(); sh += c.shared; so += c.sharedOk; nn += c.nodes; no += c.nodesOk; } printf("%-30s perfect scenes %d of %zu, groups missed %lld of %lld, identical wide trees %d, wide nodes %lld same %lld, shared %lld same %lld\n", nm, perfect, C.size(), miss, tot, whole, nn, no, sh, so); fflush(stdout); }
static void rate(const char* nm, std::vector<Sc>& C, const Cfg& g) { int perfect = 0, miss = 0, tot = 0; for (auto& s : C) { setGrid(s.T); const auto x = hier(s.T, s.o, g).sets(); int m = 0; for (auto& q : s.S) if (q.n >= 2) { ++tot; m += !x.count(q.h); } perfect += !m; miss += m; } printf("%-46s perfect scenes %d of %zu, groups missed %d of %d\n", nm, perfect, C.size(), miss, tot); fflush(stdout); }
#ifndef EXACT_LIB

struct Rt { std::set<u64> kids; std::set<u64> all; };
static Rt look(const std::vector<float>& V) { Wide W; auto S = optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); Rt r; for (size_t i = 1; i < W.par.size(); ++i) { if (!W.par[i]) r.kids.insert(S[i - 1].h); r.all.insert(S[i - 1].h); } return r; }
int main() {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx));
    for (int n : {193, 300, 420, 1000, 5000}) { auto F = scenes(40, n, 444000 + 7 * n); int bad = 0, varB = 0, varG = 0, allv = 0, hitB = 0, scl = 0, sclB = 0, goodN = 0; double share = 0;
        for (auto& s : F) { Tree t = fastBuildModel(s.T); t.sets(); const auto w = fastBuildCollapse(t); std::set<u64> M; for (int x : w[0].kid) M.insert(t.N[x].h); std::map<std::set<u64>, int> seen; std::set<std::set<u64>> alls; int m = 0; const int reps = 12; for (int r = 0; r < reps; ++r) { Rt q = look(s.V); ++seen[q.kids]; alls.insert(q.all); m += q.kids == M; }
            Wide W; auto S = s.S; std::set<u64> K; for (size_t i = 1; i < s.W.par.size(); ++i) if (!s.W.par[i]) K.insert(s.S[i - 1].h); const bool g = K == M; g ? ++goodN : ++bad; (g ? varG : varB) += seen.size() > 1; allv += alls.size() > 1; if (!g) { hitB += m > 0; share += (double)m / reps; }
            auto V2 = s.V; for (float& f : V2) f *= 4; Rt q = look(V2); scl += q.kids == K; }
        printf("n %d: model root right %d, wrong %d | 12 rebuilds of the same input: root changes on %d right and %d wrong ones, whole tree changes on %d of 40 | wrong ones where some rebuild equals the model %d (average share %.0f%%) | same root after scaling by 4: %d\n", n, goodN, bad, varG, varB, allv, hitB, bad ? 100 * share / bad : 0., scl); fflush(stdout); }
}
#endif
