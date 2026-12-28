// exact: random scenes; how many of them our model reproduces completely, for many variants of the small details.
#define ALGO_LIB
#include "algo.cu"
#include "hier.hpp"
#include <unordered_map>
#include <map>
#include <functional>
#include <string>
#include <set>
#include <random>
struct Sc { std::vector<float> V; std::vector<Bx> T; std::vector<Set> S; std::vector<std::pair<u64, u32>> o; Wide W; };
static std::vector<Sc> scenes(int count, int n, int base = 7) { std::vector<Sc> r(count); for (int seed = 0; seed < count; ++seed) { Sc& s = r[seed]; std::mt19937 g(seed + base); std::uniform_real_distribution<float> U(0, 1); const float sz = 0.3f / cbrtf((float)n); for (int i = 0; i < n; ++i) { const float p[3] = {U(g), U(g), U(g)}; for (int v = 0; v < 9; ++v) s.V.push_back(p[v % 3] + sz * (U(g) - 0.5f)); }
        s.T.resize(n); for (int i = 0; i < n; ++i) for (int c = 0; c < 9; ++c) { s.T[i].l[c % 3] = std::min(s.T[i].l[c % 3], s.V[9 * i + c]); s.T[i].h[c % 3] = std::max(s.T[i].h[c % 3], s.V[9 * i + c]); } s.S = optixSets(s.V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &s.W); setGrid(s.T); s.o = keys(s.T, 21, 6); } return r; }
static void rateModel(const char* nm, std::vector<Sc>& C) { int perfect = 0, whole = 0; long long miss = 0, tot = 0, sh = 0, so = 0, nn = 0, no = 0; for (auto& s : C) { Tree t = fastBuildModel(s.T); const auto x = t.sets(); int m = 0; for (auto& q : s.S) if (q.n >= 2) { ++tot; m += !x.count(q.h); } perfect += !m; miss += m; const WCheck c = compareWide(s.S, s.W, t); whole += c.same(); sh += c.shared; so += c.sharedOk; nn += c.nodes; no += c.nodesOk; } printf("%-30s perfect scenes %d of %zu, groups missed %lld of %lld, identical wide trees %d, wide nodes %lld same %lld, shared %lld same %lld\n", nm, perfect, C.size(), miss, tot, whole, nn, no, sh, so); fflush(stdout); }
static void rate(const char* nm, std::vector<Sc>& C, const Cfg& g) { int perfect = 0, miss = 0, tot = 0; for (auto& s : C) { setGrid(s.T); const auto x = hier(s.T, s.o, g).sets(); int m = 0; for (auto& q : s.S) if (q.n >= 2) { ++tot; m += !x.count(q.h); } perfect += !m; miss += m; } printf("%-46s perfect scenes %d of %zu, groups missed %d of %d\n", nm, perfect, C.size(), miss, tot); fflush(stdout); }
#ifndef EXACT_LIB
int main() {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); int shown = 0;
    for (int n : {193, 300, 1000}) { auto F = scenes(n < 1000 ? 200 : 60, n, 333000 + 7 * n); int bad = 0, okTot = 0, fixB[7] = {}; long long altB[7] = {}, tries[7] = {}, altG[7] = {}, triesG[7] = {};
        for (auto& s : F) { Tree t = fastBuildModel(s.T); t.sets(); std::unordered_map<u64, int> at; for (int i = 0; i < (int)t.N.size(); ++i) at[t.N[i].h] = i; std::unordered_set<int> A; bool lost = false; for (size_t i = 1; i < s.W.par.size(); ++i) if (!s.W.par[i]) { auto f = at.find(s.S[i - 1].h); if (f == at.end()) lost = true; else A.insert(f->second); } if (lost) continue;
            auto rootOk = [&](Tree& q) { const auto w = fastBuildCollapse(q); if (w[0].kid.size() != A.size()) return false; for (int x : w[0].kid) if (!A.count(x)) return false; return true; }; const bool good = rootOk(t); good ? ++okTot : ++bad;
            for (int kk = 4; kk <= 6; ++kk) { std::vector<int> C = {t.root}; while ((int)C.size() < kk) { int b = 0; for (int i = 1; i < (int)C.size(); ++i) if (C[i] > C[b]) b = i; const int v = C[b]; if (t.N[v].l < 0) break; C[b] = t.N[v].l; C.push_back(t.N[v].r); }
                Tree q = t; const int base = (int)q.N.size(); int hit = 0; std::set<std::string> seen; std::vector<std::string> how; std::vector<std::string> nm; for (int i = 0; i < kk; ++i) nm.push_back(std::string(1, 'a' + i));
                std::function<void(std::vector<int>, std::vector<std::string>)> go = [&](std::vector<int> c, std::vector<std::string> z) { if (c.size() == 1) { if (!seen.insert(z[0]).second) return; q.root = c[0]; ++(good ? triesG : tries)[kk]; if (rootOk(q)) { ++hit; how.push_back(z[0]); } return; } for (size_t i = 0; i < c.size(); ++i) for (size_t j = i + 1; j < c.size(); ++j) { Nd d; d.l = c[i]; d.r = c[j]; q.N.push_back(d); q.fix((int)q.N.size() - 1); const std::string x = z[i] < z[j] ? "(" + z[i] + z[j] + ")" : "(" + z[j] + z[i] + ")"; auto c2 = c; auto z2 = z; c2[i] = (int)q.N.size() - 1; z2[i] = x; c2.erase(c2.begin() + j); z2.erase(z2.begin() + j); go(c2, z2); q.N.resize(q.N.size() - 1); } }; if (kk < 6 || !good) go(C, nm); (void)base;
                if (good) altG[kk] += hit; else { fixB[kk] += hit > 0; altB[kk] += hit; }
                if (!good && kk == 4 && hit && shown < 14) { ++shown; std::unordered_map<int, std::string> lab; for (int i = 0; i < kk; ++i) lab[C[i]] = nm[i]; std::function<std::string(int)> str = [&](int x) -> std::string { if (lab.count(x)) return lab[x]; auto l = str(t.N[x].l), r = str(t.N[x].r); return l < r ? "(" + l + r + ")" : "(" + r + l + ")"; }; printf("n %d ours %s, fits:", n, str(t.root).c_str()); for (auto& h : how) printf(" %s", h.c_str()); Bx S; for (auto& b : s.T) S.add(b); printf("\n"); for (int i = 0; i < kk; ++i) { const Bx& b = t.N[C[i]].b; printf("   %s n%-4u centre %.3f %.3f %.3f area %.3f\n", nm[i].c_str(), t.N[C[i]].n, .5 * (b.l[0] + b.h[0]), .5 * (b.l[1] + b.h[1]), .5 * (b.l[2] + b.h[2]), b.area()); } } } }
        printf("n %d: roots right %d, wrong %d;", n, okTot, bad); for (int kk = 4; kk <= 6; ++kk) printf(" top %d: %d wrong ones fixable (%.1f%% of trees fit; for right ones %.1f%%);", kk, fixB[kk], 100.0 * altB[kk] / std::max(1ll, tries[kk]), 100.0 * altG[kk] / std::max(1ll, triesG[kk])); puts(""); fflush(stdout); }
}
#endif
