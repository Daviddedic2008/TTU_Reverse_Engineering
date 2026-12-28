// exact: random scenes; how many of them our model reproduces completely, for many variants of the small details.
#define ALGO_LIB
#include "algo.cu"
#include "hier.hpp"
#include <unordered_map>
#include <map>
#include <string>
#include <functional>
#include <random>
struct Sc { std::vector<float> V; std::vector<Bx> T; std::vector<Set> S; std::vector<std::pair<u64, u32>> o; Wide W; };
static std::vector<Sc> scenes(int count, int n, int base = 7) { std::vector<Sc> r(count); for (int seed = 0; seed < count; ++seed) { Sc& s = r[seed]; std::mt19937 g(seed + base); std::uniform_real_distribution<float> U(0, 1); const float sz = 0.3f / cbrtf((float)n); for (int i = 0; i < n; ++i) { const float p[3] = {U(g), U(g), U(g)}; for (int v = 0; v < 9; ++v) s.V.push_back(p[v % 3] + sz * (U(g) - 0.5f)); }
        s.T.resize(n); for (int i = 0; i < n; ++i) for (int c = 0; c < 9; ++c) { s.T[i].l[c % 3] = std::min(s.T[i].l[c % 3], s.V[9 * i + c]); s.T[i].h[c % 3] = std::max(s.T[i].h[c % 3], s.V[9 * i + c]); } s.S = optixSets(s.V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &s.W); setGrid(s.T); s.o = keys(s.T, 21, 6); } return r; }
static void rateModel(const char* nm, std::vector<Sc>& C) { int perfect = 0, whole = 0; long long miss = 0, tot = 0, sh = 0, so = 0, nn = 0, no = 0; for (auto& s : C) { Tree t = fastBuildModel(s.T); const auto x = t.sets(); int m = 0; for (auto& q : s.S) if (q.n >= 2) { ++tot; m += !x.count(q.h); } perfect += !m; miss += m; const WCheck c = compareWide(s.S, s.W, t); whole += c.same(); sh += c.shared; so += c.sharedOk; nn += c.nodes; no += c.nodesOk; } printf("%-30s perfect scenes %d of %zu, groups missed %lld of %lld, identical wide trees %d, wide nodes %lld same %lld, shared %lld same %lld\n", nm, perfect, C.size(), miss, tot, whole, nn, no, sh, so); fflush(stdout); }
static void rate(const char* nm, std::vector<Sc>& C, const Cfg& g) { int perfect = 0, miss = 0, tot = 0; for (auto& s : C) { setGrid(s.T); const auto x = hier(s.T, s.o, g).sets(); int m = 0; for (auto& q : s.S) if (q.n >= 2) { ++tot; m += !x.count(q.h); } perfect += !m; miss += m; } printf("%-46s perfect scenes %d of %zu, groups missed %d of %d\n", nm, perfect, C.size(), miss, tot); fflush(stdout); }
#ifndef EXACT_LIB

struct Cost { std::vector<float> C, g; std::vector<char> leaf; };
// costs and single savings, using the known rule for every node
static Cost costs(Tree& t) { std::vector<int> ord, st = {t.root}; while (!st.empty()) { int v = st.back(); st.pop_back(); ord.push_back(v); if (t.N[v].l >= 0) { st.push_back(t.N[v].l); st.push_back(t.N[v].r); } }
    const auto w = fastBuildCollapse(t); std::unordered_map<int, const WNode*> own; for (auto& x : w) own[x.node] = &x; const size_t m = t.N.size(); Cost c; c.C.assign(m, 0); c.g.assign(m, -FLT_MAX); c.leaf.assign(m, 1); std::vector<std::vector<float>> K(m, std::vector<float>(4, -FLT_MAX));
    for (size_t z = ord.size(); z--;) { int v = ord[z]; const Nd& d = t.N[v]; const float A = d.b.area(); c.C[v] = d.n <= 16 ? 0.125f * A * d.n : FLT_MAX; if (d.l < 0) continue;
        if (d.n > 8) { struct It { int x, d; }; std::vector<It> k = {{d.l, 1}, {d.r, 1}}; while (k.size() < 12) { int b = -1; float bk = 0; for (int i = 0; i < (int)k.size(); ++i) { if (t.N[k[i].x].l < 0 || (d.n > 12 && k[i].d >= 5)) continue; float s = d.n <= 12 ? 0 : K[k[i].x][4 - k[i].d]; if (b < 0 || s > bk || (s == bk && k[i].d < k[b].d)) { b = i; bk = s; } } if (b < 0) break; It x = k[b]; k[b] = {t.N[x.x].l, x.d + 1}; k.insert(k.begin() + b + 1, {t.N[x.x].r, x.d + 1}); } float s = A; for (auto& x : k) s += c.C[x.x]; c.leaf[v] = c.C[v] <= s; c.C[v] = std::min(c.C[v], s); }
        c.g[v] = c.C[v] - c.C[d.l] - c.C[d.r]; K[v][0] = c.g[v]; for (int i = 1; i < 4; ++i) K[v][i] = std::max(c.g[v], std::max(K[d.l][i - 1], K[d.r][i - 1])); } return c; }
int main() {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); std::map<std::string, std::pair<int, int>> sc; int shown = 0;
    for (int n : {193, 300, 1000, 5000}) { auto F = scenes(n < 1000 ? 150 : 60, n, 555000 + 7 * n); std::map<std::string, int> good; int N = 0, bot = 0, botN = 0;
        for (auto& s : F) { Tree t = fastBuildModel(s.T); t.sets(); Cost c = costs(t); std::unordered_map<u64, int> at; for (int i = 0; i < (int)t.N.size(); ++i) at[t.N[i].h] = i; std::unordered_set<int> A; bool bad = false; for (size_t i = 1; i < s.W.par.size(); ++i) if (!s.W.par[i]) { auto f = at.find(s.S[i - 1].h); if (f == at.end()) bad = true; else A.insert(f->second); } if (bad) continue; ++N;
            std::function<float(int, int)> key = [&](int x, int h) { return t.N[x].l < 0 ? -FLT_MAX : h <= 0 ? c.g[x] : std::max(c.g[x], std::max(key(t.N[x].l, h - 1), key(t.N[x].r, h - 1))); };
            auto run = [&](int cap, int look, int mode, bool pr) { struct It { int x, d; }; std::vector<It> k = {{t.N[t.root].l, 1}, {t.N[t.root].r, 1}}; while (k.size() < 12) { int b = -1; float bk = 0; for (int i = 0; i < (int)k.size(); ++i) { if (t.N[k[i].x].l < 0 || k[i].d >= cap) continue; float q = mode == 2 ? t.N[k[i].x].b.area() : key(k[i].x, mode ? look : std::min(look, cap - 1 - k[i].d)); if (b < 0 || q > bk || (q == bk && k[i].d < k[b].d)) { b = i; bk = q; } } if (b < 0) break; It x = k[b]; if (pr) printf("   open d%d n%u own %.4f key %.4f%s\n", x.d, t.N[x.x].n, c.g[x.x], bk, A.count(x.x) ? "  <- OptiX keeps this" : ""); k[b] = {t.N[x.x].l, x.d + 1}; k.push_back({t.N[x.x].r, x.d + 1}); } int ok = 0; for (auto& x : k) ok += A.count(x.x); if (pr) for (auto& x : k) if (!A.count(x.x)) printf("   we keep d%d n%u own %.4f key %.4f\n", x.d, t.N[x.x].n, c.g[x.x], key(x.x, std::max(0, 4 - x.d))); return ok == (int)k.size() && ok == (int)A.size(); };
            const bool ok = run(5, 9, 0, false); for (int cap = 3; cap <= 9; ++cap) { good["cap " + std::to_string(cap) + " reachable"] += run(cap, 9, 0, false); for (int l = 0; l < 6; ++l) good["cap " + std::to_string(cap) + " look " + std::to_string(l) + " unlimited"] += run(cap, l, 1, false); good["cap " + std::to_string(cap) + " area"] += run(cap, 0, 2, false); }
            double ours = 0, th = 0; if (!ok && n >= 300 && shown++ < 5) { for (int x : A) th += c.C[x]; printf("n %d, root area %.4f, OptiX cost %.4f, %zu children\n", n, t.N[t.root].b.area(), th, A.size()); run(5, 9, 0, true); } }
        std::vector<std::pair<int, std::string>> o; for (auto& x : good) o.push_back({x.second, x.first}); std::sort(o.rbegin(), o.rend()); printf("n %d: %d roots;", n, N); for (int i = 0; i < 6; ++i) printf(" %s: %d;", o[i].second.c_str(), o[i].first); printf(" standard: %d\n", good["cap 5 reachable"]); }
}
#endif
