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
int main() {  // one line per candidate of every root, for fitting: scene, kept/opened, features
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); int id = 0;
    for (int n : {193, 300, 420, 5000}) { auto F = scenes(n < 1000 ? 200 : 60, n, 444000 + 7 * n);
        for (auto& s : F) { Tree t = fastBuildModel(s.T); t.sets(); Cost c = costs(t); std::unordered_map<u64, int> at; for (int i = 0; i < (int)t.N.size(); ++i) at[t.N[i].h] = i; std::unordered_set<int> A; bool lost = false; for (size_t i = 1; i < s.W.par.size(); ++i) if (!s.W.par[i]) { auto f = at.find(s.S[i - 1].h); if (f == at.end()) lost = true; else A.insert(f->second); } if (lost || A.size() != 12) continue; ++id;
            const auto w = fastBuildCollapse(t); int hit = 0; for (int x : w[0].kid) hit += A.count(x);
            // smallest triangle index position below a node would be the Morton start: use the creation id and box instead
            std::function<void(int, int, const std::string&, bool)> go = [&](int x, int d, const std::string& p, bool in) { if (d > 5) return; const Nd& q = t.N[x]; const bool kept = A.count(x) > 0; const float A0 = t.N[t.root].b.area(); printf("%d %d %d %s %d %d %d %u %.7f %.7f %.7f %d %d\n", id, n, hit == 12, p.empty() ? "-" : p.c_str(), d, kept ? 1 : in ? 2 : 0, x - (int)t.N.size(), q.n, q.b.area() / A0, c.C[x] / A0, q.l < 0 ? -9.f : c.g[x] / A0, q.l < 0 ? 0 : q.l - (int)t.N.size(), q.l < 0 ? 0 : q.r - (int)t.N.size()); if (q.l >= 0) { go(q.l, d + 1, p + "0", in || kept); go(q.r, d + 1, p + "1", in || kept); } }; go(t.root, 0, "", false); } }
}
#endif
