// exact: random scenes; how many of them our model reproduces completely, for many variants of the small details.
#define ALGO_LIB
#include "algo.cu"
#include "hier.hpp"
#include <unordered_map>
#include <map>
#include <array>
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
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx));
    for (int n : {193, 300, 420, 5000}) { auto F = scenes(n < 1000 ? 200 : 30, n, 444000 + 7 * n); int shown = 0; std::map<std::string, std::array<int, 3>> H;
        for (auto& s : F) { Tree t = fastBuildModel(s.T); t.sets(); Cost c = costs(t); std::unordered_map<u64, int> at; for (int i = 0; i < (int)t.N.size(); ++i) at[t.N[i].h] = i; std::unordered_set<int> A; bool lost = false; for (size_t i = 1; i < s.W.par.size(); ++i) if (!s.W.par[i]) { auto f = at.find(s.S[i - 1].h); if (f == at.end()) lost = true; else A.insert(f->second); } if (lost || A.size() != 12) continue;
            // which node gives x its score
            std::function<std::pair<float, int>(int, int)> key = [&](int x, int h) -> std::pair<float, int> { if (t.N[x].l < 0) return {-FLT_MAX, x}; std::pair<float, int> r{c.g[x], x}; if (h > 0) for (int y : {t.N[x].l, t.N[x].r}) { auto q = key(y, h - 1); if (q.first > r.first) r = q; } return r; };
            // forced order: follow OptiX's set, always opening its best-scoring member; the first time a kept node beats every opening it still has to make is a contradiction
            struct It { int x, d; }; std::vector<It> k = {{t.N[t.root].l, 1}, {t.N[t.root].r, 1}}; bool bad = false; while (k.size() < 12) { int b = -1, w = -1; std::pair<float, int> qb, qw; for (int i = 0; i < (int)k.size(); ++i) { if (t.N[k[i].x].l < 0 || k[i].d >= 5) continue; auto q = key(k[i].x, 4 - k[i].d); if (A.count(k[i].x)) { if (w < 0 || q.first > qw.first) { w = i; qw = q; } } else if (b < 0 || q.first > qb.first) { b = i; qb = q; } } if (b < 0) { printf("odd\n"); break; }
                if (w >= 0 && qw.first > qb.first) { bad = true; auto desc = [&](int v) { const Nd& d = t.N[v]; char z[200]; auto sd = [&](int y) { return std::string(c.leaf[y] ? "leaf" : t.N[y].n <= 12 ? "small" : "wide"); }; std::string a = sd(d.l), b2 = sd(d.r); if (b2 < a) std::swap(a, b2); snprintf(z, 200, "%s=%s+%s", sd(v).c_str(), a.c_str(), b2.c_str()); return std::string(z); }; ++H[desc(qw.second)][0]; ++H[desc(qb.second)][1];
                    if (shown++ < 16) printf("n %d slots left %zu: OptiX kept d%d n%u (own %.4f, key %.4f from n%u=%u|%u %s) and opened d%d n%u (own %.4f, key %.4f from n%u=%u|%u %s)\n", n, 12 - k.size(), k[w].d, t.N[k[w].x].n, c.g[k[w].x], qw.first, t.N[qw.second].n, t.N[t.N[qw.second].l].n, t.N[t.N[qw.second].r].n, desc(qw.second).c_str(), k[b].d, t.N[k[b].x].n, c.g[k[b].x], qb.first, t.N[qb.second].n, t.N[t.N[qb.second].l].n, t.N[t.N[qb.second].r].n, desc(qb.second).c_str()); break; }
                { const Nd& d = t.N[qb.second]; std::string a = c.leaf[d.l] ? "leaf" : t.N[d.l].n <= 12 ? "small" : "wide", b2 = c.leaf[d.r] ? "leaf" : t.N[d.r].n <= 12 ? "small" : "wide"; if (b2 < a) std::swap(a, b2); ++H[std::string(c.leaf[qb.second] ? "leaf" : d.n <= 12 ? "small" : "wide") + "=" + a + "+" + b2][2]; }
                It x = k[b]; k[b] = {t.N[x.x].l, x.d + 1}; k.push_back({t.N[x.x].r, x.d + 1}); } (void)bad; }
        printf("n %d: node giving the score [kept too high, opened too low, opened without trouble]\n", n); for (auto& h : H) printf("   %-22s %4d %4d %5d\n", h.first.c_str(), h.second[0], h.second[1], h.second[2]); }
}
#endif
