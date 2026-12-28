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
int main() {  // for every node OptiX could open at the root (depth 1-4): blocked (kept although its own saving beats the lowest it opened) or opened, with shape measures
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx));
    for (int n : {193, 240, 300, 360, 420, 500, 600, 800, 1000, 1500, 2000, 3000, 4000, 5000, 7000, 10000}) { auto F = scenes(n < 700 ? 200 : 60, n, 444000 + 7 * n); 
        for (auto& s : F) { Tree t = fastBuildModel(s.T); t.sets(); Cost c = costs(t); std::unordered_map<u64, int> at; for (int i = 0; i < (int)t.N.size(); ++i) at[t.N[i].h] = i; std::unordered_set<int> A; bool lost = false; for (size_t i = 1; i < s.W.par.size(); ++i) if (!s.W.par[i]) { auto f = at.find(s.S[i - 1].h); if (f == at.end()) lost = true; else A.insert(f->second); } if (lost || A.size() != 12) continue;
            const auto w = fastBuildCollapse(t); std::unordered_map<int, const WNode*> own; for (auto& x : w) own[x.node] = &x; std::vector<int> H(t.N.size(), 0); std::function<int(int)> ht = [&](int x) -> int { return t.N[x].l < 0 ? 0 : H[x] = 1 + std::max(ht(t.N[x].l), ht(t.N[x].r)); }; ht(t.root); std::function<int(int)> wh = [&](int x) -> int { if (c.leaf[x]) return 0; auto f = own.find(x); if (f == own.end()) return -1; int m = 0; for (size_t j = 0; j < f->second->kid.size(); ++j) if (!f->second->leaf[j]) m = std::max(m, wh(f->second->kid[j])); return m + 1; };
            // the lowest own saving that decided an opening: every opened node with an opened child is excluded unless its own saving is the reason
            std::vector<std::pair<int, int>> op, kp; std::function<void(int, int)> go = [&](int x, int d) { if (A.count(x)) { if (t.N[x].l >= 0 && d < 5) kp.push_back({x, d}); return; } if (d) op.push_back({x, d}); go(t.N[x].l, d + 1); go(t.N[x].r, d + 1); }; go(t.root, 0);
            std::function<float(int, int)> key = [&](int x, int h) -> float { float g = t.N[x].l < 0 ? -9 : c.g[x]; if (h > 0 && t.N[x].l >= 0) g = std::max(g, std::max(key(t.N[x].l, h - 1), key(t.N[x].r, h - 1))); return g; };
            float lo = 1e9; for (auto& o : op) lo = std::min(lo, key(o.first, 4 - o.second)); const float A0 = t.N[t.root].b.area();
            auto put = [&](int st, int x, int d) { const Nd& q = t.N[x]; const int l = q.l, r = q.r; printf("%d %d %d %u %d %d %d %d %d %d %u %u %.6f %.6f %d %d\n", n, st, d, q.n, H[x], H[l], H[r], c.leaf[x], c.leaf[l], c.leaf[r], t.N[l].n, t.N[r].n, c.g[x] / A0, lo / A0, wh(l), wh(r)); };
            for (auto& o : op) if (c.g[o.first] >= lo) put(1, o.first, o.second); for (auto& o : kp) if (c.g[o.first] > lo * 1.0001f) put(0, o.first, o.second); } }
}
#endif
