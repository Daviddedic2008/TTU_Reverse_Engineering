// cells: one scene of 16^3 isolated grid cells, each with n random triangles = thousands of tiny independent builds in one.
// For each n: share of OptiX fast build's groups inside a cell that a candidate algorithm also makes, and share of cells with every group right.
#define ALGO_LIB
#include "algo.cu"
#include "hier.hpp"
#include <map>
#include <unordered_map>
#include <random>
struct Scene { std::vector<float> V; std::vector<Bx> T; int cells, n; };
static Scene make(int n, int G, float spread, float size, int seed) {  // cells of the centred cube [0,1]^3
    std::mt19937 g(seed); std::uniform_real_distribution<float> U(0, 1); Scene s; s.n = n; s.cells = 0; const float w = 1.0f / G;
    for (int z = 0; z < G; ++z) for (int y = 0; y < G; ++y) for (int x = 0; x < G; ++x) { const int id[3] = {x, y, z}; if (x + y + z == 0 || x + y + z == 3 * (G - 1)) continue; ++s.cells;
        for (int i = 0; i < n; ++i) { float c[3]; for (int k = 0; k < 3; ++k) c[k] = (id[k] + 0.5f + (U(g) - 0.5f) * spread) * w; for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) s.V.push_back(c[k] + (U(g) - 0.5f) * size * w); } }
    for (int q = 0; q < 2; ++q) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) s.V.push_back(q ? (v == k ? 1 - 1e-3f * w : 1.0f) : (v == k ? 1e-3f * w : 0.0f));
    s.T.resize(s.V.size() / 9); for (size_t i = 0; i < s.V.size(); ++i) { Bx& b = s.T[i / 9]; b.l[i % 3] = std::min(b.l[i % 3], s.V[i]); b.h[i % 3] = std::max(b.h[i % 3], s.V[i]); } return s;
}
typedef std::function<Tree(const std::vector<Bx>&, const std::vector<std::pair<u64, u32>>&)> Algo;
struct Cand { std::string name; Algo f; };
int main(int ac, char** av) {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); const int G = 16;
    std::vector<Cand> C; auto H = [&](int tr, int tg, int R, int m = 0, int gr = 0) { return Algo([=](auto& T, auto& o) { return hier(T, o, Cfg{tr, tg, R, m, gr, 0, false, 0, 0, 20}); }); };
    C.push_back({"LBVH", [](auto& T, auto& o) { return lbvh(T, o); }});
    C.push_back({"TRBVH x3", [](auto& T, auto& o) { auto t = lbvh(T, o); trbvh(t, 3, false); return t; }});
    C.push_back({"top-down SAH", [](auto& T, auto& o) { return sah(T, 16); }});
    for (int R : {1, 2, 4, 8, 16, 64}) C.push_back({"PLOC r" + std::to_string(R), [=](auto& T, auto& o) { return ploc(T, o, R); }});
    C.push_back({"closest pair first (all)", H(1000, 1, 1000, 0, 1)});
    for (int t : {4, 8, 16, 32}) C.push_back({"H-PLOC r8 limit " + std::to_string(t), H(t, t, 8)});
    C.push_back({"H-PLOC r8 over 8 -> 4", H(8, 4, 8)}); C.push_back({"H-PLOC r8 over 16 -> 8", H(16, 8, 8)}); C.push_back({"H-PLOC r8 over 32 -> 16", H(32, 16, 8)});
    const int ns[] = {3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64}; std::vector<std::vector<float>> gm(C.size()), cm(C.size()); std::vector<std::map<int, int>> leafs;
    printf("%-26s", "groups matched % / cells right %, n ="); 
    for (int n : ns) { const Scene s = make(n, G, 0.95f, 0.15f, n); const auto S = optixSets(s.V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD); const auto o = order(s.V, s.T, Key{false, 2, false, 0, 20, false});
        std::unordered_map<u64, int> dummy; std::unordered_map<u64, u32> cellOf; std::map<int, int> lf; std::vector<int> own;  // group -> cell, by trying: rebuild from the wide tree
        Wide w; optixSets(s.V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &w); std::vector<std::vector<u32>> mem(w.par.size()); for (u32 t = 0; t < w.at.size(); ++t) for (int x = w.at[t]; x >= 0; x = w.par[x]) if (w.n[x] < (u32)n) mem[x].push_back(t);
        for (size_t x = 0; x < mem.size(); ++x) if (mem[x].size() >= 1 && w.n[x] < (u32)n) ++lf[(int)w.n[x]]; leafs.push_back(lf);
        for (size_t a = 0; a < C.size(); ++a) { long long N = 0, M = 0, ok = 0; std::vector<char> bad(s.cells, 0); std::vector<std::unordered_set<u64>> sets(s.cells);
            std::vector<std::vector<std::pair<u64, u32>>> oc(s.cells); for (auto& e : o) if (e.second / n < (u32)s.cells) oc[e.second / n].push_back({e.first, e.second % n});
            for (int c = 0; c < s.cells; ++c) { std::vector<Bx> T(s.T.begin() + (size_t)c * n, s.T.begin() + (size_t)(c + 1) * n); sets[c] = C[a].f(T, oc[c]).sets(); }
            for (auto& m : mem) if (m.size() >= 2) { const u32 c = m[0] / n; u64 h = 0; bool in = true; for (u32 t : m) { h += mixh(t % n); in &= t / n == c; } if (c >= (u32)s.cells) continue; ++N; const bool hit = in && sets[c].count(h); M += hit; if (!hit) bad[c] = 1; }
            for (char b : bad) ok += !b; gm[a].push_back(N ? 100.f * M / N : -1); cm[a].push_back(100.f * ok / s.cells); }
        printf(" %d", n); fflush(stdout); }
    printf("\n"); for (int k = 0; k < 2; ++k) { printf("%s\n%-26s", k ? "cells completely right %" : "groups matched %", "n ="); for (int n : ns) printf(" %5d", n); printf("\n"); for (size_t a = 0; a < C.size(); ++a) { printf("%-26s", C[a].name.c_str()); for (float x : (k ? cm : gm)[a]) printf(" %5.1f", x); printf("\n"); } }
    for (size_t i = 0; i < leafs.size(); ++i) { printf("n %d group sizes:", ns[i]); for (auto& x : leafs[i]) printf(" %d:%d", x.first, x.second); printf("\n"); }
}
