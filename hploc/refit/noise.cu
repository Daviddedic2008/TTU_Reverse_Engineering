// noise: three point-like triangles per cell; when is the pair fast build makes NOT the one of smallest union area?
#define ALGO_LIB
#include "algo.cu"
#include <map>
#include <random>
int main(int ac, char** av) {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); const int G = 16, cells = G * G * G; const float w = 1.0f / G;
    std::map<std::string, std::map<int, std::pair<int, int>>> tab; auto add = [&](const char* t, int k, bool ok) { auto& x = tab[t][k]; ++x.first; x.second += ok; };
    for (int seed = 0; seed < 12; ++seed) { std::mt19937 g(seed); std::uniform_real_distribution<float> U(0, 1); std::vector<float> V;
        for (int c = 0; c < cells; ++c) { const int id[3] = {c % G, c / G % G, c / G / G}; for (int i = 0; i < 3; ++i) { float p[3]; for (int k = 0; k < 3; ++k) p[k] = (id[k] + 0.3f + 0.4f * U(g)) * w; for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(p[k] + (U(g) - 0.5f) * 1e-4f * w); } }
        for (int q = 0; q < 2; ++q) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(q ? (v == k ? 1 - 1e-4f : 1.0f) : (v == k ? 1e-4f : 0.0f));
        std::vector<Bx> T(V.size() / 9); for (size_t i = 0; i < V.size(); ++i) { Bx& b = T[i / 9]; b.l[i % 3] = std::min(b.l[i % 3], V[i]); b.h[i % 3] = std::max(b.h[i % 3], V[i]); }
        const auto o = order(V, T, Key{false, 2, false, 0, 20, false}); std::vector<u32> rank(T.size()); for (u32 i = 0; i < o.size(); ++i) rank[o[i].second] = i;
        Wide W; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); std::vector<std::vector<u32>> mem(W.par.size()); std::vector<int> leaf(W.par.size(), 1); for (int p : W.par) if (p >= 0) leaf[p] = 0;
        for (u32 t = 0; t < W.at.size(); ++t) for (int x = W.at[t]; x >= 0; x = W.par[x]) if (W.n[x] == 2) mem[x].push_back(t);
        for (size_t x = 0; x < mem.size(); ++x) { auto& m = mem[x]; if (m.size() != 2 || m[0] / 3 != m[1] / 3 || m[0] / 3 >= (u32)cells) continue; const u32 b = m[0] / 3 * 3, lone = 3 * b + 3 - m[0] - m[1]; float a[3]; for (int l = 0; l < 3; ++l) a[l] = uni(T[b + (l + 1) % 3], T[b + (l + 2) % 3]).area();
            const int best = a[0] <= a[1] && a[0] <= a[2] ? 0 : a[1] <= a[2] ? 1 : 2; float s2 = FLT_MAX; for (int l = 0; l < 3; ++l) if (l != best) s2 = std::min(s2, a[l]); const bool ok = b + best == lone;
            add("all", 0, ok); add("runner-up area / best area, x10 (log2 bins)", (int)(10 * std::min(4.f, log2f(s2 / a[best]))) / 5, ok); add("cell's rank mod 8", rank[b] / 3 % 8, ok); add("pair visible as a leaf (1) or node (0)", leaf[x], ok);
            u32 r[3] = {rank[b], rank[b + 1], rank[b + 2]}; std::sort(r, r + 3); const u64 x01 = o[r[0]].first ^ o[r[1]].first, x12 = o[r[1]].first ^ o[r[2]].first; const u32 bl = b + best; const int bp = rank[bl] == r[0] ? 2 : rank[bl] == r[2] ? 1 : 3;  // best pair: 1 first two, 2 last two, 3 outer
            const int lb = x01 < x12 ? 1 : 2; add("best pair is: Morton siblings 1, other neighbours 2, outer two 3", bp == lb ? 1 : bp == 3 ? 3 : 2, ok); if (!ok) { const u32 rl = rank[lone]; const int sp = rl == r[0] ? 2 : rl == r[2] ? 1 : 3; tab["wrong answers: made instead: siblings 1, neighbours 2, outer 3"][sp == lb ? 1 : sp == 3 ? 3 : 2].first++; }
            add("position of the first of the cell in the order, mod 2", r[0] % 2, ok); add("position mod 16", r[0] % 16, ok); }
    }
    for (auto& t : tab) { printf("%s:\n  ", t.first.c_str()); for (auto& x : t.second) printf(" %d: %.1f%% of %d |", x.first, 100.0 * x.second.second / x.second.first, x.second.first); printf("\n"); }
}
