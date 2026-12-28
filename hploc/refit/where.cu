// where: one fixed triple in every cell; which cells pick which pair, and does any triangle appear twice in the tree?
#define MIXED_LIB
#include "mixed.cu"
#include <map>
int main() {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); const Tp t{{.072, .600, .300}, {0, .183, .300}, {.828, .407, .300}};
    for (double b : {.05, .09, .1, .12, .2, .4}) { const double x = b < .11 ? .3683 : b < .15 ? .365 : b < .3 ? .34 : .29; std::vector<float> V; for (int c = 0; c < cells; ++c) { const int id[3] = {c % G, c / G % G, c / G / G}; for (int i = 0; i < 3; ++i) { const double* p = i == 0 ? t.p : i == 1 ? t.q : t.s; for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back((float)((id[k] + 0.125 * ((i == 1 && k == 0 ? x : p[k]) + (v == k ? 0.5 : -0.5) * b)) * w)); } }
        for (int q = 0; q < 2; ++q) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(q ? (v == k ? 1 - 1e-4f : 1.0f) : (v == k ? 1e-4f : 0.0f));
        const u32 n = (u32)V.size() / 9; Wide W; const auto S = optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); u64 leafs = 0; std::vector<char> inner(W.par.size(), 0); for (int p : W.par) if (p >= 0) inner[p] = 1; for (size_t i = 0; i < W.n.size(); ++i) if (!inner[i]) leafs += W.n[i];
        std::vector<std::vector<u32>> mem(W.par.size()); for (u32 a = 0; a < W.at.size(); ++a) if (W.at[a] >= 0) mem[W.at[a]].push_back(a); int cnt[2] = {}; std::map<int, std::array<int, 2>> by[3], par; std::vector<char> what(cells, '.');
        for (auto& m : mem) if (m.size() == 2 && m[0] / 3 == m[1] / 3 && m[0] / 3 < (u32)cells) { const int c = m[0] / 3, s = m[0] % 3 + m[1] % 3; if (s == 2) continue; const int k = s == 3; ++cnt[k]; what[c] = k ? 'S' : 'p'; const int id[3] = {c % G, c / G % G, c / G / G}; for (int a = 0; a < 3; ++a) ++by[a][id[a]][k]; ++par[(id[0] & 1) | (id[1] & 1) << 1 | (id[2] & 1) << 2][k]; }
        printf("b %.2f: triangles %u, triangle entries in leaves %llu | pq %d, qs %d\n", b, n, (unsigned long long)leafs, cnt[0], cnt[1]); for (int a = 0; a < 3; ++a) { printf("   by %c:", "xyz"[a]); for (auto& e : by[a]) printf(" %d/%d", e.second[0], e.second[1]); printf("\n"); } printf("   by parity:"); for (auto& e : par) printf(" %d:%d/%d", e.first, e.second[0], e.second[1]); printf("\n"); }
}
