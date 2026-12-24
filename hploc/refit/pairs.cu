// pairs: scatters pairs of tiny, very close triangles and records which pairs a builder separates. Pairs that straddle a cut of the
// sorting grid reveal the grid; how the separation depends on the cut's level is a fingerprint of the algorithm.
#define ALGO_LIB
#include "algo.cu"
#include <map>
#include <random>
static u32 lca(const Wide& w, int a, int b) { a = w.at[a]; b = w.at[b]; if (a < 0 || b < 0) return 0xffffffffu; std::vector<int> p; for (int x = a; x >= 0; x = w.par[x]) p.push_back(x); for (int y = b; y >= 0; y = w.par[y]) for (int x : p) if (x == y) return w.n[x]; return 0xffffffffu; }
int main(int ac, char** av) {
    const u32 np = ac > 1 ? atoi(av[1]) : 300000; const float D[3] = {1.0f, 0.7f, 0.45f}, delta = 1e-3f, e = 1e-4f; std::mt19937 g(7); std::uniform_real_distribution<float> U(0, 1);
    std::vector<float> V; std::vector<std::array<float, 3>> mid(np); auto tri = [&](const float* c) { const float o[9] = {-e, -e, -e, e, e, -e, -e, e, e}; for (int k = 0; k < 9; ++k) V.push_back(c[k % 3] + o[k]); };
    for (u32 i = 0; i < np; ++i) { for (int k = 0; k < 3; ++k) mid[i][k] = 0.002f + U(g) * (D[k] - 0.004f); for (int s = -1; s < 2; s += 2) { float c[3] = {mid[i][0], mid[i][1], mid[i][2]}; c[i % 3] += s * 0.5f * delta; tri(c); } }
    for (int s = 0; s < 2; ++s) { float c[3]; for (int k = 0; k < 3; ++k) c[k] = s ? D[k] - e : e; tri(c); }  // pin the bounds to exactly [0, D]
    const u32 n = (u32)(V.size() / 9); std::vector<Bx> T(n); for (u32 i = 0; i < n; ++i) for (int c = 0; c < 9; ++c) { T[i].l[c % 3] = std::min(T[i].l[c % 3], V[9 * (size_t)i + c]); T[i].h[c % 3] = std::max(T[i].h[c % 3], V[9 * (size_t)i + c]); }
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); printf("%u pairs, gap %g, box %g x %g x %g\n", np, delta, D[0], D[1], D[2]);
    auto report = [&](const char* name, const Wide& w, bool peaks) {
        std::vector<char> br(np); long long b = 0; for (u32 i = 0; i < np; ++i) { br[i] = lca(w, 2 * i, 2 * i + 1) > 64; b += br[i]; } printf("%-34s separated %5.2f%%\n", name, 100.0 * b / np);
        if (peaks) for (int a = 0; a < 3; ++a) { std::map<int, std::pair<int, int>> h; const float W = 2e-3f; for (u32 i = a; i < np; i += 3) { auto& x = h[(int)(mid[i][a] / W)]; ++x.second; x.first += br[i]; } std::vector<std::pair<float, float>> p; for (auto& x : h) if (x.second.second >= 20) p.push_back({(float)x.second.first / x.second.second, (x.first + 0.5f) * W}); std::sort(p.rbegin(), p.rend()); printf("   %c cuts at (position: share separated):", 'x' + a); for (int k = 0; k < 12 && k < (int)p.size(); ++k) printf(" %.3f:%.0f%%", p[k].second, 100 * p[k].first); printf("  [median bin %.1f%%]\n", 100 * p[p.size() / 2].first); }
        { printf("   separated, by top level of the cut crossed (centred cube), level 1..9:"); for (int L = 1; L <= 9; ++L) { int c = 0, m = 0; for (u32 i = 0; i < np; ++i) { const int a = i % 3; const float q = mid[i][a] + 0.5f * (1 - D[a]); const int l0 = (int)((q - 0.5f * delta) * 512), l1 = (int)((q + 0.5f * delta) * 512); if (l0 == l1) continue; int lv = 9; for (int z = 1; z <= 9; ++z) if ((l0 >> (9 - z)) != (l1 >> (9 - z))) { lv = z; break; } if (lv == L) { ++c; m += br[i]; } } if (c) printf(" %.0f%%", 100.0 * m / c); else printf(" -"); } printf("\n"); }
    };
    { Wide w; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &w); report("OptiX fast build", w, true); }
    { Wide w; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_UPDATE, &w); report("OptiX fast trace (no splits)", w, false); }
    for (int hl = 0; hl < 2; ++hl) { const Key K{false, 2, false, 0, 20, hl != 0}; const auto o = order(V, T, K); const std::string c = hl ? "Hilbert" : "Morton"; auto run = [&](const std::string& nm, Tree t, bool pk = false) { report((c + " " + nm).c_str(), collapse(t), pk); };
        auto l = lbvh(T, o); run("LBVH", l, !hl); auto t1 = l; trbvh(t1, 1, false); run("TRBVH 1 pass", t1); auto t3 = l; trbvh(t3, 3, false); run("TRBVH 3 passes", t3); run("PLOC r8", ploc(T, o, 8)); run("PLOC r25", ploc(T, o, 25)); run("H-PLOC r8", hploc(T, o, 8, 16)); run("H-PLOC r8 limit 8", hploc(T, o, 8, 8)); }
    { auto t = sah(T, 16); report("top-down SAH", collapse(t), true); }
}
