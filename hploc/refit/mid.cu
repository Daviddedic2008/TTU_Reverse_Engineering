// mid: boxes at p < q < s on a line inside a quarter-size subcell [0,1]. For each (p, s): where does q switch from p to s? Printed as
// 100 x (q* - p) / (s - p): 50 = unbiased. Far from all other cells, so nothing else interferes.
#define ALGO_LIB
#include "algo.cu"
#include <random>
int main(int ac, char** av) {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); const int G = 16, cells = G * G * G; const float w = 1.0f / G, box = ac > 1 ? (float)atof(av[1]) : 0.05f; const int N = 24, Q = 40; std::mt19937 g(1); std::uniform_real_distribution<float> U(0, 1);
    std::vector<std::array<int, 3>> H(N * N * Q, {0, 0, 0});
    for (int rep = 0; rep < 160; ++rep) { std::vector<float> V; std::vector<int> bin(cells); for (int c = 0; c < cells; ++c) { const int id[3] = {c % G, c / G % G, c / G / G}; int a, b; do { a = (int)(U(g) * N); b = (int)(U(g) * N); } while (b < a + 2); const int iq = (int)(U(g) * Q); bin[c] = (a * N + b) * Q + iq; const float p = (a + 0.5f) / N, s = (b + 0.5f) / N, x[3] = {p, p + (s - p) * (iq + 0.5f) / Q, s};
            for (int i = 0; i < 3; ++i) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back((id[k] + 0.25f * ((k ? 0.3f : x[i]) + (k == 0 ? (v == 1 ? 1e-5f : 0) : (v == k ? 0.5f : -0.5f) * box))) * w); }
        for (int q = 0; q < 2; ++q) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(q ? (v == k ? 1 - 1e-4f : 1.0f) : (v == k ? 1e-4f : 0.0f));
        Wide W; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); std::vector<std::vector<u32>> mem(W.par.size()); for (u32 t = 0; t < W.at.size(); ++t) if (W.at[t] >= 0) mem[W.at[t]].push_back(t); for (auto& m : mem) if (m.size() == 2 && m[0] / 3 == m[1] / 3 && m[0] / 3 < (u32)cells) ++H[bin[m[0] / 3]][m[0] % 3 + m[1] % 3 - 1]; }
    long long pq = 0, qs = 0, ps = 0; for (auto& h : H) { pq += h[0]; ps += h[1]; qs += h[2]; } printf("pairs p+q %lld, q+s %lld, p+s %lld. rows p, columns s (in 1/48 of the subcell); '~n' = n bins out of order\n     ", pq, qs, ps); for (int b = 2; b < N; ++b) printf("%4d ", 2 * b + 1); printf("\n");
    for (int a = 0; a + 2 < N; ++a) { printf("%4d ", 2 * a + 1); for (int b = 2; b < N; ++b) { if (b < a + 2) { printf("     "); continue; } int bestT = 0, bestE = 1 << 30, bestT2 = 0; for (int t = 0; t <= Q; ++t) { int e = 0; for (int q = 0; q < Q; ++q) { auto& h = H[(a * N + b) * Q + q]; e += q < t ? h[2] : h[0]; } if (e < bestE) { bestE = e; bestT = t; } if (e == bestE) bestT2 = t; } if (bestT2 - bestT > 6) printf("  ?  "); else printf("%3d%s ", (int)(50.0f * (bestT + bestT2) / Q), bestE ? "~" : " "); } printf("\n"); }
}
