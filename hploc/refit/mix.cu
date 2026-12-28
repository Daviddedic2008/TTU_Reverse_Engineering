// mix: a random half of the cells holds one fixed triple, the others random triples. Is the fixed triple's pair still always the same?
#define ALGO_LIB
#include "algo.cu"
#include <map>
#include <random>
int main(int ac, char** av) {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); const int G = 16, cells = G * G * G; const float w = 1.0f / G;
    for (int jitter = 0; jitter < 3; ++jitter) { long long tot = 0, major = 0, okF = 0, okR = 0, nR = 0; int okM = 0, split = 0;  // jitter 1: the fixed triple also moves around its cell; 2: and scales by up to 2
        for (int seed = 0; seed < 60; ++seed) { std::mt19937 g(seed); std::uniform_real_distribution<float> U(0, 1); float P[3][3]; for (auto& p : P) for (float& x : p) x = 0.4f * U(g);
            std::vector<float> V; std::vector<char> fx(cells); std::vector<std::array<float, 3>> A(cells); for (int c = 0; c < cells; ++c) { const int id[3] = {c % G, c / G % G, c / G / G}; fx[c] = U(g) < 0.5f; float Q[3][3], off[3]; const float sc = jitter == 2 ? 0.5f + 0.5f * U(g) : 1.f; for (float& f : off) f = jitter ? 0.05f + 0.5f * U(g) : 0.3f; for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) Q[i][k] = (fx[c] ? P[i][k] * sc : 0.4f * U(g)) + off[k];
                for (int l = 0; l < 3; ++l) { const float *x = Q[(l + 1) % 3], *y = Q[(l + 2) % 3]; const float d[3] = {fabsf(x[0] - y[0]), fabsf(x[1] - y[1]), fabsf(x[2] - y[2])}; A[c][l] = d[0] * d[1] + d[1] * d[2] + d[2] * d[0]; }
                for (int i = 0; i < 3; ++i) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back((id[k] + Q[i][k]) * w + (v == k ? 1.0f / (1 << 20) : 0)); }
            for (int q = 0; q < 2; ++q) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(q ? (v == k ? 1 - 1e-4f : 1.0f) : (v == k ? 1e-4f : 0.0f));
            Wide W; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); std::vector<std::vector<u32>> mem(W.par.size()); for (u32 t = 0; t < W.at.size(); ++t) if (W.at[t] >= 0) mem[W.at[t]].push_back(t);
            int h[3] = {}; for (auto& m : mem) if (m.size() == 2 && m[0] / 3 == m[1] / 3 && m[0] / 3 < (u32)cells) { const int c = m[0] / 3, l = 3 - m[0] % 3 - m[1] % 3; const auto& a = A[c]; const int b = a[0] <= a[1] && a[0] <= a[2] ? 0 : a[1] <= a[2] ? 1 : 2; if (fx[c]) { ++h[l]; okF += b == l; } else { ++nR; okR += b == l; } }
            const int m = std::max({h[0], h[1], h[2]}); tot += h[0] + h[1] + h[2]; major += m; split += m != h[0] + h[1] + h[2]; if (seed < 8) printf("  fixed triple, lone 0/1/2: %d %d %d\n", h[0], h[1], h[2]); }
        printf("jitter %d: fixed triple same pair %.1f%% (%d of 60 triples not unanimous), smallest area %.1f%% | random triples smallest area %.1f%% of %lld\n", jitter, 100.0 * major / tot, split, 100.0 * okF / tot, 100.0 * okR / nR, nR); }
}
