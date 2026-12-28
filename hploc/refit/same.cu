// same: the identical three point-like triangles in every cell. If the pair made differs between cells, what decides it lies outside the cell.
#define ALGO_LIB
#include "algo.cu"
#include <map>
#include <random>
int main(int ac, char** av) {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); const int G = 16, cells = G * G * G; const float w = 1.0f / G;
    long long tot = 0, major = 0, rep = 0, repN = 0; std::map<int, std::pair<int, int>> byBit; int shown = 0;
    for (int seed = 0; seed < 60; ++seed) { std::mt19937 g(seed); std::uniform_real_distribution<float> U(0, 1); float P[3][3]; for (auto& p : P) for (float& x : p) x = 0.3f + 0.4f * U(g);
        std::vector<float> V; for (int c = 0; c < cells; ++c) { const int id[3] = {c % G, c / G % G, c / G / G}; for (int i = 0; i < 3; ++i) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back((id[k] + P[i][k]) * w + (v == k ? 1.0f / (1 << 20) : 0)); }
        for (int q = 0; q < 2; ++q) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(q ? (v == k ? 1 - 1e-4f : 1.0f) : (v == k ? 1e-4f : 0.0f));
        std::vector<int> ch[2]; for (int run = 0; run < 2; ++run) { Wide W; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); std::vector<std::vector<u32>> mem(W.par.size()); for (u32 t = 0; t < W.at.size(); ++t) if (W.at[t] >= 0) mem[W.at[t]].push_back(t);
            ch[run].assign(cells, 3); for (auto& m : mem) if (m.size() == 2 && m[0] / 3 == m[1] / 3 && m[0] / 3 < (u32)cells) ch[run][m[0] / 3] = 3 - m[0] % 3 - m[1] % 3; }  // the lone triangle
        int h[4] = {}; for (int c = 0; c < cells; ++c) { ++h[ch[0][c]]; if (ch[0][c] < 3) { ++repN; rep += ch[0][c] == ch[1][c]; } } const int m = std::max({h[0], h[1], h[2]}); tot += h[0] + h[1] + h[2]; major += m;
        float a[3]; for (int l = 0; l < 3; ++l) { const float *x = P[(l + 1) % 3], *y = P[(l + 2) % 3]; const float d[3] = {fabsf(x[0] - y[0]), fabsf(x[1] - y[1]), fabsf(x[2] - y[2])}; a[l] = d[0] * d[1] + d[1] * d[2] + d[2] * d[0]; }
        if (seed < 40) printf("lone 0/1/2: %4d %4d %4d (whole %4d) | area without it %.4f %.4f %.4f\n", h[0], h[1], h[2], h[3], a[0], a[1], a[2]);
    }
    printf("same pair as the cell majority %.1f%%; same in a second build %.1f%%\n", 100.0 * major / tot, 100.0 * rep / repN);
}
