// slide: one near-tied triple slid along x in tiny steps (one step per cell). Where the chosen pair flips shows what grid the builder works on.
#define ALGO_LIB
#include "algo.cu"
#include <random>
int main(int ac, char** av) {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); const int G = 16, cells = G * G * G; const float w = 1.0f / G;
    int shown = 0; for (int seed = 0; seed < 400 && shown < 10; ++seed) { std::mt19937 g(seed); std::uniform_real_distribution<float> U(0, 1); float P[3][3]; for (auto& p : P) for (float& x : p) x = 0.4f * U(g); const float oy = 0.05f + 0.5f * U(g), oz = 0.05f + 0.5f * U(g);
        float a[3]; for (int l = 0; l < 3; ++l) { const float *x = P[(l + 1) % 3], *y = P[(l + 2) % 3]; const float d[3] = {fabsf(x[0] - y[0]), fabsf(x[1] - y[1]), fabsf(x[2] - y[2])}; a[l] = d[0] * d[1] + d[1] * d[2] + d[2] * d[0]; } float so[3] = {a[0], a[1], a[2]}; std::sort(so, so + 3); if (so[1] > 1.15f * so[0] || so[1] < 1.03f * so[0]) continue;
        std::vector<int> perm(cells); std::iota(perm.begin(), perm.end(), 0); std::shuffle(perm.begin(), perm.end(), g); std::vector<int> ch(cells, 3);
        for (int rep = 0; rep < 12; ++rep) { std::shuffle(perm.begin(), perm.end(), g); std::vector<float> V;  // different cells show different steps
            for (int c = 0; c < cells; ++c) { const int id[3] = {c % G, c / G % G, c / G / G}; const float off[3] = {0.05f + 0.5f * perm[c] / cells, oy, oz}; for (int i = 0; i < 3; ++i) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back((id[k] + P[i][k] + off[k]) * w + (v == k ? 1.0f / (1 << 20) : 0)); }
            for (int q = 0; q < 2; ++q) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(q ? (v == k ? 1 - 1e-4f : 1.0f) : (v == k ? 1e-4f : 0.0f));
            Wide W; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); std::vector<std::vector<u32>> mem(W.par.size()); for (u32 t = 0; t < W.at.size(); ++t) if (W.at[t] >= 0) mem[W.at[t]].push_back(t);
            for (auto& m : mem) if (m.size() == 2 && m[0] / 3 == m[1] / 3 && m[0] / 3 < (u32)cells) ch[perm[m[0] / 3]] = 3 - m[0] % 3 - m[1] % 3; }
        int h[4] = {}; for (int x : ch) ++h[x]; if (std::max({h[0], h[1], h[2]}) == h[0] + h[1] + h[2]) continue; ++shown;
        printf("areas %.4f %.4f %.4f, seen %d of %d. x of the three points at start (cells): %.4f %.4f %.4f\n  runs (lone triangle @ offset in 1/64 cells = 1/1024 of the scene):", a[0], a[1], a[2], cells - h[3], cells, P[0][0], P[1][0], P[2][0]); int last = 3, flips = 0; for (int i = 0; i < cells; ++i) if (ch[i] < 3 && ch[i] != last) { last = ch[i]; if (++flips <= 40) printf(" %d@%.2f", last, 64 * (0.05f + 0.5f * i / cells)); } printf("  (%d flips)\n", flips); fflush(stdout); }
}
