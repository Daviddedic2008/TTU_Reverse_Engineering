// dump3 <size> <seeds>: raw data for fitting. One line per cell with a visible pair: lone index, then the 9 vertex coordinates of each of the three triangles in units of the subcell.
#define ALGO_LIB
#include "algo.cu"
#include <random>
int main(int ac, char** av) {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); const float size = (float)atof(av[1]); const int mode = ac > 3 ? atoi(av[3]) : 3;  // 0 equal cubes, 1 cubes of random size, 2 random boxes, 3 random triangles
    const int G = 16, cells = G * G * G; const float w = 1.0f / G;
    for (int seed = 100; seed < 100 + atoi(av[2]); ++seed) { std::mt19937 g(seed); std::uniform_real_distribution<float> U(0, 1); std::vector<float> V;
        for (int c = 0; c < cells; ++c) { const int id[3] = {c % G, c / G % G, c / G / G}; for (int i = 0; i < 3; ++i) { float p[3]; for (int k = 0; k < 3; ++k) p[k] = (id[k] + 0.125f * (0.02f + 0.96f * U(g))) * w; const float sz = size * 0.125f * w * (0.2f + 1.8f * U(g)); if (mode == 3) { for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(p[k] + (U(g) - 0.5f) * sz); continue; }
                float d[3]; for (int k = 0; k < 3; ++k) d[k] = mode == 0 ? size * 0.125f * w * 0.5f : mode == 1 ? sz * 0.5f : sz * U(g); for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(p[k] + (v == k ? 0.5f : -0.5f) * d[k]); } }
        for (int q = 0; q < 2; ++q) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(q ? (v == k ? 1 - 1e-4f : 1.0f) : (v == k ? 1e-4f : 0.0f));
        std::vector<Bx> T(V.size() / 9); for (size_t i = 0; i < V.size(); ++i) { Bx& b = T[i / 9]; b.l[i % 3] = std::min(b.l[i % 3], V[i]); b.h[i % 3] = std::max(b.h[i % 3], V[i]); }
        Bx all; for (auto& t : T) all.add(t); double cs = 0, cl[3]; for (int k = 0; k < 3; ++k) cs = std::max(cs, (double)all.h[k] - all.l[k]); for (int k = 0; k < 3; ++k) cl[k] = 0.5 * ((double)all.l[k] + all.h[k]) - 0.5 * cs;  // the real grid: a cube centred on the scene
        Wide W; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); std::vector<std::vector<u32>> mem(W.par.size()); for (u32 t = 0; t < W.at.size(); ++t) if (W.at[t] >= 0) mem[W.at[t]].push_back(t);
        for (auto& m : mem) if (m.size() == 2 && m[0] / 3 == m[1] / 3 && m[0] / 3 < (u32)cells) { const int c = m[0] / 3, id[3] = {c % G, c / G % G, c / G / G}; printf("%d", 3 - m[0] % 3 - m[1] % 3); for (int i = 0; i < 27; ++i) printf(" %.7f", (((double)V[27 * (size_t)c + i] - cl[i % 3]) / cs * G - id[i % 3]) * 8); printf("\n"); } }
}
