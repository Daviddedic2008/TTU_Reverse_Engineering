// metric: A at a random spot of its cell, B at distance d along +-x, C on the far side at distance r d along another direction.
// Which partner A gets, as a function of r, draws the unit ball of the builder's merge distance. Point-like triangles.
#define ALGO_LIB
#include "algo.cu"
#include <random>
int main(int ac, char** av) {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); const float size = ac > 1 ? (float)atof(av[1]) : 1e-3f;
    const float s2 = sqrtf(0.5f), s3 = sqrtf(1 / 3.f); struct Dir { const char* n; float d[3]; }; const Dir base[] = {{"x", {1, 0, 0}}, {"xyz", {s3, s3, s3}}}; const Dir dirs[] = {{"x", {1, 0, 0}}, {"y", {0, 1, 0}}, {"z", {0, 0, 1}}, {"xy", {s2, s2, 0}}, {"yz", {0, s2, s2}}, {"xyz", {s3, s3, s3}}};
    const float rs[] = {0.3f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 0.95f, 1.05f, 1.1f, 1.2f, 1.4f, 1.6f, 2.f, 3.f};
    printf("share of seen pairs that are A+B (A+C otherwise), C at r x the distance of B\n%-14s", "B along, C along"); for (float r : rs) printf("%6.2f", r); printf("\n");
    for (auto& bd : base) for (auto& dir : dirs) { printf("%-5s %-9s", bd.n, dir.n); std::string other;
        for (float r : rs) { const int G = 16, cells = G * G * G; const float w = 1.0f / G, d = 0.1f * w; std::mt19937 g(5); std::uniform_real_distribution<float> U(0, 1); std::vector<float> V; auto pt = [&](const float* p) { for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(p[k] + (U(g) - 0.5f) * size * d); };
            for (int c = 0; c < cells; ++c) { const int id[3] = {c % G, c / G % G, c / G / G}; float a[3], b[3], e[3]; const float s = U(g) < 0.5f ? -1.f : 1.f; for (int k = 0; k < 3; ++k) { a[k] = (id[k] + 0.35f + 0.3f * U(g)) * w; b[k] = a[k] + s * d * bd.d[k]; e[k] = a[k] - s * r * d * dir.d[k]; } const float* p[3] = {a, b, e}; pt(p[0]); pt(p[1]); pt(p[2]); }
            for (int q = 0; q < 2; ++q) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(q ? (v == k ? 1 - 1e-4f : 1.0f) : (v == k ? 1e-4f : 0.0f));
            Wide W; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); std::vector<std::vector<u32>> mem(W.par.size()); for (u32 t = 0; t < W.at.size(); ++t) for (int x = W.at[t]; x >= 0; x = W.par[x]) if (W.n[x] == 2) mem[x].push_back(t);
            int ab = 0, ac_ = 0, bc = 0; for (auto& m : mem) if (m.size() == 2 && m[0] / 3 == m[1] / 3 && m[0] / 3 < (u32)cells) { const u32 s = m[0] % 3 + m[1] % 3; (s == 1 ? ab : s == 2 ? ac_ : bc)++; } printf(" %4.0f%%", 100.0 * ab / std::max(1, ab + ac_ + bc)); char q[16]; snprintf(q, 16, " %d", bc); other += q; }
        printf("   B+C:%s\n", other.c_str()); fflush(stdout); }
}
