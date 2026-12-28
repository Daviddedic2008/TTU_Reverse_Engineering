// fine: boxes at p < q < s on a line, p and s given; the exact q* where the middle box changes partner, by repeated narrowing over many cells.
#define ALGO_LIB
#include "algo.cu"
#include <random>
const int G = 16, cells = G * G * G; const float w = 1.0f / G;
static double SX[3] = {1e-5, 1e-5, 1e-5};  // length of p, q, s along the line
static double SY[3] = {-1, -1, -1}, SZ[3] = {-1, -1, -1}, OY[3] = {0, 0, 0};  // sizes across (-1: box), offsets in y
static std::vector<double> solve(const std::vector<std::array<double, 2>>& P, float box, double Y, double Z, double scale = 0.25, int stride = 1) {  // q* for each (p, s), in subcell units
    const int M = (int)P.size(); std::vector<double> lo(M), hi(M); for (int i = 0; i < M; ++i) { lo[i] = P[i][0]; hi[i] = P[i][1]; } std::mt19937 g(3); std::vector<int> perm(cells); std::iota(perm.begin(), perm.end(), 0);
    for (int round = 0; round < 7; ++round) { std::vector<std::vector<std::pair<double, int>>> seen(M);
        for (int rep = 0; rep < 3; ++rep) { std::shuffle(perm.begin(), perm.end(), g); std::vector<float> V; std::vector<double> qs(cells); const int per = cells / M;
            for (int c = 0; c < cells; ++c) { int id[3] = {c % G, c / G % G, c / G / G}; const int i = perm[c] % M, j = perm[c] / M; const double q = lo[i] + (hi[i] - lo[i]) * (j + (rep + 0.5) / 3) / (per + 1); qs[c] = q; const double x[3] = {P[i][0], q, P[i][1]}; const bool skip = stride > 1 && (id[0] % stride || id[1] % stride || id[2] % stride); if (skip) { for (int t = 0; t < 27; ++t) V.push_back(1.0f); continue; }  // moved out of the way, to the far corner
                for (int t = 0; t < 3; ++t) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back((float)((id[k] + scale * ((k == 1 ? Y + OY[t] : k == 2 ? Z : x[t]) + (k == 0 ? (v == 1 ? 0.5 : -0.5) * SX[t] : (v == k ? 0.5 : -0.5) * (k == 1 ? (SY[t] < 0 ? box : SY[t]) : (SZ[t] < 0 ? box : SZ[t]))))) * w)); }
            for (int q = 0; q < 2; ++q) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(q ? (v == k ? 1 - 1e-4f : 1.0f) : (v == k ? 1e-4f : 0.0f));
            Wide W; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); std::vector<std::vector<u32>> mem(W.par.size()); for (u32 t = 0; t < W.at.size(); ++t) if (W.at[t] >= 0) mem[W.at[t]].push_back(t);
            for (auto& m : mem) if (m.size() == 2 && m[0] / 3 == m[1] / 3 && m[0] / 3 < (u32)cells) { const int c = m[0] / 3, s = m[0] % 3 + m[1] % 3; seen[perm[c] % M].push_back({qs[c], s == 1 ? 0 : 1}); } }
        for (int i = 0; i < M; ++i) { double a = lo[i], b = hi[i]; for (auto& x : seen[i]) if (!x.second) a = std::max(a, x.first); for (auto& x : seen[i]) if (x.second) b = std::min(b, x.first); if (a < b) { lo[i] = a; hi[i] = b; } } }
    std::vector<double> r(M); for (int i = 0; i < M; ++i) r[i] = hi[i] - lo[i] < 0.02 ? 0.5 * (lo[i] + hi[i]) : NAN; return r;
}
#ifndef FINE_LIB
int main(int ac, char** av) {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx));
    for (double p : {0.02, 0.2, 0.35}) { std::vector<std::array<double, 2>> P; for (int i = 0; i < 64; ++i) P.push_back({p, 0.52 + 0.46 * i / 63}); const auto r = solve(P, 0.05f, 0.3, 0.3); printf("p = %.3f, box 0.05; s: q* \n", p); for (int i = 0; i < 64; ++i) printf(" %.3f:%.4f%s", P[i][1], r[i], i % 8 == 7 ? "\n" : ""); fflush(stdout); }
    for (float box : {0.02f, 0.15f}) { std::vector<std::array<double, 2>> P; for (int i = 0; i < 64; ++i) P.push_back({0.02, 0.52 + 0.46 * i / 63}); const auto r = solve(P, box, 0.3, 0.3); printf("p = 0.020, box %.2f; s: q* \n", box); for (int i = 0; i < 64; ++i) printf(" %.3f:%.4f%s", P[i][1], r[i], i % 8 == 7 ? "\n" : ""); fflush(stdout); }
}
#endif
