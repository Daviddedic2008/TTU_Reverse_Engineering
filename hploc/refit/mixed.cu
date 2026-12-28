// mixed: exact switch points of box q sliding in x between p and s at general 3D positions, for growing cube size b.
// Prints formula(p,q) - formula(q,s) at the measured switch: 0 means the formula is right.
#define FINE_LIB
#include "fine.cu"
static double cellSize(double a, double b) { double L = 1; for (int k = 0; k < 30; ++k) { const double h = L / 2; if (std::floor(a / h) != std::floor(b / h)) return L; L = h; } return 0; }
static double tri(double x, double h) { const double f = x / h - std::floor(x / h); return h * std::min(f, 1 - f); }
struct Tp { double p[3], q[3], s[3]; };
static void parts(const double* a, const double* c, double b, double& A, double* g) { double e[3]; for (int k = 0; k < 3; ++k) { e[k] = std::fabs(a[k] - c[k]) + b; const double L = cellSize(a[k], c[k]); g[k] = L > 0 ? L * std::min(tri(a[k], L / 2), tri(c[k], L / 2)) : 0; } A = e[0] * e[1] + e[1] * e[2] + e[2] * e[0]; }
static std::vector<std::array<double, 2>> slide(const std::vector<Tp>& P, double b, int rounds = 14, int reps = 4) {  // brackets [last pq, first qs]
    const int M = (int)P.size(), per = cells / M; std::vector<double> lo(M, 0.0), hi(M, 1.0); for (int i = 0; i < M; ++i) { lo[i] = P[i].p[0]; hi[i] = P[i].s[0]; } std::mt19937 g(5); std::vector<int> perm(cells); std::iota(perm.begin(), perm.end(), 0);
    for (int round = 0; round < rounds; ++round) { std::vector<std::vector<std::pair<double, int>>> seen(M);
        for (int rep = 0; rep < reps; ++rep) { std::shuffle(perm.begin(), perm.end(), g); std::vector<float> V; std::vector<double> qs(cells);
            for (int c = 0; c < cells; ++c) { const int id[3] = {c % G, c / G % G, c / G / G}, i = perm[c] % M, j = perm[c] / M; qs[c] = lo[i] + (hi[i] - lo[i]) * (j + (rep + 0.5) / reps) / (per + 1); for (int t = 0; t < 3; ++t) { const double* x = t == 0 ? P[i].p : t == 1 ? P[i].q : P[i].s; for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back((float)((id[k] + 0.125 * ((t == 1 && k == 0 ? qs[c] : x[k]) + (v == k ? 0.5 : -0.5) * b)) * w)); } }
            for (int q = 0; q < 2; ++q) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(q ? (v == k ? 1 - 1e-4f : 1.0f) : (v == k ? 1e-4f : 0.0f));
            Wide W; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); std::vector<std::vector<u32>> mem(W.par.size()); for (u32 t = 0; t < W.at.size(); ++t) if (W.at[t] >= 0) mem[W.at[t]].push_back(t);
            for (auto& m : mem) if (m.size() == 2 && m[0] / 3 == m[1] / 3 && m[0] / 3 < (u32)cells) { const int c = m[0] / 3, s = m[0] % 3 + m[1] % 3; seen[perm[c] % M].push_back({qs[c], s == 1 ? 0 : s == 3 ? 1 : 2}); } }
        for (int i = 0; i < M; ++i) { double a = lo[i], z = hi[i]; for (auto& x : seen[i]) if (x.second == 0) a = std::max(a, x.first); for (auto& x : seen[i]) if (x.second == 1) z = std::min(z, x.first); if (a < z) { lo[i] = a; hi[i] = z; } else printf("   (triple %d, b %.3f: outcomes overlap, %.4f .. %.4f)\n", i, b, z, a); } }
    std::vector<std::array<double, 2>> r(M); for (int i = 0; i < M; ++i) r[i] = {lo[i], hi[i]}; return r;
}
static double off(const Tp& t, double x, double b) { const double q[3] = {x, t.q[1], t.q[2]}; double A, B, ga[3], gb[3]; parts(t.p, q, b, A, ga); parts(q, t.s, b, B, gb); return A - B + ga[0] + ga[1] + ga[2] - gb[0] - gb[1] - gb[2]; }
#ifndef MIXED_LIB
int main() {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx));
    const std::vector<Tp> P = {{{.072, .600, .300}, {0, .183, .300}, {.828, .407, .300}}, {{.189, .639, .485}, {0, .821, .717}, {.837, .430, .567}}, {{.101, .234, .300}, {0, .673, .300}, {.877, .539, .300}}, {{.083, .485, .376}, {0, .689, .934}, {.914, .130, .726}}, {{.145, .523, .3}, {0, .047, .3}, {.780, .786, .3}}, {{.089, .755, .3}, {0, .383, .3}, {.775, .430, .3}}};
    const double bs[] = {.05, .06, .065, .07, .08, .09, .1, .12, .15, .2, .3}; std::vector<std::vector<std::array<double, 2>>> R; for (double b : bs) R.push_back(slide(P, b));
    for (size_t i = 0; i < P.size(); ++i) { const Tp& t = P[i]; printf("p(%.3f %.3f %.3f) q(* %.3f %.3f) s(%.3f %.3f %.3f)\n", t.p[0], t.p[1], t.p[2], t.q[1], t.q[2], t.s[0], t.s[1], t.s[2]); for (size_t j = 0; j < R.size(); ++j) printf("   b %.3f  bracket %.4f .. %.4f  formula there %8.5f .. %8.5f %s\n", bs[j], R[j][i][0], R[j][i][1], off(t, R[j][i][0], bs[j]), off(t, R[j][i][1], bs[j]), off(t, R[j][i][0], bs[j]) <= 2e-4 && off(t, R[j][i][1], bs[j]) >= -2e-4 ? "ok" : "WRONG"); }
}
#endif
