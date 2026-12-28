// raw: outcome histograms (derived from mixed.cu)
// mixed: exact switch points of box q sliding in x between p and s at general 3D positions, for growing cube size b.
// Prints formula(p,q) - formula(q,s) at the measured switch: 0 means the formula is right.
#define FINE_LIB
#include "fine.cu"
#include <map>
static double cellSize(double a, double b) { double L = 1; for (int k = 0; k < 30; ++k) { const double h = L / 2; if (std::floor(a / h) != std::floor(b / h)) return L; L = h; } return 0; }
static double tri(double x, double h) { const double f = x / h - std::floor(x / h); return h * std::min(f, 1 - f); }
struct Tp { double p[3], q[3], s[3]; };
static void parts(const double* a, const double* c, double b, double& A, double* g) { double e[3]; for (int k = 0; k < 3; ++k) { e[k] = std::fabs(a[k] - c[k]) + b; const double L = cellSize(a[k], c[k]); g[k] = L > 0 ? L * std::min(tri(a[k], L / 2), tri(c[k], L / 2)) : 0; } A = e[0] * e[1] + e[1] * e[2] + e[2] * e[0]; }
static std::vector<double> slide(const std::vector<Tp>& P, double b) {
    const int M = (int)P.size(), per = cells / M; std::vector<double> lo(M, 0.0), hi(M, 1.0); for (int i = 0; i < M; ++i) { lo[i] = P[i].p[0]; hi[i] = P[i].s[0]; } std::mt19937 g(5); std::vector<int> perm(cells); std::iota(perm.begin(), perm.end(), 0);
    for (int round = 0; round < 9; ++round) { std::vector<std::vector<std::pair<double, int>>> seen(M);
        for (int rep = 0; rep < 2; ++rep) { std::shuffle(perm.begin(), perm.end(), g); std::vector<float> V; std::vector<double> qs(cells);
            for (int c = 0; c < cells; ++c) { const int id[3] = {c % G, c / G % G, c / G / G}, i = perm[c] % M, j = perm[c] / M; qs[c] = lo[i] + (hi[i] - lo[i]) * (j + (rep + 0.5) / 2) / (per + 1); for (int t = 0; t < 3; ++t) { const double* x = t == 0 ? P[i].p : t == 1 ? P[i].q : P[i].s; for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back((float)((id[k] + 0.125 * ((t == 1 && k == 0 ? qs[c] : x[k]) + (v == k ? 0.5 : -0.5) * b)) * w)); } }
            for (int q = 0; q < 2; ++q) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(q ? (v == k ? 1 - 1e-4f : 1.0f) : (v == k ? 1e-4f : 0.0f));
            Wide W; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); std::vector<std::vector<u32>> mem(W.par.size()); for (u32 t = 0; t < W.at.size(); ++t) if (W.at[t] >= 0) mem[W.at[t]].push_back(t);
            for (auto& m : mem) if (m.size() == 2 && m[0] / 3 == m[1] / 3 && m[0] / 3 < (u32)cells) { const int c = m[0] / 3, s = m[0] % 3 + m[1] % 3; seen[perm[c] % M].push_back({qs[c], s == 1 ? 0 : s == 3 ? 1 : 2}); } }
        for (int i = 0; i < M; ++i) { double a = lo[i], z = hi[i]; for (auto& x : seen[i]) if (x.second == 0) a = std::max(a, x.first); for (auto& x : seen[i]) if (x.second == 1) z = std::min(z, x.first); if (a < z) { lo[i] = a; hi[i] = z; } } }
    std::vector<double> r(M); for (int i = 0; i < M; ++i) r[i] = hi[i] - lo[i] < 1e-3 ? 0.5 * (lo[i] + hi[i]) : NAN; return r;
}
int main() {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx));
    const Tp T[2] = {{{0.206, 0.925, 0.300}, {0, 0.686, 0.300}, {0.763, 0.177, 0.300}}, {{0.189, 0.639, 0.485}, {0, 0.821, 0.717}, {0.837, 0.430, 0.567}}};
    for (int R : {2, 4, 8}) for (auto& t : T) for (double b : {0.05, 0.1, 0.2, 0.4}) { const int B = 16; int n[B][5] = {}; std::vector<float> V; std::vector<double> qs(cells); std::mt19937 g(1); std::uniform_real_distribution<double> U(0, 1); std::map<int, int> split;
        for (int c = 0; c < cells; ++c) { const int id[3] = {c % G, c / G % G, c / G / G}; qs[c] = t.p[0] + (t.s[0] - t.p[0]) * U(g); for (int i = 0; i < 3; ++i) { const double* x = i == 0 ? t.p : i == 1 ? t.q : t.s; for (int r = 0; r < R; ++r) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back((float)((id[k] + 0.125 * ((i == 1 && k == 0 ? qs[c] : x[k]) + (v == k ? 0.5 : -0.5) * b)) * w)); } }
        for (int q = 0; q < 2; ++q) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(q ? (v == k ? 1 - 1e-4f : 1.0f) : (v == k ? 1e-4f : 0.0f));
        Wide W; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); std::vector<int> kind(cells, 4); const int per = 3 * R;
        // smallest node holding every copy of two boxes, without the third
        for (int c = 0; c < cells; ++c) { std::map<int, std::array<int, 3>> in; for (int x = 0; x < per; ++x) for (int a = W.at[c * per + x]; a >= 0 && W.n[a] <= (u32)per; a = W.par[a]) ++in[a][x / R]; for (auto& e : in) { const auto& h = e.second; if ((int)W.n[e.first] != h[0] + h[1] + h[2]) continue; if (h[0] == R && h[1] == R && !h[2]) kind[c] = 0; if (!h[0] && h[1] == R && h[2] == R) kind[c] = 1; if (h[0] == R && !h[1] && h[2] == R) kind[c] = 2; if (kind[c] == 4 && h[0] == R && h[1] == R && h[2] == R) kind[c] = 3; } }
        for (int c = 0; c < cells; ++c) { int k = (int)((qs[c] - t.p[0]) / (t.s[0] - t.p[0]) * B); ++n[std::min(k, B - 1)][kind[c]]; }
        printf("copies %d, b %.2f, by q from p to s\n", R, b); for (int k = 0; k < 5; ++k) { printf("   %-6s", k == 0 ? "pq" : k == 1 ? "qs" : k == 2 ? "ps" : k == 3 ? "pqs" : "other"); for (int i = 0; i < B; ++i) printf(" %4d", n[i][k]); printf("\n"); } fflush(stdout); }
}
