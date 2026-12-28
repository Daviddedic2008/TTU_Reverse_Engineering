// across: switch points when one box is larger, or shifted, across the line; measured against area + grid term.
#define FINE_LIB
#include "fine.cu"
static double cellSize(double a, double b) { double L = 1; for (int k = 0; k < 30; ++k) { const double h = L / 2; if (std::floor(a / h) != std::floor(b / h)) return L; L = h; } return 0; }
static double tri(double x, double h) { const double f = x / h - std::floor(x / h); return h * std::min(f, 1 - f); }
static double cost(const double* a, const double* sa, const double* b, const double* sb) { double e[3], g = 0; for (int k = 0; k < 3; ++k) { e[k] = std::max(a[k] + sa[k] / 2, b[k] + sb[k] / 2) - std::min(a[k] - sa[k] / 2, b[k] - sb[k] / 2); const double L = cellSize(a[k], b[k]); if (L > 0) g += L * std::min(tri(a[k], L / 2), tri(b[k], L / 2)); } return e[0] * e[1] + e[1] * e[2] + e[2] * e[0] + g; }
int main() {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); std::vector<std::array<double, 2>> P; for (int i = 0; i < 12; ++i) P.push_back({0.2, 0.75 + 0.018 * i}); const double Y = 0.3;
    printf("measured minus predicted q*, x 10000. p .2, box .05\n %-34s|", "s ="); for (auto& x : P) printf(" %6.3f", x[1]); printf("\n");
    struct T { const char* n; double y[3], z[3], o[3]; }; const T ts[] = {{"equal", {-1, -1, -1}, {-1, -1, -1}, {0, 0, 0}}, {"p wide .1 in y", {.1, -1, -1}, {-1, -1, -1}, {0, 0, 0}}, {"q wide .1 in y", {-1, .1, -1}, {-1, -1, -1}, {0, 0, 0}}, {"s wide .1 in y", {-1, -1, .1}, {-1, -1, -1}, {0, 0, 0}}, {"s narrow .02 in y", {-1, -1, .02}, {-1, -1, -1}, {0, 0, 0}}, {"p wide .1 in y and z", {.1, -1, -1}, {.1, -1, -1}, {0, 0, 0}},
        {"s shifted .02 in y", {-1, -1, -1}, {-1, -1, -1}, {0, 0, .02}}, {"s shifted .1 in y", {-1, -1, -1}, {-1, -1, -1}, {0, 0, .1}}, {"p shifted .1 in y", {-1, -1, -1}, {-1, -1, -1}, {.1, 0, 0}}, {"q shifted .1 in y", {-1, -1, -1}, {-1, -1, -1}, {0, .1, 0}}, {"thin, s shifted .1 in y", {1e-3, 1e-3, 1e-3}, {1e-3, 1e-3, 1e-3}, {0, 0, .1}}};
    for (auto& t : ts) { for (int k = 0; k < 3; ++k) { SY[k] = t.y[k]; SZ[k] = t.z[k]; OY[k] = t.o[k]; } const auto r = solve(P, 0.05f, Y, Y); printf(" %-34s|", t.n);
        for (size_t i = 0; i < P.size(); ++i) { double S[3][3]; for (int k = 0; k < 3; ++k) { S[k][0] = 1e-5; S[k][1] = SY[k] < 0 ? .05 : SY[k]; S[k][2] = SZ[k] < 0 ? .05 : SZ[k]; } double lo = P[i][0], hi = P[i][1]; const double p[3] = {lo, Y + OY[0], Y}, s[3] = {hi, Y + OY[2], Y}; double best = 0, bd = 1e9; for (int j = 0; j <= 20000; ++j) { const double x = lo + (hi - lo) * j / 20000, q[3] = {x, Y + OY[1], Y}; const double d = std::fabs(cost(p, S[0], q, S[1]) - cost(q, S[1], s, S[2])); if (d < bd) { bd = d; best = x; } } printf(" %6.1f", 1e4 * (r[i] - best)); } printf("\n"); fflush(stdout); }
}
