// slopes: local slopes of the switch surface q*(p, s) at random points, and the simple fractions x y z that explain them:
// (4b + x) dq = (2b + y) dp + (2b + z) ds, where 2b (box sizes in the other two axes) is the plain box-area part.
#define FINE_LIB
#include "fine.cu"
int main(int ac, char** av) {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); const float b = ac > 1 ? (float)atof(av[1]) : 0.05f; const int batches = ac > 2 ? atoi(av[2]) : 16; std::mt19937 g(11); std::uniform_real_distribution<double> U(0, 1); const double h = 0.004;
    struct R { double p, q, s, a, c; }; std::vector<R> out;
    for (int it = 0; it < batches; ++it) { std::vector<std::array<double, 2>> P; for (int i = 0; i < 12; ++i) { double p, s; do { p = U(g); s = U(g); } while (s < p + 0.15); P.push_back({p, s}); P.push_back({p - h, s}); P.push_back({p + h, s}); P.push_back({p, s - h}); P.push_back({p, s + h}); } const auto r = solve(P, b, 0.3, 0.3);
        for (int i = 0; i < 12; ++i) { const double* q = &r[5 * i]; if (!(q[0] == q[0] && q[1] == q[1] && q[2] == q[2] && q[3] == q[3] && q[4] == q[4])) continue; if (std::fabs(q[1] + q[2] - 2 * q[0]) > 2e-4 || std::fabs(q[3] + q[4] - 2 * q[0]) > 2e-4) continue; out.push_back({P[5 * i][0], q[0], P[5 * i][1], (q[2] - q[1]) / (2 * h), (q[4] - q[3]) / (2 * h)}); } }
    std::sort(out.begin(), out.end(), [](const R& a, const R& b) { return a.p < b.p; }); printf("box %.3f, %zu points\n    p       q*      s     dq/dp   dq/ds  |   x      y      z   (misfit)\n", b, out.size());
    for (auto& r : out) { double be = 1e9; int bx = 0, by = 0, bz = 0; for (int x = -16; x <= 32; ++x) for (int y = -16; y <= 16; ++y) for (int z = -16; z <= 16; ++z) { const double X = x / 8., Y = y / 8., Z = z / 8., d = 4 * b + X; if (d < 0.02) continue; const double e = std::fabs((2 * b + Y) / d - r.a) + std::fabs((2 * b + Z) / d - r.c) + 4e-4 * (abs(x) + abs(y) + abs(z)); if (e < be) { be = e; bx = x; by = y; bz = z; } }
        printf(" %.4f %.4f %.4f  %7.4f %7.4f | %6.3f %6.3f %6.3f  (%.4f)\n", r.p, r.q, r.s, r.a, r.c, bx / 8., by / 8., bz / 8., be - 4e-4 * (abs(bx) + abs(by) + abs(bz))); }
}
