// law: candidate merge costs = union half area + a grid term, scored on cells of three random boxes (only one pair can be merged first).
// Per axis: L = size of the smallest grid cell (scene cube halved repeatedly) holding both centres, t = distance of the nearer centre to a plane of spacing L / 2.
#define ALGO_LIB
#include "algo.cu"
#include <map>
#include <random>
static double cellSize(double a, double b) { double L = 1; for (int k = 0; k < 30; ++k) { const double h = L / 2; if (std::floor(a / h) != std::floor(b / h)) return L; L = h; } return 0; }
static double tri(double x, double h) { const double f = x / h - std::floor(x / h); return h * std::min(f, 1 - f); }
int main(int ac, char** av) {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); const int G = 16, cells = G * G * G; const float w = 1.0f / G;
    for (float size : {1e-3f, 0.1f, 0.4f}) { std::map<std::string, std::array<long long, 2>> hit; long long N = 0;
        for (int seed = 0; seed < 8; ++seed) { std::mt19937 g(seed); std::uniform_real_distribution<float> U(0, 1); std::vector<float> V;
            for (int c = 0; c < cells; ++c) { const int id[3] = {c % G, c / G % G, c / G / G}; for (int i = 0; i < 3; ++i) { float p[3]; for (int k = 0; k < 3; ++k) p[k] = (id[k] + 0.01f + 0.48f * U(g)) * w; const float sz = size * 0.5f * w * (0.2f + 1.8f * U(g)); for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(p[k] + (U(g) - 0.5f) * sz); } }
            for (int q = 0; q < 2; ++q) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(q ? (v == k ? 1 - 1e-4f : 1.0f) : (v == k ? 1e-4f : 0.0f));
            std::vector<Bx> T(V.size() / 9); for (size_t i = 0; i < V.size(); ++i) { Bx& b = T[i / 9]; b.l[i % 3] = std::min(b.l[i % 3], V[i]); b.h[i % 3] = std::max(b.h[i % 3], V[i]); }
            Wide W; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); std::vector<std::vector<u32>> mem(W.par.size()); for (u32 t = 0; t < W.at.size(); ++t) if (W.at[t] >= 0) mem[W.at[t]].push_back(t);
            for (auto& m : mem) { if (m.size() != 2 || m[0] / 3 != m[1] / 3 || m[0] / 3 >= (u32)cells) continue; ++N; const u32 b = m[0] / 3 * 3, lone = 3 * b + 3 - m[0] - m[1];
                auto test = [&](const char* nm, auto f) { int bi = 0; double bv = 1e30; for (int l = 0; l < 3; ++l) { const double v = f(T[b + (l + 1) % 3], T[b + (l + 2) % 3]); if (v < bv) { bv = v; bi = l; } } hit[nm][0] += b + bi == lone; };
                const Bx* B = &T[b]; (void)B; auto TR = [&](double x, double L) { return tri(x, L / 2); };
                test("0 plain area", [&](const Bx& x, const Bx& y) { return (double)uni(x, y).area(); });
                test("1 centres", [&](const Bx& x, const Bx& y) { double s = uni(x, y).area(); for (int k = 0; k < 3; ++k) { const double a = 0.5 * ((double)x.l[k] + x.h[k]), c = 0.5 * ((double)y.l[k] + y.h[k]), L = cellSize(a, c); if (L > 0) s += L * std::min(TR(a, L), TR(c, L)); } return s; });
                test("2 edges of the combined box", [&](const Bx& x, const Bx& y) { const Bx q = uni(x, y); double s = q.area(); for (int k = 0; k < 3; ++k) { const double L = cellSize(q.l[k], q.h[k]); if (L > 0) s += L * std::min(TR(q.l[k], L), TR(q.h[k], L)); } return s; });
                test("3 same minus each box's own", [&](const Bx& x, const Bx& y) { auto f = [&](const Bx& q) { double s = q.area(); for (int k = 0; k < 3; ++k) { const double L = cellSize(q.l[k], q.h[k]); if (L > 0) s += L * std::min(TR(q.l[k], L), TR(q.h[k], L)); } return s; }; return f(uni(x, y)) - f(x) - f(y); });
                test("4 cell of centres, edges of combined", [&](const Bx& x, const Bx& y) { const Bx q = uni(x, y); double s = q.area(); for (int k = 0; k < 3; ++k) { const double L = cellSize(0.5 * ((double)x.l[k] + x.h[k]), 0.5 * ((double)y.l[k] + y.h[k])); if (L > 0) s += L * std::min(TR(q.l[k], L), TR(q.h[k], L)); } return s; });
                test("5 only planes inside (crossing part)", [&](const Bx& x, const Bx& y) { const Bx q = uni(x, y); double s = q.area(); for (int k = 0; k < 3; ++k) { const double L = cellSize(q.l[k], q.h[k]); if (L > 0) { const double m = (std::floor(q.l[k] / L) + 0.5) * L; s += L * std::min(m - q.l[k], q.h[k] - m); } } return s; });
                test("6 centres, area of centres' box", [&](const Bx& x, const Bx& y) { double s = 0, e[3]; for (int k = 0; k < 3; ++k) { const double a = 0.5 * ((double)x.l[k] + x.h[k]), c = 0.5 * ((double)y.l[k] + y.h[k]), L = cellSize(a, c); e[k] = std::fabs(a - c); if (L > 0) s += L * std::min(TR(a, L), TR(c, L)); } return s + e[0] * e[1] + e[1] * e[2] + e[2] * e[0]; });
            } }
        printf("triangle size %.3f, %lld cells\n", size, N); for (auto& h : hit) printf("   %-36s %.2f%%\n", h.first.c_str(), 100.0 * h.second[0] / N); fflush(stdout); }
}
