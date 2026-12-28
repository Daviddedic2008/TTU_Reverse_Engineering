// three: cells of n = 3 triangles, well apart. Only one pair can be merged first, so the pair OptiX fast build picks exposes its merge rule.
#define ALGO_LIB
#include "algo.cu"
#include "hier.hpp"
#include <map>
#include <random>
int main(int ac, char** av) {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx));
    for (float spread : {0.05f, 0.2f, 0.4f}) for (float size : {0.001f, 0.02f, 0.2f}) {
        const int G = 16; const float w = 1.0f / G; std::mt19937 g(5); std::uniform_real_distribution<float> U(0, 1); std::vector<float> V; const int cells = G * G * G;
        for (int c = 0; c < cells; ++c) { const int id[3] = {c % G, c / G % G, c / G / G}; for (int i = 0; i < 3; ++i) { float p[3]; for (int k = 0; k < 3; ++k) p[k] = (id[k] + 0.5f + (U(g) - 0.5f) * spread) * w; const float sz = size * spread * w * (0.2f + 1.8f * U(g)); for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(p[k] + (U(g) - 0.5f) * sz); } }
        for (int q = 0; q < 2; ++q) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(q ? (v == k ? 1 - 1e-4f : 1.0f) : (v == k ? 1e-4f : 0.0f));
        std::vector<Bx> T(V.size() / 9); for (size_t i = 0; i < V.size(); ++i) { Bx& b = T[i / 9]; b.l[i % 3] = std::min(b.l[i % 3], V[i]); b.h[i % 3] = std::max(b.h[i % 3], V[i]); }
        const auto o = order(V, T, Key{false, 2, false, 0, 20, false}); std::vector<u32> rank(T.size()); for (u32 i = 0; i < o.size(); ++i) rank[o[i].second] = i;
        Wide w3; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &w3); std::vector<std::vector<u32>> mem(w3.par.size()); for (u32 t = 0; t < w3.at.size(); ++t) for (int x = w3.at[t]; x >= 0; x = w3.par[x]) if (w3.n[x] <= 3) mem[x].push_back(t);
        long long single = 0, pair = 0, cross = 0, whole = 0; std::map<std::string, int> hit; int rankPair[3] = {}, wholeOrder[6] = {};
        for (auto& m : mem) { if (m.empty()) continue; if (m.size() == 1) { ++single; continue; } bool in = true; for (u32 t : m) in &= t / 3 == m[0] / 3; if (m[0] / 3 >= (u32)cells) continue; if (!in) { ++cross; continue; } if (m.size() == 3) { ++whole; continue; } ++pair;
            const u32 b = m[0] / 3 * 3; u32 r[3] = {b, b + 1, b + 2}; std::sort(r, r + 3, [&](u32 x, u32 y) { return rank[x] < rank[y]; }); const u32 lone = 3 * b + 3 - m[0] - m[1]; ++rankPair[lone == r[0] ? 0 : lone == r[2] ? 1 : 2];  // pair = last two, first two, outer two
            auto test = [&](const char* nm, auto f) { int bi = 0; float bv = FLT_MAX; for (int l = 0; l < 3; ++l) { const float v = f(b + (l + 1) % 3, b + (l + 2) % 3); if (v < bv) { bv = v; bi = l; } } hit[nm] += b + bi == lone; };
            test("union area", [&](u32 x, u32 y) { return uni(T[x], T[y]).area(); });
            test("area increase", [&](u32 x, u32 y) { return uni(T[x], T[y]).area() - T[x].area() - T[y].area(); });
            test("union volume", [&](u32 x, u32 y) { const Bx q = uni(T[x], T[y]); return (q.h[0] - q.l[0]) * (q.h[1] - q.l[1]) * (q.h[2] - q.l[2]); });
            test("union diagonal", [&](u32 x, u32 y) { const Bx q = uni(T[x], T[y]); float s = 0; for (int k = 0; k < 3; ++k) s += (q.h[k] - q.l[k]) * (q.h[k] - q.l[k]); return s; });
            test("union longest side", [&](u32 x, u32 y) { const Bx q = uni(T[x], T[y]); float s = 0; for (int k = 0; k < 3; ++k) s = std::max(s, q.h[k] - q.l[k]); return s; });
            test("centre distance", [&](u32 x, u32 y) { float s = 0; for (int k = 0; k < 3; ++k) { const float d = T[x].l[k] + T[x].h[k] - T[y].l[k] - T[y].h[k]; s += d * d; } return s; });
            test("centre distance L1", [&](u32 x, u32 y) { float s = 0; for (int k = 0; k < 3; ++k) s += fabsf(T[x].l[k] + T[x].h[k] - T[y].l[k] - T[y].h[k]); return s; });
            test("Morton distance", [&](u32 x, u32 y) { return (float)(o[rank[x]].first ^ o[rank[y]].first); });
            test("worst union area", [&](u32 x, u32 y) { return -uni(T[x], T[y]).area(); });
        }
        printf("spread %.2f size %.3f: whole %lld, pairs %lld, across cells %lld, single %lld | pair is first two %d, last two %d, outer two %d\n ", spread, size, whole, pair, cross, single, rankPair[1], rankPair[0], rankPair[2]); for (auto& h : hit) printf(" %s %.1f%% |", h.first.c_str(), 100.0 * h.second / pair); printf("\n"); fflush(stdout);
    }
}
