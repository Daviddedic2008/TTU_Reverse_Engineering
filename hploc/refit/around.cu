// around: the same triple in 1/8 of the cells, with different surroundings; does the surrounding change which pair merges?
#define MIXED_LIB
#include "mixed.cu"
int main() {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); const Tp t{{.072, .600, .300}, {0, .183, .300}, {.828, .407, .300}};
    const char* nm[] = {"nothing", "same triple", "random triples, same size", "random triples, tiny", "random triples, large (.4)", "one triangle, same size", "one huge triangle (3 subcells)", "9 random, same size"};
    for (double b : {.05, .12, .2}) for (int mode = 0; mode < 8; ++mode) { printf("b %.2f, around: %-32s pq/qs/hidden by q:", b, nm[mode]);
        for (double x : {.30, .33, .35, .36, .365, .368, .372, .38, .40, .45}) { int cnt[2] = {}, tot = 0; for (int seed = 0; seed < 4; ++seed) { std::mt19937 g(seed); std::uniform_real_distribution<double> U(0, 1); std::vector<float> V; std::vector<int> cell; auto put = [&](const int* id, const double* p, double s, int c) { for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back((float)((id[k] + 0.125 * (p[k] + (v == k ? 0.5 : -0.5) * s)) * w)); cell.push_back(c); };
                for (int c = 0; c < cells; ++c) { const int id[3] = {c % G, c / G % G, c / G / G}; const bool test = (id[0] * 5 + id[1] * 3 + id[2]) % 8 == seed; const double q[3] = {x, t.q[1], t.q[2]}; if (test || mode == 1) { put(id, t.p, b, test ? c : -1); put(id, q, b, test ? c : -1); put(id, t.s, b, test ? c : -1); tot += test; continue; } if (!mode) continue; const int num = mode == 5 || mode == 6 ? 1 : mode == 7 ? 9 : 3; const double s = mode == 3 ? .001 : mode == 4 ? .4 : mode == 6 ? 3 : b; for (int i = 0; i < num; ++i) { const double r[3] = {U(g), U(g), U(g)}; put(id, r, s, -1); } }
                for (int q = 0; q < 2; ++q) { for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(q ? (v == k ? 1 - 1e-4f : 1.0f) : (v == k ? 1e-4f : 0.0f)); cell.push_back(-1); }
                std::vector<int> first(cells, -1); for (size_t i = 0; i < cell.size(); ++i) if (cell[i] >= 0 && first[cell[i]] < 0) first[cell[i]] = (int)i; Wide W; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); std::vector<std::vector<u32>> mem(W.par.size()); for (u32 a = 0; a < W.at.size(); ++a) if (W.at[a] >= 0) mem[W.at[a]].push_back(a);
                for (auto& m : mem) if (m.size() == 2 && cell[m[0]] >= 0 && cell[m[0]] == cell[m[1]]) { const int f = first[cell[m[0]]], s = m[0] + m[1] - 2 * f; if (s == 1) ++cnt[0]; if (s == 3) ++cnt[1]; } }
            printf("  %.3f %d/%d", x, cnt[0], cnt[1]); }
        printf("\n"); fflush(stdout); }
}
