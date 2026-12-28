// flips: many near-tied triples slid along one axis; histogram of where each point sits in its cell at the moment the chosen pair flips.
#define ALGO_LIB
#include "algo.cu"
#include <random>
int main(int ac, char** av) {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); const int G = 16, cells = G * G * G; const float w = 1.0f / G; const float ext = ac > 1 ? (float)atof(av[1]) : 0.6f; const int want = ac > 2 ? atoi(av[2]) : 60;
    for (int ax = 0; ax < 3; ++ax) { std::vector<int> H(128, 0); int nf = 0, used = 0; float gap = 0;
        for (int seed = 0; used < want && seed < 4000; ++seed) { std::mt19937 g(seed); std::uniform_real_distribution<float> U(0, 1); float P[3][3]; for (auto& p : P) for (float& x : p) x = ext * U(g); float off[3]; const float room = 0.98f - ext; for (float& f : off) f = 0.01f + room * U(g);
            float a[3]; for (int l = 0; l < 3; ++l) { const float *x = P[(l + 1) % 3], *y = P[(l + 2) % 3]; const float d[3] = {fabsf(x[0] - y[0]), fabsf(x[1] - y[1]), fabsf(x[2] - y[2])}; a[l] = d[0] * d[1] + d[1] * d[2] + d[2] * d[0]; } float so[3] = {a[0], a[1], a[2]}; std::sort(so, so + 3); if (so[1] > 1.2f * so[0]) continue; ++used;
            std::vector<int> perm(cells), ch(cells, 3); std::iota(perm.begin(), perm.end(), 0);
            for (int rep = 0; rep < 5; ++rep) { std::shuffle(perm.begin(), perm.end(), g); std::vector<float> V; V.reserve(9 * (3 * cells + 2)); for (int c = 0; c < cells; ++c) { const int id[3] = {c % G, c / G % G, c / G / G}; float o[3] = {off[0], off[1], off[2]}; o[ax] = 0.01f + room * perm[c] / cells; for (int i = 0; i < 3; ++i) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back((id[k] + P[i][k] + o[k]) * w + (v == k ? 1.0f / (1 << 20) : 0)); }
                for (int q = 0; q < 2; ++q) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(q ? (v == k ? 1 - 1e-4f : 1.0f) : (v == k ? 1e-4f : 0.0f));
                Wide W; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); std::vector<std::vector<u32>> mem(W.par.size()); for (u32 t = 0; t < W.at.size(); ++t) if (W.at[t] >= 0) mem[W.at[t]].push_back(t); for (auto& m : mem) if (m.size() == 2 && m[0] / 3 == m[1] / 3 && m[0] / 3 < (u32)cells) ch[perm[m[0] / 3]] = 3 - m[0] % 3 - m[1] % 3; }
            std::vector<int> v; for (int i = 0; i < cells; ++i) if (ch[i] < 3) v.push_back(i); const int K = 12;  // a clean flip: K equal answers before, K after
            for (int i = K; i + K <= (int)v.size(); ++i) { bool ok = ch[v[i]] != ch[v[i - 1]] && v[i] - v[i - 1] < 40; for (int j = 1; j < K && ok; ++j) ok = ch[v[i + j]] == ch[v[i]] && ch[v[i - 1 - j]] == ch[v[i - 1]]; if (!ok) continue; ++nf; gap += 64 * room * (v[i] - v[i - 1]) / cells; const float o = 0.01f + room * 0.5f * (v[i - 1] + v[i]) / cells; for (int p = 0; p < 3; ++p) ++H[std::min(127, (int)(128 * (P[p][ax] + o)))]; } }
        printf("axis %c: %d triples, %d flips (located to %.2f units on average). points at flips, position in the cell in 1/128 (average %.1f per bin), bins over 2x average:\n ", 'x' + ax, used, nf, gap / std::max(1, nf), 3.0 * nf / 128); for (int b = 0; b < 128; ++b) if (H[b] > 2 * 3.0 * nf / 128) printf(" %d:%d", b, H[b]); printf("\n"); fflush(stdout); }
}
