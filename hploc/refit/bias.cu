// bias: B and C on opposite sides of A along the cell's diagonal, C at r x the distance of B. The r where A changes partner, against A's position
// along x. An unbiased rule gives 1 everywhere.
#define ALGO_LIB
#include "algo.cu"
#include <random>
int main(int ac, char** av) {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); const int G = 16, cells = G * G * G; const float w = 1.0f / G; std::mt19937 g(1); std::uniform_real_distribution<float> U(0, 1);
    for (float d : {0.15f, 0.075f}) for (float yz : {0.4f, 0.45f}) { const int NX = 96, NR = 81; std::vector<std::array<int, 2>> H(NX * NR, {0, 0});
        for (int rep = 0; rep < 40; ++rep) { std::vector<float> V; std::vector<int> bin(cells); for (int c = 0; c < cells; ++c) { const int id[3] = {c % G, c / G % G, c / G / G}; const int ix = (int)(U(g) * NX), ir = (int)(U(g) * NR); bin[c] = ix * NR + ir; const float r = powf(2.0f, (ir - NR / 2) / 40.0f); const float A[3] = {0.25f + 0.5f * ix / NX, yz, yz}; 
                for (int i = 0; i < 3; ++i) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back((id[k] + A[k] + (i == 1 ? d : i == 2 ? -r * d : 0)) * w + (v == k ? 1.0f / (1 << 20) : 0)); }
            for (int q = 0; q < 2; ++q) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(q ? (v == k ? 1 - 1e-4f : 1.0f) : (v == k ? 1e-4f : 0.0f));
            Wide W; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); std::vector<std::vector<u32>> mem(W.par.size()); for (u32 t = 0; t < W.at.size(); ++t) if (W.at[t] >= 0) mem[W.at[t]].push_back(t); for (auto& m : mem) if (m.size() == 2 && m[0] / 3 == m[1] / 3 && m[0] / 3 < (u32)cells) { const int s = m[0] % 3 + m[1] % 3; if (s < 3) ++H[bin[m[0] / 3]][s - 1]; } }
        printf("distance %.3f cells, y = z = %.2f. across: x of A, 16..48 (1/64 cell); down: r from 2 to 0.5. B / C = A's partner, * both, . never seen as a pair\n", d, yz);
        for (int ir = NR - 1; ir >= 0; ir -= 2) { printf("%5.2f ", powf(2.f, (ir - NR / 2) / 40.f)); for (int ix = 0; ix < NX; ++ix) { int b = 0, c = 0; for (int z = 0; z < 2 && ir - z >= 0; ++z) { b += H[ix * NR + ir - z][0]; c += H[ix * NR + ir - z][1]; } putchar(b && c ? '*' : b ? 'B' : c ? 'C' : '.'); } printf("\n"); } fflush(stdout); }
}
