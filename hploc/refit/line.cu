// line: three equal boxes in a row along x (C, A, B). Map of A's partner over A's x position and C's relative distance r. Any fair measure of
// closeness switches at r = 1 everywhere. scale shrinks the whole picture towards the cell's origin: a self-similar rule keeps the map.
#define ALGO_LIB
#include "algo.cu"
#include <random>
int main(int ac, char** av) {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); const int G = 16, cells = G * G * G; const float w = 1.0f / G; std::mt19937 g(1); std::uniform_real_distribution<float> U(0, 1);
    struct S { float d, yz, box, scale; int ax; }; const S st[] = {{0.08f, 0.40f, 0.05f, 1, 0}, {0.08f, 0.27f, 0.05f, 1, 0}, {0.08f, 0.40f, 0.05f, 0.5f, 0}, {0.08f, 0.40f, 0.05f, 1, 1}, {0.08f, 0.40f, 0.15f, 1, 0}, {0.16f, 0.40f, 0.05f, 1, 0}};
    for (auto& s : st) { const int NX = 96, NR = 42; std::vector<std::array<int, 3>> H(NX * NR, {0, 0, 0});
        for (int rep = 0; rep < 30; ++rep) { std::vector<float> V; std::vector<int> bin(cells); for (int c = 0; c < cells; ++c) { const int id[3] = {c % G, c / G % G, c / G / G}; const int ix = (int)(U(g) * NX), ir = (int)(U(g) * NR); bin[c] = ix * NR + ir; const float r = powf(2.0f, (ir - NR / 2 + 0.5f) / 20.0f), x = 0.2f + 0.6f * (ix + 0.5f) / NX;
                for (int i = 0; i < 3; ++i) { float p[3] = {s.yz, s.yz, s.yz}; p[s.ax] = x + (i == 1 ? s.d : i == 2 ? -r * s.d : 0); for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back((id[k] + s.scale * (p[k] + (k == s.ax ? (v == 1 ? 1e-5f : 0) : (v == (k == (s.ax + 1) % 3 ? 1 : 2) ? 0.5f : -0.5f) * s.box))) * w); } }
            for (int q = 0; q < 2; ++q) for (int v = 0; v < 3; ++v) for (int k = 0; k < 3; ++k) V.push_back(q ? (v == k ? 1 - 1e-4f : 1.0f) : (v == k ? 1e-4f : 0.0f));
            Wide W; optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); std::vector<std::vector<u32>> mem(W.par.size()); for (u32 t = 0; t < W.at.size(); ++t) if (W.at[t] >= 0) mem[W.at[t]].push_back(t); for (auto& m : mem) if (m.size() == 2 && m[0] / 3 == m[1] / 3 && m[0] / 3 < (u32)cells) ++H[bin[m[0] / 3]][m[0] % 3 + m[1] % 3 - 1]; }
        printf("axis %c, distance %.2f, other axes at %.2f, box %.2f, scale %.2f | across: A at 0.2..0.8 of the cell; down: r 2 .. 0.5\n", 'x' + s.ax, s.d, s.yz, s.box, s.scale);
        for (int ir = NR - 1; ir >= 0; ir -= 2) { printf("%5.2f ", powf(2.f, (ir - NR / 2) / 20.f)); for (int ix = 0; ix < NX; ++ix) { int b = 0, c = 0, o = 0; for (int z = 0; z < 2; ++z) { auto& h = H[ix * NR + ir - z]; b += h[0]; c += h[1]; o += h[2]; } putchar(o ? 'o' : b && c ? '*' : b ? 'B' : c ? 'C' : '.'); } printf("\n"); } fflush(stdout); }
}
