// sm12 <count> <seed> : mesh chunks of 13..32 triangles: how many are not identical?
#define VAR_LIB
#include "var.cu"
struct Cs { std::vector<Bx> T; std::vector<Set> S; Wide W; };
int main(int ac, char** av) { setvbuf(stdout, nullptr, _IONBF, 0); CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); const std::vector<std::vector<float>> M = {loadV("../scenes/dragon.raw"), loadV("../scenes/sponza.raw"), loadV("../scenes/conference.bin"), loadV("../scenes/buddha.bin")}; std::vector<Cs> A; std::mt19937 g(atoi(av[2])); for (int s = 0; s < atoi(av[1]); ++s) { const auto& m = M[s & 3]; const int n = 13 + g() % 20; const size_t a = (((size_t)g() << 16) ^ g()) % (m.size() / 9 - n); const std::vector<float> V(m.begin() + 9 * a, m.begin() + 9 * (a + n)); Cs c; c.T = boxes(V); c.S = optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &c.W); A.push_back(std::move(c)); }
    { int bad[4] = {}; for (size_t i = 0; i < A.size(); ++i) { Tree t; const auto w = fastBuildSmall(A[i].T, t); bad[i & 3] += !compareNodes(A[i].S, A[i].W, t, w).same(); } printf("wrong: dragon %d sponza %d conference %d buddha %d\n", bad[0], bad[1], bad[2], bad[3]); } }
