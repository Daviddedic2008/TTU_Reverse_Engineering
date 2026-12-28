// twice <scene> [n]: builds the same scene several times and counts groups that are not in the first build.
#define VAR_LIB
#include "var.cu"
int main(int ac, char** av) { setvbuf(stdout, nullptr, _IONBF, 0); CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); auto V = loadV(av[1]); if (ac > 2) V.resize(std::min(V.size(), (size_t)9 * atoi(av[2]))); std::unordered_set<u64> f; printf("%s %zu triangles, groups not in the first build:", av[1], V.size() / 9); for (int r = 0; r < 5; ++r) { const auto S = optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD); if (!r) { for (auto& s : S) f.insert(s.h); continue; } int d = 0; for (auto& s : S) d += !f.count(s.h); printf(" %d", d); } printf("\n"); }
