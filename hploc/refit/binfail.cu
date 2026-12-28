// binfail <scenes> <seed> <mode> <dir> : copy scenes whose binary tree misses a group of OptiX's; writes them out for bmiss
#define main copies_main
#include "copies.cu"
#undef main
int main(int ac, char** av) { setvbuf(stdout, nullptr, _IONBF, 0); CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); int k = 0; const int cnt = atoi(av[1]), seed = atoi(av[2]), mode = atoi(av[3]); for (int s = 0; s < cnt; ++s) { const auto V = copyScene(seed + s, mode); const auto S = optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD); const auto T = boxes(V); Tree t = fastBuildModel(T); const auto x = t.sets(); int miss = 0, tot = 0; for (auto& q : S) if (q.n >= 2) { ++tot; miss += !x.count(q.h); } if (!miss) continue; const Prep P = prep(T); int eq = 0; for (size_t i = 1; i < P.O.size(); ++i) eq += P.O[i].first == P.O[i - 1].first;
        char nm[200]; snprintf(nm, sizeof nm, "%s/m%d_%d.bin", av[4], mode, seed + s); FILE* f = fopen(nm, "wb"); fwrite(V.data(), 4, V.size(), f); fclose(f); printf("%s: %zu triangles, missed %d of %d, equal keys %d\n", nm, T.size(), miss, tot, eq); ++k; } printf("%d of %d scenes\n", k, cnt); }
