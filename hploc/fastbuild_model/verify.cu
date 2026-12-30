// verify <scene> : the finished model of OptiX fast build (fixed settings) against the real tree, with plain H-PLOC for comparison.
#define ALGO_LIB
#include "algo.cu"
#include "hier.hpp"
#include <map>
int main(int ac, char** av) {
    std::vector<float> A, V; const std::string s = av[1]; if (s.substr(s.size() - 4) == ".bin") { FILE* f = fopen(av[1], "rb"); _fseeki64(f, 0, SEEK_END); A.resize(_ftelli64(f) / 4); rewind(f); fread(A.data(), 4, A.size(), f); fclose(f); } else { FILE* f = fopen(av[1], "r"); float x; while (fscanf(f, "%f", &x) == 1) A.push_back(x); fclose(f); }
    for (size_t i = 0; i + 9 <= A.size(); i += 9) { const float* p = &A[i]; const ttu::vec3 c = ttu::cross({p[3] - p[0], p[4] - p[1], p[5] - p[2]}, {p[6] - p[0], p[7] - p[1], p[8] - p[2]}); if (c.x || c.y || c.z) V.insert(V.end(), p, p + 9); }
    const u32 n = (u32)(V.size() / 9); std::vector<Bx> T(n); for (u32 i = 0; i < n; ++i) for (int c = 0; c < 9; ++c) { T[i].l[c % 3] = std::min(T[i].l[c % 3], V[9 * (size_t)i + c]); T[i].h[c % 3] = std::max(T[i].h[c % 3], V[9 * (size_t)i + c]); }
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); Wide W; const auto S = optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); u32 lost = 0; for (int a : W.at) lost += a < 0;
    Tree t = fastBuildModel(T); const auto x = t.sets(); int N = 0, m = 0; for (auto& q : S) if (q.n >= 2) { ++N; m += !x.count(q.h); } const WCheck c = compareWide(S, W, t);
    printf("RESULT triangles %u undecoded %u groups %d missed %d match %.4f | wide nodes %lld same %lld match %.3f ours %lld | leaves %lld same %lld match %.3f ours %lld | shared %lld same %lld match %.3f\n", n, lost, N, m, 100.0 * (N - m) / N, c.nodes, c.nodesOk, 100.0 * c.nodesOk / c.nodes, c.ours, c.leaves, c.leavesOk, 100.0 * c.leavesOk / c.leaves, c.ourLeaves, c.shared, c.sharedOk, 100.0 * c.sharedOk / c.shared);
}
