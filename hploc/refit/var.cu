// var <scene...> : misses of the binary model for many variants of its details, all scenes at once.
#define ALGO_LIB
#include "algo.cu"
#include "hier.hpp"
#include "fb.hpp"
#include <thread>
#include <atomic>
#include <map>
static std::vector<float> loadV(const char* p) { std::vector<float> A, V; const std::string s = p; if (s.substr(s.size() - 4) == ".bin") { FILE* f = fopen(p, "rb"); _fseeki64(f, 0, SEEK_END); A.resize(_ftelli64(f) / 4); rewind(f); fread(A.data(), 4, A.size(), f); fclose(f); } else { FILE* f = fopen(p, "r"); float x; while (fscanf(f, "%f", &x) == 1) A.push_back(x); fclose(f); }
    for (size_t i = 0; i + 9 <= A.size(); i += 9) { const float* q = &A[i]; const ttu::vec3 c = ttu::cross({q[3] - q[0], q[4] - q[1], q[5] - q[2]}, {q[6] - q[0], q[7] - q[1], q[8] - q[2]}); if (c.x || c.y || c.z) V.insert(V.end(), q, q + 9); } return V; }
static std::vector<Bx> boxes(const std::vector<float>& V) { const size_t n = V.size() / 9; std::vector<Bx> T(n); for (size_t i = 0; i < n; ++i) for (int c = 0; c < 9; ++c) { T[i].l[c % 3] = std::min(T[i].l[c % 3], V[9 * i + c]); T[i].h[c % 3] = std::max(T[i].h[c % 3], V[9 * i + c]); } return T; }
#include <random>
static std::vector<float> rnd(int n, int seed) { std::vector<float> A; std::mt19937 g(seed); std::uniform_real_distribution<float> D(0, 1); const float sz = 0.3f / cbrtf((float)n); for (int i = 0; i < n; ++i) { const float p[3] = {D(g), D(g), D(g)}; for (int v = 0; v < 9; ++v) A.push_back(p[v % 3] + sz * (D(g) - 0.5f)); } return A; }
#ifndef VAR_LIB
int main(int ac, char** av) { setvbuf(stdout, nullptr, _IONBF, 0);
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); std::vector<std::vector<Set>> S; std::vector<Prep> P; for (int i = 1; i < ac; ++i) { const auto V = std::string(av[i])[0] == '#' ? rnd(atoi(av[i] + 1), i) : loadV(av[i]); S.push_back(optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD)); P.push_back(prep(boxes(V))); }
    std::vector<Opt> v; { Opt o; o.dup = 1; o.cost = 2; o.slot = 1; for (int g : {24, 23, 25, 32}) { o.grid = g; v.push_back(o); } o.grid = 24; for (int c : {1, 3, 9, 10, 12}) { o.cen = c; v.push_back(o); } o.cen = 0; for (int d : {0, 2, 3, 4}) { o.dup = d; v.push_back(o); } o.dup = 1; o.tie = 1; v.push_back(o); }
    std::vector<std::vector<int>> R(v.size(), std::vector<int>(P.size())); std::atomic<int> next{0}; std::vector<std::thread> th; for (int k = 0; k < 4; ++k) th.emplace_back([&] { for (;;) { const int j = next++; if (j >= (int)(v.size() * P.size())) return; const int a = j / (int)P.size(), s = j % (int)P.size(); const auto t0 = clock(); Prep rv; if (v[a].desc) { rv = P[s]; auto& q = rv.O; for (size_t i = 0; i < q.size();) { size_t j = i; while (j < q.size() && q[j].first == q[i].first) ++j; std::reverse(q.begin() + i, q.begin() + j); i = j; } } Fb f{v[a].desc ? rv : P[s], v[a]}; f.run(); if (a == 0) printf("scene %d %.1f s\n", s, (clock() - t0) / 1000.0); int m = 0; for (auto& q : S[s]) m += q.n >= 2 && !f.made.count(q.h); R[a][s] = m; } }); for (auto& t : th) t.join();
    for (size_t a = 0; a < v.size(); ++a) { printf("grid %d centre %d dup %d costtie %d slottie %d desc %d bits %3d cost %d area %2d centre %d sum %d dup %d :", v[a].grid, v[a].cen, v[a].dup, v[a].dtie, v[a].tie, v[a].desc, v[a].gb, v[a].cost, v[a].ar, v[a].ce, v[a].su, v[a].dup); for (int x : R[a]) printf(" %6d", x); printf("\n"); }
}
#endif
