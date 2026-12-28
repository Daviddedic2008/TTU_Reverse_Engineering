// wide <scene> : how fast build collapses its binary tree. Uses only wide nodes whose own set and all child sets are nodes of the model's binary tree.
#define ALGO_LIB
#include "algo.cu"
#include "hier.hpp"
#include <map>
#include <thread>
#include <atomic>
#include <unordered_map>
int main(int ac, char** av) {
    std::vector<float> A, V; const std::string s = av[1]; if (s.substr(s.size() - 4) == ".bin") { FILE* f = fopen(av[1], "rb"); _fseeki64(f, 0, SEEK_END); A.resize(_ftelli64(f) / 4); rewind(f); fread(A.data(), 4, A.size(), f); fclose(f); } else { FILE* f = fopen(av[1], "r"); float x; while (fscanf(f, "%f", &x) == 1) A.push_back(x); fclose(f); }
    for (size_t i = 0; i + 9 <= A.size(); i += 9) { const float* p = &A[i]; const ttu::vec3 c = ttu::cross({p[3] - p[0], p[4] - p[1], p[5] - p[2]}, {p[6] - p[0], p[7] - p[1], p[8] - p[2]}); if (c.x || c.y || c.z) V.insert(V.end(), p, p + 9); }
    const u32 n = (u32)(V.size() / 9); std::vector<Bx> T(n); for (u32 i = 0; i < n; ++i) for (int c = 0; c < 9; ++c) { T[i].l[c % 3] = std::min(T[i].l[c % 3], V[9 * (size_t)i + c]); T[i].h[c % 3] = std::max(T[i].h[c % 3], V[9 * (size_t)i + c]); }
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); Wide W; const auto S = optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); u32 lost = 0; for (int a : W.at) lost += a < 0;
    Tree t = fastBuildModel(T); t.sets(); std::unordered_map<u64, int> at; at.reserve(t.N.size() * 2); for (int i = 0; i < (int)t.N.size(); ++i) at[t.N[i].h] = i;
    const int W0 = (int)W.par.size(); int M = W0; for (int a : W.at) M = std::min(M, a); std::vector<int> bn(W0, -1); bn[0] = t.root; for (int i = 1; i < W0; ++i) { auto f = at.find(S[i - 1].h); if (f != at.end()) bn[i] = f->second; }
    std::vector<std::vector<int>> kid(M); for (int i = 1; i < W0; ++i) kid[W.par[i]].push_back(i);
    struct Ex { int node; std::vector<int> keep; }; std::vector<Ex> E; std::vector<char> isLeaf(t.N.size(), 0), isWide(t.N.size(), 0); for (int i = M; i < W0; ++i) if (bn[i] >= 0) isLeaf[bn[i]] = 1; for (int i = 0; i < M; ++i) if (bn[i] >= 0) isWide[bn[i]] = 1;
    int nf = 0, nfs = 0; for (int i = 0; i < M; ++i) { bool ok = bn[i] >= 0; for (int k : kid[i]) ok &= bn[k] >= 0; if (!ok) continue; Ex e{bn[i], {}}; bool single = true; for (int k : kid[i]) { e.keep.push_back(bn[k]); single &= t.N[bn[k]].n == 1; } if (e.keep.size() < 12) { ++nf; nfs += single; } E.push_back(e); }
    printf("%s: %zu usable wide nodes, %d not full, of which %d have only single triangles left\n", av[1], E.size(), nf, nfs);
    // dynamic programming (Ylitie et al. 2017): best forest of up to 12 roots; leaf cost area * (count * p + f), node cost area * c
    std::vector<int> ord, stk = {t.root}; while (!stk.empty()) { int v = stk.back(); stk.pop_back(); ord.push_back(v); if (t.N[v].l >= 0) { stk.push_back(t.N[v].l); stk.push_back(t.N[v].r); } }
    struct P { float c[13]; char sp[13]; char leaf; };
    struct Va { int lim; float p, f; int tie; }; std::vector<Va> va; for (float p : {0.06f, 0.08f, 0.09f, 0.1f, 0.11f, 0.12f, 0.125f, 0.13f, 0.14f, 0.15f, 0.17f, 0.2f}) for (float f : {0.f, 0.02f, 0.05f, 0.1f, 0.2f}) va.push_back({16, p, f, 0}); for (float p : {0.1f, 0.12f, 0.125f, 0.15f}) for (int tie : {1, 2, 3}) va.push_back({16, p, 0, tie});
    std::vector<std::array<double, 4>> out(va.size()); std::vector<std::thread> th; std::atomic<int> next{0};
    for (int w = 0; w < 8; ++w) th.emplace_back([&] { std::vector<P> D(t.N.size()); for (int y; (y = next++) < (int)va.size();) { const auto V1 = va[y];
        for (size_t z = ord.size(); z--;) { const int v = ord[z]; const Nd& d = t.N[v]; P& q = D[v]; const float A = d.b.area(); const float lc = d.n <= (u32)V1.lim ? A * (V1.p * d.n + V1.f) : FLT_MAX; if (d.l < 0) { for (int i = 1; i < 13; ++i) { q.c[i] = lc; q.sp[i] = i > 1 ? -1 : 0; } q.leaf = 1; continue; } const P &a = D[d.l], &b = D[d.r];
            for (int i = 2; i < 13; ++i) { q.c[i] = FLT_MAX; q.sp[i] = 1; for (int j = 1; j < i; ++j) { const float x = a.c[j] + b.c[i - j]; if (V1.tie & 1 ? x <= q.c[i] : x < q.c[i]) { q.c[i] = x; q.sp[i] = (char)j; } } } const float ic = q.c[12] + A; q.leaf = lc <= ic; q.c[1] = std::min(lc, ic); q.sp[1] = 0; for (int i = 2; i < 12; ++i) if (V1.tie & 2 ? q.c[i - 1] < q.c[i] : q.c[i - 1] <= q.c[i]) { q.c[i] = q.c[i - 1]; q.sp[i] = -1; } }
        long long good = 0, inter = 0, kept = 0, lg = 0, ln = 0; for (auto& e : E) { std::unordered_set<int> want(e.keep.begin(), e.keep.end()); int k = 0, g = 0; const Nd& r = t.N[e.node]; const int j0 = D[e.node].sp[12]; std::vector<std::pair<int, int>> q = {{r.l, j0}, {r.r, 12 - j0}}; while (!q.empty()) { auto [v, i] = q.back(); q.pop_back(); while (D[v].sp[i] == -1) --i; if (i == 1 || t.N[v].l < 0) { ++k; g += want.count(v) > 0; continue; } const int j = D[v].sp[i]; q.push_back({t.N[v].l, j}); q.push_back({t.N[v].r, i - j}); } good += g == k && k == (int)want.size(); inter += g; kept += want.size(); for (int v : e.keep) if (t.N[v].n >= 9 && t.N[v].n <= 16) { ++ln; lg += (bool)D[v].leaf == (bool)isLeaf[v]; } }
        out[y] = {100.0 * good / E.size(), 100.0 * inter / kept, 100.0 * lg / std::max(1ll, ln), (double)y}; } }); for (auto& x : th) x.join(); std::sort(out.begin(), out.end(), [](auto& a, auto& b) { return a[0] > b[0]; });
    for (int i = 0; i < 16; ++i) { auto& q = va[(int)out[i][3]]; printf("  per triangle %.3f, per leaf %.2f, tie %d: whole nodes %.2f%%, children %.2f%%, leaf-or-node right (9-16) %.2f%%\n", q.p, q.f, q.tie, out[i][0], out[i][1], out[i][2]); }
}
