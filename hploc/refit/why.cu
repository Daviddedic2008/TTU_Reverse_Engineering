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
    std::vector<P> D(t.N.size()); for (size_t z = ord.size(); z--;) { const int v = ord[z]; const Nd& d = t.N[v]; P& q = D[v]; const float A = d.b.area(); const float lc = d.n <= 16 ? A * 0.125f * d.n : FLT_MAX; if (d.l < 0) { for (int i = 1; i < 13; ++i) { q.c[i] = lc; q.sp[i] = i > 1 ? -1 : 0; } q.leaf = 1; continue; } const P &a = D[d.l], &b = D[d.r];
        for (int i = 2; i < 13; ++i) { q.c[i] = FLT_MAX; q.sp[i] = 1; for (int j = 1; j < i; ++j) { const float x = a.c[j] + b.c[i - j]; if (x < q.c[i]) { q.c[i] = x; q.sp[i] = (char)j; } } } const float ic = q.c[12] + A; q.leaf = lc <= ic; q.c[1] = std::min(lc, ic); q.sp[1] = 0; for (int i = 2; i < 12; ++i) if (q.c[i - 1] < q.c[i]) { q.c[i] = q.c[i - 1]; q.sp[i] = -1; } }
    long long bk[7][6] = {}, cs[7][3] = {}; int shown = 0; long long pt[4] = {};
    for (auto& e : E) { std::unordered_set<int> want(e.keep.begin(), e.keep.end()); int g = 0; std::vector<int> mine; const Nd& r = t.N[e.node]; const int j0 = D[e.node].sp[12]; std::vector<std::pair<int, int>> q = {{r.l, j0}, {r.r, 12 - j0}}; while (!q.empty()) { auto [v, i] = q.back(); q.pop_back(); while (D[v].sp[i] == -1) --i; if (i == 1 || t.N[v].l < 0) { mine.push_back(v); g += want.count(v) > 0; continue; } const int j = D[v].sp[i]; q.push_back({t.N[v].l, j}); q.push_back({t.N[v].r, i - j}); }
        const bool ok = g == (int)mine.size() && mine.size() == want.size(); const int b = r.n <= 12 ? 0 : r.n <= 16 ? 1 : r.n <= 32 ? 2 : r.n <= 64 ? 3 : r.n <= 256 ? 4 : r.n <= 4096 ? 5 : 6; ++cs[b][0]; cs[b][1] += ok; if (ok) continue; double ct = 0, cm = 0; for (int v : e.keep) ct += D[v].c[1]; for (int v : mine) cm += D[v].c[1]; const double rel = (ct - cm) / cm; ++bk[b][rel < -1e-6 ? 0 : rel < 1e-6 ? 1 : rel < 1e-3 ? 2 : rel < 1e-2 ? 3 : rel < 0.05 ? 4 : 5]; bool sm = true; for (int v : mine) sm &= t.N[v].n <= 16; for (int v : e.keep) sm &= t.N[v].n <= 16;
        ++pt[(mine.size() == 12) * 2 + (want.size() == 12)];
        if (shown < 8 && r.n <= 40 && rel > 1e-3) { ++shown; std::unordered_set<int> K(mine.begin(), mine.end()); printf("  node of %u, theirs %zu children cost %.4f of node, ours %zu cost %.4f\n    ", r.n, want.size(), ct / r.b.area(), mine.size(), cm / r.b.area()); std::function<void(int, int)> pr = [&](int v, int st) { const Nd& d = t.N[v]; const bool a = want.count(v), b = K.count(v); printf(" (%u a%.3f%s%s", d.n, d.b.area() / r.b.area(), a ? isLeaf[v] ? " THEIRS" : " THEIRS-wide" : "", b ? D[v].leaf ? " OURS" : " OURS-wide" : ""); st |= a | b << 1; if (st != 3) { pr(d.l, st); pr(d.r, st); } printf(")"); }; pr(e.node, 0); printf("\n"); } }
    const char* bn2[] = {"<=12", "13-16", "17-32", "33-64", "65-256", "257-4096", "more"}; printf("node size: count, whole nodes right | for the wrong ones, extra cost of OptiX's choice: lower, equal, <0.1%%, <1%%, <5%%, more\n"); for (int b = 0; b < 7; ++b) printf("  %-9s %lld, %.2f%% | %lld %lld %lld %lld %lld %lld\n", bn2[b], cs[b][0], 100.0 * cs[b][1] / std::max(1ll, cs[b][0]), bk[b][0], bk[b][1], bk[b][2], bk[b][3], bk[b][4], bk[b][5]);
    printf("  wrong nodes: both not full %lld, only theirs full %lld, only ours full %lld, both full %lld\n", pt[0], pt[1], pt[2], pt[3]);
}
