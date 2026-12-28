// wide <scene> : how fast build collapses its binary tree. Uses only wide nodes whose own set and all child sets are nodes of the model's binary tree.
#define ALGO_LIB
#include "algo.cu"
#include "hier.hpp"
#include <map>
#include <unordered_map>
int main(int ac, char** av) {
    std::vector<float> A, V; const std::string s = av[1]; if (s.substr(s.size() - 4) == ".bin") { FILE* f = fopen(av[1], "rb"); _fseeki64(f, 0, SEEK_END); A.resize(_ftelli64(f) / 4); rewind(f); fread(A.data(), 4, A.size(), f); fclose(f); } else { FILE* f = fopen(av[1], "r"); float x; while (fscanf(f, "%f", &x) == 1) A.push_back(x); fclose(f); }
    for (size_t i = 0; i + 9 <= A.size(); i += 9) { const float* p = &A[i]; const ttu::vec3 c = ttu::cross({p[3] - p[0], p[4] - p[1], p[5] - p[2]}, {p[6] - p[0], p[7] - p[1], p[8] - p[2]}); if (c.x || c.y || c.z) V.insert(V.end(), p, p + 9); }
    const u32 n = (u32)(V.size() / 9); std::vector<Bx> T(n); for (u32 i = 0; i < n; ++i) for (int c = 0; c < 9; ++c) { T[i].l[c % 3] = std::min(T[i].l[c % 3], V[9 * (size_t)i + c]); T[i].h[c % 3] = std::max(T[i].h[c % 3], V[9 * (size_t)i + c]); }
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); Wide W; const auto S = optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, &W); u32 lost = 0; for (int a : W.at) lost += a < 0;
    Tree t = fastBuildModel(T); t.sets(); std::unordered_map<u64, int> at; at.reserve(t.N.size() * 2); for (int i = 0; i < (int)t.N.size(); ++i) at[t.N[i].h] = i;
    const int W0 = (int)W.par.size(); int M = W0; for (int a : W.at) M = std::min(M, a); std::vector<int> bn(W0, -1); bn[0] = t.root; for (int i = 1; i < W0; ++i) { auto f = at.find(S[i - 1].h); if (f != at.end()) bn[i] = f->second; }
    std::vector<std::vector<int>> kid(M); for (int i = 1; i < W0; ++i) kid[W.par[i]].push_back(i);
    long long lh[40] = {}, kh[14] = {}, use = 0, lk[14] = {}, notfull = 0, nfOpen = 0; for (int i = M; i < W0; ++i) ++lh[std::min(39u, W.n[i])];
    // state of binary nodes by size: opened inside a wide node, own wide node, leaf, inside a leaf
    long long st[40][4] = {}; 
    struct Ex { int node; std::vector<int> open, keep; std::vector<char> leaf; }; std::vector<Ex> E;
    for (int i = 0; i < M; ++i) { ++kh[kid[i].size()]; bool ok = bn[i] >= 0; for (int k : kid[i]) ok &= bn[k] >= 0; if (!ok) continue; ++use; std::unordered_map<int, int> K; for (int k : kid[i]) K[bn[k]] = k; Ex e; e.node = bn[i]; std::vector<int> q = {t.N[bn[i]].l, t.N[bn[i]].r}; e.open.push_back(bn[i]); while (!q.empty()) { int v = q.back(); q.pop_back(); auto f = K.find(v); if (f != K.end()) { e.keep.push_back(v); e.leaf.push_back(f->second >= M); continue; } if (t.N[v].l < 0) { printf("bad\n"); break; } e.open.push_back(v); q.push_back(t.N[v].l); q.push_back(t.N[v].r); }
        int nl = 0, big = 0; for (size_t z = 0; z < e.keep.size(); ++z) { nl += e.leaf[z]; big += !e.leaf[z]; ++st[std::min(39u, t.N[e.keep[z]].n)][e.leaf[z] ? 2 : 1]; } for (size_t z = 1; z < e.open.size(); ++z) ++st[std::min(39u, t.N[e.open[z]].n)][0]; ++lk[nl]; if (e.keep.size() < 12) { ++notfull; nfOpen += big > 0; } E.push_back(std::move(e)); }
    printf("%s: %u triangles, %d wide nodes (%lld usable), %d leaves\nleaf sizes:", av[1], n, M, use, W0 - M); for (int i = 0; i < 40; ++i) if (lh[i]) printf(" %d:%.2f%%", i, 100.0 * lh[i] / (W0 - M)); printf("\nchildren:"); for (int i = 0; i < 14; ++i) if (kh[i]) printf(" %d:%.2f%%", i, 100.0 * kh[i] / M); printf("\nnodes with under 12 children %lld, of which %lld still had an internal child to open\n", notfull, nfOpen);
    printf("subtree size: opened / own wide node / leaf\n"); for (int i = 1; i < 40; ++i) if (st[i][0] + st[i][1] + st[i][2]) printf("  %d%s: %lld / %lld / %lld\n", i, i == 39 ? "+" : "", st[i][0], st[i][1], st[i][2]);
    // opening order: the kept internal nodes must score below every opened one that was available; replay greedy with different scores
    std::unordered_map<int, char> leafNode; for (int i = M; i < W0; ++i) if (bn[i] >= 0) leafNode[bn[i]] = 1;
    const char* nm[] = {"area", "triangle count", "area x count", "first come (breadth)", "depth first", "longest side", "volume", "area minus children", "area / count"};
    for (int sc = 0; sc < 9; ++sc) { long long good = 0, tot = 0; for (auto& e : E) { bool any = false; for (size_t z = 0; z < e.keep.size(); ++z) any |= !e.leaf[z]; if (!any) continue; ++tot; std::unordered_set<int> want(e.keep.begin(), e.keep.end()); std::vector<std::pair<int, int>> k = {{t.N[e.node].l, 0}, {t.N[e.node].r, 0}}; int step = 0; const size_t lim = 12;
            while (k.size() < lim) { int b = -1; double bs = -1e300; for (size_t j = 0; j < k.size(); ++j) { const Nd& d = t.N[k[j].first]; if (d.l < 0 || leafNode.count(k[j].first)) continue; const double A = d.b.area(); double v = 0; const float* l = d.b.l; const float* h = d.b.h; switch (sc) { case 0: v = A; break; case 1: v = d.n; break; case 2: v = A * d.n; break; case 3: v = -k[j].second; break; case 4: v = k[j].second; break; case 5: v = std::max({h[0] - l[0], h[1] - l[1], h[2] - l[2]}); break; case 6: v = (double)(h[0] - l[0]) * (h[1] - l[1]) * (h[2] - l[2]); break; case 7: v = 2 * A - t.N[d.l].b.area() - t.N[d.r].b.area(); break; case 8: v = A / d.n; break; } if (v > bs) { bs = v; b = (int)j; } } if (b < 0) break; const int x = k[b].first; ++step; k[b] = {t.N[x].l, step}; k.push_back({t.N[x].r, step}); }
            bool g = k.size() == want.size(); for (auto& x : k) g &= want.count(x.first) > 0; good += g; } printf("  greedy by %-22s reproduces %lld of %lld (%.2f%%)\n", nm[sc], good, tot, 100.0 * good / std::max(1ll, tot)); }
}
