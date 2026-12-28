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
    // DP where forests may only reach down L levels below the wide node; the cost of a kept child is its own best cost
    std::vector<int> dep(t.N.size(), 0); for (int v : ord) if (t.N[v].l >= 0) dep[t.N[v].l] = dep[t.N[v].r] = dep[v] + 1;
    std::vector<float> single(t.N.size()); for (size_t z = ord.size(); z--;) { const int v = ord[z]; const Nd& d = t.N[v]; single[v] = d.l < 0 ? 0.125f * d.b.area() : single[d.l] + single[d.r]; }
    std::unordered_map<int, int> want; for (size_t i = 0; i < E.size(); ++i) want[E[i].node] = (int)i;
    // price limits for wide children: a wide child x is kept only if price(x) < (best cost without x) - (best cost with x free)
    struct TN { int v, l, r, dp; float c[13]; }; std::vector<TN> q; auto solve = [&](std::vector<TN>& q, const std::vector<float>& P) { for (int j = (int)q.size(); j-- > 0;) { TN& x = q[j]; for (int i = 1; i < 13; ++i) x.c[i] = 1e30f; if (j) x.c[1] = P[j]; if (x.l < 0) continue; const TN &a = q[x.l], &b = q[x.r]; for (int i = 2; i < 13; ++i) for (int s2 = 1; s2 < i; ++s2) x.c[i] = std::min(x.c[i], a.c[s2] + b.c[i - s2]); } float m = 1e30f; for (int i = 2; i < 13; ++i) m = std::min(m, q[0].c[i]); return m; };
    std::vector<float> C1(t.N.size()), C12(t.N.size()); std::vector<char> lf(t.N.size(), 1); auto grow = [&](int v) { q.clear(); q.push_back({v, -1, -1, 0}); for (size_t j = 0; j < q.size(); ++j) if (q[j].dp < 5 && t.N[q[j].v].l >= 0) { const int V2 = q[j].v, D2 = q[j].dp; q[j].l = (int)q.size(); q[j].r = q[j].l + 1; q.push_back({t.N[V2].l, -1, -1, D2 + 1}); q.push_back({t.N[V2].r, -1, -1, D2 + 1}); } };
    for (size_t z = ord.size(); z--;) { const int v = ord[z]; const Nd& d = t.N[v]; const float A = d.b.area(), lc = d.n <= 16 ? 0.125f * A * d.n : FLT_MAX; if (d.n <= 8) { C1[v] = C12[v] = lc; continue; } if (d.n <= 12) C12[v] = single[v]; else { grow(v); std::vector<float> P(q.size()); for (size_t j = 1; j < q.size(); ++j) P[j] = C1[q[j].v]; C12[v] = solve(q, P); } lf[v] = lc <= C12[v] + A; C1[v] = std::min(lc, C12[v] + A); }
    FILE* f = fopen("data/price.txt", "w"); for (auto& e : E) { const int v = e.node; if (t.N[v].n < 17) continue; std::unordered_set<int> K(e.keep.begin(), e.keep.end()); int X = -1, nw = 0; for (int x : e.keep) if (!isLeaf[x]) { ++nw; X = x; } if (nw > 1) continue; grow(v); std::vector<float> P(q.size()); std::vector<int> cand; for (size_t j = 1; j < q.size(); ++j) { P[j] = lf[q[j].v] ? C1[q[j].v] : 1e30f; if (!lf[q[j].v] && (nw ? q[j].v == X : true)) cand.push_back((int)j); }
        if (cand.empty()) continue; const float T0 = solve(q, P); if (T0 >= 1e29f) continue; double act = 0; for (int x : e.keep) if (isLeaf[x]) act += C1[x]; for (int j : cand) { P[j] = 0; const float T1 = solve(q, P); P[j] = 1e30f; const int x = q[j].v; const Nd& d = t.N[x]; if (T0 - T1 <= 0) continue; fprintf(f, "%d %u %.7g %.7g %.7g %u %d %.7g %u %.7g\n", nw, d.n, d.b.area(), C12[x], T0 - T1, t.N[v].n, q[j].dp, single[x], t.N[v].n - d.n, t.N[v].b.area()); } } fclose(f);
}
