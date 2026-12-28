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
    std::vector<float> single(t.N.size()); std::vector<int> depthOf(t.N.size(), 0); for (size_t z = ord.size(); z--;) { const int v = ord[z]; const Nd& d = t.N[v]; if (d.l < 0) single[v] = 0.125f * d.b.area(); else { single[v] = single[d.l] + single[d.r]; depthOf[v] = 1 + std::max(depthOf[d.l], depthOf[d.r]); } }
    for (int md = 0; md < 4; ++md) for (int L : {4, 5, 6}) { long long bs[6][2] = {}; const bool strict = md & 1, small = md < 2; std::vector<float> C1(t.N.size()); long long good = 0, inter = 0, kept = 0, lg = 0, ln = 0; std::unordered_map<int, int> want; for (size_t i = 0; i < E.size(); ++i) want[E[i].node] = (int)i; std::vector<char> lf(t.N.size(), 1);
        struct Q { float c[13]; char sp[13]; }; std::vector<std::vector<Q>> F(t.N.size()); // F[v][d]: best forest of v with d more levels allowed
        for (size_t z = ord.size(); z--;) { const int v = ord[z]; const Nd& d = t.N[v]; const float A = d.b.area(), lc = d.n <= 16 ? A * 0.125f * d.n : FLT_MAX; F[v].resize(L + 1); if (d.l < 0) { C1[v] = lc; for (auto& q : F[v]) for (int i = 1; i < 13; ++i) { q.c[i] = lc; q.sp[i] = i > 1 ? -1 : 0; } continue; }
            for (int r = 1; r <= L; ++r) { Q& q = F[v][r]; const Q &a = F[d.l][r - 1], &b = F[d.r][r - 1]; for (int i = 2; i < 13; ++i) { q.c[i] = FLT_MAX; q.sp[i] = 1; for (int j = 1; j < i; ++j) { const float x = a.c[j] + b.c[i - j]; if (strict ? x < q.c[i] : x <= q.c[i]) { q.c[i] = x; q.sp[i] = (char)j; } } } }
            const float ic = (small && d.n <= 12 ? single[v] : F[v][L].c[12]) + A; C1[v] = std::min(lc, ic); lf[v] = lc <= ic; for (int r = 0; r <= L; ++r) { Q& q = F[v][r]; if (r == L) { } q.c[1] = C1[v]; q.sp[1] = 0; if (!r) { for (int i = 2; i < 13; ++i) { q.c[i] = C1[v]; q.sp[i] = -1; } continue; } for (int i = 2; i < 12; ++i) if (q.c[i - 1] < q.c[i]) { q.c[i] = q.c[i - 1]; q.sp[i] = -1; } }
            auto it = want.find(v); if (it != want.end()) { auto& e = E[it->second]; std::unordered_set<int> K(e.keep.begin(), e.keep.end()); int k = 0, g = 0; struct S3 { int v, i, r; }; const int j0 = F[v][L].sp[12]; std::vector<S3> st = {{d.l, j0, L - 1}, {d.r, 12 - j0, L - 1}}; while (!st.empty()) { S3 s3 = st.back(); st.pop_back(); const Q& q = F[s3.v][s3.r]; while (q.sp[s3.i] == -1) --s3.i; if (s3.i == 1 || t.N[s3.v].l < 0) { ++k; g += K.count(s3.v) > 0; continue; } const int j = q.sp[s3.i]; st.push_back({t.N[s3.v].l, j, s3.r - 1}); st.push_back({t.N[s3.v].r, s3.i - j, s3.r - 1}); } bool okk = g == k && k == (int)K.size(); if (d.n <= 12) { okk = (int)K.size() == (int)d.n; g = okk ? k = (int)K.size() : 0; } { const int b = d.n <= 12 ? 0 : d.n <= 16 ? 1 : d.n <= 32 ? 2 : d.n <= 64 ? 3 : d.n <= 256 ? 4 : 5; ++bs[b][0]; bs[b][1] += okk; } good += okk; inter += g; kept += K.size(); for (int x : e.keep) if (t.N[x].n >= 9 && t.N[x].n <= 16) { ++ln; lg += (bool)lf[x] == (bool)isLeaf[x]; } }
        }
        printf("  small-node rule %d, tie %d |", small, strict); for (int b = 0; b < 6; ++b) printf(" %.1f%%", 100.0 * bs[b][1] / std::max(1ll, bs[b][0])); printf(" | at most %d levels: whole nodes %.2f%%, children %.2f%%, leaf-or-node right %.2f%%\n", L, 100.0 * good / E.size(), 100.0 * inter / kept, 100.0 * lg / std::max(1ll, ln)); fflush(stdout); }
}
