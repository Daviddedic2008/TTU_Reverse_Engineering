// wide <scene> : how fast build collapses its binary tree. Uses only wide nodes whose own set and all child sets are nodes of the model's binary tree.
#define ALGO_LIB
#include "algo.cu"
#include "hier.hpp"
#include <map>
#include <set>
#include <tuple>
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
    // exact 5-level search with the best and second-best total; is OptiX right, by margin?
    struct TN { int v, l, r, dp; float c[13], c2[13]; }; std::vector<TN> q; FILE* fo = fopen("data/leaves.txt", "w"); std::vector<float> C1(t.N.size()); std::vector<char> lf(t.N.size(), 1); long long H[3][14][3] = {}; std::vector<std::array<float, 6>> rec; static long long cnt[6][13][2] = {}, side[2][2] = {}; std::map<std::tuple<int, int, int, int>, int> mv;
    for (size_t z = ord.size(); z--;) { const int v = ord[z]; const Nd& d = t.N[v]; const float A = d.b.area(), lc = d.n <= 16 ? 0.125f * A * d.n : FLT_MAX; if (d.n <= 8) { C1[v] = lc; continue; } if (d.n <= 12) { C1[v] = std::min(lc, single[v] + A); lf[v] = lc <= single[v] + A; continue; }
        q.clear(); q.push_back({v, -1, -1, 0}); for (size_t j = 0; j < q.size(); ++j) if (q[j].dp < 5 && t.N[q[j].v].l >= 0) { const int V2 = q[j].v, D2 = q[j].dp; q[j].l = (int)q.size(); q[j].r = q[j].l + 1; q.push_back({t.N[V2].l, -1, -1, D2 + 1}); q.push_back({t.N[V2].r, -1, -1, D2 + 1}); }
        for (int j = (int)q.size(); j-- > 0;) { TN& x = q[j]; for (int i = 1; i < 13; ++i) x.c[i] = x.c2[i] = 1e30f; if (j) x.c[1] = C1[x.v]; if (x.l < 0) continue; const TN &a = q[x.l], &b = q[x.r]; for (int i = 2; i < 13; ++i) for (int s2 = 1; s2 < i; ++s2) for (int k = 0; k < 3; ++k) { const float c = (k == 1 ? a.c2[s2] : a.c[s2]) + (k == 2 ? b.c2[i - s2] : b.c[i - s2]); if (c < x.c[i]) { x.c2[i] = x.c[i]; x.c[i] = c; } else if (c < x.c2[i]) x.c2[i] = c; } }
        const float best = *std::min_element(q[0].c + 2, q[0].c + 13); C1[v] = std::min(lc, best + A); lf[v] = lc <= best + A; auto it = want.find(v); if (it == want.end()) continue; auto& e = E[it->second]; bool al = e.keep.size() == 12; for (int x : e.keep) al &= (bool)lf[x]; if (!al) continue; std::unordered_set<int> K(e.keep.begin(), e.keep.end());
        // deepest opened nodes whose own forest is not the cheapest for its slot count, while both halves are cheapest for theirs
        auto dump = [&](int kept, int x, int dp) { if (kept < 0) return; std::vector<int> tr, st = {x}; while (!st.empty()) { int y = st.back(); st.pop_back(); if (t.N[y].l < 0) tr.push_back(y); else { st.push_back(t.N[y].l); st.push_back(t.N[y].r); } } std::set<std::array<float, 3>> vs; for (int y : tr) for (int c = 0; c < 3; ++c) vs.insert({V[9 * (size_t)y + 3 * c], V[9 * (size_t)y + 3 * c + 1], V[9 * (size_t)y + 3 * c + 2]}); int lo = 1 << 30, hi = 0; for (int y : tr) { lo = std::min(lo, y); hi = std::max(hi, y); } const int nl = t.N[t.N[x].l].n; fprintf(fo, "%d %zu %zu %d %d %.6g %.6g %.6g %d\n", kept, tr.size(), vs.size(), dp, hi - lo, t.N[x].b.area(), single[x] * 8 / t.N[x].b.area(), (t.N[t.N[x].l].b.area() * nl + t.N[t.N[x].r].b.area() * (tr.size() - nl)) / t.N[x].b.area() / tr.size(), std::min(nl, (int)tr.size() - nl)); };
        std::function<std::pair<int, bool>(int, float&)> go = [&](int j, float& c) -> std::pair<int, bool> { TN& x = q[j]; if (K.count(x.v)) { c = C1[x.v]; return {1, true}; } float ca, cb; auto L2 = go(x.l, ca), R2 = go(x.r, cb); c = ca + cb; const int i = L2.first + R2.first; if (!L2.second || !R2.second) return {i, false}; const bool ok = c <= x.c[i] * 1.000002f; ++cnt[x.dp][i][ok]; if (i <= 6) { int bj = 1; float m = 1e30f; for (int s2 = 1; s2 < i; ++s2) { const float y = q[x.l].c[s2] + q[x.r].c[i - s2]; if (y < m) { m = y; bj = s2; } } for (int side2 = 0; side2 < 2; ++side2) { const int want1 = side2 ? i - bj : bj, has = side2 ? R2.first : L2.first; const int ch = q[side2 ? x.r : x.l].v; if (want1 == 1 && lf[ch] && t.N[ch].n >= 2 && t.N[ch].n <= 8) dump(ok && has == 1 ? 1 : has > 1 && !ok ? 0 : -1, ch, x.dp + 1); } } return {i, ok}; }; float c0; go(0, c0); }
    for (int d = 0; d < 5; ++d) { printf("level %d, wrong share by slots:", d); for (int i = 2; i < 13; ++i) if (cnt[d][i][0] + cnt[d][i][1]) printf(" %d:%.2f%%/%lld", i, 100.0 * cnt[d][i][0] / (cnt[d][i][0] + cnt[d][i][1]), cnt[d][i][0] + cnt[d][i][1]); printf("\n"); }
    std::vector<std::pair<int, std::tuple<int, int, int, int>>> o; for (auto& x : mv) o.push_back({x.second, x.first}); std::sort(o.rbegin(), o.rend()); printf("most common: level, slots, OptiX split -> best split\n"); for (size_t i = 0; i < o.size() && i < 24; ++i) { auto [d, sl, a, b] = o[i].second; printf("  L%d %d: %d|%d -> %d|%d x%d\n", d, sl, a / 100, a % 100, b / 100, b % 100, o[i].first); } printf("best gives fewer to left %lld/%lld, more %lld/%lld (left larger/smaller)\n", side[1][0], side[1][1], side[0][0], side[0][1]);
    fclose(fo);
}
