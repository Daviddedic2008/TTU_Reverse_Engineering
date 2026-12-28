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
    // greedy by the largest single saving found in the subtree
    struct Va { int cap, small, tie, clamp; }; std::vector<Va> va; for (int look : {0, 1, 2, 3, 4, 5, 6, 8}) for (int rem : {0, 1}) for (int tie : {0, 3}) va.push_back({5, rem, tie, look}); const char* tn[] = {"first", "last", "own saving", "area"}; struct Re { double w, c, l; double b[5]; int id; long long ch, eq, de; }; std::vector<Re> out(va.size()); std::vector<std::thread> th; std::atomic<int> next{0};
    for (int w = 0; w < 12; ++w) th.emplace_back([&] { for (int y; (y = next++) < (int)va.size();) { const Va Q = va[y]; std::vector<float> C1(t.N.size()), own(t.N.size(), 0); std::vector<std::array<float, 9>> kl(t.N.size()); for (auto& x : kl) x.fill(-1); auto keyOf = [&](int x, int dp) { return kl[x][Q.small ? std::max(0, std::min(Q.clamp, Q.cap - 1 - dp)) : Q.clamp]; }; std::vector<char> lf(t.N.size(), 1); long long good = 0, inter = 0, kept = 0, lg = 0, ln = 0, bs[5][2] = {}, ch = 0, eq = 0, de = 0;
        for (size_t z = ord.size(); z--;) { const int v = ord[z]; const Nd& d = t.N[v]; const float A = d.b.area(), lc = d.n <= 16 ? 0.125f * A * d.n : FLT_MAX; if (d.l < 0) { C1[v] = lc; continue; } std::vector<std::pair<int, int>> k = {{d.l, 1}, {d.r, 1}}; float cost = 0;
            if (d.n <= 8) C1[v] = lc; else { if (d.n <= 12 && true) { cost = single[v]; } else { while (k.size() < 12) { int b = -1; for (int i = 0; i < (int)k.size(); ++i) { const int x = k[i].first; if (t.N[x].l < 0 || k[i].second >= Q.cap) continue; if (b < 0) { b = i; continue; } const int m = k[b].first; const float kx = keyOf(x, k[i].second), km = keyOf(m, k[b].second); bool tk = kx > km; if (kx == km) tk = Q.tie == 1 ? true : Q.tie == 2 ? own[x] > own[m] : Q.tie == 3 ? t.N[x].b.area() > t.N[m].b.area() : false; if (tk) b = i; } if (b < 0) break; const auto x = k[b]; k[b] = {t.N[x.first].l, x.second + 1}; k.insert(k.begin() + b + 1, {t.N[x.first].r, x.second + 1}); } for (auto& x : k) cost += C1[x.first]; } C1[v] = std::min(lc, cost + A); lf[v] = lc <= cost + A; }
            own[v] = C1[v] - C1[d.l] - C1[d.r]; kl[v][0] = own[v]; for (int h = 1; h < 9; ++h) kl[v][h] = std::max(own[v], std::max(kl[d.l][h - 1], kl[d.r][h - 1]));
            auto it = want.find(v); if (it == want.end()) continue; auto& e = E[it->second]; std::unordered_set<int> K(e.keep.begin(), e.keep.end()); int kk = 0, g = 0; if (d.n <= 12 && true) { kk = d.n; g = (int)K.size() == kk ? kk : 0; } else { kk = (int)k.size(); for (auto& x : k) g += K.count(x.first) > 0; }
            const bool ok = g == kk && kk == (int)K.size(); if (!ok && d.n > 12) { double ct = 0; for (int q : e.keep) ct += C1[q]; const double r = ct / cost - 1; ++(r < -1e-6 ? ch : r < 1e-6 ? eq : de); } good += ok; inter += g; kept += K.size(); const int bb = d.n <= 16 ? 0 : d.n <= 32 ? 1 : d.n <= 64 ? 2 : d.n <= 256 ? 3 : 4; if (d.n > 12) { ++bs[bb][0]; bs[bb][1] += ok; } for (int q : e.keep) if (t.N[q].n >= 9 && t.N[q].n <= 16) { ++ln; lg += (bool)lf[q] == (bool)isLeaf[q]; } }
        Re r{100.0 * good / E.size(), 100.0 * inter / kept, 100.0 * lg / std::max(1ll, ln)}; for (int b = 0; b < 5; ++b) r.b[b] = 100.0 * bs[b][1] / std::max(1ll, bs[b][0]); r.id = y; r.ch = ch; r.eq = eq; r.de = de; out[y] = r; } }); for (auto& x : th) x.join();
    std::sort(out.begin(), out.end(), [](const Re& a, const Re& b) { return a.w > b.w; }); for (int i = 0; i < 14; ++i) { const Va& Q = va[out[i].id]; printf("  cap %d, only reachable levels %d, tie %-6s look-ahead %d: whole nodes %.3f%%, children %.3f%%, leaf-or-node %.2f%% | 13-16 %.2f%%, 17-32 %.2f%%, 33-64 %.2f%%, 65-256 %.2f%%, more %.2f%% | misses %lld/%lld/%lld\n", Q.cap, true, tn[Q.tie], Q.clamp, out[i].w, out[i].c, out[i].l, out[i].b[0], out[i].b[1], out[i].b[2], out[i].b[3], out[i].b[4], out[i].ch, out[i].eq, out[i].de); }
}
