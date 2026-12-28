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
    struct Va { int cap, tie, small; }; std::vector<Va> va; for (int cap : {4, 5, 6}) for (int tie = 0; tie < 6; ++tie) for (int sm : {0, 1}) va.push_back({cap, tie, sm});
    const char* tn[] = {"first split", "last split", "lower height, first", "lower height, last", "most even", "higher height"}; struct Re { double w, c, l; double b[5]; int id; long long ch, eq, de; }; std::vector<Re> out(va.size()); std::vector<std::thread> th; std::atomic<int> next{0};
    for (int w = 0; w < 6; ++w) th.emplace_back([&] { struct R1 { float c[13]; char sp[13], h[13]; }; std::vector<R1> F(t.N.size()); for (int y; (y = next++) < (int)va.size();) { const Va Q = va[y]; std::vector<char> lf(t.N.size(), 1); long long good = 0, inter = 0, kept = 0, lg = 0, ln = 0, bs[5][2] = {}, ch = 0, eq = 0, de = 0;
        for (size_t z = ord.size(); z--;) { const int v = ord[z]; const Nd& d = t.N[v]; const float A = d.b.area(), lc = d.n <= 16 ? 0.125f * A * d.n : FLT_MAX; R1& x = F[v]; for (int i = 1; i < 13; ++i) { x.c[i] = 1e30f; x.sp[i] = 0; x.h[i] = 0; } if (d.l < 0) { x.c[1] = lc; continue; }
            const R1 &a = F[d.l], &b = F[d.r]; for (int i = 2; i < 13; ++i) for (int s2 = 1; s2 < i; ++s2) { const float c = a.c[s2] + b.c[i - s2]; if (c >= 1e30f) continue; const int h = 1 + std::max(a.h[s2], b.h[i - s2]); if (h > Q.cap) continue; bool tk = c < x.c[i]; if (c == x.c[i]) switch (Q.tie) { case 1: tk = true; break; case 2: tk = h < x.h[i]; break; case 3: tk = h <= x.h[i]; break; case 4: tk = abs(2 * s2 - i) < abs(2 * x.sp[i] - i); break; case 5: tk = h > x.h[i]; break; } if (tk) { x.c[i] = c; x.sp[i] = (char)s2; x.h[i] = (char)h; } }
            int top = 12; for (int i = 11; i >= 2; --i) if (x.c[i] < x.c[top]) top = i; const float ic = (Q.small && d.n <= 12 ? single[v] : x.c[top]) + A; x.c[1] = std::min(lc, ic); lf[v] = lc <= ic;
            auto it = want.find(v); if (it == want.end()) continue; auto& e = E[it->second]; std::unordered_set<int> K(e.keep.begin(), e.keep.end()); int k = 0, g = 0; double cm = 0; if (d.n <= 12) { k = d.n; g = (int)K.size() == k ? k : 0; } else { std::vector<std::pair<int, int>> st = {{v, top}}; while (!st.empty()) { auto [j, i] = st.back(); st.pop_back(); if (i == 1) { ++k; cm += F[j].c[1]; g += K.count(j) > 0; continue; } const int s2 = F[j].sp[i]; st.push_back({t.N[j].l, s2}); st.push_back({t.N[j].r, i - s2}); } }
            const bool ok = g == k && k == (int)K.size(); if (!ok && d.n > 12) { double ct = 0; for (int q : e.keep) ct += F[q].c[1]; const double r = (ct - cm) / cm; ++(r < -1e-6 ? ch : r < 1e-6 ? eq : de); } good += ok; inter += g; kept += K.size(); const int bb = d.n <= 16 ? 0 : d.n <= 32 ? 1 : d.n <= 64 ? 2 : d.n <= 256 ? 3 : 4; if (d.n > 12) { ++bs[bb][0]; bs[bb][1] += ok; } for (int q : e.keep) if (t.N[q].n >= 9 && t.N[q].n <= 16) { ++ln; lg += (bool)lf[q] == (bool)isLeaf[q]; } }
        Re r{100.0 * good / E.size(), 100.0 * inter / kept, 100.0 * lg / std::max(1ll, ln)}; for (int b = 0; b < 5; ++b) r.b[b] = 100.0 * bs[b][1] / std::max(1ll, bs[b][0]); r.id = y; r.ch = ch; r.eq = eq; r.de = de; out[y] = r; } }); for (auto& x : th) x.join();
    std::sort(out.begin(), out.end(), [](const Re& a, const Re& b) { return a.w > b.w; }); for (int i = 0; i < 14; ++i) { const Va& Q = va[out[i].id]; printf("  height cap %d, tie: %-20s small rule %d: whole nodes %.2f%%, children %.2f%%, leaf-or-node %.2f%% | 13-16 %.1f%%, 17-32 %.1f%%, 33-64 %.1f%%, 65-256 %.1f%%, more %.1f%% | misses: OptiX cheaper %lld, equal %lld, dearer %lld\n", Q.cap, tn[Q.tie], Q.small, out[i].w, out[i].c, out[i].l, out[i].b[0], out[i].b[1], out[i].b[2], out[i].b[3], out[i].b[4], out[i].ch, out[i].eq, out[i].de); }
}
