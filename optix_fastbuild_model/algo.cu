// algo <scene> : which algorithm does OptiX fast build use? (1) stretch the scene bounds with one far triangle and see how much of the
// tree survives; (2) share of its subtrees (as triangle sets) that also exist as nodes of LBVH / TRBVH / PLOC / binned SAH trees.
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>
#include "../rt_format/blas.hpp"
#include "../cpu_builder/encode_check.hpp"
using namespace ttu::layout;
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
#define OX(x) do { OptixResult e = (x); if (e != OPTIX_SUCCESS) { printf("%s: optix error %d\n", #x, (int)e); exit(1); } } while (0)
typedef uint64_t u64; typedef uint32_t u32;
static u64 mixh(u64 x) { x += 0x9e3779b97f4a7c15ull; x = (x ^ x >> 30) * 0xbf58476d1ce4e5b9ull; x = (x ^ x >> 27) * 0x94d049bb133111ebull; return x ^ x >> 31; }
struct Bx { float l[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, h[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX}; void add(const Bx& b) { for (int k = 0; k < 3; ++k) { l[k] = std::min(l[k], b.l[k]); h[k] = std::max(h[k], b.h[k]); } } float area() const { float x = h[0] - l[0], y = h[1] - l[1], z = h[2] - l[2]; return x * y + y * z + z * x; } };
static Bx uni(Bx a, const Bx& b) { a.add(b); return a; }
struct Set { u64 h; u32 n; };
OptixDeviceContext ctx;
struct Wide { std::vector<int> par, at; std::vector<u32> n; };  // nodes (complets, then leaves), node of each triangle, triangles per node
static std::vector<Set> optixSets(const std::vector<float>& V, unsigned pref, Wide* w = nullptr) {  // subtrees (complets) of the built tree, then leaves
    const u32 n = (u32)(V.size() / 9); CUdeviceptr dV, tmp, out; CK(cudaMalloc((void**)&dV, V.size() * 4)); CK(cudaMemcpy((void*)dV, V.data(), V.size() * 4, cudaMemcpyHostToDevice));
    unsigned gf = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT; OptixBuildInput in{}; in.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES; auto& ta = in.triangleArray; ta.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3; ta.numVertices = 3 * n; ta.vertexBuffers = &dV; ta.vertexStrideInBytes = 12; ta.flags = &gf; ta.numSbtRecords = 1;
    OptixAccelBuildOptions ao{}; ao.buildFlags = pref; ao.operation = OPTIX_BUILD_OPERATION_BUILD; OptixAccelBufferSizes bs{}; OX(optixAccelComputeMemoryUsage(ctx, &ao, &in, 1, &bs)); CK(cudaMalloc((void**)&tmp, bs.tempSizeInBytes)); CK(cudaMalloc((void**)&out, bs.outputSizeInBytes)); OptixTraversableHandle h;
    OX(optixAccelBuild(ctx, 0, &ao, &in, 1, tmp, bs.tempSizeInBytes, out, bs.outputSizeInBytes, &h, nullptr, 0)); CK(cudaDeviceSynchronize()); std::vector<uint8_t> B(bs.outputSizeInBytes); CK(cudaMemcpy(B.data(), (void*)out, B.size(), cudaMemcpyDeviceToHost)); for (auto p : {dV, tmp, out}) CK(cudaFree((void*)p));
    u32 root; memcpy(&root, &B[0x20], 4); struct It { int64_t c; int par; }; std::vector<It> q = {{root / 128, -1}}; std::vector<Set> S, L; std::vector<int> lpar; if (w) w->at.assign(n, -1);
    for (size_t i = 0; i < q.size(); ++i) { const It it = q[i]; S.push_back({0, 0}); const InternalNode& N = *(InternalNode*)&B[it.c * 128]; int64_t blk = it.c + (int32_t)N.leafWindowOffset / 128; u32 pos = N.firstTriangleInLeaf, rk = 0;
        for (int k = 0; k < 12; ++k) { const ChildRecord& r = N.childRecords[k]; if (r.xlo > r.xhi + 1 || r.ylo > r.yhi + 1 || r.zlo > r.zhi + 1) continue; if (!r.endTriangleIdx && !r.triangleBlocksCovered) { q.push_back({it.c + (int32_t)N.childGroupOffset + rk++, (int)i}); continue; }
            const int64_t eb = blk + r.triangleBlocksCovered; const u32 et = r.endTriangleIdx; Set l{0, 0}; while (blk != eb || pos != et) { if (blk > eb) break; auto T = ttu::decodeTriangleBlock(*(TriangleBlock*)&B[blk * 128]); if (pos >= T.size()) { ++blk; pos = 0; continue; } if (w) w->at[T[pos].primId] = (int)L.size(); l.h += mixh(T[pos++].primId); ++l.n; } S[i].h += l.h; S[i].n += l.n; L.push_back(l); if (w) lpar.push_back((int)i); } }
    for (size_t i = q.size(); i-- > 1;) { S[q[i].par].h += S[i].h; S[q[i].par].n += S[i].n; }
    if (w) { const int M = (int)q.size(); for (auto& x : q) { w->par.push_back(x.par); w->n.push_back(S[w->par.size() - 1].n); } for (size_t i = 0; i < L.size(); ++i) { w->par.push_back(lpar[i]); w->n.push_back(L[i].n); } for (int& x : w->at) if (x >= 0) x += M; }
    S.erase(S.begin()); S.insert(S.end(), L.begin(), L.end()); return S;
}
static void score(const char* name, const std::vector<Set>& S, const std::unordered_set<u64>& T) {
    int n[5] = {}, m[5] = {}; for (auto& s : S) { if (s.n < 2) continue; const int b = s.n < 8 ? 0 : s.n < 32 ? 1 : s.n < 256 ? 2 : s.n < 4096 ? 3 : 4; ++n[b]; m[b] += T.count(s.h) > 0; }
    int N = 0, M = 0; for (int b = 0; b < 5; ++b) { N += n[b]; M += m[b]; } printf("  %-52s all %5.1f%% |", name, 100.0 * M / N); for (int b = 0; b < 5; ++b) printf(" %5.1f%%", n[b] ? 100.0 * m[b] / n[b] : 0); printf("\n"); fflush(stdout);
}
static u64 sp(u64 v) { v &= 0x1fffff; v = (v | v << 32) & 0x1f00000000ffffull; v = (v | v << 16) & 0x1f0000ff0000ffull; v = (v | v << 8) & 0x100f00f00f00f00full; v = (v | v << 4) & 0x10c30c30c30c30c3ull; return (v | v << 2) & 0x1249249249249249ull; }
struct Nd { Bx b; int l = -1, r = -1; u32 n = 1; float c = 0; u64 h = 0; };
struct Tree { std::vector<Nd> N; int root; u32 n; void fix(int i) { Nd& x = N[i]; x.b = uni(N[x.l].b, N[x.r].b); x.n = N[x.l].n + N[x.r].n; x.h = N[x.l].h + N[x.r].h; } std::unordered_set<u64> sets() { std::unordered_set<u64> s; std::vector<int> st = {root}, o; while (!st.empty()) { int i = st.back(); st.pop_back(); if (N[i].l < 0) continue; o.push_back(i); st.push_back(N[i].l); st.push_back(N[i].r); } for (size_t k = o.size(); k--;) { fix(o[k]); s.insert(N[o[k]].h); } return s; } };
struct Key { bool centroid; int cube; bool cbounds; int perm, bits; bool hilbert; };
static u64 hilb(u32 x, u32 y, u32 z, int bits) { u32 X[3] = {x, y, z}; const u32 M = 1u << (bits - 1); for (u32 Q = M; Q > 1; Q >>= 1) { const u32 P = Q - 1; for (int i = 0; i < 3; ++i) if (X[i] & Q) X[0] ^= P; else { const u32 t = (X[0] ^ X[i]) & P; X[0] ^= t; X[i] ^= t; } } for (int i = 1; i < 3; ++i) X[i] ^= X[i - 1]; u32 t = 0; for (u32 Q = M; Q > 1; Q >>= 1) if (X[2] & Q) t ^= Q - 1; for (int i = 0; i < 3; ++i) X[i] ^= t; return sp(X[0]) << 2 | sp(X[1]) << 1 | sp(X[2]); }
static std::vector<std::pair<u64, u32>> order(const std::vector<float>& V, const std::vector<Bx>& T, Key K) {
    const u32 n = (u32)T.size(); std::vector<float> C(3 * (size_t)n); Bx s; for (u32 i = 0; i < n; ++i) { Bx p; for (int k = 0; k < 3; ++k) { C[3 * (size_t)i + k] = K.centroid ? (V[9 * (size_t)i + k] + V[9 * (size_t)i + 3 + k] + V[9 * (size_t)i + 6 + k]) / 3 : 0.5f * (T[i].l[k] + T[i].h[k]); p.l[k] = p.h[k] = C[3 * (size_t)i + k]; } s.add(K.cbounds ? p : T[i]); }
    float e[3]; for (int k = 0; k < 3; ++k) e[k] = s.h[k] - s.l[k]; if (K.cube) { const float m = std::max({e[0], e[1], e[2]}); for (int k = 0; k < 3; ++k) { if (K.cube == 2) s.l[k] -= 0.5f * (m - e[k]); e[k] = m; } } static const char* P[6] = {"xyz", "xzy", "yxz", "yzx", "zxy", "zyx"}; const float R = (float)(1u << K.bits);
    std::vector<std::pair<u64, u32>> o(n); for (u32 i = 0; i < n; ++i) { u32 g[3]; for (int j = 0; j < 3; ++j) { const int a = P[K.perm][j] - 'x'; const float u = e[a] > 0 ? (C[3 * (size_t)i + a] - s.l[a]) / e[a] : 0; g[j] = (u32)std::min(R - 1, std::max(0.0f, u * R)); } o[i] = {K.hilbert ? hilb(g[0], g[1], g[2], K.bits) : sp(g[0]) << 2 | sp(g[1]) << 1 | sp(g[2]), i}; }
    std::sort(o.begin(), o.end()); return o;
}
static Tree leaves(const std::vector<Bx>& T) { Tree t; t.n = (u32)T.size(); t.N.resize(t.n); for (u32 i = 0; i < t.n; ++i) { t.N[i].b = T[i]; t.N[i].h = mixh(i); } return t; }
static Tree lbvh(const std::vector<Bx>& T, const std::vector<std::pair<u64, u32>>& o) {
    Tree t = leaves(T); t.N.reserve(2 * (size_t)t.n); auto dl = [&](u32 i) { const u64 x = o[i].first ^ o[i + 1].first; return x ? std::make_pair(x, 0u) : std::make_pair((u64)0, i ^ (i + 1)); };
    std::function<int(u32, u32)> rec = [&](u32 a, u32 b) -> int { if (a == b) return o[a].second; u32 lo = a, hi = b - 1; const u64 x = o[a].first ^ o[b].first; u32 s; if (x) { int m = 63; while (!(x >> m)) --m; while (lo < hi) { const u32 mid = (lo + hi) / 2; if ((o[a].first ^ o[mid + 1].first) >> m) hi = mid; else lo = mid + 1; } s = lo; } else { const u32 y = a ^ b; int m = 31; while (!(y >> m)) --m; s = ((b >> m) << m) - 1; } (void)dl; const int l = rec(a, s), r = rec(s + 1, b); Nd d; d.l = l; d.r = r; t.N.push_back(d); t.fix((int)t.N.size() - 1); return (int)t.N.size() - 1; };
    t.root = rec(0, t.n - 1); return t;
}
static void trbvh(Tree& t, int iters, bool greedy) {  // Karras & Aila 2013: 7-leaf treelets, bottom-up; greedy = agglomerative treelets (ATRBVH)
    const float Ci = 1.2f, Ct = 1.0f; u32 gamma = 7; for (u32 i = 0; i < t.n; ++i) t.N[i].c = Ct * t.N[i].b.area();
    for (int it = 0; it < iters; ++it, gamma *= 2) {
        std::vector<int> st = {t.root}, o; while (!st.empty()) { int i = st.back(); st.pop_back(); if (t.N[i].l < 0) continue; o.push_back(i); st.push_back(t.N[i].l); st.push_back(t.N[i].r); }
        auto cost = [&](int i) { Nd& x = t.N[i]; x.c = std::min(Ci * x.b.area() + t.N[x.l].c + t.N[x.r].c, Ct * x.b.area() * x.n); };
        for (size_t k = o.size(); k--;) { const int r = o[k]; t.fix(r); cost(r); if (t.N[r].n < gamma || t.N[r].n < 3) continue;
            int s[7] = {t.N[r].l, t.N[r].r}, ns = 2, in[6] = {r}, ni = 1; while (ns < 7) { int b = -1; float ba = -1; for (int j = 0; j < ns; ++j) if (t.N[s[j]].l >= 0 && t.N[s[j]].b.area() > ba) { ba = t.N[s[j]].b.area(); b = j; } if (b < 0) break; const int x = s[b]; in[ni++] = x; s[b] = t.N[x].l; s[ns++] = t.N[x].r; } if (ns < 3) continue;
            if (greedy) { std::vector<int> a(s, s + ns); while (a.size() > 1) { float bA = FLT_MAX; int x = 0, y = 1; for (size_t i = 0; i < a.size(); ++i) for (size_t j = i + 1; j < a.size(); ++j) { const float q = uni(t.N[a[i]].b, t.N[a[j]].b).area(); if (q < bA) { bA = q; x = (int)i; y = (int)j; } } const int d = in[--ni]; t.N[d].l = a[x]; t.N[d].r = a[y]; t.fix(d); cost(d); a[x] = d; a.erase(a.begin() + y); } continue; }
            const u32 F = (1u << ns) - 1; Bx bx[128]; u32 cn[128] = {}; float c[128]; u32 bp[128] = {}; for (u32 m = 1; m <= F; ++m) { const int j = [&] { int q = 0; while (!((m >> q) & 1)) ++q; return q; }(); const u32 rest = m & (m - 1); bx[m] = rest ? uni(bx[rest], t.N[s[j]].b) : t.N[s[j]].b; cn[m] = cn[rest] + t.N[s[j]].n; if (!rest) { c[m] = t.N[s[j]].c; continue; } const u32 dl = (m - 1) & m; u32 p = (0u - dl) & m; float b = FLT_MAX; do { const float q = c[p] + c[m ^ p]; if (q < b) { b = q; bp[m] = p; } p = (p - dl) & m; } while (p); c[m] = std::min(Ci * bx[m].area() + b, Ct * bx[m].area() * cn[m]); }
            if (c[F] >= t.N[r].c * 0.99999f) continue; int nx = 1; std::function<int(u32, int)> mk = [&](u32 m, int id) -> int { if (!(m & (m - 1))) { int q = 0; while (!((m >> q) & 1)) ++q; return s[q]; } if (id < 0) id = in[nx++]; const int l = mk(bp[m], -1), rr = mk(m ^ bp[m], -1); t.N[id].l = l; t.N[id].r = rr; t.fix(id); cost(id); return id; }; mk(F, r); }
    }
}
static Tree ploc(const std::vector<Bx>& T, const std::vector<std::pair<u64, u32>>& o, int R) {
    Tree t = leaves(T); t.N.reserve(2 * (size_t)t.n); std::vector<int> C(t.n), D; for (u32 i = 0; i < t.n; ++i) C[i] = o[i].second;
    while (C.size() > 1) { const int m = (int)C.size(); std::vector<int> nn(m, -1); std::vector<float> best(m, FLT_MAX); for (int i = 0; i < m; ++i) for (int j = i + 1; j <= std::min(m - 1, i + R); ++j) { const float a = uni(t.N[C[i]].b, t.N[C[j]].b).area(); if (a < best[i]) { best[i] = a; nn[i] = j; } if (a < best[j]) { best[j] = a; nn[j] = i; } }
        D.clear(); for (int i = 0; i < m; ++i) { const int j = nn[i]; if (j >= 0 && nn[j] == i) { if (i < j) { Nd d; d.l = C[i]; d.r = C[j]; t.N.push_back(d); t.fix((int)t.N.size() - 1); D.push_back((int)t.N.size() - 1); } } else D.push_back(C[i]); } if (D.size() == C.size()) { Nd d; d.l = C[0]; d.r = C[1]; t.N.push_back(d); t.fix((int)t.N.size() - 1); D.erase(D.begin()); D[0] = (int)t.N.size() - 1; } C.swap(D); }
    t.root = C[0]; return t;
}
static Tree hploc(const std::vector<Bx>& T, const std::vector<std::pair<u64, u32>>& o, int R, int thr) {  // PLOC inside each LBVH range, down to thr clusters
    Tree t = leaves(T); t.N.reserve(2 * (size_t)t.n); auto merge = [&](std::vector<int>& C, size_t target) { while (C.size() > target) { const int m = (int)C.size(); std::vector<int> nn(m, -1), D; std::vector<float> b(m, FLT_MAX); for (int i = 0; i < m; ++i) for (int j = i + 1; j <= std::min(m - 1, i + R); ++j) { const float a = uni(t.N[C[i]].b, t.N[C[j]].b).area(); if (a < b[i]) { b[i] = a; nn[i] = j; } if (a < b[j]) { b[j] = a; nn[j] = i; } }
        for (int i = 0; i < m; ++i) { const int j = nn[i]; if (nn[j] == i) { if (i < j) { Nd d; d.l = C[i]; d.r = C[j]; t.N.push_back(d); t.fix((int)t.N.size() - 1); D.push_back((int)t.N.size() - 1); } } else D.push_back(C[i]); } if (D.size() == C.size()) { Nd d; d.l = C[0]; d.r = C[1]; t.N.push_back(d); t.fix((int)t.N.size() - 1); D.erase(D.begin()); D[0] = (int)t.N.size() - 1; } C.swap(D); } };
    std::function<std::vector<int>(u32, u32)> rec = [&](u32 a, u32 b) -> std::vector<int> { if (a == b) return {(int)o[a].second}; const u64 x = o[a].first ^ o[b].first; u32 s = (a + b) / 2; if (x) { int m = 63; while (!(x >> m)) --m; u32 lo = a, hi = b - 1; while (lo < hi) { const u32 mid = (lo + hi) / 2; if ((o[a].first ^ o[mid + 1].first) >> m) hi = mid; else lo = mid + 1; } s = lo; } auto l = rec(a, s); const auto r = rec(s + 1, b); l.insert(l.end(), r.begin(), r.end()); if (b - a + 1 > (u32)thr) merge(l, thr); return l; };
    auto l = rec(0, t.n - 1); merge(l, 1); t.root = l[0]; return t;
}
static Wide collapse(Tree& t) {  // greedy largest-area opening to 12 children, single-triangle leaves
    t.sets(); Wide w; w.at.assign(t.n, -1); std::vector<std::pair<int, int>> q = {{t.root, -1}}; for (size_t i = 0; i < q.size(); ++i) { const int r = q[i].first; w.par.push_back(q[i].second); w.n.push_back(t.N[r].n); std::vector<int> k = {t.N[r].l, t.N[r].r}; while (k.size() < 12) { int b = -1; float ba = -1; for (size_t j = 0; j < k.size(); ++j) if (t.N[k[j]].l >= 0 && t.N[k[j]].b.area() > ba) { ba = t.N[k[j]].b.area(); b = (int)j; } if (b < 0) break; const int x = k[b]; k[b] = t.N[x].l; k.push_back(t.N[x].r); } for (int x : k) if (t.N[x].l >= 0) q.push_back({x, (int)i}); else w.at[x] = (int)i; } return w;
}
static Tree sah(const std::vector<Bx>& T, int bins) {
    Tree t = leaves(T); t.N.reserve(2 * (size_t)t.n); std::vector<u32> I(t.n); std::iota(I.begin(), I.end(), 0u); auto cen = [&](u32 i, int k) { return 0.5f * (T[i].l[k] + T[i].h[k]); };
    std::function<int(u32, u32)> rec = [&](u32 a, u32 b) -> int { if (b - a == 1) return I[a]; Bx cb; for (u32 i = a; i < b; ++i) { Bx p; for (int k = 0; k < 3; ++k) p.l[k] = p.h[k] = cen(I[i], k); cb.add(p); } float bc = FLT_MAX; int bk = -1, bs = 0; for (int k = 0; k < 3; ++k) { const float e = cb.h[k] - cb.l[k]; if (!(e > 0)) continue; std::vector<Bx> bb(bins); std::vector<u32> cn(bins, 0); for (u32 i = a; i < b; ++i) { const int q = std::min(bins - 1, (int)((cen(I[i], k) - cb.l[k]) / e * bins)); bb[q].add(T[I[i]]); ++cn[q]; } std::vector<float> ra(bins, 0); Bx r; u32 c = 0; for (int q = bins - 1; q > 0; --q) { r.add(bb[q]); c += cn[q]; ra[q] = c ? r.area() * c : FLT_MAX; } Bx l; c = 0; for (int q = 0; q + 1 < bins; ++q) { l.add(bb[q]); c += cn[q]; if (!c || ra[q + 1] == FLT_MAX) continue; const float x = l.area() * c + ra[q + 1]; if (x < bc) { bc = x; bk = k; bs = q; } } }
        u32 mid = (a + b) / 2; if (bk >= 0) { const float e = cb.h[bk] - cb.l[bk]; mid = (u32)(std::partition(I.begin() + a, I.begin() + b, [&](u32 i) { return std::min(bins - 1, (int)((cen(i, bk) - cb.l[bk]) / e * bins)) <= bs; }) - I.begin()); if (mid == a || mid == b) mid = (a + b) / 2; } const int l = rec(a, mid), r = rec(mid, b); Nd d; d.l = l; d.r = r; t.N.push_back(d); t.fix((int)t.N.size() - 1); return (int)t.N.size() - 1; };
    t.root = rec(0, t.n); return t;
}
#ifndef ALGO_LIB
int main(int ac, char** av) {
    std::vector<float> A, V; const std::string s = av[1]; const u32 cap = ac > 2 ? (u32)atoi(av[2]) : 0xffffffffu;
    if (s.substr(s.size() - 4) == ".bin") { FILE* f = fopen(av[1], "rb"); _fseeki64(f, 0, SEEK_END); A.resize(_ftelli64(f) / 4); rewind(f); fread(A.data(), 4, A.size(), f); fclose(f); } else { FILE* f = fopen(av[1], "r"); float x; while (fscanf(f, "%f", &x) == 1) A.push_back(x); fclose(f); }
    for (size_t i = 0; i + 9 <= A.size() && V.size() / 9 < cap; i += 9) { const float* p = &A[i]; const ttu::vec3 c = ttu::cross({p[3] - p[0], p[4] - p[1], p[5] - p[2]}, {p[6] - p[0], p[7] - p[1], p[8] - p[2]}); if (c.x || c.y || c.z) V.insert(V.end(), p, p + 9); }
    const u32 n = (u32)(V.size() / 9); std::vector<Bx> T(n); Bx all; for (u32 i = 0; i < n; ++i) { for (int c = 0; c < 9; ++c) { T[i].l[c % 3] = std::min(T[i].l[c % 3], V[9 * (size_t)i + c]); T[i].h[c % 3] = std::max(T[i].h[c % 3], V[9 * (size_t)i + c]); } all.add(T[i]); }
    printf("#### %s: %u triangles (zero-area ones dropped)\n", av[1], n); CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx));
    const auto S = optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD); auto toSet = [](const std::vector<Set>& s) { std::unordered_set<u64> t; for (auto& x : s) t.insert(x.h); return t; };
    printf("groups of fast build found again, by group size:                 <8    8-31  32-255 256-4k   >4k\n(1) fast build against itself, bounds stretched by one far triangle\n"); score("built twice", S, toSet(optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD)));
    for (float f : {2.f, 4.f, 16.f, 256.f, 4096.f, 1.3f, 1.5f, 3.f}) { auto W = V; float hi[3]; for (int k = 0; k < 3; ++k) hi[k] = all.l[k] + f * (all.h[k] - all.l[k]); const float d = 1e-4f * (all.h[0] - all.l[0]); for (int c = 0; c < 3; ++c) for (int k = 0; k < 3; ++k) W.push_back(c == k ? hi[k] - d : hi[k]); char nm[64]; snprintf(nm, sizeof nm, "bounds x%g", f); score(nm, S, toSet(optixSets(W, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD))); }
    printf("    same, but stretched evenly about the centre into a cube (two far triangles)\n"); float mx = 0; for (int k = 0; k < 3; ++k) mx = std::max(mx, all.h[k] - all.l[k]);
    for (float f : {1.f, 2.f, 4.f, 8.f, 1.5f, 3.f, 5.f}) { auto W = V; const float d = 1e-4f * mx; for (int q = -1; q < 2; q += 2) for (int c = 0; c < 3; ++c) for (int k = 0; k < 3; ++k) { const float p = 0.5f * (all.l[k] + all.h[k]) + q * 0.5f * f * mx; W.push_back(c == k ? p - q * d : p); } char nm[64]; snprintf(nm, sizeof nm, "centred x%g", f); score(nm, S, toSet(optixSets(W, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD))); }
    printf("(2) fast build against CPU builders\n"); float bestS = -1; Key bk{}; static const char* P[6] = {"xyz", "xzy", "yxz", "yzx", "zxy", "zyx"};
    auto rate = [&](const std::unordered_set<u64>& t) { int N = 0, M = 0; for (auto& x : S) if (x.n >= 2) { ++N; M += t.count(x.h) > 0; } return 100.0f * M / N; };
    for (int hl = 0; hl < 2; ++hl) for (int cube = 0; cube < 3; ++cube) for (int cb = 0; cb < 2; ++cb) for (int ce = 0; ce < 2; ++ce) for (int p = 0; p < 6; ++p) { Key K{ce != 0, cube, cb != 0, p, 20, hl != 0}; const float r = rate(ploc(T, order(V, T, K), 8).sets()); if (r > bestS) { bestS = r; bk = K; } if (p == 0 || r > 75) printf("    order %s %s %s %s %s: %.1f%%\n", hl ? "Hilbert" : "Morton", cube == 2 ? "centred cube" : cube ? "corner cube" : "per axis", cb ? "centre bounds" : "scene bounds", ce ? "centroid" : "box centre", P[p], r); }
    printf("  best order for PLOC r8: %s, %s, %s, %s, %s: %.1f%%\n", bk.hilbert ? "Hilbert" : "Morton", bk.centroid ? "centroid" : "box centre", bk.cube == 2 ? "centred cube" : bk.cube ? "corner cube" : "per axis", bk.cbounds ? "centre bounds" : "scene bounds", P[bk.perm], bestS);
    for (int bits : {10, 16, 20}) { bk.bits = bits; const auto o = order(V, T, bk); char nm[80]; snprintf(nm, sizeof nm, "LBVH, %d bits/axis", bits); auto l = lbvh(T, o); score(nm, S, l.sets()); if (bits == 16) continue;
        for (int g = 0; g < 2; ++g) for (int it : {1, 3}) { auto t = l; trbvh(t, it, g != 0); snprintf(nm, sizeof nm, "%s, %d pass%s, %d bits/axis", g ? "TRBVH, greedy treelets" : "TRBVH, optimal treelets", it, it > 1 ? "es" : "", bits); score(nm, S, t.sets()); }
        for (int R : {4, 8, 16}) for (int th : {8, 16, 32}) { snprintf(nm, sizeof nm, "H-PLOC radius %d, threshold %d, %d bits/axis", R, th, bits); score(nm, S, hploc(T, o, R, th).sets()); }
        for (int R : {1, 2, 4, 8, 16, 25, 50, 100}) { snprintf(nm, sizeof nm, "PLOC radius %d, %d bits/axis", R, bits); score(nm, S, ploc(T, o, R).sets()); } }
    for (int b : {16, 32}) { char nm[40]; snprintf(nm, sizeof nm, "top-down SAH, %d bins", b); score(nm, S, sah(T, b).sets()); }
}
#endif
