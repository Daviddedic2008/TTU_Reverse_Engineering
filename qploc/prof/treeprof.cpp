// treeprof <rays.bin> <name=tree.bin> ... : where trees spend their work. Decodes trees in the RT-core format (OptiX dumps or ours, see BENCH_DUMP in bench.cu),
// prints SAH terms and shape, then walks the rays bench.cu timed (BENCH_RAYS) near to far on the CPU and counts what they touch.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include "../../rt_format/blas.hpp"
#include "../../cpu_builder/encode_check.hpp"
using namespace ttu; using namespace ttu::layout; typedef int64_t i64; typedef uint32_t u32;
static std::vector<uint8_t> rd(const char* p) { FILE* f = fopen(p, "rb"); if (!f) { printf("cannot open %s\n", p); exit(1); } _fseeki64(f, 0, SEEK_END); std::vector<uint8_t> v(_ftelli64(f)); rewind(f); fread(v.data(), 1, v.size(), f); fclose(f); return v; }
struct Box { float l[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, h[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX}; void add(const Box& b) { for (int k = 0; k < 3; ++k) { l[k] = std::min(l[k], b.l[k]); h[k] = std::max(h[k], b.h[k]); } } double area() const { const double x = h[0] - l[0], y = h[1] - l[1], z = h[2] - l[2]; return x < 0 || y < 0 || z < 0 ? 0 : x * y + y * z + z * x; } };
static Box cut(const Box& a, const Box& b) { Box c; for (int k = 0; k < 3; ++k) { c.l[k] = std::max(a.l[k], b.l[k]); c.h[k] = std::min(a.h[k], b.h[k]); } return c; }
struct Kid { Box b; int node = -1; u32 t0 = 0, nt = 0, b0 = 0, b1 = 0; };  // node < 0: leaf, its triangles and first / last block
struct Node { u32 k0; int nk, depth; Box b; };
struct Tree { std::string name; std::vector<Node> N; std::vector<Kid> K; std::vector<Triangle> T; size_t blocks = 0, bytes = 0; };
static Tree load(const std::string& name, const char* path) {
    Tree t; t.name = name; auto B = rd(path); t.bytes = B.size(); i64 root = 0; if (B[0] != 0x60) { u32 r; memcpy(&r, &B[0x20], 4); root = r / 128; }
    struct It { i64 c; int depth; Box b; }; std::vector<It> q = {{root, 0, Box()}}; std::unordered_map<i64, int> seen;
    for (size_t i = 0; i < q.size(); ++i) {
        const It it = q[i]; const InternalNode& N = *(InternalNode*)&B[it.c * 128]; Node nd{(u32)t.K.size(), 0, it.depth, it.b}; const float o[3] = {N.cx, N.cy, N.cz}; const uint8_t ex[3] = {N.ex, N.ey, N.ez}; Box all;
        i64 blk = it.c + (int32_t)N.leafWindowOffset / 128; u32 pos = N.firstTriangleInLeaf, rank = 0; i64 have = -1; std::vector<Triangle> D;
        for (int k = 0; k < 12; ++k) {
            const ChildRecord& r = N.childRecords[k]; const uint8_t e[6] = {r.xlo, r.xhi, r.ylo, r.yhi, r.zlo, r.zhi}; if (e[0] > e[1] + 1 || e[2] > e[3] + 1 || e[4] > e[5] + 1) continue;  // lo == hi + 1: a flat box
            Kid c; for (int x = 0; x < 3; ++x) { const float s = ex[x] ? ldexpf(1, ex[x] - 135) : 0; c.b.l[x] = o[x] + e[2 * x] * s; c.b.h[x] = o[x] + (e[2 * x + 1] + 1) * s; } all.add(c.b);
            if (!r.endTriangleIdx && !r.triangleBlocksCovered) { c.node = (int)q.size(); q.push_back({it.c + (int32_t)N.childGroupOffset + rank++, it.depth + 1, c.b}); }
            else { const i64 eb = blk + r.triangleBlocksCovered; const u32 et = r.endTriangleIdx; c.t0 = (u32)t.T.size(); bool any = false;
                while (blk != eb || pos != et) { if (blk > eb) break; /* end 15 in a shorter block: to its end (OptiX, last leaf of a complet) */ if (have != blk) { D = decodeTriangleBlock(*(TriangleBlock*)&B[blk * 128]); have = blk; seen[blk] = 1; } if (pos >= D.size()) { ++blk; pos = 0; continue; } if (!any) { c.b0 = (u32)blk; any = true; } c.b1 = (u32)blk; t.T.push_back(D[pos++]); }
                c.nt = (u32)t.T.size() - c.t0; }
            t.K.push_back(c); ++nd.nk;
        }
        if (!i) nd.b = all; t.N.push_back(nd);
    }
    t.blocks = seen.size(); return t;
}
static Box triBox(const Triangle& t) { Box b; for (auto& v : t.v) { const float p[3] = {v.x, v.y, v.z}; Box q; for (int k = 0; k < 3; ++k) q.l[k] = q.h[k] = p[k]; b.add(q); } return b; }
static void sah(const Tree& t) {
    const double R = t.N[0].b.area(); double node = 0, leaf = 0, tri = 0, blk = 0, lap = 0, pad = 0, dep[6] = {}, bysz[4] = {}; size_t leaves = 0, slots = 0, nsz[4] = {}; std::vector<double> ex; int maxd = 0;
    std::vector<char> once; size_t uniq = 0; for (auto& x : t.T) { if (x.primId >= once.size()) once.resize(x.primId + 1, 0); uniq += !once[x.primId]; once[x.primId] = 1; } const bool split = uniq != t.T.size();
    std::vector<Box> E(t.N.size()); double exNode = 0, exTri = 0;  // the same tree with exact boxes, no 8-bit grid (meaningless with split triangles)
    for (size_t i = t.N.size(); i--;) for (int k = 0; k < t.N[i].nk; ++k) { const Kid& c = t.K[t.N[i].k0 + k]; Box b; if (c.node >= 0) b = E[c.node]; else { for (u32 j = 0; j < c.nt; ++j) b.add(triBox(t.T[c.t0 + j])); exTri += b.area() * c.nt; } E[i].add(b); }
    for (auto& b : E) exNode += b.area();
    for (auto& n : t.N) { const double a = n.b.area(); node += a; dep[std::min(5, n.depth / 2)] += a; maxd = std::max(maxd, n.depth); slots += n.nk;
        for (int k = 0; k < n.nk; ++k) { const Kid& c = t.K[n.k0 + k]; for (int j = 0; j < k; ++j) lap += cut(c.b, t.K[n.k0 + j].b).area(); if (c.node >= 0) continue; const double A = c.b.area(); ++leaves; leaf += A; tri += A * c.nt; blk += A * (c.b1 - c.b0 + 1); const int z = c.nt <= 2 ? 0 : c.nt <= 4 ? 1 : c.nt <= 8 ? 2 : 3; bysz[z] += A * c.nt; ++nsz[z]; } }
    printf("SAH %-10s nodes %8.3f leaves %8.3f blocks %8.3f tris %8.3f overlap %8.3f | exact boxes: nodes %8.3f tris %8.3f %s\n", t.name.c_str(), node / R, leaf / R, blk / R, tri / R, lap / R, exNode / R, exTri / R, split ? "(split, n/a)" : "");
    printf("SHAPE %-10s refs %zu unique %zu (%.3fx) complets %zu leaves %zu kids %.2f tris/leaf %.2f blocks %zu tris/block %.2f depth %d MB %.1f\n", t.name.c_str(), t.T.size(), uniq, (double)t.T.size() / uniq, t.N.size(), leaves, (double)slots / t.N.size(), (double)t.T.size() / leaves, t.blocks, (double)t.T.size() / t.blocks, maxd, t.bytes / 1048576.0);
    printf("DEPTH %-10s node area at levels 0-1 / 2-3 / 4-5 / 6-7 / 8-9 / 10+:", t.name.c_str()); for (double d : dep) printf(" %.3f", d / R); printf(" | tri tests by leaf size 1-2 / 3-4 / 5-8 / 9+:"); for (int z = 0; z < 4; ++z) printf(" %.3f (%zu)", bysz[z] / R, nsz[z]); printf("\n");
}
struct Cnt { double v[8] = {}; void add(const Cnt& c) { for (int i = 0; i < 8; ++i) v[i] += c.v[i]; } };  // rays, complets, leaves, blocks, tris, leaves without a closer hit, complets where no child is hit, hits
static bool hitBox(const Box& b, const float* o, const float* inv, float t0, float t1, float& tn) { for (int x = 0; x < 3; ++x) { float p = (b.l[x] - o[x]) * inv[x], q = (b.h[x] - o[x]) * inv[x]; if (p > q) std::swap(p, q); if (p == p) t0 = std::max(t0, p); if (q == q) t1 = std::min(t1, q); } tn = t0; return t0 <= t1; }
static float walk(const Tree& t, const float* r, float tmax, Cnt& n) {
    float inv[3]; for (int x = 0; x < 3; ++x) inv[x] = 1 / r[4 + x]; const vec3 O{r[0], r[1], r[2]}, D{r[4], r[5], r[6]}; float best = tmax; bool any = false; struct E { float t; const Kid* k; int node; }; E st[1024]; int s = 0; st[s++] = {0, nullptr, 0}; i64 last = -1; n.v[0]++;
    while (s) { const E e = st[--s]; if (e.t > best) continue;
        if (e.node < 0) { const Kid& L = *e.k; n.v[2]++; n.v[4] += L.nt; for (i64 b = L.b0; b <= L.b1; ++b) if (b != last) { n.v[3]++; last = b; } bool better = false;
            for (u32 j = 0; j < L.nt; ++j) { const Triangle& T = t.T[L.t0 + j]; const vec3 a = T.v[1] - T.v[0], b = T.v[2] - T.v[0], P = cross(D, b); const float det = dot(a, P); if (det == 0) continue; const float i = 1 / det; const vec3 S = O - T.v[0]; const float u = dot(S, P) * i; if (u < 0 || u > 1) continue; const vec3 Q = cross(S, a); const float v = dot(D, Q) * i; if (v < 0 || u + v > 1) continue; const float h = dot(b, Q) * i; if (h > r[3] && h < best) { best = h; better = any = true; } }
            n.v[5] += !better; continue; }
        n.v[1]++; const Node& N = t.N[e.node]; E h[12]; int m = 0; for (int k = 0; k < N.nk; ++k) { const Kid& c = t.K[N.k0 + k]; float tn; if (hitBox(c.b, r, inv, r[3], best, tn)) h[m++] = {tn, &c, c.node}; } n.v[6] += !m;
        std::sort(h, h + m, [](const E& a, const E& b) { return a.t > b.t; }); for (int k = 0; k < m; ++k) st[s++] = h[k]; }
    n.v[7] += any; return any ? best : -1;
}
#ifndef TREEPROF_LIB
int main(int ac, char** av) {
    std::vector<Tree> T; for (int i = 2; i < ac; ++i) { const std::string a = av[i]; const size_t e = a.find('='); T.push_back(load(a.substr(0, e), a.c_str() + e + 1)); sah(T.back()); fflush(stdout); }
    struct Set { std::string name; std::vector<float> r; }; std::vector<Set> S; const auto B = rd(av[1]);
    for (size_t p = 0; p + 20 <= B.size();) { char nm[17] = {}; memcpy(nm, &B[p], 16); int n; memcpy(&n, &B[p + 16], 4); p += 20; Set* s = nullptr; for (auto& x : S) if (x.name == nm) s = &x; if (!s) { S.push_back({nm, {}}); s = &S.back(); } const size_t o = s->r.size(); s->r.resize(o + 8 * (size_t)n); memcpy(s->r.data() + o, &B[p], 32 * (size_t)n); p += 32 * (size_t)n; }
    for (auto& s : S) { const int n = (int)(s.r.size() / 8); std::vector<float> ref; if (!n) continue;
        for (auto& t : T) for (int pass = 0; pass < 2; ++pass) {  // pass 1: the hit distance is known from the start, so the visiting order cannot matter
            std::vector<float> d(n); const int W = std::max(1u, std::thread::hardware_concurrency()); std::vector<Cnt> c(W); std::vector<std::thread> th;
            for (int w = 0; w < W; ++w) th.emplace_back([&, w] { for (int i = w; i < n; i += W) { const float* r = &s.r[8 * (size_t)i]; d[i] = walk(t, r, pass && ref[i] > 0 ? ref[i] * 1.00001f : r[7], c[w]); } }); for (auto& x : th) x.join(); Cnt q; for (auto& x : c) q.add(x);
            if (!pass && ref.empty()) ref = d; int bad = 0; for (int i = 0; i < n; ++i) bad += (d[i] > 0) != (ref[i] > 0) || (d[i] > 0 && fabsf(d[i] - ref[i]) > 1e-3f * std::max(1.f, ref[i])); const double* v = q.v;
            printf("%s %s %-10s rays %d complets %.3f leaves %.3f blocks %.3f tris %.3f wasted-leaves %.3f empty-complets %.3f hit %.3f differ %d\n", pass ? "ORACLE" : "WALK", s.name.c_str(), t.name.c_str(), n, v[1] / v[0], v[2] / v[0], v[3] / v[0], v[4] / v[0], v[5] / v[0], v[6] / v[0], v[7] / v[0], bad); fflush(stdout); } }
}
#endif
