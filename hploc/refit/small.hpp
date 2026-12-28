// OptiX fast build for at most 192 triangles: no cost model, one or two levels of wide nodes. Boxes stay in scene units.
// Up to 32 triangles: one node. Morton order with 8 bits per axis (box centres, cube around the centres' own bounds); neighbours with the smallest union area * triangle count
// are merged, the last pair winning ties, until 12 groups are left. No group gets more than 15 triangles.
// 33 to 192: Morton order with 10 bits per axis in the scene's cube. LBVH ranges of at most 32 triangles, with small leftovers joined on the way up, become the root's children, each built as above.
#pragma once
static u32 cell(float x, float mid, float inv, float R) { return (u32)std::min(R - 1, std::max(0.0f, (fmaf(x - mid, inv, 0.5f) + 1.0f - 1.0f) * R)); }  // the + 1 rounds to the mantissa of [1, 2)
static std::vector<std::pair<u64, u32>> smallOrder(const std::vector<Bx>& T, const Bx& s, float R) { float z = 0; for (int k = 0; k < 3; ++k) z = std::max(z, s.h[k] - s.l[k]); const float inv = z > 0 ? rcpGpu(z) : 0; std::vector<std::pair<u64, u32>> o; for (u32 i = 0; i < T.size(); ++i) { u32 g[3]; for (int k = 0; k < 3; ++k) g[k] = cell(0.5f * (T[i].l[k] + T[i].h[k]), 0.5f * (s.l[k] + s.h[k]), inv, R); o.push_back({sp(g[0]) << 2 | sp(g[1]) << 1 | sp(g[2]), i}); } std::sort(o.begin(), o.end()); return o; }
static std::vector<WNode> fastBuildSmall(const std::vector<Bx>& T, Tree& t) {
    t = leaves(T); std::vector<WNode> w; const int n = (int)T.size(); auto put = [&](const Bx& b, u64 h, u32 c) { Nd d; d.b = b; d.h = h; d.n = c; t.N.push_back(d); return (int)t.N.size() - 1; };
    auto node = [&](const std::vector<u32>& o) { struct G { Bx b; u64 h; u32 n; int id; }; std::vector<G> C; Bx all; u64 ah = 0; for (u32 i : o) { C.push_back({T[i], mixh(i), 1, (int)i}); all.add(T[i]); ah += mixh(i); }
        while (C.size() > 12) { size_t b = 0; float best = FLT_MAX; for (size_t i = 0; i + 1 < C.size(); ++i) { const u32 m = C[i].n + C[i + 1].n; const float c = areaV(uni(C[i].b, C[i + 1].b), 1) * (float)m; if (m <= 15 && c <= best) { best = c; b = i; } } C[b] = {uni(C[b].b, C[b + 1].b), C[b].h + C[b + 1].h, C[b].n + C[b + 1].n, -1}; C.erase(C.begin() + b + 1); }
        WNode x; for (auto& c : C) { x.kid.push_back(c.id >= 0 ? c.id : put(c.b, c.h, c.n)); x.leaf.push_back(1); } x.node = put(all, ah, (u32)o.size()); w.push_back(x); return x.node; };
    Bx s; if (n <= 32) { for (auto& b : T) for (int k = 0; k < 3; ++k) { const float c = 0.5f * (b.l[k] + b.h[k]); s.l[k] = std::min(s.l[k], c); s.h[k] = std::max(s.h[k], c); } std::vector<u32> o; for (auto& q : smallOrder(T, s, 256)) o.push_back(q.second); t.root = node(o); return w; }
    for (auto& b : T) s.add(b); const auto O = smallOrder(T, s, 1024); WNode root; auto emit = [&](const std::vector<u32>& o) { root.kid.push_back(node(o)); root.leaf.push_back(0); };
    // Each range passes its leftover up: two leftovers join when they fit in 32, otherwise both become children of the root and nothing goes up. Such a pair holds 33 or more, so 192 triangles give at most 12 children.
    std::function<std::vector<u32>(int, int)> up = [&](int a, int e) -> std::vector<u32> { std::vector<u32> o; if (e - a < 32) { for (int i = a; i <= e; ++i) o.push_back(O[i].second); return o; } const u64 x = O[a].first ^ O[e].first; int m = 63, c; if (x) { while (!(x >> m)) --m; c = a; while (!((O[a].first ^ O[c + 1].first) >> m)) ++c; } else { while (!((u64)(a ^ e) >> m)) --m; c = ((e >> m) << m) - 1; }
        auto l = up(a, c), r = up(c + 1, e); if (!l.empty() && !r.empty() && l.size() + r.size() > 32) { emit(l); emit(r); return {}; } l.insert(l.end(), r.begin(), r.end()); return l; };
    const auto rest = up(0, n - 1); if (!rest.empty()) emit(rest); Bx b; u64 h = 0; for (int k : root.kid) { b.add(t.N[k].b); h += t.N[k].h; } root.node = t.root = put(b, h, n); w.push_back(root); return w;
}
// The whole of fast build: the wide tree for any number of triangles.
static std::vector<WNode> fastBuildWide(const std::vector<Bx>& T, Tree& t) { if (T.size() <= 192) return fastBuildSmall(T, t); t = fastBuildModel(T); t.sets(); return fastBuildCollapse(t); }
