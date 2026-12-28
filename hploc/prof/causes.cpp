// causes <rays.bin> <name=tree.bin> ... : work per ray for every view and ray set (CSV), and why triangle tests miss. Causes, first that applies: round = the ray misses the leaf's exact box
// (8-bit edges), big = it would miss the leaf without the leaf's largest triangle, loose = it misses this triangle's own box, thin / shape = it passes the triangle's box but not the triangle
// (longest edge^2 > or <= 20 x area). behind = tests in leaves entered beyond the final hit (visiting order; counted across the causes).
#define TREEPROF_LIB
#include "treeprof.cpp"
#include <atomic>
struct LeafX { Box all, rest; int big = -1; };
struct Acc { double v[16] = {}; std::vector<float> cost[2]; };  // rays complets leaves blocks tris hits round big loose thin shape behind
static const char* H = "rays,complets,leaves,blocks,tris,hittests,round,big,loose,thin,shape,behind";
int main(int ac, char** av) {
    std::vector<Tree> T; std::vector<std::vector<LeafX>> X; std::vector<std::vector<Box>> TB; std::vector<std::vector<char>> TH;
    for (int i = 2; i < ac; ++i) { const std::string a = av[i]; const size_t e = a.find('='); T.push_back(load(a.substr(0, e), a.c_str() + e + 1)); const Tree& t = T.back(); sah(t);
        std::vector<Box> tb(t.T.size()); std::vector<char> th(t.T.size()); for (size_t j = 0; j < tb.size(); ++j) { tb[j] = triBox(t.T[j]); const vec3 a = t.T[j].v[1] - t.T[j].v[0], b = t.T[j].v[2] - t.T[j].v[0], c = b - a, n = cross(a, b); th[j] = std::max({dot(a, a), dot(b, b), dot(c, c)}) > 10 * sqrtf(dot(n, n)); }
        std::vector<LeafX> x(t.K.size()); for (size_t k = 0; k < x.size(); ++k) { const Kid& c = t.K[k]; if (c.node >= 0) continue; double m = -1; for (u32 j = c.t0; j < c.t0 + c.nt; ++j) { x[k].all.add(tb[j]); if (tb[j].area() > m) m = tb[j].area(), x[k].big = (int)j; } for (u32 j = c.t0; j < c.t0 + c.nt; ++j) if ((int)j != x[k].big) x[k].rest.add(tb[j]); }
        TB.push_back(std::move(tb)); TH.push_back(std::move(th)); X.push_back(std::move(x)); }
    std::vector<std::vector<std::atomic<u32>>> cul; for (auto& t : T) cul.emplace_back(t.T.size());
    printf("CSV view,set,tree,%s,p99complets,p9999complets,maxcomplets,p99tris,p9999tris,maxtris\n", H); const auto B = rd(av[1]); int view = -1;
    for (size_t p = 0; p + 20 <= B.size();) { char nm[17] = {}; memcpy(nm, &B[p], 16); int n; memcpy(&n, &B[p + 16], 4); p += 20; const float* R = (const float*)&B[p]; std::vector<float> rays(8 * (size_t)n); if (n) memcpy(rays.data(), R, 32 * (size_t)n); p += 32 * (size_t)n; if (!strncmp(nm, "primary", 7)) ++view; if (!n) continue;
        std::vector<float> ref;
        for (size_t ti = 0; ti < T.size(); ++ti) { const Tree& t = T[ti]; const int W = std::max(1u, std::thread::hardware_concurrency()); std::vector<Acc> ac2(W); std::vector<std::thread> th; std::vector<float> D(n);
            for (int w = 0; w < W; ++w) th.emplace_back([&, w] { Acc& q = ac2[w]; std::vector<std::pair<float, u32>> lv; for (int i = w; i < n; i += W) {
                const float* r = &rays[8 * (size_t)i]; float inv[3]; for (int x = 0; x < 3; ++x) inv[x] = 1 / r[4 + x]; const vec3 O{r[0], r[1], r[2]}, Dv{r[4], r[5], r[6]}; float best = r[7]; bool any = false; struct E { float t; const Kid* k; int node; }; E st[1024]; int s = 0; st[s++] = {0, nullptr, 0}; i64 last = -1; lv.clear(); const double c0 = q.v[1], t0 = q.v[4]; q.v[0]++; float tn;
                while (s) { const E e = st[--s]; if (e.t > best) continue;
                    if (e.node < 0) { const Kid& L = *e.k; const LeafX& x = X[ti][&L - t.K.data()]; q.v[2]++; q.v[4] += L.nt; for (i64 b = L.b0; b <= L.b1; ++b) if (b != last) { q.v[3]++; last = b; } lv.push_back({e.t, L.nt}); const float bin = best;
                        const bool inAll = hitBox(x.all, r, inv, r[3], bin, tn), inRest = L.nt > 1 && hitBox(x.rest, r, inv, r[3], bin, tn);
                        for (u32 j = L.t0; j < L.t0 + L.nt; ++j) { const Triangle& Y = t.T[j]; const vec3 a = Y.v[1] - Y.v[0], b = Y.v[2] - Y.v[0], P = cross(Dv, b); const float det = dot(a, P); bool hit = false; if (det != 0) { const float f = 1 / det; const vec3 S = O - Y.v[0]; const float u = dot(S, P) * f; if (u >= 0 && u <= 1) { const vec3 Q = cross(S, a); const float v = dot(Dv, Q) * f; if (v >= 0 && u + v <= 1) { const float h = dot(b, Q) * f; hit = h > r[3]; if (hit && h < best) { best = h; any = true; } } } }
                            if (hit) { q.v[5]++; continue; } const bool own = hitBox(TB[ti][j], r, inv, r[3], bin, tn);
                            if (own) q.v[TH[ti][j] ? 9 : 10]++; else if (!inAll) q.v[6]++; else if (!inRest && L.nt > 1) { q.v[7]++; cul[ti][x.big]++; } else q.v[8]++;
                            if (own) cul[ti][j]++; }
                        continue; }
                    q.v[1]++; const Node& N = t.N[e.node]; E h[12]; int m = 0; for (int k = 0; k < N.nk; ++k) { const Kid& c = t.K[N.k0 + k]; if (hitBox(c.b, r, inv, r[3], best, tn)) h[m++] = {tn, &c, c.node}; } std::sort(h, h + m, [](const E& a, const E& b) { return a.t > b.t; }); for (int k = 0; k < m; ++k) st[s++] = h[k]; }
                for (auto& l : lv) if (l.first > best) q.v[11] += l.second; D[i] = any ? best : -1; q.cost[0].push_back((float)(q.v[1] - c0)); q.cost[1].push_back((float)(q.v[4] - t0)); } });
            for (auto& x : th) x.join(); Acc q; for (auto& x : ac2) { for (int k = 0; k < 16; ++k) q.v[k] += x.v[k]; for (int k = 0; k < 2; ++k) q.cost[k].insert(q.cost[k].end(), x.cost[k].begin(), x.cost[k].end()); }
            if (!ti) ref = D; int bad = 0; for (int i = 0; i < n; ++i) bad += (D[i] > 0) != (ref[i] > 0) || (D[i] > 0 && fabsf(D[i] - ref[i]) > 1e-3f * std::max(1.f, ref[i])); if (bad > n / 500) printf("WARN %d of %d hits differ\n", bad, n);
            printf("CSV %d,%s,%s", view, nm, t.name.c_str()); for (int k = 0; k < 12; ++k) printf(",%.0f", q.v[k]); for (auto& c : q.cost) { std::sort(c.begin(), c.end()); printf(",%.0f,%.0f,%.0f", c[c.size() * 99 / 100], c[(size_t)(c.size() * 0.9999)], c.back()); } printf("\n"); fflush(stdout); } }
    for (size_t ti = 0; ti < T.size(); ++ti) { std::vector<std::pair<u32, u32>> c; double sum = 0; for (size_t j = 0; j < cul[ti].size(); ++j) if (cul[ti][j]) { c.push_back({cul[ti][j], (u32)j}); sum += cul[ti][j]; } std::sort(c.rbegin(), c.rend()); printf("CULPRITS %s blamed %.0f on %zu triangles; top 100 / 1000 / 10000 hold", T[ti].name.c_str(), sum, c.size()); double a = 0; for (size_t i = 0; i < c.size(); ++i) { a += c[i].first; if (i == 99 || i == 999 || i == 9999) printf(" %.1f%%", 100 * a / sum); } printf("\n"); }
}
