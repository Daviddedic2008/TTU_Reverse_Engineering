// behind <rays.bin> <name=tree.bin> ... : for each ray, what it would test with no hit to stop it, and what the triangles behind the hit look like
#define TREEPROF_LIB
#include "treeprof.cpp"
int main(int ac, char** av) {
    const auto B = rd(av[1]);
    for (int i = 2; i < ac; ++i) { const std::string a = av[i]; const size_t e = a.find('='); const Tree t = load(a.substr(0, e), a.c_str() + e + 1); int id = 0;
        for (size_t p = 0; p + 52 <= B.size(); p += 52, ++id) { float r[8]; memcpy(r, &B[p + 20], 32); Cnt c; const float hit = walk(t, r, r[7], c); float inv[3], tn; for (int x = 0; x < 3; ++x) inv[x] = 1 / r[4 + x];
            std::vector<int> st = {0}; size_t nodes = 0, leaves = 0, tris = 0, started = 0; Box u; std::vector<float> len, asp, dx;
            while (!st.empty()) { const Node N = t.N[st.back()]; st.pop_back(); ++nodes; for (int k = 0; k < N.nk; ++k) { const Kid& c = t.K[N.k0 + k]; if (!hitBox(c.b, r, inv, r[3], r[7], tn)) continue; if (c.node >= 0) { st.push_back(c.node); continue; } if (hit > 0 && tn <= hit) continue; ++leaves; tris += c.nt;
                for (u32 j = c.t0; j < c.t0 + c.nt; ++j) { const Triangle& T = t.T[j]; const vec3 E[3] = {T.v[1] - T.v[0], T.v[2] - T.v[1], T.v[0] - T.v[2]}; int m = 0; for (int q = 1; q < 3; ++q) if (dot(E[q], E[q]) > dot(E[m], E[m])) m = q; const vec3 n = cross(E[0], E[1]); const float l = sqrtf(dot(E[m], E[m])); len.push_back(l); asp.push_back(l * l / (sqrtf(dot(n, n)) + 1e-30f)); dx.push_back(fabsf(E[m].x) / l); u.add(triBox(T)); } } }
            auto med = [](std::vector<float>& v) { if (v.empty()) return 0.f; std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); return v[v.size() / 2]; };
            printf("%s %d hit %.4g | with stopping tris %.0f | behind the hit: leaves %zu tris %zu | median edge %.4g, length/width %.0f, along x %.2f | extent %.4g %.4g %.4g\n", t.name.c_str(), id, hit, c.v[4], leaves, tris, med(len), med(asp), med(dx), u.h[0] - u.l[0], u.h[1] - u.l[1], u.h[2] - u.l[2]); }
        printf("scene %.4g %.4g %.4g\n", t.N[0].b.h[0] - t.N[0].b.l[0], t.N[0].b.h[1] - t.N[0].b.l[1], t.N[0].b.h[2] - t.N[0].b.l[2]); } }
