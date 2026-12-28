// childorder.hpp: rewrites a finished QPLOC tree with the children of every node stored in another order (same boxes, same leaves, same blocks). Internal children can go anywhere: they are
// swapped within their group and their relative offsets fixed. Leaves keep their order among each other, since their triangles are stored in sequence.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>
#include "../../bvh/blas.hpp"
#include "../../bvh/encode_check.hpp"
struct ChildOrder {
    std::vector<uint32_t> tris;  // triangles under each complet, by position
    std::vector<float> work, surf;  // work: expected nodes + leaves visited by a ray that enters; surf: summed triangle area
    static int byte(const uint32_t* w, int k, int b) { return (w[8 + 2 * k + b / 4] >> (8 * (b % 4))) & 255; }
    static bool used(const uint32_t* w, int k) { return byte(w, k, 0) <= byte(w, k, 1) + 1 && byte(w, k, 2) <= byte(w, k, 3) + 1 && byte(w, k, 4) <= byte(w, k, 5) + 1; }
    static bool leaf(const uint32_t* w, int k) { return byte(w, k, 7) != 0; }
    static void box(const uint32_t* w, int k, float* lo, float* hi) { for (int a = 0; a < 3; ++a) { float o; memcpy(&o, &w[1 + a], 4); const int ex = (w[0] >> (8 * (a + 1))) & 255; const float s = ex ? ldexpf(1, ex - 135) : 0; lo[a] = o + byte(w, k, 2 * a) * s; hi[a] = o + (byte(w, k, 2 * a + 1) + 1) * s; } }
    static double half(const uint32_t* w, int k) { float l[3], h[3]; box(w, k, l, h); const double x = h[0] - l[0], y = h[1] - l[1], z = h[2] - l[2]; return x * y + y * z + z * x; }
    void count(const std::vector<uint32_t>& B) {
        const size_t N = B.size() / 32; tris.assign(N, 0); work.assign(N, 1); surf.assign(N, 0); std::vector<uint32_t> q = {0}, par = {0}; std::vector<double> area = {0};
        for (size_t i = 0; i < q.size(); ++i) {
            const uint32_t* w = &B[(size_t)q[i] * 32]; int r = 0; size_t blk = q[i] + w[4] / 128, have = ~size_t(0); uint32_t pos = (w[5] >> 24) & 15, c = 0; double s = 0; std::vector<ttu::Triangle> D;
            for (int k = 0; k < 12; ++k) if (used(w, k)) {
                if (!leaf(w, k)) { q.push_back(q[i] + (int32_t)w[7] + r++); par.push_back(q[i]); area.push_back(half(w, k)); continue; }
                const size_t eb = blk + (byte(w, k, 7) & 7); const uint32_t et = byte(w, k, 7) >> 3;
                while ((blk != eb || pos != et) && blk <= eb) { if (have != blk) { D = ttu::decodeTriangleBlock(*(const ttu::layout::TriangleBlock*)&B[blk * 32]); have = blk; } if (pos >= D.size()) { ++blk; pos = 0; continue; } const auto& T = D[pos++]; const auto n = ttu::cross(T.v[1] - T.v[0], T.v[2] - T.v[0]); s += 0.5 * sqrt((double)ttu::dot(n, n)); ++c; }
            }
            tris[q[i]] = c; surf[q[i]] = (float)s; if (i) { double own = 0; for (int k = 0; k < 12; ++k) if (used(w, k) && leaf(w, k)) own += half(w, k); work[q[i]] += (float)(own / std::max(area[i], 1e-30)); }
        }
        std::vector<double> A(N); for (size_t i = 0; i < q.size(); ++i) A[q[i]] = area[i];
        for (size_t i = q.size(); --i;) { tris[par[i]] += tris[q[i]]; surf[par[i]] += surf[q[i]]; if (par[i]) work[par[i]] += (float)(work[q[i]] * area[i] / std::max(A[par[i]], 1e-30)); }
    }
    int run(std::vector<uint32_t>& B, const std::string& how) {  // returns the nodes changed, -1 on a bad offset
        std::vector<uint32_t> T = tris, st = {0}; std::vector<float> W = work, U = surf; int changed = 0;
        while (!st.empty()) {
            const uint32_t p = st.back(); st.pop_back(); uint32_t* w = &B[(size_t)p * 32]; std::vector<int> in, lf, us; for (int k = 0; k < 12; ++k) if (used(w, k)) { us.push_back(k); (leaf(w, k) ? lf : in).push_back(k); }
            const int m = (int)in.size(); if (!m) continue; const uint32_t base = p + (int32_t)w[7];
            std::vector<double> key(m); for (int j = 0; j < m; ++j) { float l[3], h[3]; box(w, in[j], l, h); const double x = h[0] - l[0], y = h[1] - l[1], z = h[2] - l[2], a = x * y + y * z + z * x, t = T[base + j]; key[j] = how == "small" ? a : how == "big" ? -a : how == "few" ? t : how == "many" ? -t : how == "xup" ? l[0] + h[0] : how == "xdown" ? -(l[0] + h[0]) : how == "reverse" ? -j : how == "cost" ? a * t : how == "mix" ? sqrt(a) * t : how == "density" ? t / std::max(a, 1e-30) : how == "long" ? std::max(x, std::max(y, z)) : how == "work" ? W[base + j] : j;
                const double P = 1 - exp(-U[base + j] / std::max(a, 1e-30)); if (how == "opaque") key[j] = -P; if (how == "tsearch") key[j] = t / std::max(P, 1e-9); if (how == "csearch") key[j] = t * a / std::max(P, 1e-9); if (how == "search") key[j] = W[base + j] / std::max(P, 1e-9);
                if (how == "overlap") { double o = 0; for (int s : us) if (s != in[j]) { float m[3], n[3]; box(w, s, m, n); double d[3]; bool any = true; for (int c = 0; c < 3; ++c) { d[c] = std::min(h[c], n[c]) - std::max(l[c], m[c]); any = any && d[c] >= 0; } if (any) o += d[0] * d[1] + d[1] * d[2] + d[2] * d[0]; } key[j] = o / std::max(a, 1e-30); } }
            std::vector<int> o(m); std::iota(o.begin(), o.end(), 0); std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return key[a] < key[b]; });
            std::vector<int> slotIn = in, slotLf = lf; if (how == "leaf1st") { for (size_t i = 0; i < us.size(); ++i) (i < lf.size() ? slotLf[i] : slotIn[i - lf.size()]) = us[i]; } if (how == "leaflast") { for (size_t i = 0; i < us.size(); ++i) (i < in.size() ? slotIn[i] : slotLf[i - in.size()]) = us[i]; }
            uint32_t rec[24]; memcpy(rec, w + 8, 96); for (int j = 0; j < m; ++j) memcpy(w + 8 + 2 * slotIn[j], rec + 2 * in[o[j]], 8); for (size_t i = 0; i < lf.size(); ++i) memcpy(w + 8 + 2 * slotLf[i], rec + 2 * lf[i], 8); changed += memcmp(rec, w + 8, 96) != 0;
            std::vector<uint32_t> old(&B[(size_t)base * 32], &B[(size_t)base * 32] + 32 * m), ot(&T[base], &T[base] + m); std::vector<float> ow(&W[base], &W[base] + m), ou(&U[base], &U[base] + m);
            for (int j = 0; j < m; ++j) {
                const int d = o[j] - j; uint32_t* c = &B[(size_t)(base + j) * 32]; memcpy(c, &old[32 * (size_t)o[j]], 128); T[base + j] = ot[o[j]]; W[base + j] = ow[o[j]]; U[base + j] = ou[o[j]]; int kids = 0; bool lv = false; for (int k = 0; k < 12; ++k) if (used(c, k)) (leaf(c, k) ? lv = true : (++kids, false));
                if (lv) { const int64_t v = (int64_t)c[4] + d * 128; if (v <= 0) return -1; c[4] = (uint32_t)v; }
                c[5] = (c[5] & 0x0fffffffu) | (uint32_t)slotIn[j] << 28; c[6] += d;
                if (kids) { c[7] += d; for (int g = 0; g < kids; ++g) B[(size_t)(base + j + (int32_t)c[7] + g) * 32 + 6] -= d; }
                st.push_back(base + j);
            }
        }
        return changed;
    }
};
