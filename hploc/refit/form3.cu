// key <scene...> : which single-precision formula turns a box centre into a Morton grid coordinate? Misses of the full model for each candidate.
#define ALGO_LIB
#include "algo.cu"
#include "hier.hpp"
#include <map>
#include <thread>
#include <mutex>
#include <chrono>
#include <atomic>
struct Sc { std::vector<Bx> T; std::vector<Set> S; };
static float kLo[3], kHi[3], kSz;
static float key1(float l, float h, int k, int cf, int lf, int mf) {
    const float e = kHi[k] - kLo[k], inv = 1.0f / kSz, mid = 0.5f * (kLo[k] + kHi[k]); const float lo = lf == 0 ? mid - 0.5f * kSz : lf == 1 ? kLo[k] - 0.5f * (kSz - e) : lf == 2 ? (float)(0.5 * ((double)kLo[k] + kHi[k]) - 0.5 * kSz) : 0.5f * ((kLo[k] + kHi[k]) - kSz);
    const float c = cf == 0 ? 0.5f * (l + h) : cf == 1 ? 0.5f * l + 0.5f * h : cf == 2 ? l + 0.5f * (h - l) : l + h;  // 3: twice the centre
    const float s = cf == 3 ? 0.5f * inv : inv;
    switch (mf) { case 0: return cf == 3 ? (c - 2 * lo) * s : (c - lo) * inv; case 1: return cf == 3 ? (c - 2 * lo) / (2 * kSz) : (c - lo) / kSz; case 2: return c * s + -(lo * inv); case 3: return fmaf(c, s, -(lo * inv)); case 4: return (cf == 3 ? c - (kLo[k] + kHi[k]) : c - mid) * s + 0.5f; case 5: return c * s + (0.5f - mid * inv); case 6: return fmaf(c, s, 0.5f - mid * inv); case 7: return fmaf(c, s, fmaf(-mid, inv, 0.5f)); case 8: return 0.5f * ((l - lo) * inv + (h - lo) * inv); case 9: return 0.5f * (fmaf(l, inv, -(lo * inv)) + fmaf(h, inv, -(lo * inv))); case 10: return 0.5f * (fmaf(l, inv, 0.5f - mid * inv) + fmaf(h, inv, 0.5f - mid * inv)); default: return fmaf(cf == 3 ? c - (kLo[k] + kHi[k]) : c - mid, s, 0.5f); }
}
static float form(float l, float h, int k, int sf, int of, int mf) {  // result in [1, 2) (or [0, 1) for of >= 6)
    float sz = kSz; float s = sf == 1 ? 1.0f / nextafterf(sz, FLT_MAX) : 1.0f / sz; if (sf == 2) s = nextafterf(s, 0); if (sf == 3) s = s * (1 - 0x1p-23f); if (sf == 4) s = s * (1 - 0x1p-22f); if (sf == 5) s = (1 - 0x1p-23f) / sz; if (sf == 6) s = s * 0.999999f; if (sf == 7) s = 1.0f / (sz * (1 + 0x1p-23f)); 
    const float mid = 0.5f * (kLo[k] + kHi[k]), lo = mid - 0.5f * sz, c = 0.5f * (l + h), c2 = l + h, s2 = 0.5f * s, m2 = kLo[k] + kHi[k], lo2 = m2 - sz;
    const float off = of == 0 ? 1.0f - lo * s : of == 1 ? 1.5f - mid * s : of == 2 ? fmaf(-mid, s, 1.5f) : of == 3 ? fmaf(-lo, s, 1.0f) : of == 4 ? (float)(1.5 - (double)mid * s) : fmaf(-m2, s2, 1.5f);
    switch (mf) { case 0: return fmaf(c, s, off); case 1: return c * s + off; case 2: return fmaf(c2, s2, off); case 3: return c2 * s2 + off; case 4: return fmaf(c - mid, s, 1.5f); case 5: return (c - mid) * s + 1.5f; case 6: return fmaf(c - lo, s, 1.0f); case 7: return (c - lo) * s + 1.0f; case 8: return fmaf(c2 - m2, s2, 1.5f); case 9: return fmaf(c2 - lo2, s2, 1.0f); case 10: return 0.5f * (fmaf(l, s, off) + fmaf(h, s, off)); case 11: return 0.5f * ((l * s + off) + (h * s + off)); default: return 1.0f + 0.5f * (((l - lo) * s) + ((h - lo) * s)); }
}
static double exact(const Bx& b, int k) { return (0.5 * ((double)b.l[k] + b.h[k]) - (0.5 * ((double)kLo[k] + kHi[k]) - 0.5 * kSz)) / kSz; }
static double var(const Bx& b, int k, int v) {  // v = centre + 10 * mid + 100 * scale + 1000 * shape
    const float l = b.l[k], h = b.h[k], L = kLo[k], H = kHi[k]; const int ce = v % 10, mi = v / 10 % 10, sc = v / 100 % 10, sh = v / 1000; if (sh == 9) { const double x = exact(b, k), q = v % 100 < 50 ? 0x1p23 : v % 100 < 60 ? 0x1p22 : 0x1p24; const int m = v % 10; return m == 0 ? floor(x * q + 0.5) / q : m == 1 ? ceil(x * q) / q : m == 2 ? x + 0.25 / q : m == 3 ? x + 0.75 / q : x; }
    const float c = ce == 0 ? 0.5f * (l + h) : ce == 1 ? l + 0.5f * (h - l) : ce == 2 ? h - 0.5f * (h - l) : (l + h) * 0.5f; const float mid = mi == 0 ? 0.5f * (L + H) : mi == 1 ? L + 0.5f * (H - L) : mi == 2 ? H - 0.5f * (H - L) : (float)(0.5 * ((double)L + H));
    float half = 0, ext = 0; for (int j = 0; j < 3; ++j) { const float m = 0.5f * (kLo[j] + kHi[j]); half = std::max(half, std::max(kHi[j] - m, m - kLo[j])); ext = std::max(ext, 0.5f * (kHi[j] - kLo[j])); }
    const float s = sc == 0 ? 1.0f / kSz : sc == 1 ? 0.5f / half : sc == 2 ? 1.0f / (2 * half) : sc == 3 ? 0.5f / ext : nextafterf(1.0f / kSz, 1e9f);
    switch (sh) { case 0: return (double)((c - mid) * s + 1.5f) - 1; case 1: return (double)((c - mid) / kSz + 1.5f) - 1; case 2: return (double)(0.5f * ((c - mid) * (2 * s)) + 1.5f) - 1; case 3: return (double)((((l - mid) * s) + 1.5f + ((h - mid) * s + 1.5f)) * 0.5f) - 1; case 4: return (double)(0.5f * ((l - mid) * s + (h - mid) * s) + 1.5f) - 1; case 5: return (double)((0.5f * ((l - mid) + (h - mid))) * s + 1.5f) - 1; case 6: return (double)(((l - mid) + (h - mid)) * (0.5f * s) + 1.5f) - 1; case 7: return 0.5 * ((double)((c - mid) * (2 * s) + 3.0f)) - 1; default: return (double)(fmaf(l - mid, 0.5f * s, (h - mid) * (0.5f * s)) + 1.5f) - 1; }
}
static std::vector<std::pair<u64, u32>> mk(const std::vector<Bx>& T, int bits, int cf, int lf, int mf, double add = 0, double mul = 1) { std::vector<std::pair<u64, u32>> o(T.size()); const double R = (double)(1u << bits); for (u32 i = 0; i < T.size(); ++i) { u32 g[3]; for (int k = 0; k < 3; ++k) g[k] = (u32)std::min(R - 1, std::max(0.0, (cf == -2 ? var(T[i], k, mf) : (cf < 0 ? (exact(T[i], k) - 0.5) * mul + 0.5 + add : (double)key1(T[i].l[k], T[i].h[k], k, cf, lf, mf))) * R)); o[i] = {sp(g[0]) << 2 | sp(g[1]) << 1 | sp(g[2]), i}; } std::sort(o.begin(), o.end()); return o; }
int main(int ac, char** av) {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); gStop = 1; gPlace = 7; gCond = 5; gTie = 1; std::vector<std::vector<int>> res(4 * 4 * 12); std::vector<int> tot; std::vector<std::vector<int>> all;
    for (int a = 1; a < ac; ++a) { std::vector<float> A, V; const std::string s = av[a]; if (s.substr(s.size() - 4) == ".bin") { FILE* f = fopen(av[a], "rb"); _fseeki64(f, 0, SEEK_END); A.resize(_ftelli64(f) / 4); rewind(f); fread(A.data(), 4, A.size(), f); fclose(f); } else { FILE* f = fopen(av[a], "r"); float x; while (fscanf(f, "%f", &x) == 1) A.push_back(x); fclose(f); }
        for (size_t i = 0; i + 9 <= A.size(); i += 9) { const float* p = &A[i]; const ttu::vec3 c = ttu::cross({p[3] - p[0], p[4] - p[1], p[5] - p[2]}, {p[6] - p[0], p[7] - p[1], p[8] - p[2]}); if (c.x || c.y || c.z) V.insert(V.end(), p, p + 9); }
        const u32 n = (u32)(V.size() / 9); std::vector<Bx> T(n); for (u32 i = 0; i < n; ++i) for (int c = 0; c < 9; ++c) { T[i].l[c % 3] = std::min(T[i].l[c % 3], V[9 * (size_t)i + c]); T[i].h[c % 3] = std::max(T[i].h[c % 3], V[9 * (size_t)i + c]); }
        const auto S = optixSets(V, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD); setGrid(T); Bx b; for (auto& t : T) b.add(t); kSz = 0; for (int k = 0; k < 3; ++k) { kLo[k] = b.l[k]; kHi[k] = b.h[k]; kSz = std::max(kSz, b.h[k] - b.l[k]); } int N = 0; for (auto& e : S) N += e.n >= 2; tot.push_back(N);
        // one build per distinct set of keys; the names of all formulas that give it
        std::map<u64, std::vector<int>> cls; std::mutex mu; { std::vector<std::thread> th; std::atomic<int> next{0}; for (int w = 0; w < 14; ++w) th.emplace_back([&] { for (int i; (i = next++) < 10000;) { const int ce = i % 10, mi = i / 10 % 10, sc = i / 100 % 10, sh = i / 1000; if (sh == 9) { if (sc || (mi != 0 && mi != 5 && mi != 6) || ce > 4) continue; } else { if (ce > 2 || mi > 3 || sc > 4) continue; if (sh >= 3 && sh != 7 && ce) continue; } const auto q = mk(T, 20, -2, 0, i); u64 h = 0; for (size_t z = 0; z < q.size(); ++z) h += mixh(q[z].first * 31 + z); std::lock_guard<std::mutex> g(mu); cls[h].push_back(i); } }); for (auto& t : th) t.join(); }
        std::vector<std::pair<u64, std::vector<int>>> L(cls.begin(), cls.end()); printf("%s: %d groups, %zu distinct key sets\n", av[a], N, L.size()); fflush(stdout); std::vector<std::pair<int, int>> r(L.size(), {1 << 30, 0}); std::vector<std::thread> th; std::atomic<int> next{0}; const auto t0 = std::chrono::steady_clock::now();
        for (int w = 0; w < 10; ++w) th.emplace_back([&] { gLsrc = 1; gTsrc = 0; gEval = 3; for (int i; (i = next++) < (int)L.size();) { if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 400) break; const int j = L[i].second[0]; const auto x = hier(T, mk(T, 20, -2, 0, j), {8, 8, 16, 6, 0, 0, false, 0, 0, 21}).sets(); int m = 0; for (auto& e : S) if (e.n >= 2) m += !x.count(e.h); r[i] = {m, i}; } }); for (auto& t : th) t.join(); std::sort(r.begin(), r.end());
        for (size_t z = 0; z < r.size() && z < 24; ++z) { if (r[z].first == 1 << 30) break; printf("  %d :", r[z].first); const auto& v = L[r[z].second].second; for (size_t y = 0; y < v.size() && y < 14; ++y) printf(" %04d", v[y]); printf(" (%zu)\n", v.size()); } fflush(stdout); }

}
