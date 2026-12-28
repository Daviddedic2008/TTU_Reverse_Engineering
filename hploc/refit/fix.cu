// fix: for random scenes our model gets wrong, which single change of a dropped-pair decision makes the whole scene right?
#include <intrin.h>
#define EXACT_LIB
#include "exact.cu"
int main() {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx)); auto C = scenes(200, 256); const Cfg g{8, 8, 16, 6, 0, 0, false, 0, 0, 20}; gStop = 1;
    for (int p : {4, 5}) { gPlace = p; printf("==== place %d\n", p); int fixed = 0, bad = 0; for (size_t q = 0; q < C.size(); ++q) { auto& s = C[q]; setGrid(s.T); auto miss = [&] { gEv = 0; const auto x = hier(s.T, s.o, g).sets(); int m = 0; for (auto& e : s.S) if (e.n >= 2) m += !x.count(e.h); return m; }; std::vector<Ev> L; gLog = &L; gForceId = -1; const int m0 = miss(); gLog = nullptr; if (!m0) continue; ++bad; int best = m0; const Ev* be = nullptr; u32 bm = 0; int same = 0;
            for (auto& e : L) { const int k = e.m - e.target, np = (int)e.pairs.size(); for (u32 mask = 0; mask < (1u << np); ++mask) { if ((int)__popcnt(mask) != k) continue; gForceId = e.id; gForceMask = mask; const int m = miss(); if (m < best) { best = m; be = &e; bm = mask; same = 1; } else if (be && m == best) ++same; } } gForceId = -1;
            printf("seed %zu: missed %d, after the best single change %d (%d ways)", q, m0, best, same); if (be) { fixed += best == 0; printf(" | event %d, %d clusters to %d, pairs", be->id, be->m, be->target); for (size_t k = 0; k < be->pairs.size(); ++k) printf(" %s%d-%d%s(%.4f)", be->took[k] ? "*" : "", be->pairs[k][0], be->pairs[k][1], bm >> k & 1 ? "+" : "", be->cost[k]); printf(" | sizes"); for (int c : be->cnt) printf(" %d", c); } printf("\n"); fflush(stdout); } printf("fixed %d of %d   (* = we merged, + = needed)\n", fixed, bad); }
}
