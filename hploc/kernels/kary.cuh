#pragma once
// EXPERIMENT (-DFPLOC_KARY, env KARY=tau,passes,maxK,direct): FPLOC's tree with merges of more than two clusters. karyKernel is hploc.cuh's kernel with groups in place
// of pairs, karyCollapseKernel is fploc.cuh's collapse opening such nodes whole (direct: not at all, each node becomes one complet).
#include "fploc.cuh"

namespace ttu::hploc {

__global__ void __launch_bounds__(kHplocBlock, 1)  // (at 128 threads, capping registers for 10 / 12 blocks per SM measured 5-13% slower)
karyKernel(const uint32_t* __restrict__ codes, Node* nodes, uint32_t* cnt, uint32_t* clusters, uint32_t* parent,
            uint32_t* counters, uint64_t* slots, uint32_t* info, uint32_t n, uint32_t* kids, float tau, int passes, uint32_t maxK, int rule) {
    __shared__ unsigned long long sBest[kHplocBlock / 32][32];
    __shared__ uint32_t sIdx[kHplocBlock / 32][32], sCnt[kHplocBlock / 32][32];
    __shared__ float sBox[kHplocBlock / 32][6][32];
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint32_t ltMask = (1u << lane) - 1;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t L = i, R = i, split = 0;
    bool active = i < n;

    while (__ballot_sync(kFull, active)) {
        if (active) {  // one step up the implicit LBVH: the second thread to arrive continues
            uint32_t prev;
            if (L == 0 || (R != n - 1 && delta(codes, R) < delta(codes, L - 1))) {
                prev = atomicExch(&parent[R], L);
                if (prev != kInvalid) { split = R + 1; R = prev; }
            } else {
                prev = atomicExch(&parent[L - 1], R);
                if (prev != kInvalid) { split = L; L = prev; }
            }
            if (prev == kInvalid) active = false;
        }
        const uint32_t size = R - L + 1;
        const bool fin = active && size == n;
        uint32_t todo = __ballot_sync(kFull, (active && size > kThreshold) || fin);
        // Fences only around merges (H-PLOC -1.4% Bistro, -4.3% Power Plant, +1.7% dragon vs a fence on each side of every climb step): the
        // release is the fence after each merge's writes, the acquire this one, before a merge reads another warp's lists.
        if (todo) __threadfence();
        while (todo) {  // the whole warp merges each lane's list in turn
            const int src = __ffs(todo) - 1;
            todo &= todo - 1;
            const uint32_t mL = __shfl_sync(kFull, L, src), mR = __shfl_sync(kFull, R, src), mS = __shfl_sync(kFull, split, src);
            const bool mFin = __shfl_sync(kFull, fin, src);
            const uint32_t nL = min(mS - mL, kThreshold), nR = min(mR + 1 - mS, kThreshold);

            uint32_t idx = kInvalid;
            if (lane < nL) idx = __ldcg(&clusters[mL + lane]);
            else if (lane < nL + nR) idx = __ldcg(&clusters[mS + lane - nL]);
            float lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
            uint32_t myCnt = 0;
            if (idx != kInvalid) {  // L1-bypassing loads: other warps wrote these nodes
                const float4 a = __ldcg(reinterpret_cast<const float4*>(nodes + idx));
                const float4 b = __ldcg(reinterpret_cast<const float4*>(nodes + idx) + 1);
                lo[0] = a.x; lo[1] = a.y; lo[2] = a.z; hi[0] = a.w; hi[1] = b.x; hi[2] = b.y;
                
            }
            auto compact = [&](bool keep) -> uint32_t {
                const uint32_t b = __ballot_sync(kFull, keep);
                if (keep) {
                    const uint32_t r = __popc(b & ltMask);
                    sIdx[warp][r] = idx; sCnt[warp][r] = myCnt;
                    for (int k = 0; k < 3; ++k) { sBox[warp][k][r] = lo[k]; sBox[warp][3 + k][r] = hi[k]; }
                }
                __syncwarp();
                const uint32_t m = __popc(b);
                if (lane < m) {
                    idx = sIdx[warp][lane]; myCnt = sCnt[warp][lane];
                    for (int k = 0; k < 3; ++k) { lo[k] = sBox[warp][k][lane]; hi[k] = sBox[warp][3 + k][lane]; }
                } else {
                    idx = kInvalid;
                }
                __syncwarp();
                return m;
            };
            uint32_t num = compact(idx != kInvalid);
            const uint32_t target = mFin ? 1 : kThreshold;

            while (num > target) {
                // Nearest neighbour within kRadius: each pair costed once, offered to both ends.
                uint64_t best = kInvalid64;
#pragma unroll
                for (int d = 1; d <= kRadius; ++d) {
                    float olo[3], ohi[3];
                    for (int k = 0; k < 3; ++k) {
                        olo[k] = __shfl_down_sync(kFull, lo[k], d);
                        ohi[k] = __shfl_down_sync(kFull, hi[k], d);
                    }
                    float a = FLT_MAX;
                    if (lane + d < num) {
                        float ulo[3], uhi[3];
                        for (int k = 0; k < 3; ++k) { ulo[k] = fminf(lo[k], olo[k]); uhi[k] = fmaxf(hi[k], ohi[k]); }
                        a = halfArea(ulo, uhi);
                        const uint64_t c = ((uint64_t)__float_as_uint(a) << 32) | (lane + d);
                        best = c < best ? c : best;
                    }
                    const float ab = __shfl_up_sync(kFull, a, d);
                    if (lane >= (uint32_t)d && lane < num) {
                        const uint64_t c = ((uint64_t)__float_as_uint(ab) << 32) | (lane - d);
                        best = c < best ? c : best;
                    }
                }
                uint32_t nn = (uint32_t)best & 31;
                const uint32_t nnOfNn = __shfl_sync(kFull, nn, nn);
                bool mutual = lane < num && nnOfNn == lane;
                if (__ballot_sync(kFull, mutual) == 0) {  // ties left no mutual pair: merge lanes 0 and 1
                    nn = lane == 0 ? 1 : lane == 1 ? 0 : nn;
                    mutual = lane < 2;
                }
                // Groups: a mutual pair starts one. Then, up to `passes` times, a cluster left over joins the group its best partner is in if that grows the group's
                // half-area by at most tau; each group takes the joiner that grows it least and looks again.
                uint32_t lead = mutual ? min(lane, nn) : lane, gs = mutual ? 2 : 1, rank = mutual && lane > nn ? 1 : 0;
                float glo[3], ghi[3];
                for (int k = 0; k < 3; ++k) {
                    const float a = __shfl_sync(kFull, lo[k], nn), b = __shfl_sync(kFull, hi[k], nn);
                    glo[k] = mutual ? fminf(lo[k], a) : lo[k]; ghi[k] = mutual ? fmaxf(hi[k], b) : hi[k];
                }
                for (int p = 0; p < passes; ++p) {
                    sBest[warp][lane] = kInvalid64;
                    __syncwarp();
                    const uint32_t tl = __shfl_sync(kFull, lead, nn), ts = __shfl_sync(kFull, gs, nn);
                    float ulo[3], uhi[3], tlo[3], thi[3];
                    for (int k = 0; k < 3; ++k) { tlo[k] = __shfl_sync(kFull, glo[k], nn); thi[k] = __shfl_sync(kFull, ghi[k], nn); ulo[k] = fminf(lo[k], tlo[k]); uhi[k] = fmaxf(hi[k], thi[k]); }
                    const float ga = halfArea(tlo, thi), ua = halfArea(ulo, uhi);
                    const float own = halfArea(lo, hi), grow = ua - ga;
                    float alt = FLT_MAX;  // rule 4: the best this cluster could do with another cluster that is still free
                    if (rule == 4)
                        for (int d = 1; d <= kRadius; ++d)
                            for (int up = 0; up < 2; ++up) {
                                float xl[3], xh[3];
                                for (int k = 0; k < 3; ++k) { xl[k] = fminf(lo[k], up ? __shfl_up_sync(kFull, lo[k], d) : __shfl_down_sync(kFull, lo[k], d)); xh[k] = fmaxf(hi[k], up ? __shfl_up_sync(kFull, hi[k], d) : __shfl_down_sync(kFull, hi[k], d)); }
                                const uint32_t og = up ? __shfl_up_sync(kFull, gs, d) : __shfl_down_sync(kFull, gs, d);
                                if ((up ? lane >= (uint32_t)d : lane + d < num) && og == 1) alt = fminf(alt, halfArea(xl, xh));
                            }
                    const bool good = rule == 0 ? grow <= tau * ga              // the group's box grows little
                                    : rule == 1 ? grow <= tau * own             // ... compared with the joiner's own box
                                    : rule == 2 ? ua <= tau * (ga + own)        // little empty space in the joint box
                                    : rule == 3 ? grow * (ts - 1) <= tau * ga   // rule 0, stricter as the group fills up
                                                : grow <= tau * (alt - own);    // joining costs less than waiting for the best free cluster
                    const bool wants = lane < num && gs == 1 && ts >= 2 && ts < maxK && good;
                    if (!__any_sync(kFull, wants)) break;
                    if (wants) atomicMin(&sBest[warp][tl], (unsigned long long)__float_as_uint(ua - ga) << 32 | lane);
                    __syncwarp();
                    if (wants && (uint32_t)sBest[warp][tl] == lane) { lead = tl; rank = ts; gs = ts; }  // joined; the box and size follow below
                    const unsigned long long w = sBest[warp][lead];
                    const uint32_t wl = (uint32_t)w & 31;
                    const bool grown = lane < num && gs >= 2 && w != kInvalid64;
                    float jl[3], jh[3], hl[3], hh[3];
                    for (int k = 0; k < 3; ++k) { jl[k] = __shfl_sync(kFull, lo[k], wl); jh[k] = __shfl_sync(kFull, hi[k], wl); hl[k] = __shfl_sync(kFull, glo[k], lead); hh[k] = __shfl_sync(kFull, ghi[k], lead); }
                    if (grown) { ++gs; for (int k = 0; k < 3; ++k) { glo[k] = fminf(hl[k], jl[k]); ghi[k] = fmaxf(hh[k], jh[k]); } }
                    __syncwarp();
                }
                const bool make = lane < num && gs >= 2 && lead == lane;
                const uint32_t cm = __ballot_sync(kFull, make);
                uint32_t id = 0;
                if (lane == 0) id = atomicAdd(&counters[cNodes], __popc(cm));  // one atomic per wave
                id = __shfl_sync(kFull, id, 0) + __popc(cm & ltMask);
                const uint32_t mine = __shfl_sync(kFull, id, lead);
                if (lane < num && gs >= 2) kids[(size_t)(mine - n) * kWide + rank] = idx;
                if (make) {  // left = number of children, listed in kids
                    float4* dst = reinterpret_cast<float4*>(nodes + id);
                    dst[0] = make_float4(glo[0], glo[1], glo[2], ghi[0]);
                    dst[1] = make_float4(ghi[1], ghi[2], __uint_as_float(gs), 0.0f);
                    idx = id;
                    for (int k = 0; k < 3; ++k) { lo[k] = glo[k]; hi[k] = ghi[k]; }
                }
                num = compact(lane < num && (gs == 1 || lead == lane));
            }
            // Store the list at the start of the range, padding the first 16 slots.
            const uint32_t span = min(mR - mL + 1, kThreshold);
            if (lane < num) clusters[mL + lane] = idx;
            else if (lane < span) clusters[mL + lane] = kInvalid;
            if (mFin && lane == 0) {  // the root: first work slot, complet 0
                info[0] = kInvalid;
                slots[0] = (uint64_t)idx << 32;
            }
            __threadfence();
        }
    }
}


// karyKernel for any cluster limit T (KARY's fifth value): B >= 2 T threads merge one range together through shared memory instead of warp shuffles. For tree quality, not speed.
template <int B>
__global__ void __launch_bounds__(B) bigKernel(const uint32_t* __restrict__ codes, Node* nodes, uint32_t* clusters, uint32_t* parent, uint32_t* counters, uint64_t* slots, uint32_t* info,
                                               uint32_t n, uint32_t* kids, float tau, int passes, uint32_t maxK, uint32_t T, int rule) {
    __shared__ uint32_t sReq[4][B], sIdx[B], sNN[B], sLead[B], sGs[B], sId[B], sMask[B / 32], sOne;
    __shared__ float sBox[6][B], sG[6][B];
    __shared__ unsigned long long sBest[B];
    const uint32_t t = threadIdx.x, lane = t & 31, warp = t >> 5, i = blockIdx.x * B + t;
    uint32_t L = i, R = i, split = 0;
    bool active = i < n;
    auto rankOf = [&](bool p, uint32_t& total) { const uint32_t b = __ballot_sync(kFull, p); if (lane == 0) sMask[warp] = b; __syncthreads(); uint32_t r = __popc(b & ((1u << lane) - 1)); total = 0; for (uint32_t w = 0; w < B / 32; ++w) { const uint32_t c = __popc(sMask[w]); total += c; if (w < warp) r += c; } __syncthreads(); return r; };
    while (__syncthreads_or(active)) {
        if (active) {
            uint32_t prev;
            if (L == 0 || (R != n - 1 && delta(codes, R) < delta(codes, L - 1))) { prev = atomicExch(&parent[R], L); if (prev != kInvalid) { split = R + 1; R = prev; } }
            else { prev = atomicExch(&parent[L - 1], R); if (prev != kInvalid) { split = L; L = prev; } }
            if (prev == kInvalid) active = false;
        }
        const uint32_t size = R - L + 1;
        const bool need = active && (size > T || size == n);
        sReq[0][t] = need; sReq[1][t] = L; sReq[2][t] = R; sReq[3][t] = split;
        if (!__syncthreads_or(need)) continue;
        __threadfence();
        for (int src = 0; src < B; ++src) {
            if (!sReq[0][src]) continue;
            const uint32_t mL = sReq[1][src], mR = sReq[2][src], mS = sReq[3][src], nL = min(mS - mL, T), nR = min(mR + 1 - mS, T);
            const bool mFin = mR - mL + 1 == n;
            uint32_t idx = kInvalid, num = 0;
            if (t < nL) idx = __ldcg(&clusters[mL + t]); else if (t < nL + nR) idx = __ldcg(&clusters[mS + t - nL]);
            float b[6] = {};
            if (idx != kInvalid) { const float4 x = __ldcg(reinterpret_cast<const float4*>(nodes + idx)), y = __ldcg(reinterpret_cast<const float4*>(nodes + idx) + 1); b[0] = x.x; b[1] = x.y; b[2] = x.z; b[3] = x.w; b[4] = y.x; b[5] = y.y; }
            auto compact = [&](bool keep) { uint32_t m; const uint32_t r = rankOf(keep, m); if (keep) { sIdx[r] = idx; for (int k = 0; k < 6; ++k) sBox[k][r] = b[k]; } __syncthreads(); idx = kInvalid; if (t < m) { idx = sIdx[t]; for (int k = 0; k < 6; ++k) b[k] = sBox[k][t]; } __syncthreads(); return m; };  // the list also stays in sBox
            auto join = [&](const float* x, const float (*y)[B], uint32_t j, float* o) { for (int k = 0; k < 3; ++k) { o[k] = fminf(x[k], y[k][j]); o[3 + k] = fmaxf(x[3 + k], y[3 + k][j]); } };
            num = compact(idx != kInvalid);
            const uint32_t target = mFin ? 1 : T;
            while (num > target) {
                uint64_t best = kInvalid64; float u[6];
                if (t < num) for (int d = -kRadius; d <= kRadius; ++d) { const int j = (int)t + d; if (!d || j < 0 || j >= (int)num) continue; join(b, sBox, j, u); const uint64_t c = (uint64_t)__float_as_uint(halfArea(u, u + 3)) << 32 | (uint32_t)j; best = c < best ? c : best; }
                uint32_t nn = t < num ? (uint32_t)best : t;
                sNN[t] = nn;
                __syncthreads();
                bool mutual = t < num && sNN[nn] == t;
                if (!__syncthreads_or(mutual)) { nn = t == 0 ? 1 : t == 1 ? 0 : nn; mutual = t < 2; }
                uint32_t lead = mutual ? min(t, nn) : t, gs = mutual ? 2 : 1, rank = mutual && t > nn ? 1 : 0;
                float g[6]; if (mutual) join(b, sBox, nn, g); else for (int k = 0; k < 6; ++k) g[k] = b[k];
                auto show = [&] { sLead[t] = lead; sGs[t] = gs; for (int k = 0; k < 6; ++k) sG[k][t] = g[k]; __syncthreads(); };
                show();
                for (int p = 0; p < passes; ++p) {
                    sBest[t] = kInvalid64;
                    __syncthreads();
                    const uint32_t tl = sLead[nn], ts = sGs[nn];
                    float o[6]; for (int k = 0; k < 6; ++k) o[k] = sG[k][nn];
                    join(b, sG, nn, u);
                    const float ga = halfArea(o, o + 3), ua = halfArea(u, u + 3);
                    const bool wants = t < num && gs == 1 && ts >= 2 && ts < maxK && ua - ga <= tau * (rule == 1 ? halfArea(b, b + 3) : ga);  // rules 0 and 1 only
                    if (!__syncthreads_or(wants)) break;
                    if (wants) atomicMin(&sBest[tl], (unsigned long long)__float_as_uint(ua - ga) << 32 | t);
                    __syncthreads();
                    if (wants && (uint32_t)sBest[tl] == t) { lead = tl; rank = ts; gs = ts; }
                    const unsigned long long w = sBest[lead];
                    if (t < num && gs >= 2 && w != kInvalid64) { ++gs; for (int k = 0; k < 6; ++k) o[k] = sG[k][lead]; join(o, sBox, (uint32_t)w, g); }
                    __syncthreads();
                    show();
                }
                const bool make = t < num && gs >= 2 && lead == t;
                uint32_t made; const uint32_t r = rankOf(make, made);
                if (t == 0) sOne = atomicAdd(&counters[cNodes], made);
                __syncthreads();
                const uint32_t id = sOne + r;
                sId[t] = id;
                __syncthreads();
                if (t < num && gs >= 2) kids[(size_t)(sId[lead] - n) * kWide + rank] = idx;
                __syncthreads();
                if (make) {
                    float4* dst = reinterpret_cast<float4*>(nodes + id);
                    dst[0] = make_float4(g[0], g[1], g[2], g[3]); dst[1] = make_float4(g[4], g[5], __uint_as_float(gs), 0.0f);
                    idx = id; for (int k = 0; k < 6; ++k) b[k] = g[k];
                }
                num = compact(t < num && (gs == 1 || lead == t));
            }
            const uint32_t span = min(mR - mL + 1, T);
            if (t < num) clusters[mL + t] = idx; else if (t < span) clusters[mL + t] = kInvalid;
            if (mFin && t == 0) { info[0] = kInvalid; slots[0] = (uint64_t)idx << 32; }
            __threadfence();
        }
    }
}

// The collapse of collapse.cuh over m blocks: every block is a leaf, and is copied into its complet's run.
__global__ void __launch_bounds__(kBlock) karyCollapseKernel(const Node* __restrict__ nodes, uint64_t* slots, uint32_t* info, const uint32_t* __restrict__ stage,
                                                              uint32_t* counters, uint32_t* out, uint32_t capUnits, uint32_t n, float ovW,
                                                              const Run* __restrict__ runs, const uint32_t* __restrict__ kidsOf, bool direct) {
    __shared__ uint32_t sW[kGroupsPerBlock][32];
    const uint32_t gl = threadIdx.x & 15, grp = threadIdx.x >> 4;
    uint32_t* SW = sW[grp];
    volatile uint64_t* vslots = slots;
    volatile uint32_t* vdone = counters + cPrimsDone;
    uint64_t item = kInvalid64;
    uint32_t ticket = 0, backoff = 32;
    bool hasTicket = false, finished = false;
    while (true) {
        const bool want = !finished && item == kInvalid64, needTicket = want && !hasTicket;
        uint32_t tk = 0;
        if (needTicket && gl == 0) tk = atomicAdd(&counters[cTicket], 1);
        tk = gShfl(tk, 0);
        if (needTicket) { ticket = tk; hasTicket = true; if (tk >= maxBlockSlots(n)) finished = true; }
        const bool poll = want && !finished;
        unsigned long long e = kInvalid64;
        uint32_t d = 0;
        if (poll && gl == 0) {
            e = vslots[ticket];
            if (e == kInvalid64) { __threadfence(); d = *vdone; }
        }
        e = gShfl64(e, 0);
        d = gShfl(d, 0);
        if (poll) {
            if (e != kInvalid64) { item = e; hasTicket = false; }
            else if (d >= n) finished = true;
        }
        if (__all_sync(kFull, finished)) return;
        const bool active = item != kInvalid64;
        if (!__any_sync(kFull, active)) { __nanosleep(backoff); backoff = min(backoff * 2, 1024u); continue; }
        backoff = 32;
        const uint32_t bin = (uint32_t)(item >> 32), c = (uint32_t)item;
        uint32_t par = kInvalid, slot = 0;
        if (active) {
            const uint32_t inf = __ldcg(&info[c]);
            if (inf != kInvalid) { par = inf & 0x0fffffffu; slot = inf >> 28; }
        }
        // ---- children: open the internal child of largest area + overlap until there are 12
        const uint32_t k0 = active ? __float_as_uint(__ldg(reinterpret_cast<const float4*>(nodes + bin) + 1).z) : 0;
        uint32_t kid = 0, numKids = k0, left = 0, right = 0, used = numKids, width = 1;  // width: slots this child takes
        float ar = -1.0f, bl[3] = {0, 0, 0}, bh[3] = {-1, -1, -1};
        auto setKid = [&](uint32_t x) {
            kid = x;
            const float4 a = __ldg(reinterpret_cast<const float4*>(nodes + x)), b = __ldg(reinterpret_cast<const float4*>(nodes + x) + 1);
            bl[0] = a.x; bl[1] = a.y; bl[2] = a.z; bh[0] = a.w; bh[1] = b.x; bh[2] = b.y;
            left = __float_as_uint(b.z); right = __float_as_uint(b.w);
            const uint32_t extra = (left >> kStageBits) & 3;  // a block: runs beyond the first
            ar = x >= n ? halfArea(bl, bh) : extra ? kSplitWeight * halfArea(bl, bh) * (float)(left >> (kStageBits + 2)) / (127.0f * extra) : -1.0f;
        };
        if (active && gl < k0) setKid(__ldg(kidsOf + (size_t)(bin - n) * kWide + gl));
        while (true) {
            float m = ar, ov = 0.0f;
            if (used + (kid >= n ? left - 1 : (left >> kStageBits) & 3) > kWide || (direct && kid >= n)) m = -1.0f;  // an opened node brings all its children
            if (ovW > 0.0f) {
                for (int j = 0; j < kWide; ++j) {
                    float ol[3], oh[3], x[3];
                    for (int a = 0; a < 3; ++a) { ol[a] = __shfl_sync(kFull, bl[a], j, kGroup); oh[a] = __shfl_sync(kFull, bh[a], j, kGroup); }
                    if (j == (int)gl || j >= (int)numKids) continue;
                    bool any = true;
                    for (int a = 0; a < 3; ++a) { x[a] = fminf(bh[a], oh[a]) - fmaxf(bl[a], ol[a]); any = any && x[a] >= 0.0f; }
                    if (any) ov += x[0] * x[1] + x[1] * x[2] + x[2] * x[0];
                }
                if (m >= 0.0f && kid >= n) m += ovW * ov;
            }
            uint32_t who = gl;
            for (int o = 8; o; o >>= 1) {
                const float om = __shfl_xor_sync(kFull, m, o, kGroup);
                const uint32_t ow = __shfl_xor_sync(kFull, who, o, kGroup);
                if (om > m || (om == m && ow < who)) { m = om; who = ow; }
            }
            const bool go = active && m >= 0.0f;
            if (!__any_sync(kFull, go)) break;
            const uint32_t node = gShfl(kid, who), kn = gShfl(left, who);
            const uint32_t xr = gShfl(kid < n ? (left >> kStageBits) & 3 : 0u, who);  // > 0: split that block into its runs
            if (go && xr) {
                if (gl == who) { width = xr + 1; ar = -1.0f; }
                used += xr;
            } else if (go) {
                if (gl == who || (gl >= numKids && gl < numKids + kn - 1)) setKid(__ldg(kidsOf + (size_t)(node - n) * kWide + (gl == who ? 0 : gl - numKids + 1)));
                numKids += kn - 1; used += kn - 1;
            }
        }
        // ---- spread split blocks over consecutive slots: slot s = run `run` of the child held by lane `src`
        uint32_t run = 0, nRun = 1;
        if (__any_sync(kFull, used != numKids)) {
            uint32_t off = active && gl < numKids ? width : 0;
            const uint32_t w0 = off;
            for (int o = 1; o < kGroup; o <<= 1) { const uint32_t y = __shfl_up_sync(kFull, off, o, kGroup); if (gl >= (uint32_t)o) off += y; }
            off -= w0;
            for (uint32_t k = 0; k < w0; ++k) SW[off + k] = gl | k << 4;
            __syncwarp();
            const uint32_t mp = active && gl < used ? SW[gl] : gl, src = mp & 15;
            __syncwarp();
            run = mp >> 4;
            kid = gShfl(kid, src); left = gShfl(left, src); nRun = gShfl(width, src);
            for (int a = 0; a < 3; ++a) { bl[a] = __shfl_sync(kFull, bl[a], src, kGroup); bh[a] = __shfl_sync(kFull, bh[a], src, kGroup); }
            numKids = used;
        }
        // ---- hand the internal children on
        const bool mineKid = active && gl < numKids, isInt = mineKid && kid >= n, isLeaf = mineKid && kid < n, isBlk = isLeaf && run == 0;
        uint32_t end = 0;  // this leaf's end marker; 0: the end of the block
        if (isLeaf && nRun > 1) {
            const float4* s = reinterpret_cast<const float4*>(runs + (size_t)(left & ((1u << kStageBits) - 1)) * kMaxRuns + run);
            const float4 a = __ldg(s), b = __ldg(s + 1);
            bl[0] = a.x; bl[1] = a.y; bl[2] = a.z; bh[0] = a.w; bh[1] = b.x; bh[2] = b.y;
            if (run + 1 < nRun) end = __float_as_uint(b.z);
        }
        const uint32_t intMask = gBallot(isInt), leafMask = gBallot(isBlk), nInt = __popc(intMask), nLeaf = __popc(leafMask);
        uint32_t base = 0, extra = 0, first = 0;
        if (active && gl == 0) {
            base = atomicAdd(&counters[cAlloc], nInt + nLeaf);  // child group, then this complet's blocks
            if (nInt > 1) extra = atomicAdd(&counters[cSlots], nInt - 1);
            if (nLeaf) atomicAdd(&counters[cBlocks], nLeaf);
        }
        base = gShfl(base, 0);
        extra = gShfl(extra, 0);
        first = base + nInt;
        unsigned long long mine = kInvalid64;
        if (isInt) {
            const uint32_t j = __popc(intMask & ((1u << gl) - 1)), cw = base + j;
            info[cw] = c | gl << 28;
            const unsigned long long entry = (unsigned long long)kid << 32 | cw;
            if (j == 0) mine = entry;
            else { __threadfence(); atomicExch((unsigned long long*)&slots[extra + j - 1], entry); }
        }
        mine = gShfl64(mine, intMask ? __ffs(intMask) - 1 : 0);
        __threadfence();
        if (active && gl == 0 && nLeaf) atomicAdd(&counters[cPrimsDone], nLeaf);
        // ---- copy my block; write the complet
        const bool fitsOut = (uint64_t)first + nLeaf <= capUnits && c < capUnits;
        if (active && gl == 0 && !fitsOut) atomicExch(&counters[cOverflow], 1u);
        if (isBlk && fitsOut) {
            const uint4* s = reinterpret_cast<const uint4*>(stage + (size_t)(left & ((1u << kStageBits) - 1)) * 32);
            const uint32_t u = first + __popc(leafMask & ((1u << gl) - 1));
            info[u] = kBlockUnit;  // for refits
            uint4* o = reinterpret_cast<uint4*>(out + (size_t)u * 32);
            for (int h = 0; h < 8; h += 4) {
                const uint4 x0 = __ldg(s + h), x1 = __ldg(s + h + 1), x2 = __ldg(s + h + 2), x3 = __ldg(s + h + 3);
                o[h] = x0; o[h + 1] = x1; o[h + 2] = x2; o[h + 3] = x3;
            }
        }
        if (active) {
            const Node self = nodes[bin];
            uint8_t ex[3];
            float inv[3];
            for (int a = 0; a < 3; ++a) { ex[a] = chooseExponentD(self.lo[a], self.hi[a]); inv[a] = ex[a] ? ldexpf(1.0f, 135 - ex[a]) : 0.0f; }
            if (gl < kWide) {
                uint32_t r0 = 0, r1 = kEmptySlotZlo;
                if (mineKid) {
                    uint32_t q[6];
                    for (int a = 0; a < 3; ++a) {
                        if (!ex[a]) { q[2 * a] = 0; q[2 * a + 1] = 255; continue; }
                        const float ql = floorf(__fsub_rd(bl[a], self.lo[a]) * inv[a]);
                        const float qh = ceilf(__fsub_ru(bh[a], self.lo[a]) * inv[a]) - 1.0f;
                        const float l = fminf(fmaxf(ql, 0.0f), 255.0f);
                        q[2 * a] = (uint32_t)l;
                        q[2 * a + 1] = (uint32_t)fminf(fmaxf(qh, l), 255.0f);
                    }
                    r0 = q[0] | q[1] << 8 | q[2] << 16 | q[3] << 24;
                    r1 = q[4] | q[5] << 8 | (uint32_t)kChildUsed << 16 | (isLeaf ? (end ? end << 3 : 1u) : 0u) << 24;  // a leaf: up to its run's end, or to the end of the block
                }
                SW[8 + 2 * gl] = r0;
                SW[9 + 2 * gl] = r1;
            }
            if (gl == 0) {
                SW[0] = kCompletType | (uint32_t)ex[0] << 8 | (uint32_t)ex[1] << 16 | (uint32_t)ex[2] << 24;
                SW[1] = __float_as_uint(self.lo[0]); SW[2] = __float_as_uint(self.lo[1]); SW[3] = __float_as_uint(self.lo[2]);
                SW[4] = nLeaf ? (uint32_t)(((int64_t)first - c) * 128) : 0;
                SW[5] = (uint32_t)(par == kInvalid ? kRootSlot : slot) << 28;
                SW[6] = par == kInvalid ? 0 : (uint32_t)((int32_t)par - (int32_t)c);
                SW[7] = nInt ? (uint32_t)((int32_t)base - (int32_t)c) : (uint32_t)kNoChildGroup;
            }
        }
        __syncwarp();
        if (active && fitsOut) { uint32_t* dst = out + (size_t)c * 32; dst[gl] = SW[gl]; dst[gl + 16] = SW[gl + 16]; }
        if (active) item = mine;
        __syncwarp();
    }
}

}  // namespace ttu::hploc
