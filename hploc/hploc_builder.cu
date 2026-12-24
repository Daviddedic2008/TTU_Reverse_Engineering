// H-PLOC builder: see hploc_builder.hpp. Host side: buffers, kernel choice, the pipeline.
#include "hploc_builder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include "kernels/collapse.cuh"
#include "kernels/hploc.cuh"
#include "kernels/setup.cuh"
#include "passes/reinsert.cuh"
#include "passes/size_bits.cuh"
#include "passes/presplit.cuh"
#include "passes/subdivide.cuh"
#include "passes/spatial_split.cuh"

#define HCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "H-PLOC %s: %s\n", #x, cudaGetErrorString(e_)); exit(2); } } while (0)

namespace ttu {
using namespace hploc;
namespace {

inline unsigned grid(uint32_t n) { return (n + kBlock - 1) / kBlock; }

// One instance per combination of passes; the all-off instances are the core algorithm.
using KeyFn = decltype(&keyKernel<false>);
using HplocFn = decltype(&hplocKernel<false, false>);
constexpr int kStrideBlocks = 160;  // grid-stride kernels over short device-sized lists
using CollapseFn = decltype(&collapseKernel<false, false>);
KeyFn keyFor(const HplocOptions& o) { return o.extendedMorton ? keyKernel<true> : keyKernel<false>; }
HplocFn hplocFor(const HplocOptions& o) {
    if (o.reinsertIterations > 0) return o.sahLeaves ? hplocKernel<true, true> : hplocKernel<false, true>;
    return o.sahLeaves ? hplocKernel<true, false> : hplocKernel<false, false>;
}
CollapseFn collapseFor(const HplocOptions& o, bool idx = false) {
    static const CollapseFn table[2][2][2] = {
        {{collapseKernel<false, false>, collapseKernel<false, true>}, {collapseKernel<true, false>, collapseKernel<true, true>}},
        {{collapseKernel<false, false, true>, collapseKernel<false, true, true>},
         {collapseKernel<true, false, true>, collapseKernel<true, true, true>}}};  // [indexed][fill][sah]
    return table[idx][o.fillSlots || o.fill3][o.sahLeaves];
}

}  // namespace

HplocBuilder::HplocBuilder(uint32_t maxTris, const HplocOptions& options) : opt_(options), maxTris_(maxTris) {
    if (maxTris < 2 || maxTris >= (1u << 26)) throw std::runtime_error("H-PLOC: 2 <= n < 2^26");
    // Leaf capacity: the triangles, plus the duplicate budget and a little slack with spatial splits.
    cap_ = maxTris;
    if (opt_.spatialSplits) {
        if (opt_.reinsertIterations > 0) throw std::runtime_error("H-PLOC: spatial splits and reinsertion cannot be combined");
        cap_ = (uint32_t)std::min<double>((1u << 26) - 2, maxTris + std::ceil(opt_.splitBudget * maxTris) + maxTris / 100 + 4096);
        cap_ = (cap_ + 1) & ~1u;  // even: the second reference buffer stays 8-byte aligned
    }
    if (opt_.subdivide) {
        if (opt_.presplit || opt_.spatialSplits || opt_.reinsertIterations > 0 || opt_.sizeBitsPos >= 0)
            throw std::runtime_error("H-PLOC: subdivision cannot be combined with other split passes, reinsertion or size bits");
        cap_ = (uint32_t)std::min<double>((1u << 26) - 2, maxTris + std::ceil(opt_.splitBudget * maxTris) + 8);
    }
    if (opt_.presplit) {
        if (opt_.spatialSplits || opt_.reinsertIterations > 0 || opt_.sizeBitsPos >= 0)
            throw std::runtime_error("H-PLOC: pre-split cannot be combined with spatial splits, reinsertion or size bits");
        cap_ = (uint32_t)std::min<double>((1u << 26) - 2, maxTris + std::ceil(opt_.splitBudget * maxTris) + 8);
    }
    const size_t n = cap_;
    capUnits_ = 2 * cap_ + 1;  // worst case: every leaf its own block, n - 1 complets
    if (opt_.outputBytesPerTri > 0.0f)
        capUnits_ = (uint32_t)std::min<double>(capUnits_, std::ceil(opt_.outputBytesPerTri * cap_ / 128.0) + 64);
    HCK(cudaMalloc(&out_, bvhBytes()));
    HCK(cudaMalloc((void**)&codesA_, n * 4));
    HCK(cudaMalloc((void**)&codesB_, n * 4));
    HCK(cudaMalloc((void**)&ids_, n * 4));
    HCK(cudaMalloc((void**)&cen_, n * 12));
    HCK(cudaMalloc((void**)&slots_, n * 8));
    HCK(cudaMalloc((void**)&info_, (2 * n + 1) * 4));
    HCK(cudaMalloc(&nodes_, 2 * n * sizeof(Node)));
    HCK(cudaMalloc((void**)&cnt_, 2 * n * 4));
    HCK(cudaMalloc((void**)&clusters_, n * 4));
    HCK(cudaMalloc((void**)&parent_, n * 4));
    HCK(cudaMalloc((void**)&counters_, cCount * 4));
    if (opt_.sahLeaves) HCK(cudaMalloc((void**)&cost_, 2 * n * 4));
    if (opt_.sizeBitsPos >= 0 && (opt_.extendedMorton || opt_.sizeBitsPos > 27))
        throw std::runtime_error("H-PLOC: size bits need plain Morton codes and a position 0-27");
    if (opt_.reinsertIterations > 0) {  // lock and dirty arrays start zero and are left zero by every build
        candCap_ = std::max<uint32_t>(1024, maxTris / 8);
        HCK(cudaMalloc((void**)&par_, 2 * n * 4));
        HCK(cudaMalloc((void**)&cand_, candCap_ * 4));
        HCK(cudaMalloc(&moves_, candCap_ * sizeof(Move)));
        HCK(cudaMalloc((void**)&lock_, 2 * n * 8));
        HCK(cudaMalloc((void**)&dirty_, n * 4));
        HCK(cudaMalloc((void**)&need_, n * 4));
        HCK(cudaMalloc((void**)&arrive_, n * 4));
        HCK(cudaMalloc((void**)&dirtyList_, n * 4));
        HCK(cudaMemset(lock_, 0, 2 * n * 8));
        for (uint32_t* a : {dirty_, need_, arrive_}) HCK(cudaMemset(a, 0, n * 4));
    }
    if (opt_.subdivide) {
        HCK(cudaMalloc((void**)&sdVerts_, n * 36));
        HCK(cudaMalloc((void**)&sdMask_, (n + 31) / 32 * 4));
    }
    if (opt_.presplit || opt_.subdivide) {
        HCK(cudaMalloc((void**)&refPrim_, n * 4));
        if (bvhBytes() >= n * 24) psBox_ = static_cast<float*>(out_);  // read before the collapse writes out_
        else HCK(cudaMalloc((void**)&psBox_, n * 24));
        HCK(cudaMalloc((void**)&psMisc_, 8 * 4));
        cub::DeviceScan::ExclusiveSum(nullptr, psTempBytes_, codesB_, clusters_, (int)maxTris);
        HCK(cudaMalloc(&psTemp_, psTempBytes_));
    }
    if (opt_.spatialSplits) {
        HCK(cudaMalloc((void**)&refPrim_, n * 4));
        const size_t refBytes = 2 * n * 28;  // two buffers: 6 floats + prim per reference
        if (bvhBytes() >= refBytes) splitScratch_ = out_;  // collapse writes out_ only at the very end
        else HCK(cudaMalloc(&splitScratch_, refBytes));
        maxPNodes_ = (uint32_t)(n / (opt_.splitStop + 1) + 2);
        maxFlags_ = std::min<uint32_t>(maxPNodes_, 16384);
        maxTiles_ = (uint32_t)(n / kTile + 2 * maxPNodes_ + 2);
        HCK(cudaMalloc(&pnodes_, 2 * (size_t)maxPNodes_ * sizeof(PNode)));
        HCK(cudaMalloc(&pemits_, 2 * (size_t)maxPNodes_ * sizeof(PEmit)));
        HCK(cudaMalloc(&ptiles_, (size_t)maxTiles_ * sizeof(PTile)));
        HCK(cudaMalloc(&pemitTiles_, (size_t)maxTiles_ * sizeof(PTile)));
        HCK(cudaMalloc(&pcounters_, sizeof(PCounters)));
        HCK(cudaMalloc((void**)&objBins_, (size_t)maxPNodes_ * 3 * kSB * kObjF * 4));
        HCK(cudaMalloc((void**)&spaBins_, (size_t)maxFlags_ * 3 * kSB * kSpaF * 4));
    }
    cub::DeviceRadixSort::SortPairs(nullptr, cubTempBytes_, codesA_, codesB_, ids_, clusters_, (int)n, 0, kMortonBits);
    HCK(cudaMalloc(&cubTemp_, cubTempBytes_));
    int dev = 0, sms = 0, perSm = 0;  // the collapse kernel is persistent: one wave of blocks
    HCK(cudaGetDevice(&dev));
    HCK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, collapseFor(opt_), kBlock, 0));
    int perSmIdx = 0;  // the indexed variant: the smaller residency of the two (persistent grid)
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSmIdx, collapseFor(opt_, true), kBlock, 0));
    perSm = std::min(perSm, perSmIdx);
    collapseBlocks_ = sms * (perSm > 0 ? perSm : 1);
}

HplocBuilder::~HplocBuilder() {
    for (void* p : {out_, (void*)codesA_, (void*)codesB_, (void*)ids_, (void*)cen_, (void*)slots_, (void*)info_, nodes_,
                    (void*)cnt_, (void*)clusters_, (void*)parent_, (void*)counters_, cubTemp_, (void*)cost_,
                    (void*)par_, (void*)cand_, moves_, (void*)lock_, (void*)dirty_, (void*)need_, (void*)arrive_,
                    (void*)dirtyList_, (void*)refPrim_, pnodes_, pemits_, ptiles_, pemitTiles_, pcounters_, (void*)objBins_,
                    (void*)spaBins_, (void*)psMisc_, psTemp_, (void*)sdVerts_, (void*)sdMask_})
        if (p) cudaFree(p);
    if (splitScratch_ && splitScratch_ != out_) cudaFree(splitScratch_);
    if (psBox_ && psBox_ != out_) cudaFree(psBox_);
}

void HplocBuilder::build(const float* dVerts, uint32_t n, cudaStream_t st, const HplocRefs* refs, const uint32_t* dIdx) {
    if (dIdx && (refs || opt_.spatialSplits || opt_.presplit || opt_.subdivide || opt_.sizeBitsPos >= 0))
        throw std::runtime_error("HplocBuilder: indexed input works without splits / presplit / subdivision / size bits / refs");
    if (n < 2 || n > maxTris_) throw std::runtime_error("H-PLOC: bad triangle count");
    const bool split = opt_.spatialSplits && !refs;
    const bool pre = opt_.presplit && !refs;
    const bool sub = opt_.subdivide && !refs;
    Node* nodes = static_cast<Node*>(nodes_);
    uint32_t bits = 12;  // triangle-index width class of the blocks
    const uint32_t maxPrim = refs ? refs->triCount - 1 : n - 1;  // with spatial splits n is the triangle count
    while (bits < 28 && (maxPrim >> bits) != 0) bits += 4;
    const uint32_t cls = (28 - bits) / 4;
    size_t tb = cubTempBytes_;

    // HPLOC_STAGES=1: print per-stage GPU times (setup+keys, sort, H-PLOC, collapse); syncs, debug only
    static const bool stages = getenv("HPLOC_STAGES") != nullptr;
    cudaEvent_t ev[5] = {};
    auto mark = [&](int k) { if (stages) { if (!ev[k]) HCK(cudaEventCreate(&ev[k])); HCK(cudaEventRecord(ev[k], st)); } };
    for (auto& e : ev) e = nullptr;
    mark(0);
    // 1. setup
    initKernel<<<1, 32, 0, st>>>(counters_, n);
    uint32_t leaves = n;  // leaf slots H-PLOC and the sort see (the real count is on the device)
    if (split) {  // pass: spatial split partitioning writes the leaves, keys and IDs directly
        leaves = cap_;
        const SplitParams P{(uint32_t)opt_.splitStop, maxPNodes_, maxFlags_, (uint32_t)(opt_.splitBudget * n), (uint32_t)opt_.splitDepth,
                            cap_, opt_.splitAlpha};
        float* bx[2] = {static_cast<float*>(splitScratch_), static_cast<float*>(splitScratch_) + 7 * (size_t)cap_};
        uint32_t* pr[2] = {reinterpret_cast<uint32_t*>(bx[0] + 6 * (size_t)cap_), reinterpret_cast<uint32_t*>(bx[1] + 6 * (size_t)cap_)};
        PNode* lists[2] = {static_cast<PNode*>(pnodes_), static_cast<PNode*>(pnodes_) + maxPNodes_};
        PCounters* pc = static_cast<PCounters*>(pcounters_);
        PTile *tiles = static_cast<PTile*>(ptiles_), *etiles = static_cast<PTile*>(pemitTiles_);
        PEmit* emits = static_cast<PEmit*>(pemits_);
        const unsigned tileGrid = (unsigned)collapseBlocks_ * 2, nodeGrid = 64;
        splitInitKernel<<<grid(n), kBlock, 0, st>>>(dVerts, n, bx[0], pr[0], lists[0], pc);
        for (int lvl = 0; lvl < opt_.splitDepth; ++lvl) {
            const int c = lvl & 1, x = c, y = c ^ 1;
            levelBeginKernel<<<1, 1, 0, st>>>(pc, c ^ 1);
            splitPrepKernel<<<tileGrid, kBlock, 0, st>>>(lists[c], pc, c, tiles, objBins_);
            if (lvl == 0) splitBoundsKernel<<<tileGrid, 256, 0, st>>>(lists[c], tiles, pc, bx[x]);  // later levels: from the scatter
            splitObjBinKernel<<<tileGrid, 256, 0, st>>>(lists[c], tiles, pc, bx[x], objBins_);
            splitObjEvalKernel<<<tileGrid, 256, 0, st>>>(lists[c], pc, c, objBins_, spaBins_, P);
            splitSpaBinKernel<<<tileGrid, 256, 0, st>>>(lists[c], tiles, pc, bx[x], pr[x], dVerts, spaBins_);
            splitDecideKernel<<<tileGrid, 256, 0, st>>>(lists[c], pc, c, spaBins_, P);
            splitAllocKernel<<<nodeGrid, 128, 0, st>>>(lists[c], lists[c ^ 1], emits, etiles, pc, c, P, counters_);
            splitScatterKernel<<<tileGrid, 256, 0, st>>>(lists[c], lists[c ^ 1], tiles, pc, bx[x], pr[x], dVerts, bx[y], pr[y]);
            splitEmitKernel<<<tileGrid, 256, 0, st>>>(emits, etiles, pc, bx[y], pr[y], nodes, codesA_, ids_, parent_, slots_, refPrim_);
        }
        splitFinishKernel<<<grid(cap_), kBlock, 0, st>>>(pc, cap_, counters_, codesA_, ids_, parent_, slots_);
    } else if (pre) {  // pass: pre-split writes the references, then leaves / keys / padding over the capacity
        leaves = cap_;
        static const uint32_t init[8] = {kInvalid, kInvalid, kInvalid, 0, 0, 0, 0, 0};  // box min, box max, extra
        HCK(cudaMemcpyAsync(psMisc_, init, sizeof init, cudaMemcpyHostToDevice, st));
        psSceneKernel<<<grid(n), kBlock, 0, st>>>(dVerts, n, psMisc_);
        const PresplitParams P{opt_.presplitK1, opt_.presplitK2, (uint32_t)(opt_.splitBudget * n), cap_};
        // per-triangle counts in codesB_, offsets in clusters_ (both free until the sort)
        psCountKernel<<<grid(n), kBlock, 0, st>>>(dVerts, n, psMisc_, P, codesB_, psMisc_ + 6);
        size_t sb = psTempBytes_;
        cub::DeviceScan::ExclusiveSum(psTemp_, sb, codesB_, clusters_, (int)n, st);
        psEmitKernel<<<grid(n), kBlock, 0, st>>>(dVerts, n, psMisc_, codesB_, clusters_, psBox_, refPrim_, counters_);
        psLeafKernel<<<grid(cap_), kBlock, 0, st>>>(psBox_, cap_, counters_, nodes, cen_);
    } else if (sub) {  // pass: subdivision (bounds + per-warp max extent -> warp counts -> warp scan -> pieces)
        const uint32_t W = (n + 31) / 32;
        float* wmax = reinterpret_cast<float*>(codesB_);
        uint32_t *wcnt = codesB_ + W, *woff = codesB_ + 2 * W;  // codesB_ / clusters_: free until the sort
        static const uint32_t init[8] = {kInvalid, kInvalid, kInvalid, 0, 0, 0, 0, 0};
        HCK(cudaMemcpyAsync(psMisc_, init, sizeof init, cudaMemcpyHostToDevice, st));
        sdBoundsKernel<<<grid(n), kBlock, 0, st>>>(dVerts, n, counters_, nodes, cen_, psMisc_, wmax);
        const SubdivParams P{opt_.subdivThreshold, (uint32_t)opt_.subdivMaxLevel, (uint32_t)(opt_.splitBudget * n)};
        sdCountKernel<<<grid(W * 32), kBlock, 0, st>>>(dVerts, n, psMisc_, P, wmax, clusters_, wcnt, sdMask_, psMisc_ + 6);
        size_t sb = psTempBytes_;
        cub::DeviceScan::ExclusiveSum(psTemp_, sb, wcnt, woff, (int)W, st);
        sdEmitKernel<<<grid(W * 32), kBlock, 0, st>>>(dVerts, n, clusters_, wcnt, woff, sdVerts_, refPrim_, counters_, nodes, cen_);
        // the sort and H-PLOC run over the real leaf count, not the capacity: one 4-byte readback
        HCK(cudaMemcpyAsync(&leaves, counters_ + cRefs, 4, cudaMemcpyDeviceToHost, st));
        HCK(cudaStreamSynchronize(st));
    } else if (refs) refBoundsKernel<<<grid(n), kBlock, 0, st>>>(refs->boxes, n, counters_, nodes, cen_);
    else if (dIdx) boundsKernel<true><<<grid(n), kBlock, 0, st>>>(dVerts, n, counters_, nodes, cen_, dIdx);
    else boundsKernel<false><<<grid(n), kBlock, 0, st>>>(dVerts, n, counters_, nodes, cen_, nullptr);
    if (split) {
    } else if (pre) {
        keyFor(opt_)<<<grid(cap_), kBlock, 0, st>>>(cen_, cap_, counters_, codesA_, ids_, parent_, slots_);
        psPadKernel<<<kStrideBlocks, kBlock, 0, st>>>(cap_, counters_, codesA_, ids_, parent_, slots_);
    } else if (refs && refs->keys)  // (spatial splits wrote their keys above)
        givenKeyKernel<<<grid(n), kBlock, 0, st>>>(refs->keys, n, codesA_, ids_, parent_, slots_);
    else if (opt_.sizeBitsPos >= 0)  // pass: size bits
        (opt_.sizeBitsWidth ? sizeKeyKernel<true> : sizeKeyKernel<false>)<<<grid(n), kBlock, 0, st>>>(
            cen_, nodes, n, counters_, codesA_, ids_, parent_, slots_, opt_.sizeBitsPos, dVerts);
    else
        keyFor(opt_)<<<grid(leaves), kBlock, 0, st>>>(cen_, leaves, counters_, codesA_, ids_, parent_, slots_);
    mark(1);
    // 2. sort (stable: equal codes keep index order; leaves start as the sorted IDs)
    cub::DeviceRadixSort::SortPairs(cubTemp_, tb, codesA_, codesB_, ids_, clusters_, (int)leaves, 0, kMortonBits, st);
    mark(2);
    // 3. H-PLOC
    if (opt_.reinsertIterations > 0) HCK(cudaMemsetAsync(counters_ + cReinserted, 0, 12, st));  // + cCand, cDirty
    hplocFor(opt_)<<<(leaves + kHplocBlock - 1) / kHplocBlock, kHplocBlock, 0, st>>>(codesB_, nodes, cnt_, clusters_, parent_, counters_, slots_, info_, cost_,
                                               ReinsertSetup{par_, cand_, candCap_, opt_.reinsertRatio});
    // pass: reinsertion (H-PLOC has recorded parents and candidates)
    for (int it = 0; it < opt_.reinsertIterations; ++it) {
        reinsertSearchKernel<<<grid(candCap_), kBlock, 0, st>>>(nodes, par_, n, counters_, cand_, candCap_, static_cast<Move*>(moves_), lock_);
        reinsertApplyKernel<<<grid(candCap_), kBlock, 0, st>>>(nodes, par_, slots_, counters_, candCap_, static_cast<Move*>(moves_), lock_);
        reinsertMarkKernel<<<grid(candCap_), kBlock, 0, st>>>(par_, n, counters_, candCap_, static_cast<Move*>(moves_), lock_, dirty_, dirtyList_);
        reinsertNeedKernel<<<kStrideBlocks, kBlock, 0, st>>>(par_, n, counters_, dirtyList_, dirty_, need_);
        reinsertRefitKernel<<<kStrideBlocks, kBlock, 0, st>>>(nodes, cnt_, par_, n, counters_, dirtyList_, dirty_, need_, arrive_);
        reinsertClearKernel<<<kStrideBlocks, kBlock, 0, st>>>(n, counters_, dirtyList_, dirty_, need_, arrive_);
        HCK(cudaMemsetAsync(counters_ + cDirty, 0, 4, st));
    }
    mark(3);
    // 4. collapse + encode
    collapseFor(opt_, dIdx != nullptr)<<<collapseBlocks_, kBlock, 0, st>>>(nodes, cnt_, slots_, info_, dVerts, cls, counters_,
                                                          static_cast<uint32_t*>(out_), capUnits_, cost_,
                                                          (split || pre || sub) ? refPrim_ : refs ? refs->prim : nullptr, sub ? sdVerts_ : nullptr,
                                                          sdMask_, n, opt_.overlapWeight,
                                                          (opt_.quantAware ? 1u : 0u) | (opt_.fill3 && !opt_.fillSlots ? 2u : 0u) | (opt_.sortLeaf ? 4u : 0u), opt_.group3, dIdx);
    HCK(cudaGetLastError());
    mark(4);
    if (stages) {
        HCK(cudaEventSynchronize(ev[4]));
        float t[4];
        for (int k = 0; k < 4; ++k) HCK(cudaEventElapsedTime(&t[k], ev[k], ev[k + 1]));
        fprintf(stderr, "STAGES setup %.3f sort %.3f hploc %.3f collapse %.3f ms (leaves %u)\n", t[0], t[1], t[2], t[3], leaves);
        for (auto e : ev) cudaEventDestroy(e);
    }
    // Submit now: under Windows WDDM the driver otherwise holds the batch back until the next
    // synchronizing call, which costs ~1.4 ms of idle GPU on the dragon. Does not block.
    (void)cudaStreamQuery(st);
}

uint32_t HplocBuilder::counter(int i) const {
    uint32_t c = 0;
    HCK(cudaMemcpy(&c, counters_ + i, 4, cudaMemcpyDeviceToHost));
    return c;
}
uint32_t HplocBuilder::completCount() const { return counter(cAlloc) - counter(cBlocks); }
uint32_t HplocBuilder::blockCount() const { return counter(cBlocks); }
bool HplocBuilder::overflowed() const { return counter(cOverflow) != 0; }
uint32_t HplocBuilder::reinsertedCount() const { return opt_.reinsertIterations > 0 ? counter(cReinserted) : 0; }  // only cleared when on
uint32_t HplocBuilder::leafCount() const { return counter(cRefs); }
size_t HplocBuilder::usedBytes() const { return (size_t)counter(cAlloc) * 128; }

}  // namespace ttu
