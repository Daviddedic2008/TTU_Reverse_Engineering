// H-PLOC builder: see hploc_builder.hpp. Host side: buffers, kernel choice, the pipeline.
#include "hploc_builder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include <cub/device/device_radix_sort.cuh>

#include "kernels/collapse.cuh"
#include "kernels/hploc.cuh"
#include "kernels/setup.cuh"
#include "passes/reinsert.cuh"
#include "passes/size_bits.cuh"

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
CollapseFn collapseFor(const HplocOptions& o) {
    static const CollapseFn table[2][2] = {{collapseKernel<false, false>, collapseKernel<false, true>},  // [fill][sah]
                                           {collapseKernel<true, false>, collapseKernel<true, true>}};
    return table[o.fillSlots][o.sahLeaves];
}

}  // namespace

HplocBuilder::HplocBuilder(uint32_t maxTris, const HplocOptions& options) : opt_(options), maxTris_(maxTris) {
    if (maxTris < 2 || maxTris >= (1u << 26)) throw std::runtime_error("H-PLOC: 2 <= n < 2^26");
    const size_t n = maxTris;
    capUnits_ = 2 * maxTris + 1;  // worst case: every triangle its own block, n - 1 complets
    if (opt_.outputBytesPerTri > 0.0f)
        capUnits_ = (uint32_t)std::min<double>(capUnits_, std::ceil(opt_.outputBytesPerTri * maxTris / 128.0) + 64);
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
    cub::DeviceRadixSort::SortPairs(nullptr, cubTempBytes_, codesA_, codesB_, ids_, clusters_, (int)n, 0, kMortonBits);
    HCK(cudaMalloc(&cubTemp_, cubTempBytes_));
    int dev = 0, sms = 0, perSm = 0;  // the collapse kernel is persistent: one wave of blocks
    HCK(cudaGetDevice(&dev));
    HCK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, collapseFor(opt_), kBlock, 0));
    collapseBlocks_ = sms * (perSm > 0 ? perSm : 1);
}

HplocBuilder::~HplocBuilder() {
    for (void* p : {out_, (void*)codesA_, (void*)codesB_, (void*)ids_, (void*)cen_, (void*)slots_, (void*)info_, nodes_,
                    (void*)cnt_, (void*)clusters_, (void*)parent_, (void*)counters_, cubTemp_, (void*)cost_,
                    (void*)par_, (void*)cand_, moves_, (void*)lock_, (void*)dirty_, (void*)need_, (void*)arrive_,
                    (void*)dirtyList_})
        if (p) cudaFree(p);
}

void HplocBuilder::build(const float* dVerts, uint32_t n, cudaStream_t st) {
    if (n < 2 || n > maxTris_) throw std::runtime_error("H-PLOC: bad triangle count");
    Node* nodes = static_cast<Node*>(nodes_);
    uint32_t bits = 12;  // triangle-index width class of the blocks
    while (bits < 28 && ((n - 1) >> bits) != 0) bits += 4;
    const uint32_t cls = (28 - bits) / 4;
    size_t tb = cubTempBytes_;

    // 1. setup
    initKernel<<<1, 32, 0, st>>>(counters_, n);
    boundsKernel<<<grid(n), kBlock, 0, st>>>(dVerts, n, counters_, nodes, cen_);
    if (opt_.sizeBitsPos >= 0)  // pass: size bits
        sizeKeyKernel<<<grid(n), kBlock, 0, st>>>(cen_, nodes, n, counters_, codesA_, ids_, parent_, slots_, opt_.sizeBitsPos);
    else
        keyFor(opt_)<<<grid(n), kBlock, 0, st>>>(cen_, n, counters_, codesA_, ids_, parent_, slots_);
    // 2. sort (stable: equal codes keep index order; leaves start as the sorted IDs)
    cub::DeviceRadixSort::SortPairs(cubTemp_, tb, codesA_, codesB_, ids_, clusters_, (int)n, 0, kMortonBits, st);
    // 3. H-PLOC
    if (opt_.reinsertIterations > 0) HCK(cudaMemsetAsync(counters_ + cReinserted, 0, 12, st));  // + cCand, cDirty
    hplocFor(opt_)<<<grid(n), kBlock, 0, st>>>(codesB_, nodes, cnt_, clusters_, parent_, counters_, slots_, info_, cost_,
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
    // 4. collapse + encode
    collapseFor(opt_)<<<collapseBlocks_, kBlock, 0, st>>>(nodes, cnt_, slots_, info_, dVerts, cls, counters_,
                                                          static_cast<uint32_t*>(out_), capUnits_, cost_);
    HCK(cudaGetLastError());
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
size_t HplocBuilder::usedBytes() const { return (size_t)counter(cAlloc) * 128; }

}  // namespace ttu
