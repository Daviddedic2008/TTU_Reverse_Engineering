// H-PLOC builder: see hploc_builder.hpp. Host side: buffers, kernel choice, the pipeline.
#include "hploc_builder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include "kernels/collapse.cuh"
#include "kernels/hploc.cuh"
#include "kernels/fploc.cuh"
#include "kernels/setup.cuh"

#define HCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "H-PLOC %s: %s\n", #x, cudaGetErrorString(e_)); exit(2); } } while (0)

namespace ttu {
using namespace hploc;
namespace {

inline unsigned grid(uint32_t n) { return (n + kBlock - 1) / kBlock; }

using CollapseFn = decltype(&collapseKernel<false>);
CollapseFn collapseFor(bool indexed) { return indexed ? collapseKernel<true> : collapseKernel<false>; }

}  // namespace

HplocBuilder::HplocBuilder(uint32_t maxTris, const HplocOptions& options) : opt_(options), maxTris_(maxTris) {
    if (maxTris < 2 || maxTris >= (1u << 26)) throw std::runtime_error("H-PLOC: 2 <= n < 2^26");
    const size_t n = maxTris;
    capUnits_ = 2 * maxTris + 1;  // worst case: every leaf its own block, n - 1 complets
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
    cub::DeviceRadixSort::SortPairs(nullptr, cubTempBytes_, codesA_, codesB_, ids_, clusters_, (int)n, 0, kMortonBits);
    HCK(cudaMalloc(&cubTemp_, cubTempBytes_));
    if (opt_.packFirst) {
        capStage_ = (maxTris < (1u << 20) ? maxTris / 2 : maxTris / 4) + 64;
        if (capStage_ > 1u << kStageBits) throw std::runtime_error("FPLOC: at most 2^25 triangles");
        HCK(cudaMalloc(&runs_, (size_t)capStage_ * kMaxRuns * sizeof(Run)));
        HCK(cudaMalloc((void**)&stage_, (size_t)capStage_ * 128));
        cub::DeviceScan::ExclusiveSum(nullptr, scanBytes_, ids_, codesA_, (int)((n + kWin - 1) / kWin));
        HCK(cudaMalloc(&scanTemp_, scanBytes_));
    }
    int dev = 0, sms = 0, perSm = 0;  // the collapse kernel is persistent: one wave of blocks
    HCK(cudaGetDevice(&dev));
    HCK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, collapseFor(false), kBlock, 0));
    int perSmIdx = 0;  // the indexed variant: the smaller residency of the two (persistent grid)
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSmIdx, collapseFor(true), kBlock, 0));
    perSm = std::min(perSm, perSmIdx);
    collapseBlocks_ = sms * (perSm > 0 ? perSm : 1);
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, blockCollapseKernel, kBlock, 0));
    blockCollapseBlocks_ = sms * (perSm > 0 ? perSm : 1);
}

HplocBuilder::~HplocBuilder() {
    for (void* p : {out_, (void*)codesA_, (void*)codesB_, (void*)ids_, (void*)cen_, (void*)slots_, (void*)info_, nodes_,
                    (void*)cnt_, (void*)clusters_, (void*)parent_, (void*)counters_, cubTemp_, (void*)stage_, runs_, scanTemp_})
        if (p) cudaFree(p);
}

void HplocBuilder::build(const float* dVerts, uint32_t n, cudaStream_t st, const uint32_t* dIdx) {
    if (n < 2 || n > maxTris_) throw std::runtime_error("H-PLOC: bad triangle count");
    Node* nodes = static_cast<Node*>(nodes_);
    uint32_t bits = 12;  // triangle-index width class of the blocks
    while (bits < 28 && ((n - 1) >> bits) != 0) bits += 4;
    const uint32_t cls = (28 - bits) / 4;
    size_t tb = cubTempBytes_;
    const bool fploc = opt_.packFirst && n > 16;  // more than one block
    if (fploc && dIdx) throw std::runtime_error("FPLOC: flat triangle lists only");

    // HPLOC_STAGES=1: print per-stage GPU times (setup+keys, sort, H-PLOC, collapse); syncs, debug only
    static const bool stages = getenv("HPLOC_STAGES") != nullptr;
    cudaEvent_t ev[5] = {}, evPack = nullptr;
    auto mark = [&](int k) { if (stages) { if (!ev[k]) HCK(cudaEventCreate(&ev[k])); HCK(cudaEventRecord(ev[k], st)); } };
    for (auto& e : ev) e = nullptr;
    mark(0);
    // 1. setup
    initKernel<<<1, 32, 0, st>>>(counters_, n);
    if (dIdx) boundsKernel<true><<<grid(n), kBlock, 0, st>>>(dVerts, n, counters_, nodes, cen_, dIdx);
    else boundsKernel<false><<<grid(n), kBlock, 0, st>>>(dVerts, n, counters_, fploc ? nullptr : nodes, cen_, nullptr);
    keyKernel<<<grid(n), kBlock, 0, st>>>(cen_, n, counters_, codesA_, ids_, parent_, slots_);
    mark(1);
    // 2. sort (stable: equal codes keep index order; leaves start as the sorted IDs)
    cub::DeviceRadixSort::SortPairs(cubTemp_, tb, codesA_, codesB_, ids_, clusters_, (int)n, 0, kMortonBits, st);
    mark(2);
    if (fploc) {
        // 3. pack blocks window by window, order them by Morton code, and build the binary tree over the m blocks
        const uint32_t W = (n + kWin - 1) / kWin;
        Run* runs = static_cast<Run*>(runs_);
        packKernel<<<(W + kGroupsPerBlock - 1) / kGroupsPerBlock, kBlock, 0, st>>>(clusters_, codesB_, dVerts, n, cls, nodes + n, ids_, counters_, stage_, capStage_, runs);
        size_t sb = scanBytes_;
        cub::DeviceScan::ExclusiveSum(scanTemp_, sb, ids_, codesA_, (int)W, st);
        placeKernel<<<grid(n), kBlock, 0, st>>>(nodes + n, n, ids_, codesA_, nodes, codesB_, clusters_);
        uint32_t m = 0;
        HCK(cudaMemcpyAsync(&m, counters_ + cStage, 4, cudaMemcpyDeviceToHost, st));
        HCK(cudaStreamSynchronize(st));
        if (m > capStage_) throw std::runtime_error("FPLOC: too many blocks (" + std::to_string(m) + ", room for " + std::to_string(capStage_) + "); use QPLOC");
        setNodesKernel<<<1, 1, 0, st>>>(counters_, m);
        HCK(cudaMemsetAsync(slots_, 0xff, (size_t)maxBlockSlots(m) * 8, st));
        if (stages) { HCK(cudaEventCreate(&evPack)); HCK(cudaEventRecord(evPack, st)); }
        hplocKernel<<<(m + kHplocBlock - 1) / kHplocBlock, kHplocBlock, 0, st>>>(codesB_, nodes, cnt_, clusters_, parent_, counters_, slots_, info_, m);
        mark(3);
        // 4. collapse; the blocks are copied into place
        blockCollapseKernel<<<blockCollapseBlocks_, kBlock, 0, st>>>(nodes, slots_, info_, stage_, counters_, static_cast<uint32_t*>(out_), capUnits_, m, opt_.overlapWeight, runs);
    } else {
    // 3. H-PLOC
    hplocKernel<<<(n + kHplocBlock - 1) / kHplocBlock, kHplocBlock, 0, st>>>(codesB_, nodes, cnt_, clusters_, parent_, counters_, slots_, info_, n);
    mark(3);
    // 4. collapse + encode
    collapseFor(dIdx != nullptr)<<<collapseBlocks_, kBlock, 0, st>>>(nodes, cnt_, slots_, info_, dVerts, cls, counters_,
                                                                     static_cast<uint32_t*>(out_), capUnits_, n, opt_.overlapWeight, dIdx);
    }
    HCK(cudaGetLastError());
    mark(4);
    if (stages) {
        HCK(cudaEventSynchronize(ev[4]));
        float t[4];
        for (int k = 0; k < 4; ++k) HCK(cudaEventElapsedTime(&t[k], ev[k], ev[k + 1]));
        fprintf(stderr, "STAGES setup %.3f sort %.3f hploc %.3f collapse %.3f ms (leaves %u)\n", t[0], t[1], t[2], t[3], n);
        if (evPack) { float p; HCK(cudaEventElapsedTime(&p, ev[2], evPack)); fprintf(stderr, "PACK %.3f of the hploc time\n", p); cudaEventDestroy(evPack); }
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
size_t HplocBuilder::usedBytes() const { return (size_t)counter(cAlloc) * 128; }

}  // namespace ttu
