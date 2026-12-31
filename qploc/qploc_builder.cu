// QPLOC builder: see qploc_builder.hpp. Host side: buffers, kernel choice, the pipeline.
#include "qploc_builder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include <cub/device/device_merge_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include "kernels/collapse.cuh"
#include "kernels/binary_tree.cuh"
#include "kernels/fploc.cuh"
#include "kernels/aploc.cuh"
#include "kernels/refit.cuh"
#include "kernels/setup.cuh"

#define HCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "QPLOC %s: %s\n", #x, cudaGetErrorString(e_)); exit(2); } } while (0)

namespace ttu {
using namespace qploc;
namespace {

inline unsigned grid(uint32_t n) { return (n + kBlock - 1) / kBlock; }
// CUB's radix sort does up to 4,864 keys in one small kernel; above that its passes have a fixed cost of about 0.1 ms, and a merge sort is
// faster up to about 80,000 keys (RTX 4050). Both are stable, so the order is the same.
constexpr uint32_t kMergeMin = 4865, kMergeMax = 80000;
struct Less { __host__ __device__ bool operator()(uint32_t a, uint32_t b) const { return a < b; } };

using CollapseFn = decltype(&collapseKernel<false>);
CollapseFn collapseFor(bool indexed) { return indexed ? collapseKernel<true> : collapseKernel<false>; }


}  // namespace

QplocBuilder::QplocBuilder(uint32_t maxTris, const QplocOptions& options) : opt_(options), maxTris_(maxTris) {
    if (maxTris < 2 || maxTris >= (1u << 26)) throw std::runtime_error("QPLOC: 2 <= n < 2^26");
    const size_t n = maxTris;
    capUnits_ = 2 * maxTris + 1;  // worst case: every leaf its own block, n - 1 complets
    if (opt_.outputBytesPerTri > 0.0f)
        capUnits_ = (uint32_t)std::min<double>(capUnits_, std::ceil(opt_.outputBytesPerTri * maxTris / 128.0) + 64);
    int dev = 0, sms = 0, perSm = 0;
    HCK(cudaGetDevice(&dev));
    HCK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    HCK(cudaMalloc(&out_, bvhBytes()));
    // Sort scratch: radix for all of it, merge for the small scenes.
    size_t mb = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, cubTempBytes_, codesA_, codesB_, ids_, clusters_, (int)n, 0, kMortonBits);
    if (maxTris >= kMergeMin) cub::DeviceMergeSort::StableSortPairs(nullptr, mb, codesB_, clusters_, (int)std::min(maxTris, kMergeMax), Less());
    cubTempBytes_ = std::max(cubTempBytes_, mb);
    compact_ = !opt_.packFirst;
    if (compact_) {
        // Arrays that are never needed at the same time share memory:
        //   the binary tree (merges only, written from step 3 on) holds the centroids, unsorted codes and IDs, and the sort's scratch before that,
        //   and one box per output unit in refits;
        //   the sorted codes, the cluster lists and parents (done after step 3) hold the collapse's info, and refit's two lists.
        const size_t early = (n * 20 + 255) / 256 * 256;
        HCK(cudaMalloc(&nodes_, std::max(std::max<size_t>(n, capUnits_) * sizeof(Node), early + cubTempBytes_)));
        cen_ = static_cast<float*>(nodes_);
        codesA_ = reinterpret_cast<uint32_t*>(cen_ + 3 * n);
        ids_ = codesA_ + n;
        cubTemp_ = static_cast<char*>(nodes_) + early;
        HCK(cudaMalloc((void**)&codesB_, 3 * n * 4));
        clusters_ = codesB_ + n;
        parent_ = clusters_ + n;
        info_ = codesB_;                // up to 2 n + 1 entries
        starts_ = info_ + 2 * n + 1;    // refit: at most n - 1 complets
        HCK(cudaMalloc((void**)&cnt_, n * 4));  // merges only: a leaf's count is 1
        HCK(cudaMalloc((void**)&slots_, maxSlots(maxTris) * 8ull));
    } else {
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
        HCK(cudaMalloc(&cubTemp_, cubTempBytes_));
        starts_ = codesA_;
    }
    if (opt_.packFirst) {
        capStage_ = (maxTris < (1u << 20) ? maxTris / 2 : maxTris / 4) + 64;
        if (capStage_ > 1u << kStageBits) throw std::runtime_error("FPLOC: at most 2^25 triangles");
        HCK(cudaMalloc(&runs_, (size_t)capStage_ * kMaxRuns * sizeof(Run)));
        HCK(cudaMalloc((void**)&stage_, (size_t)capStage_ * 128));
        cub::DeviceScan::ExclusiveSum(nullptr, scanBytes_, ids_, codesA_, (int)((n + kWin - 1) / kWin));
        HCK(cudaMalloc(&scanTemp_, scanBytes_));
    }
    // the collapse kernel is persistent: one wave of blocks
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, collapseFor(false), kBlock, 0));
    int perSmIdx = 0;  // the indexed variant: the smaller residency of the two (persistent grid)
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSmIdx, collapseFor(true), kBlock, 0));
    perSm = std::min(perSm, perSmIdx);
    collapseBlocks_ = sms * (perSm > 0 ? perSm : 1);
    shards_ = getenv("QPLOC_SHARDS") ? atoi(getenv("QPLOC_SHARDS")) : (collapseBlocks_ + kBlocksPerShard - 1) / kBlocksPerShard;  // (the variable: tests only)
    HCK(cudaMalloc((void**)&counters_, shardAt(shards_) * 4));
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, blockCollapseKernel, kBlock, 0));
    blockCollapseBlocks_ = sms * (perSm > 0 ? perSm : 1);
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, aplocCollapseKernel, kBlock, 0));
    aplocCollapseBlocks_ = sms * (perSm > 0 ? perSm : 1);
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, refitKernel<false>, kBlock, 0));
    refitBlocks_ = sms * (perSm > 0 ? perSm : 1);
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, repackKernel<false>, kBlock, 0));
    repackBlocks_ = sms * (perSm > 0 ? perSm : 1);
}

QplocBuilder::~QplocBuilder() {
    if (compact_) cen_ = nullptr, codesA_ = ids_ = clusters_ = parent_ = info_ = nullptr, cubTemp_ = nullptr;  // parts of other arrays
    for (void* p : {out_, (void*)codesA_, (void*)codesB_, (void*)ids_, (void*)cen_, (void*)slots_, (void*)info_, nodes_,
                    (void*)cnt_, (void*)clusters_, (void*)parent_, (void*)counters_, cubTemp_, (void*)stage_, runs_, scanTemp_})
        if (p) cudaFree(p);
}

void QplocBuilder::build(const float* dVerts, uint32_t n, cudaStream_t st, const uint32_t* dIdx) {
    if (n < 2 || n > maxTris_) throw std::runtime_error("QPLOC: bad triangle count");
    // compact: merges only, numbered from n (a leaf's box comes from its vertices, its count is 1)
    Node* nodes = compact_ ? static_cast<Node*>(nodes_) - n : static_cast<Node*>(nodes_);
    uint32_t* cnt = compact_ ? cnt_ - n : cnt_;
    const bool merge = n >= kMergeMin && n <= kMergeMax;  // this sort works in place: the keys go straight to the output arrays
    uint32_t bits = 12;  // triangle-index width class of the blocks
    while (bits < 28 && ((n - 1) >> bits) != 0) bits += 4;
    const uint32_t cls = (28 - bits) / 4;
    size_t tb = cubTempBytes_;
    built_ = 0;
    prepared_ = false;
    const bool fploc = opt_.packFirst && n > 16;  // more than one block
    if (fploc && dIdx) throw std::runtime_error("FPLOC: flat triangle lists only");

    // QPLOC_STAGES=1: print per-stage GPU times (setup+keys, sort, binary tree, collapse); syncs, debug only
    static const bool stages = getenv("QPLOC_STAGES") != nullptr;
    cudaEvent_t ev[5] = {}, evPack = nullptr;
    auto mark = [&](int k) { if (stages) { if (!ev[k]) HCK(cudaEventCreate(&ev[k])); HCK(cudaEventRecord(ev[k], st)); } };
    for (auto& e : ev) e = nullptr;
    mark(0);
    // 1. setup
    initKernel<<<1, 32 + shards_, 0, st>>>(counters_, n);
    if (dIdx) boundsKernel<true><<<grid(n), kBlock, 0, st>>>(dVerts, n, counters_, compact_ ? nullptr : nodes, cen_, dIdx);
    else boundsKernel<false><<<grid(n), kBlock, 0, st>>>(dVerts, n, counters_, compact_ || fploc ? nullptr : nodes, cen_, nullptr);
    keyKernel<<<grid(n), kBlock, 0, st>>>(cen_, n, counters_, merge ? codesB_ : codesA_, merge ? clusters_ : ids_, parent_, slots_);
    mark(1);
    // 2. sort (stable: equal codes keep index order; leaves start as the sorted IDs)
    if (merge) cub::DeviceMergeSort::StableSortPairs(cubTemp_, tb, codesB_, clusters_, (int)n, Less(), st);
    else cub::DeviceRadixSort::SortPairs(cubTemp_, tb, codesA_, codesB_, ids_, clusters_, (int)n, 0, kMortonBits, st);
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
        if (opt_.groupGrowth > 0.0f) {  // APLOC; the child lists go in cnt_ (2 n entries, at most 1.5 m used)
            aplocKernel<<<(m + kTreeBlock - 1) / kTreeBlock, kTreeBlock, 0, st>>>(codesB_, nodes, cnt_, clusters_, parent_, counters_, slots_, info_, m, opt_.groupGrowth);
            mark(3);
            aplocCollapseKernel<<<aplocCollapseBlocks_, kBlock, 0, st>>>(nodes, slots_, info_, stage_, counters_, static_cast<uint32_t*>(out_), capUnits_, m, opt_.overlapWeight, runs, cnt_);
        } else {
        binaryTreeKernel<kStoredBoxes><<<(m + kTreeBlock - 1) / kTreeBlock, kTreeBlock, 0, st>>>(codesB_, nodes, cnt_, clusters_, parent_, counters_, slots_, info_, m, nullptr, nullptr);
        mark(3);
        // 4. collapse; the blocks are copied into place
        blockCollapseKernel<<<blockCollapseBlocks_, kBlock, 0, st>>>(nodes, slots_, info_, stage_, counters_, static_cast<uint32_t*>(out_), capUnits_, m, opt_.overlapWeight, runs);
        }
    } else {
    // 3. binary tree
    (dIdx ? binaryTreeKernel<kIndexedTris> : binaryTreeKernel<kFlatTris>)<<<(n + kTreeBlock - 1) / kTreeBlock, kTreeBlock, 0, st>>>(codesB_, nodes, cnt, clusters_, parent_, counters_, slots_, info_, n, dVerts, dIdx);
    mark(3);
    // 4. collapse + encode
    collapseFor(dIdx != nullptr)<<<collapseBlocks_, kBlock, 0, st>>>(nodes, cnt, slots_, info_, dVerts, cls, counters_,
                                                                     static_cast<uint32_t*>(out_), capUnits_, n, opt_.overlapWeight, dIdx, shards_);
    }
    HCK(cudaGetLastError());
    built_ = n;
    mark(4);
    if (stages) {
        HCK(cudaEventSynchronize(ev[4]));
        float t[4];
        for (int k = 0; k < 4; ++k) HCK(cudaEventElapsedTime(&t[k], ev[k], ev[k + 1]));
        fprintf(stderr, "STAGES setup %.3f sort %.3f tree %.3f collapse %.3f ms (leaves %u)\n", t[0], t[1], t[2], t[3], n);
        if (evPack) { float p; HCK(cudaEventElapsedTime(&p, ev[2], evPack)); fprintf(stderr, "PACK %.3f of the binary tree time\n", p); cudaEventDestroy(evPack); }
        for (auto e : ev) cudaEventDestroy(e);
    }
    // Submit now: under Windows WDDM the driver otherwise holds the batch back until the next
    // synchronizing call, which costs ~1.4 ms of idle GPU on the dragon. Does not block.
    (void)cudaStreamQuery(st);
}

void QplocBuilder::refit(const float* dVerts, cudaStream_t st, const uint32_t* dIdx) {
    if (!built_) throw std::runtime_error("QPLOC: refit before build");
    // build scratch, free by now: boxes in the binary nodes, start list and repack list in the sort's arrays (compact: the repack list replaces info, which only
    // prepareKernel reads)
    Node* box = static_cast<Node*>(nodes_);
    uint32_t* out = static_cast<uint32_t*>(out_);
    refitInitKernel<<<1, 1, 0, st>>>(counters_, !prepared_);
    if (!prepared_) prepareKernel<<<refitBlocks_, kBlock, 0, st>>>(out, capUnits_, info_, box, starts_, counters_);
    prepared_ = true;
    (dIdx ? refitKernel<true> : refitKernel<false>)<<<refitBlocks_, kBlock, 0, st>>>(out, box, starts_, counters_, dVerts, dIdx, codesB_);
    (dIdx ? repackKernel<true> : repackKernel<false>)<<<repackBlocks_, kBlock, 0, st>>>(out, capUnits_, box, counters_, dVerts, dIdx, codesB_);
    HCK(cudaGetLastError());
    (void)cudaStreamQuery(st);  // submit now, as in build()
}

uint32_t QplocBuilder::counter(int i) const {
    uint32_t c = 0;
    HCK(cudaMemcpy(&c, counters_ + i, 4, cudaMemcpyDeviceToHost));
    return c;
}
uint32_t QplocBuilder::completCount() const { return counter(cAlloc) - blockCount(); }
uint32_t QplocBuilder::blockCount() const {  // cBlocks: FPLOC, APLOC and refits
    uint32_t c = counter(cBlocks);
    for (int s = 0; s < shards_; ++s) c += counter(shardAt(s) + sBlocks);
    return c;
}
uint32_t QplocBuilder::repackedCount() const { return counter(cRepack); }
bool QplocBuilder::overflowed() const { return counter(cOverflow) != 0; }
size_t QplocBuilder::usedBytes() const { return (size_t)counter(cAlloc) * 128; }

}  // namespace ttu
