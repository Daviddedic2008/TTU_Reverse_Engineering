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

#include "kernels/collapse.cuh"
#include "kernels/binary_tree.cuh"
#include "kernels/fploc.cuh"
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

using CollapseFn = decltype(&collapseKernel<false, false>);
CollapseFn collapseFor(bool indexed, bool ranges) {
    return ranges ? (indexed ? collapseKernel<true, true> : collapseKernel<false, true>) : (indexed ? collapseKernel<true, false> : collapseKernel<false, false>);
}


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
    // Sort scratch: radix for all of it, merge for the small scenes.
    size_t mb = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, cubTempBytes_, codesA_, codesB_, ids_, clusters_, (int)n, 0, kMortonBits);
    if (maxTris >= kMergeMin) cub::DeviceMergeSort::StableSortPairs(nullptr, mb, codesB_, clusters_, (int)std::min(maxTris, kMergeMax), Less());
    cubTempBytes_ = std::max(cubTempBytes_, mb);
    // One allocation: the tree's room (capUnits_ units), then the binary tree. Arrays that are never needed at the same time share memory:
    //   the sorted codes, the cluster lists and parents are done after step 3, before the collapse writes the tree: they lie where the tree goes
    //   (OptiX fast build does the same with its keys). FPLOC needs its sorted IDs in the collapse, so there these arrays are separate;
    //   the binary tree (merges only, written from step 3 on) holds the centroids, unsorted codes and IDs, and the sort's scratch before that,
    //   and in refits one box per output unit, then the list of complets to start from.
    // FPLOC: the tree and its counts also hold the leaves (at most n), which have codes and cluster lists of their own; the sorted IDs stay until the collapse.
    const size_t early = (n * 20 + 255) / 256 * 256, perTri = opt_.packFirst ? 2 : 1;
    const size_t treeRoom = opt_.packFirst ? bvhBytes() : std::max(bvhBytes(), (3 * n * 4 + 127) / 128 * 128);
    HCK(cudaMalloc(&out_, treeRoom + std::max(std::max<size_t>(perTri * n * sizeof(Node), capUnits_ * (sizeof(Node) + 4)), early + cubTempBytes_)));
    nodes_ = static_cast<char*>(out_) + treeRoom;
    cen_ = static_cast<float*>(nodes_);
    codesA_ = reinterpret_cast<uint32_t*>(cen_ + 3 * n);
    ids_ = codesA_ + n;
    cubTemp_ = static_cast<char*>(nodes_) + early;
    starts_ = reinterpret_cast<uint32_t*>(static_cast<Node*>(nodes_) + capUnits_);
    HCK(cudaMalloc((void**)&info_, (opt_.packFirst ? std::max<size_t>(5 * n + grid(maxTris), capUnits_) : capUnits_) * 4));
    codesB_ = opt_.packFirst ? info_ : static_cast<uint32_t*>(out_);
    parent_ = codesB_ + (opt_.packFirst ? n : 2 * n);
    clusters_ = codesB_ + (opt_.packFirst ? 4 * n : n);
    rangeLists_ = codesB_ + 2 * n;   // (these three: FPLOC only)
    rangeCodes_ = codesB_ + 3 * n;
    rangeStatus_ = codesB_ + 5 * n;
    if (opt_.packFirst) HCK(cudaMalloc((void**)&cnt_, 2 * n * 4));  // (QPLOC: the merges carry their counts, packCount)
    HCK(cudaMalloc((void**)&slots_, maxSlots(maxTris, opt_.packFirst) * 8ull));
    // the collapse kernel is persistent: one wave of blocks
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, collapseFor(false, opt_.packFirst), kBlock, 0));
    int perSmIdx = 0;  // the indexed variant: the smaller residency of the two (persistent grid)
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSmIdx, collapseFor(true, opt_.packFirst), kBlock, 0));
    perSm = std::min(perSm, perSmIdx);
    collapseBlocks_ = sms * (perSm > 0 ? perSm : 1);
    shards_ = getenv("QPLOC_SHARDS") ? atoi(getenv("QPLOC_SHARDS")) : (collapseBlocks_ + kBlocksPerShard - 1) / kBlocksPerShard;  // (the variable: tests only)
    HCK(cudaMalloc((void**)&counters_, shardAt(shards_) * 4));
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, refitKernel<false>, kBlock, 0));
    refitBlocks_ = sms * (perSm > 0 ? perSm : 1);
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, repackKernel<false>, kBlock, 0));
    repackBlocks_ = sms * (perSm > 0 ? perSm : 1);
}

QplocBuilder::~QplocBuilder() {
    for (void* p : {out_, (void*)info_, (void*)slots_, (void*)cnt_, (void*)counters_})  // (the other pointers are parts of these)
        if (p) cudaFree(p);
}

void QplocBuilder::build(const float* dVerts, uint32_t n, cudaStream_t st, const uint32_t* dIdx) {
    if (n < 2 || n > maxTris_) throw std::runtime_error("QPLOC: bad triangle count");
    const bool fploc = opt_.packFirst && n > 16;  // else the tree could be a single leaf
    // merges only, numbered from n (a leaf's box comes from its vertices, its count is 1); FPLOC: the leaves, then the merges
    Node* nodes = static_cast<Node*>(nodes_) - (fploc ? 0 : n);
    uint32_t* cnt = cnt_;  // FPLOC only
    const bool merge = n >= kMergeMin && n <= kMergeMax;  // this sort works in place: the keys go straight to the output arrays
    uint32_t bits = 12;  // triangle-index width class of the blocks
    while (bits < 28 && ((n - 1) >> bits) != 0) bits += 4;
    const uint32_t cls = (28 - bits) / 4;
    size_t tb = cubTempBytes_;
    built_ = 0;
    prepared_ = false;

    // QPLOC_STAGES=1: print per-stage GPU times (setup+keys, sort, binary tree, collapse); syncs, debug only
    static const bool stages = getenv("QPLOC_STAGES") != nullptr;
    cudaEvent_t ev[5] = {}, evPack = nullptr;
    auto mark = [&](int k) { if (stages) { if (!ev[k]) HCK(cudaEventCreate(&ev[k])); HCK(cudaEventRecord(ev[k], st)); } };
    for (auto& e : ev) e = nullptr;
    mark(0);
    // 1. setup
    initKernel<<<1, 32 + shards_, 0, st>>>(counters_, n);
    if (dIdx) boundsKernel<true><<<grid(n), kBlock, 0, st>>>(dVerts, n, counters_, cen_, dIdx);
    else boundsKernel<false><<<grid(n), kBlock, 0, st>>>(dVerts, n, counters_, cen_, nullptr);
    keyKernel<<<grid(n), kBlock, 0, st>>>(cen_, n, counters_, merge ? codesB_ : codesA_, merge ? clusters_ : ids_, parent_, slots_, maxSlots(n, fploc));
    mark(1);
    // 2. sort (stable: equal codes keep index order; leaves start as the sorted IDs)
    if (merge) cub::DeviceMergeSort::StableSortPairs(cubTemp_, tb, codesB_, clusters_, (int)n, Less(), st);
    else cub::DeviceRadixSort::SortPairs(cubTemp_, tb, codesA_, codesB_, ids_, clusters_, (int)n, 0, kMortonBits, st);
    mark(2);
    const unsigned treeGrid = (n + kTreeBlock - 1) / kTreeBlock;
    if (fploc) {
        // 3. leaves from the Morton order, then the binary tree over them (their number stays on the GPU)
        HCK(cudaMemsetAsync(rangeStatus_, 0, grid(n) * 4ull, st));
        (dIdx ? rangeKernel<true> : rangeKernel<false>)<<<grid(n), kBlock, 0, st>>>(codesB_, clusters_, nodes, cnt, rangeLists_, rangeCodes_, rangeStatus_, counters_, n, dVerts, dIdx);
        if (stages) { HCK(cudaEventCreate(&evPack)); HCK(cudaEventRecord(evPack, st)); }
        binaryTreeKernel<kStoredBoxes><<<treeGrid, kTreeBlock, 0, st>>>(rangeCodes_, nodes, cnt, rangeLists_, parent_, counters_, slots_, info_, n, nullptr, nullptr);
    } else {
        // 3. binary tree
        (dIdx ? binaryTreeKernel<kIndexedTris> : binaryTreeKernel<kFlatTris>)<<<treeGrid, kTreeBlock, 0, st>>>(codesB_, nodes, cnt, clusters_, parent_, counters_, slots_, info_, n, dVerts, dIdx);
    }
    mark(3);
    // 4. collapse + encode
    collapseFor(dIdx != nullptr, fploc)<<<collapseBlocks_, kBlock, 0, st>>>(nodes, cnt, slots_, info_, dVerts, cls, counters_,
                                                                            static_cast<uint32_t*>(out_), capUnits_, n, opt_.overlapWeight, dIdx, shards_, clusters_);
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
    // build scratch, free by now: boxes and start list in the binary tree's memory, the repack list replaces info (only prepareKernel reads that)
    Node* box = static_cast<Node*>(nodes_);
    uint32_t* out = static_cast<uint32_t*>(out_);
    refitInitKernel<<<1, 1, 0, st>>>(counters_, !prepared_);
    if (!prepared_) prepareKernel<<<refitBlocks_, kBlock, 0, st>>>(out, capUnits_, info_, box, starts_, counters_);
    prepared_ = true;
    (dIdx ? refitKernel<true> : refitKernel<false>)<<<refitBlocks_, kBlock, 0, st>>>(out, box, starts_, counters_, dVerts, dIdx, info_);
    (dIdx ? repackKernel<true> : repackKernel<false>)<<<repackBlocks_, kBlock, 0, st>>>(out, capUnits_, box, counters_, dVerts, dIdx, info_);
    HCK(cudaGetLastError());
    (void)cudaStreamQuery(st);  // submit now, as in build()
}

uint32_t QplocBuilder::counter(int i) const {
    uint32_t c = 0;
    HCK(cudaMemcpy(&c, counters_ + i, 4, cudaMemcpyDeviceToHost));
    return c;
}
uint32_t QplocBuilder::completCount() const { return counter(cAlloc) - blockCount(); }
uint32_t QplocBuilder::blockCount() const {  // cBlocks: refits
    uint32_t c = counter(cBlocks);
    for (int s = 0; s < shards_; ++s) c += counter(shardAt(s) + sBlocks);
    return c;
}
uint32_t QplocBuilder::repackedCount() const { return counter(cRepack); }
bool QplocBuilder::overflowed() const { return counter(cOverflow) != 0; }
size_t QplocBuilder::usedBytes() const { return (size_t)counter(cAlloc) * 128; }

}  // namespace ttu
