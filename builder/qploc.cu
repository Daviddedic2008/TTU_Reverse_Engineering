// QPLOC builder, host side: buffers and the pipeline. See qploc.hpp.
#include "qploc.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include <cub/device/device_merge_sort.cuh>
#include <cub/device/device_radix_sort.cuh>

#include "collapse.cuh"
#include "binary_tree.cuh"
#include "fploc.cuh"
#include "setup.cuh"

#define HCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "QPLOC %s: %s\n", #x, cudaGetErrorString(e_)); exit(2); } } while (0)

namespace ttu {
using namespace qploc;

static unsigned grid(uint32_t n) { return (n + kBlock - 1) / kBlock; }
constexpr float kOverlapWeight = 1.0f;  // collapse: open the child with the largest area + weight x overlap with the other children

// CUB's radix sort does up to 4,864 keys in one small kernel; above that its passes have a fixed cost of about 0.1 ms, and a merge sort is
// faster up to about 80,000 keys (RTX 4050). Both are stable, so the order is the same.
constexpr uint32_t kMergeMin = 4865, kMergeMax = 80000;
struct Less { __host__ __device__ bool operator()(uint32_t a, uint32_t b) const { return a < b; } };

QplocBuilder::QplocBuilder(uint32_t maxTris, bool fploc) : fploc_(fploc), maxTris_(maxTris) {
    if (maxTris < 2 || maxTris >= (1u << 26)) throw std::runtime_error("QPLOC: 2 <= n < 2^26");
    const size_t n = maxTris;
    capUnits_ = (uint32_t)std::min<double>(2 * maxTris + 1, std::ceil(54.0 * maxTris / 128.0) + 64);  // 128-byte units: 54 bytes per triangle, as OptiX fast build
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
    //   the binary tree (merges only, written from step 3 on) holds the centroids, unsorted codes and IDs, and the sort's scratch before that.
    // FPLOC: the tree and its counts also hold the leaves (at most n), which have codes and cluster lists of their own.
    const size_t early = (n * 20 + 255) / 256 * 256, perTri = fploc_ ? 2 : 1;
    const size_t treeRoom = std::max((size_t)capUnits_ * 128, (3 * n * 4 + 127) / 128 * 128);
    HCK(cudaMalloc(&out_, treeRoom + std::max(perTri * n * sizeof(Node), early + cubTempBytes_)));
    nodes_ = static_cast<char*>(out_) + treeRoom;
    cen_ = static_cast<float*>(nodes_);
    codesA_ = reinterpret_cast<uint32_t*>(cen_ + 3 * n);
    ids_ = codesA_ + n;
    cubTemp_ = reinterpret_cast<char*>(cen_) + early;
    HCK(cudaMalloc((void**)&info_, (fploc_ ? std::max<size_t>(5 * n + grid(maxTris), capUnits_) : capUnits_) * 4));
    codesB_ = fploc_ ? info_ : static_cast<uint32_t*>(out_);
    parent_ = codesB_ + (fploc_ ? n : 2 * n);
    clusters_ = codesB_ + (fploc_ ? 4 * n : n);
    rangeLists_ = codesB_ + 2 * n;   // (these three: FPLOC only)
    rangeCodes_ = codesB_ + 3 * n;
    rangeStatus_ = codesB_ + 5 * n;
    if (fploc_) HCK(cudaMalloc((void**)&cnt_, 2 * n * 4));  // (QPLOC: the merges carry their counts, packCount)
    HCK(cudaMalloc((void**)&slots_, maxSlots(maxTris, fploc) * 8ull));
    // the collapse kernel is persistent: one wave of blocks
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, fploc_ ? collapseKernel<true> : collapseKernel<false>, kBlock, 0));
    collapseBlocks_ = sms * (perSm > 0 ? perSm : 1);
    shards_ = (collapseBlocks_ + kBlocksPerShard - 1) / kBlocksPerShard;
    HCK(cudaMalloc((void**)&counters_, shardAt(shards_) * 4));
}

QplocBuilder::~QplocBuilder() {
    for (void* p : {out_, (void*)info_, (void*)cnt_, (void*)slots_, (void*)counters_})  // (the other pointers are parts of these)
        if (p) cudaFree(p);
}

void QplocBuilder::build(const float* verts, uint32_t n, const uint32_t* idx) {
    if (n < 2 || n > maxTris_) throw std::runtime_error("QPLOC: bad triangle count");
    const bool fploc = fploc_ && n > 16;  // else the tree could be a single leaf
    Node* nodes = static_cast<Node*>(nodes_) - (fploc ? 0 : n);  // merges only, numbered from n; a leaf's box comes from its vertices. FPLOC: the leaves, then the merges
    uint32_t bits = 12;  // triangle-index width class of the blocks
    while (bits < 28 && ((n - 1) >> bits) != 0) bits += 4;
    const uint32_t cls = (28 - bits) / 4;
    size_t tb = cubTempBytes_;
    const bool merge = n >= kMergeMin && n <= kMergeMax;  // it sorts in place: the keys go straight to the output arrays
    // 1. setup
    initKernel<<<1, 32 + shards_>>>(counters_, n);
    boundsKernel<<<grid(n), kBlock>>>(verts, n, counters_, nullptr, cen_, idx);
    keyKernel<<<grid(n), kBlock>>>(cen_, n, counters_, merge ? codesB_ : codesA_, merge ? clusters_ : ids_, parent_, slots_, maxSlots(n, fploc));
    // 2. sort (stable: equal codes keep index order; leaves start as the sorted IDs)
    if (merge) cub::DeviceMergeSort::StableSortPairs(cubTemp_, tb, codesB_, clusters_, (int)n, Less());
    else cub::DeviceRadixSort::SortPairs(cubTemp_, tb, codesA_, codesB_, ids_, clusters_, (int)n, 0, kMortonBits);
    const unsigned treeGrid = (n + kTreeBlock - 1) / kTreeBlock;
    if (fploc) {
        // 3. leaves from the Morton order, then the binary tree over them (their number stays on the GPU)
        HCK(cudaMemsetAsync(rangeStatus_, 0, grid(n) * 4ull));
        rangeKernel<<<grid(n), kBlock>>>(codesB_, clusters_, nodes, cnt_, rangeLists_, rangeCodes_, rangeStatus_, counters_, n, verts, idx);
        binaryTreeKernel<true><<<treeGrid, kTreeBlock>>>(rangeCodes_, nodes, cnt_, rangeLists_, parent_, counters_, slots_, info_, n, nullptr, nullptr);
    } else {
        // 3. binary tree
        binaryTreeKernel<false><<<treeGrid, kTreeBlock>>>(codesB_, nodes, nullptr, clusters_, parent_, counters_, slots_, info_, n, verts, idx);
    }
    // 4. collapse + encode
    (fploc ? collapseKernel<true> : collapseKernel<false>)<<<collapseBlocks_, kBlock>>>(nodes, cnt_, slots_, info_, verts, cls, counters_,
                                                static_cast<uint32_t*>(out_), capUnits_, n, kOverlapWeight, idx, shards_, clusters_);
    HCK(cudaGetLastError());
    (void)cudaStreamQuery(0);  // submit now: Windows otherwise holds the batch back until the next synchronizing call. Does not block.
}

uint32_t QplocBuilder::counter(int i) const {
    uint32_t c = 0;
    HCK(cudaMemcpy(&c, counters_ + i, 4, cudaMemcpyDeviceToHost));
    return c;
}
uint32_t QplocBuilder::completCount() const { return counter(cAlloc) - blockCount(); }
uint32_t QplocBuilder::blockCount() const {
    uint32_t c = 0;
    for (int s = 0; s < shards_; ++s) c += counter(shardAt(s) + sBlocks);
    return c;
}
bool QplocBuilder::overflowed() const { return counter(cOverflow) != 0; }
size_t QplocBuilder::usedBytes() const { return (size_t)counter(cAlloc) * 128; }

}  // namespace ttu
