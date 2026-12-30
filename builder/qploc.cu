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
#include "hploc.cuh"
#include "setup.cuh"

#define HCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "QPLOC %s: %s\n", #x, cudaGetErrorString(e_)); exit(2); } } while (0)

namespace ttu {
using namespace hploc;

static unsigned grid(uint32_t n) { return (n + kBlock - 1) / kBlock; }
constexpr float kOverlapWeight = 1.0f;  // collapse: open the child with the largest area + weight x overlap with the other children

// CUB's radix sort does up to 4,864 keys in one small kernel; above that its passes have a fixed cost of about 0.1 ms, and a merge sort is
// faster up to about 80,000 keys (RTX 4050). Both are stable, so the order is the same.
constexpr uint32_t kMergeMin = 4865, kMergeMax = 80000;
struct Less { __host__ __device__ bool operator()(uint32_t a, uint32_t b) const { return a < b; } };

HplocBuilder::HplocBuilder(uint32_t maxTris) : maxTris_(maxTris) {
    if (maxTris < 2 || maxTris >= (1u << 26)) throw std::runtime_error("QPLOC: 2 <= n < 2^26");
    const size_t n = maxTris;
    capUnits_ = (uint32_t)std::min<double>(2 * maxTris + 1, std::ceil(96.0 * maxTris / 128.0) + 64);  // 128-byte units: 96 bytes per triangle
    int dev = 0, sms = 0, perSm = 0;
    HCK(cudaGetDevice(&dev));
    HCK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    HCK(cudaMalloc(&out_, (size_t)capUnits_ * 128));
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
    cub::DeviceRadixSort::SortPairs(nullptr, cubTempBytes_, codesA_, codesB_, ids_, clusters_, (int)n, 0, kMortonBits);
    if (maxTris >= kMergeMin) {
        size_t mb = 0;
        cub::DeviceMergeSort::StableSortPairs(nullptr, mb, codesB_, clusters_, (int)std::min(maxTris, kMergeMax), Less());
        cubTempBytes_ = std::max(cubTempBytes_, mb);
    }
    HCK(cudaMalloc(&cubTemp_, cubTempBytes_));
    // the collapse kernel is persistent: one wave of blocks
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, collapseKernel, kBlock, 0));
    collapseBlocks_ = sms * (perSm > 0 ? perSm : 1);
    shards_ = (collapseBlocks_ + kBlocksPerShard - 1) / kBlocksPerShard;
    HCK(cudaMalloc((void**)&counters_, shardAt(shards_) * 4));
}

HplocBuilder::~HplocBuilder() {
    for (void* p : {out_, (void*)codesA_, (void*)codesB_, (void*)ids_, (void*)cen_, (void*)slots_, (void*)info_, nodes_,
                    (void*)cnt_, (void*)clusters_, (void*)parent_, (void*)counters_, cubTemp_})
        if (p) cudaFree(p);
}

void HplocBuilder::build(const float* verts, uint32_t n, const uint32_t* idx) {
    if (n < 2 || n > maxTris_) throw std::runtime_error("QPLOC: bad triangle count");
    Node* nodes = static_cast<Node*>(nodes_);
    uint32_t bits = 12;  // triangle-index width class of the blocks
    while (bits < 28 && ((n - 1) >> bits) != 0) bits += 4;
    const uint32_t cls = (28 - bits) / 4;
    size_t tb = cubTempBytes_;
    const bool merge = n >= kMergeMin && n <= kMergeMax;  // it sorts in place: the keys go straight to the output arrays
    // 1. setup
    initKernel<<<1, 32 + shards_>>>(counters_, n);
    boundsKernel<<<grid(n), kBlock>>>(verts, n, counters_, nodes, cen_, idx);
    keyKernel<<<grid(n), kBlock>>>(cen_, n, counters_, merge ? codesB_ : codesA_, merge ? clusters_ : ids_, parent_, slots_);
    // 2. sort (stable: equal codes keep index order; leaves start as the sorted IDs)
    if (merge) cub::DeviceMergeSort::StableSortPairs(cubTemp_, tb, codesB_, clusters_, (int)n, Less());
    else cub::DeviceRadixSort::SortPairs(cubTemp_, tb, codesA_, codesB_, ids_, clusters_, (int)n, 0, kMortonBits);
    // 3. H-PLOC
    hplocKernel<<<(n + kHplocBlock - 1) / kHplocBlock, kHplocBlock>>>(codesB_, nodes, cnt_, clusters_, parent_, counters_, slots_, info_, n);
    // 4. collapse + encode
    collapseKernel<<<collapseBlocks_, kBlock>>>(nodes, cnt_, slots_, info_, verts, cls, counters_, static_cast<uint32_t*>(out_), capUnits_, n,
                                                kOverlapWeight, idx, shards_);
    HCK(cudaGetLastError());
    (void)cudaStreamQuery(0);  // submit now: Windows otherwise holds the batch back until the next synchronizing call. Does not block.
}

uint32_t HplocBuilder::counter(int i) const {
    uint32_t c = 0;
    HCK(cudaMemcpy(&c, counters_ + i, 4, cudaMemcpyDeviceToHost));
    return c;
}
uint32_t HplocBuilder::completCount() const { return counter(cAlloc) - blockCount(); }
uint32_t HplocBuilder::blockCount() const {
    uint32_t c = 0;
    for (int s = 0; s < shards_; ++s) c += counter(shardAt(s) + sBlocks);
    return c;
}
bool HplocBuilder::overflowed() const { return counter(cOverflow) != 0; }
size_t HplocBuilder::usedBytes() const { return (size_t)counter(cAlloc) * 128; }

}  // namespace ttu
