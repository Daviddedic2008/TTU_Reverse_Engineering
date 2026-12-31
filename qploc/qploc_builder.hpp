// QPLOC builder: the whole BVH build on the GPU, straight into the SM89 RT-core format.
//
// Core pipeline (qploc_builder.cu, build()), all on one stream, no host round trips:
//   1. setup     kernels/setup.cuh     scene bounds and centroids, then a 32-bit Morton code per triangle
//   2. sort      CUB radix sort (merge sort from 4,865 to 80,000 triangles) of (code, triangle ID); the sorted IDs are the cluster list
//   3. tree      kernels/binary_tree.cuh  H-PLOC (Benthin, Meister et al., HPG 2024) the binary BVH: an implicit
//                LBVH climb (Apetrei 2014) that runs PLOC (radius 8) on any Morton range over 16 clusters
//   4. collapse  kernels/collapse.cuh  binary tree -> 12-wide complets, greedily opening the largest
//                child (QPLOC: plus its overlap with the others), and the leaves' triangles packed into blocks, in one persistent kernel
//   Leaf size: kMaxLeaf in kernels/common.cuh (-DQPLOC_MAX_LEAF=n), default 10. A leaf is never
//   cut across two blocks if it fits one.
//
// Pass bvh() (tagged as usual) straight to the patched TTU kernel.
#pragma once
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace ttu {

// QPLOC is the main preset: use QplocOptions::qploc(). The defaults alone are plain H-PLOC, kept for comparison.
struct QplocOptions {
    float outputBytesPerTri = 0;  // output buffer size; 0 = worst case (256 B per triangle). Too small:
                                  // the build still runs but overflowed() is set and the BVH is unusable
    float overlapWeight = 0.0f;   // collapse: open the child with the largest area + w x (half-area of its box's
                                  //   overlap with the complet's other children); 0 = largest area (default)
    // QPLOC (quality PLOC): H-PLOC plus the overlap-aware collapse at weight 1 (flythroughs vs plain
    // H-PLOC: Bistro -0.6%, Power Plant -1.7%, dragon -0.4%; build +0.5 / +1.7 / +0.15 ms).
    static QplocOptions qploc() {
        QplocOptions o;
        o.overlapWeight = 1.0f;
        return o;
    }
    // FPLOC (fast PLOC): triangle blocks are packed from the Morton order first (kernels/fploc.cuh) and the tree is built
    // over blocks. Faster builds than QPLOC, mostly slower traces. Flat triangle lists only, up to 2^25 triangles; build()
    // waits once for the block count, and throws if the blocks average under 4 triangles (under 2 below 1M triangles).
    bool packFirst = false;
    static QplocOptions fploc() {
        QplocOptions o = qploc();
        o.packFirst = true;
        return o;
    }
    // APLOC: FPLOC whose tree merges up to 12 clusters at once (kernels/aploc.cuh): one joins a group if the group's box grows by
    // at most groupGrowth x its own half-area. 0 = pairs only.
    float groupGrowth = 0.0f;
    static QplocOptions aploc() {
        QplocOptions o = fploc();
        o.groupGrowth = 0.25f;
        return o;
    }
};

class QplocBuilder {
public:
    explicit QplocBuilder(uint32_t maxTris, const QplocOptions& options = {});  // allocates everything up front
    ~QplocBuilder();
    QplocBuilder(const QplocBuilder&) = delete;
    QplocBuilder& operator=(const QplocBuilder&) = delete;

    // dVerts: device array of 9 floats per triangle (3 vertices). Enqueues the full build on
    // `stream` and returns at once: no host synchronization, no host<->device transfers.
    // Primitive IDs are the triangle indices. Needs 2 <= n <= maxTris < 2^26.
    // dIdx (optional): indexed input, 3 vertex indices per triangle into dVerts (then 3 floats per
    // vertex); the same tree as the expanded triangle list.
    void build(const float* dVerts, uint32_t n, cudaStream_t stream = 0, const uint32_t* dIdx = nullptr);

    // Same triangles, moved vertices: updates the tree in place, without a rebuild (kernels/refit.cuh). Call after build(), with
    // the same triangle count and indices; dVerts may be another buffer. Does not wait. Boxes grow as neighbours drift apart, so
    // rebuild now and then. Triangle blocks that no longer fit are repacked into the spare room of the output buffer; if that
    // runs out (only possible with a small outputBytesPerTri), overflowed() is set and the tree must be rebuilt.
    void refit(const float* dVerts, cudaStream_t stream = 0, const uint32_t* dIdx = nullptr);
    uint32_t repackedCount() const;  // complets whose blocks the last refit had to repack (statistics: synchronizes)

    void* bvh() const { return out_; }  // root complet at offset 0
    size_t bvhBytes() const { return (size_t)capUnits_ * 128; }  // allocated

    // Statistics only (each synchronizes and copies a counter back).
    size_t usedBytes() const;   // complets + blocks
    uint32_t completCount() const;
    uint32_t blockCount() const;
    bool overflowed() const;    // the output did not fit (see outputBytesPerTri)

private:
    uint32_t counter(int i) const;

    QplocOptions opt_;
    uint32_t maxTris_, capUnits_ = 0;
    void* out_ = nullptr;
    uint32_t *codesA_ = nullptr, *codesB_ = nullptr, *ids_ = nullptr;  // sort: Morton codes, triangle IDs
    float* cen_ = nullptr;          // centroids (setup)
    uint64_t* slots_ = nullptr;     // collapse work slots
    uint32_t* info_ = nullptr;      // per complet: parent | slot in parent << 28
    void* nodes_ = nullptr;         // binary nodes: merges only if compact_, else 2n
    uint32_t* starts_ = nullptr;    // refit: complets without internal children
    bool compact_ = false;          // QPLOC and plain H-PLOC: arrays share memory (qploc_builder.cu)
    uint32_t *cnt_ = nullptr, *clusters_ = nullptr, *parent_ = nullptr;
    uint32_t* counters_ = nullptr;
    void* cubTemp_ = nullptr;
    size_t cubTempBytes_ = 0;
    int collapseBlocks_ = 0, refitBlocks_ = 0, repackBlocks_ = 0;
    int shards_ = 1;         // split counters: their number grows with the card (kernels/common.cuh)
    uint32_t built_ = 0;     // triangles in the current tree
    bool prepared_ = false;  // refit lists made for this tree
    // FPLOC: packed blocks waiting for their place in the tree, and their runs' boxes
    uint32_t* stage_ = nullptr;
    uint32_t capStage_ = 0;
    void *runs_ = nullptr, *scanTemp_ = nullptr;
    size_t scanBytes_ = 0;
    int blockCollapseBlocks_ = 0, aplocCollapseBlocks_ = 0;
};

}  // namespace ttu
