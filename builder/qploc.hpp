// QPLOC: the whole BVH build on the GPU, straight into the SM89 RT-core format.
//
// Four steps (qploc.cu, build()), all on the GPU, no host round trips:
//   1. setup     setup.cuh     scene bounds and centroids, then a 32-bit Morton code per triangle
//   2. sort      CUB radix sort (merge sort from 4,865 to 80,000 triangles) of (code, triangle ID); the sorted IDs are the cluster list
//   3. tree      binary_tree.cuh  H-PLOC (Benthin, Meister et al., HPG 2024) the binary BVH: an implicit LBVH climb (Apetrei 2014)
//                              that runs PLOC (radius 8) on any Morton range over 16 clusters
//   4. collapse  collapse.cuh  binary tree -> 12-wide nodes, opening the child with the largest area + overlap with the
//                              others, and the leaves' triangles packed into blocks, in one persistent kernel
// FPLOC (fast PLOC), the second builder: fploc.cuh cuts the leaves from the Morton order first, each as big as one triangle block allows, and
// step 3 builds the tree over them. Faster builds, slower rays.
#pragma once
#include <cstddef>
#include <cstdint>

namespace ttu {

class QplocBuilder {
public:
    explicit QplocBuilder(uint32_t maxTris, bool fploc = false);  // allocates everything up front
    ~QplocBuilder();
    QplocBuilder(const QplocBuilder&) = delete;
    QplocBuilder& operator=(const QplocBuilder&) = delete;

    // verts: 3 floats per vertex, idx: 3 vertex indices per triangle, both on the GPU. Enqueues the full build and returns at
    // once. Primitive IDs are the triangle indices. Needs 2 <= n <= maxTris < 2^26.
    void build(const float* verts, uint32_t n, const uint32_t* idx);

    void* bvh() const { return out_; }  // the root is at offset 0

    // Statistics (each waits for the GPU and copies counters back).
    size_t usedBytes() const;   // complets + blocks
    uint32_t completCount() const;
    uint32_t blockCount() const;
    bool overflowed() const;    // the output did not fit in 54 bytes per triangle: the BVH is unusable

private:
    uint32_t counter(int i) const;

    bool fploc_;
    uint32_t maxTris_, capUnits_ = 0;
    void* out_ = nullptr;
    uint32_t *codesA_ = nullptr, *codesB_ = nullptr, *ids_ = nullptr;  // sort: Morton codes, triangle IDs
    float* cen_ = nullptr;          // centroids (setup)
    uint64_t* slots_ = nullptr;     // collapse work slots
    uint32_t* info_ = nullptr;      // per complet: parent | slot in parent << 28
    void* nodes_ = nullptr;         // binary nodes, merges only (a leaf is its triangle; FPLOC: leaves, then merges); before step 3: centroids, unsorted codes and IDs, sort scratch
    uint32_t *cnt_ = nullptr, *clusters_ = nullptr, *parent_ = nullptr;
    uint32_t* counters_ = nullptr;
    void* cubTemp_ = nullptr;
    size_t cubTempBytes_ = 0;
    int collapseBlocks_ = 0;
    uint32_t *rangeLists_ = nullptr, *rangeCodes_ = nullptr, *rangeStatus_ = nullptr;  // FPLOC: the leaves' cluster lists and Morton codes, and their numbering
    int shards_ = 1;         // split counters: their number grows with the card (common.cuh)
};

}  // namespace ttu
