// H-PLOC builder: the whole BVH build on the GPU, straight into the SM89 RT-core format.
//
// Core pipeline (hploc_builder.cu, build()), all on one stream, no host round trips:
//   1. setup     kernels/setup.cuh     scene bounds and centroids, then a 30-bit Morton code per triangle
//   2. sort      CUB radix sort of (code, triangle ID); the sorted IDs are the cluster list
//   3. H-PLOC    kernels/hploc.cuh     (Benthin, Meister et al., HPG 2024) the binary BVH: an implicit
//                LBVH climb (Apetrei 2014) that runs PLOC (radius 8) on any Morton range over 16 clusters
//   4. collapse  kernels/collapse.cuh  binary tree -> 12-wide complets, greedily opening the largest
//                child, and the leaves' triangles packed into blocks, in one persistent kernel
//   Leaf size: kMaxLeaf in kernels/common.cuh (-DHPLOC_MAX_LEAF=n), default 8, the measured sweet
//   spot (10: diminishing returns; past 10 a small trace gain for much slower builds)
//
// Optional passes (passes/), each a compile-time switch of the kernels it touches, so the core
// kernels carry no code for a pass that is off:
//   extendedMorton  extended_morton.cuh  more Morton bits on the longer scene axes
//   sahLeaves       sah_leaves.cuh       small subtrees stay leaves only where the SAH prefers it
//   fillSlots       (collapse.cuh)       free complet slots open leaf subtrees, largest first
//   sizeBitsPos     size_bits.cuh        triangle size class in the sort key (Vinkler et al. 2017)
//   reinsertIter..  reinsert.cuh         move nodes that dominate their sibling to a cheaper place
//
// Pass bvh() (tagged as usual) straight to the patched TTU kernel.
#pragma once
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace ttu {

struct HplocOptions {
    float outputBytesPerTri = 0;  // output buffer size; 0 = worst case (256 B per triangle). Too small:
                                  // the build still runs but overflowed() is set and the BVH is unusable
    bool fillSlots = false;       // spend free complet slots opening leaf subtrees (HIPRT's collapse)
    bool sahLeaves = false;       // small subtrees stay leaves only if the SAH prefers it (PLOC's rule)
    bool extendedMorton = false;  // extended Morton codes (more bits on the longer axes)
    int sizeBitsPos = -1;         // >= 0: 3 size-class bits in the key after this many spatial bits (0-27)
    int reinsertIterations = 0;   // > 0: rounds of targeted reinsertion on the binary BVH
    float reinsertRatio = 8.0f;   // reinsertion candidates: area >= ratio x their sibling's area
    bool spatialSplits = false;   // SAH-guided spatial split partitioning before H-PLOC (passes/spatial_split.cuh)
    int splitStop = 4096;         //   partitions of at most this many references go to H-PLOC whole
    float splitBudget = 0.3f;     //   most duplicated references, as a fraction of the triangle count
    float splitAlpha = 1e-3f;     //   bin a spatial split only where the object split's children overlap > alpha x root area
    int splitDepth = 10;          //   most partition levels (path bits of the sort key)
};

// Optional input for split triangles: the leaves are pieces (references), several per triangle.
struct HplocRefs {
    const float* boxes = nullptr;     // device, 6 floats per piece: lo xyz, hi xyz (clipped to the piece)
    const uint32_t* prim = nullptr;   // device, the triangle (index into dVerts) of each piece
    const uint32_t* keys = nullptr;   // device, optional 30-bit sort keys; null = Morton codes of the box centres
    uint32_t triCount = 0;            // triangles in dVerts (sets the primitive-ID width)
};

class HplocBuilder {
public:
    explicit HplocBuilder(uint32_t maxTris, const HplocOptions& options = {});  // allocates everything up front
    ~HplocBuilder();
    HplocBuilder(const HplocBuilder&) = delete;
    HplocBuilder& operator=(const HplocBuilder&) = delete;

    // dVerts: device array of 9 floats per triangle (3 vertices). Enqueues the full build on
    // `stream` and returns at once: no host synchronization, no host<->device transfers.
    // Primitive IDs are the triangle indices. Needs 2 <= n <= maxTris < 2^26.
    void build(const float* dVerts, uint32_t n, cudaStream_t stream = 0, const HplocRefs* refs = nullptr);  // refs: n = pieces

    void* bvh() const { return out_; }  // root complet at offset 0
    size_t bvhBytes() const { return (size_t)capUnits_ * 128; }  // allocated

    // Statistics only (each synchronizes and copies a counter back).
    size_t usedBytes() const;   // complets + blocks
    uint32_t completCount() const;
    uint32_t blockCount() const;
    bool overflowed() const;    // the output did not fit (see outputBytesPerTri)
    uint32_t reinsertedCount() const;  // moves applied by the reinsertion pass
    uint32_t leafCount() const;
                                       // ^ leaves built: triangles, or pieces with spatial splits

private:
    uint32_t counter(int i) const;

    HplocOptions opt_;
    uint32_t maxTris_, cap_ = 0, capUnits_ = 0;  // cap_: leaf capacity (triangles + split budget)
    void* out_ = nullptr;
    uint32_t *codesA_ = nullptr, *codesB_ = nullptr, *ids_ = nullptr;  // sort: Morton codes, triangle IDs
    float* cen_ = nullptr;          // centroids (setup)
    uint64_t* slots_ = nullptr;     // collapse work slots
    uint32_t* info_ = nullptr;      // per complet: parent | slot in parent << 28
    void* nodes_ = nullptr;         // binary nodes, 2n
    uint32_t *cnt_ = nullptr, *clusters_ = nullptr, *parent_ = nullptr;
    uint32_t* counters_ = nullptr;
    void* cubTemp_ = nullptr;
    size_t cubTempBytes_ = 0;
    int collapseBlocks_ = 0;
    float* cost_ = nullptr;         // pass: SAH leaves, per-node cost, negative where a leaf wins
    uint32_t *par_ = nullptr, *cand_ = nullptr, candCap_ = 0;  // pass: reinsertion
    void* moves_ = nullptr;
    unsigned long long* lock_ = nullptr;
    uint32_t *dirty_ = nullptr, *need_ = nullptr, *arrive_ = nullptr, *dirtyList_ = nullptr;
    // pass: spatial splits
    uint32_t* refPrim_ = nullptr;   // leaf -> triangle
    void* splitScratch_ = nullptr;  // reference ping-pong buffers (aliases out_ when it is big enough)
    void *pnodes_ = nullptr, *pemits_ = nullptr, *ptiles_ = nullptr, *pemitTiles_ = nullptr, *pcounters_ = nullptr;
    uint32_t *objBins_ = nullptr, *spaBins_ = nullptr;
    uint32_t maxPNodes_ = 0, maxFlags_ = 0, maxTiles_ = 0;
};

}  // namespace ttu
