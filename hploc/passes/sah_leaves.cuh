#pragma once
// Pass: SAH leaves (option sahLeaves), PLOC's adaptive-leaf rule (Meister & Bittner 2018) with a
// unit node cost. H-PLOC (kSahLeaves) costs every node it creates; the greedy collapse then also
// opens subtrees of <= kMaxLeaf triangles whose split is cheaper than a leaf.
#include "../kernels/common.cuh"

namespace ttu::hploc {

// Cost of a single-triangle leaf.
__device__ __forceinline__ float triangleCost(const float lo[3], const float hi[3]) { return kTriCost * halfArea(lo, hi); }

// Cost of new node id (half area A, count triangles, children costs cL, cR): the cheaper of a split
// and, within kMaxLeaf, a leaf. Stored negative where the leaf wins, so the collapse can read it.
__device__ __forceinline__ float nodeCost(float* cost, uint32_t id, float A, uint32_t count, float cL, float cR) {
    const float split = A + cL + cR, leaf = kTriCost * A * count;
    const bool asLeaf = count <= kMaxLeaf && leaf <= split;
    cost[id] = asLeaf ? -leaf : split;
    return asLeaf ? leaf : split;
}
__device__ __forceinline__ bool prefersSplit(const float* cost, uint32_t v) { return cost[v] >= 0.0f; }

}  // namespace ttu::hploc
