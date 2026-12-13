#pragma once
// Pass: reinsertion, the part run inside H-PLOC (kReinsert): as each node is created it records its
// children's parent links and lists a child as a candidate when it dominates its sibling
// (area >= ratio x the sibling's area: typically a giant triangle next to small geometry).
#include "../kernels/common.cuh"

namespace ttu::hploc {

struct ReinsertSetup {
    uint32_t* par;   // parent of every node (2n - 1)
    uint32_t* cand;  // candidate nodes, count in counters[cCand]
    uint32_t cap;    // capacity of cand
    float ratio;
};

__device__ __forceinline__ void recordNode(const ReinsertSetup& rs, uint32_t* counters, uint32_t id, uint32_t a,
                                           const float alo[3], const float ahi[3], uint32_t b, const float blo[3],
                                           const float bhi[3]) {
    rs.par[a] = id;
    rs.par[b] = id;
    const float aa = halfArea(alo, ahi), ab = halfArea(blo, bhi);
    for (int k = 0; k < 2; ++k) {
        if (k == 0 ? aa >= rs.ratio * ab : ab >= rs.ratio * aa) {
            const uint32_t pos = atomicAdd(&counters[cCand], 1);
            if (pos < rs.cap) rs.cand[pos] = k == 0 ? a : b;
        }
    }
}

}  // namespace ttu::hploc
