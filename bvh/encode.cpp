#include "encode.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ttu {

using namespace layout;

namespace {

constexpr uint32_t kVirtualRoot = 0xffffffff;  // stands for "a root complet around the single leaf nodes[0]"

// One complet to write, in breadth-first order.
struct CompletJob {
    uint32_t node;            // BvhNode index (or kVirtualRoot)
    int32_t parent;           // complet index of the parent, -1 for the root
    uint8_t slot;             // slot in the parent
    int32_t firstChild = -1;  // complet index of the first internal child
};

// Where a leaf's run of the stream starts and ends (block index, triangle in block).
struct LeafRun {
    uint32_t startBlock, startTri;
    uint32_t endBlock, endTri;
};

// Grid of one complet: smallest power-of-two step per axis so 256 steps cover the box.
struct Grid {
    float origin[3];
    uint8_t exponent[3];
    double step[3];
};

uint8_t chooseExponent(float lo, float hi) {
    const float extent = hi - lo;
    if (!(extent > 0.0f)) return 0;  // flat axis
    int p = 0;
    const float m = std::frexp(extent, &p);
    int e = (m == 0.5f ? p - 1 : p) + 127;
    if (e < 1) e = 1;
    while (e < 254 && lo + std::ldexp(1.0f, e - 127) < hi) ++e;  // the grid's top must really reach hi
    return (uint8_t)e;
}

Grid makeGrid(vec3 lo, vec3 hi) {
    Grid g;
    const float l[3] = {lo.x, lo.y, lo.z}, h[3] = {hi.x, hi.y, hi.z};
    for (int a = 0; a < 3; ++a) {
        g.origin[a] = l[a];
        g.exponent[a] = chooseExponent(l[a], h[a]);
        g.step[a] = g.exponent[a] ? std::ldexp(1.0, g.exponent[a] - 135) : 0.0;
    }
    return g;
}

// Child box on the parent's grid, rounded outward.
void quantize(const Grid& g, vec3 lo, vec3 hi, ChildRecord& r) {
    const float l[3] = {lo.x, lo.y, lo.z}, h[3] = {hi.x, hi.y, hi.z};
    uint8_t q[6];
    for (int a = 0; a < 3; ++a) {
        if (g.step[a] == 0.0) { q[2 * a] = 0; q[2 * a + 1] = 255; continue; }
        double ql = std::floor((double(l[a]) - g.origin[a]) / g.step[a]);
        double qh = std::ceil((double(h[a]) - g.origin[a]) / g.step[a]) - 1.0;
        ql = std::clamp(ql, 0.0, 255.0);
        qh = std::clamp(qh, ql, 255.0);
        q[2 * a] = (uint8_t)ql;
        q[2 * a + 1] = (uint8_t)qh;
    }
    r.xlo = q[0]; r.xhi = q[1];
    r.ylo = q[2]; r.yhi = q[3];
    r.zlo = q[4]; r.zhi = q[5];
}

void writeEmptyChild(ChildRecord& r) {
    memset(&r, 0, sizeof r);
    r.zlo = kEmptySlotZlo;
}

}  // namespace

EncodedBlas encodeBVH(const Bvh& bvh) {
    EncodedBlas out;
    if (bvh.nodes.empty()) return out;

    const uint32_t rootNode = bvh.nodes[0].isLeaf() ? kVirtualRoot : 0;
    auto childrenOf = [&](uint32_t node) {
        return node == kVirtualRoot ? std::vector<uint32_t>{0} : bvh.nodes[node].children;
    };
    auto boxOf = [&](uint32_t node) { return bvh.nodes[node == kVirtualRoot ? 0 : node]; };

    // 1. Complets in breadth-first order: a complet's internal children are appended together.
    std::vector<CompletJob> complets = {{rootNode, -1, kRootSlot}};
    for (size_t c = 0; c < complets.size(); ++c) {
        const std::vector<uint32_t> kids = childrenOf(complets[c].node);
        if (kids.size() > 12) throw std::runtime_error("node with more than 12 children");
        for (size_t s = 0; s < kids.size(); ++s) {
            if (bvh.nodes[kids[s]].isLeaf()) continue;
            if (complets[c].firstChild < 0) complets[c].firstChild = (int32_t)complets.size();
            complets.push_back({kids[s], (int32_t)c, (uint8_t)s});
        }
    }

    // 2. The triangle stream: complets in order, each one's leaf children in slot order.
    std::vector<Triangle> stream;
    std::vector<uint32_t> leafStart, leafCount;       // per leaf, in stream order
    std::vector<int32_t> firstLeafOfComplet(complets.size(), -1);
    for (size_t c = 0; c < complets.size(); ++c)
        for (uint32_t kid : childrenOf(complets[c].node)) {
            const BvhNode& n = bvh.nodes[kid];
            if (!n.isLeaf()) continue;
            if (firstLeafOfComplet[c] < 0) firstLeafOfComplet[c] = (int32_t)leafStart.size();
            leafStart.push_back((uint32_t)stream.size());
            leafCount.push_back(n.triCount);
            stream.insert(stream.end(), bvh.tris.begin() + n.triStart, bvh.tris.begin() + n.triStart + n.triCount);
        }

    // 3. Pack the stream into blocks: keep adding triangles to the current block until one doesn't fit.
    //    Every block uses the same primitive-ID width, sized for the largest ID in the BLAS.
    uint32_t maxPrimId = 0;
    for (const Triangle& t : bvh.tris) maxPrimId = std::max(maxPrimId, t.primId);
    if (maxPrimId >> 28) throw std::runtime_error("primitive IDs must be below 2^28");
    const uint32_t idClass = primIdClassFor(maxPrimId);

    std::vector<std::vector<Triangle>> blockTris;
    std::vector<uint32_t> triBlock(stream.size()), triPos(stream.size());
    std::vector<Triangle> current;
    TriangleBlock scratch;
    for (size_t i = 0; i < stream.size(); ++i) {
        current.push_back(stream[i]);
        if (!buildTriangleBlock(current, scratch, idClass)) {
            current.pop_back();
            blockTris.push_back(current);
            current = {stream[i]};
        }
        triBlock[i] = (uint32_t)blockTris.size();
        triPos[i] = (uint32_t)current.size() - 1;
    }
    if (!current.empty()) blockTris.push_back(current);

    // Each leaf's run: start at its first triangle, end just after its last one. Ending at the
    // end of a block is written as "triangle 0 of the next block", as the driver does.
    std::vector<LeafRun> runs(leafStart.size());
    for (size_t l = 0; l < runs.size(); ++l) {
        const uint32_t first = leafStart[l], last = leafStart[l] + leafCount[l] - 1;
        LeafRun& r = runs[l];
        r.startBlock = triBlock[first];
        r.startTri = triPos[first];
        r.endBlock = triBlock[last];
        r.endTri = triPos[last] + 1;
        if (r.endTri == blockTris[r.endBlock].size()) { ++r.endBlock; r.endTri = 0; }
        if (r.endBlock - r.startBlock > 7) throw std::runtime_error("leaf spans more than 8 blocks");
    }

    // 4. Write everything: complets first, then blocks.
    out.numComplets = (uint32_t)complets.size();
    out.numBlocks = (uint32_t)blockTris.size();
    out.leafSectionOffset = out.numComplets * 128;
    out.bytes.assign((size_t)(out.numComplets + out.numBlocks) * 128, 0);
    InternalNode* nodes = reinterpret_cast<InternalNode*>(out.bytes.data());
    TriangleBlock* blocks = reinterpret_cast<TriangleBlock*>(out.bytes.data() + out.leafSectionOffset);

    for (uint32_t b = 0; b < out.numBlocks; ++b)
        if (!buildTriangleBlock(blockTris[b], blocks[b], idClass)) throw std::runtime_error("block failed to encode");

    uint32_t nextLeaf = 0;  // leaves are numbered in stream order, which is complet order then slot order
    for (uint32_t c = 0; c < out.numComplets; ++c) {
        const CompletJob& job = complets[c];
        const BvhNode& box = boxOf(job.node);
        const Grid g = makeGrid(box.lo, box.hi);
        InternalNode& n = nodes[c];

        n.type = kCompletType;
        n.ex = g.exponent[0]; n.ey = g.exponent[1]; n.ez = g.exponent[2];
        n.cx = g.origin[0]; n.cy = g.origin[1]; n.cz = g.origin[2];
        n.slotInParent = job.slot;
        n.parentBackOffset = (uint32_t)(job.parent < 0 ? 0 : job.parent - (int32_t)c);
        n.childGroupOffset = (uint32_t)(job.firstChild < 0 ? kNoChildGroup : job.firstChild - (int32_t)c);
        if (firstLeafOfComplet[c] >= 0) {
            const LeafRun& r = runs[firstLeafOfComplet[c]];
            n.leafWindowOffset = (uint32_t)((int64_t)out.leafSectionOffset + r.startBlock * 128 - (int64_t)c * 128);
            n.firstTriangleInLeaf = r.startTri;
        }

        const std::vector<uint32_t> kids = childrenOf(job.node);
        for (int s = 0; s < 12; ++s) {
            ChildRecord& rec = n.childRecords[s];
            if (s >= (int)kids.size()) { writeEmptyChild(rec); continue; }
            const BvhNode& kid = bvh.nodes[kids[s]];
            quantize(g, kid.lo, kid.hi, rec);
            rec.meta = kChildUsed;
            if (kid.isLeaf()) {
                const LeafRun& r = runs[nextLeaf++];
                rec.endTriangleIdx = r.endTri;
                rec.triangleBlocksCovered = r.endBlock - r.startBlock;
            }  // internal child: end fields stay 0
        }
    }
    return out;
}

}  // namespace ttu
