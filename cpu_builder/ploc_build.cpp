// PLOC-CPU: Parallel Locally-Ordered Clustering (Meister & Bittner, TVCG 2018), on the CPU.
// Clusters stay in Morton order; each pass every cluster finds its nearest neighbour (smallest
// merged box) within kRadius clusters on either side, and mutual pairs merge. The merge tree is
// then reordered depth-first (every node a contiguous triangle range) and collapsed to 12-wide
// with the SAH-optimal collapse (collapse.hpp). The GPU version is qploc/qploc_builder.cu (QPLOC).
#include <algorithm>
#include <cfloat>
#include <cmath>

#include "binary_tree.hpp"
#include "bvh.hpp"
#include "collapse.hpp"
#include "morton.hpp"
#include "presplit.hpp"

namespace ttu {

namespace {

struct MergeNode {
    Aabb box;
    int64_t child[2];  // >= 0: MergeNode index; < 0: triangle ~child
};

struct Item {
    Aabb box;
    int64_t ref;       // as MergeNode::child
};

float unionArea(const Aabb& a, const Aabb& b) {
    Aabb u = a;
    u.grow(b);
    return u.area();
}

// Reorders the triangles depth-first along an arbitrary merge tree, so every node covers a
// contiguous range, and collapses it to the wide tree.
Bvh finishMergeTree(const std::vector<Triangle>& input, const std::vector<Aabb>& boxes,
                    const std::vector<MergeNode>& nodes, const Item& root, const BuildOptions& options) {
    Bvh bvh;
    const uint32_t n = (uint32_t)input.size();
    // Depth-first order: triangles in leaf order, BinaryNodes in preorder (children after parent).
    std::vector<uint32_t> order;
    order.reserve(n);
    std::vector<BinaryNode> binary;
    if (root.ref >= 0) {
        binary.reserve(nodes.size());
        struct Task { int64_t ref; uint32_t parent; int slot; };
        std::vector<Task> stack = {{root.ref, UINT32_MAX, 0}};
        std::vector<uint32_t> post;  // internal nodes in the order they finish, to set `last`
        while (!stack.empty()) {
            const Task t = stack.back();
            stack.pop_back();
            if (t.ref < 0) {  // a triangle: next sorted position
                const uint32_t pos = (uint32_t)order.size();
                order.push_back((uint32_t)~t.ref);
                if (t.parent != UINT32_MAX) {
                    binary[t.parent].child[t.slot] = pos;
                    binary[t.parent].childIsLeaf[t.slot] = true;
                }
                continue;
            }
            const uint32_t id = (uint32_t)binary.size();
            binary.push_back({});
            binary[id].box = nodes[t.ref].box;
            binary[id].first = (uint32_t)order.size();
            if (t.parent != UINT32_MAX) {
                binary[t.parent].child[t.slot] = id;
                binary[t.parent].childIsLeaf[t.slot] = false;
            }
            stack.push_back({nodes[t.ref].child[1], id, 1});  // pushed first, visited second
            stack.push_back({nodes[t.ref].child[0], id, 0});
        }
        // `last` = largest sorted position below each node; children have larger indices.
        for (size_t i = binary.size(); i-- > 0;) {
            uint32_t last = binary[i].first;
            for (int c = 0; c < 2; ++c)
                last = std::max(last, binary[i].childIsLeaf[c] ? binary[i].child[c] : binary[binary[i].child[c]].last);
            binary[i].last = last;
        }
    } else {
        order.push_back((uint32_t)~root.ref);
    }

    bvh.tris.reserve(n);
    std::vector<Aabb> leafBoxes(n);
    for (uint32_t i = 0; i < n; ++i) { bvh.tris.push_back(input[order[i]]); leafBoxes[i] = boxes[order[i]]; }
    collapseToWide(binary, leafBoxes, options, bvh.nodes);
    return bvh;
}

}  // namespace

Bvh buildPLOC(const std::vector<Triangle>& original, const BuildOptions& options) {
    // Optional pre-split: large, badly fitting triangles become several references (presplit.hpp).
    const std::vector<Triangle> refs = options.splitBudget > 0.0f ? presplitTriangles(original, options.splitBudget)
                                                                  : std::vector<Triangle>();
    const std::vector<Triangle>& input = options.splitBudget > 0.0f ? refs : original;
    const uint32_t n = (uint32_t)input.size();
    if (n == 0) return {};
    constexpr int kRadius = 16;
    std::vector<Aabb> boxes(n);
    for (uint32_t i = 0; i < n; ++i) boxes[i] = bounds(input[i]);
    const std::vector<MortonKey> keys = sortedMortonKeys(input);
    std::vector<MergeNode> nodes;
    nodes.reserve(n);
    std::vector<Item> clusters(n);
    for (uint32_t i = 0; i < n; ++i) clusters[i] = {boxes[keys[i].index], ~(int64_t)keys[i].index};

    std::vector<int> nn;
    std::vector<float> nnArea;
    std::vector<float> bx[6];  // cluster boxes as flat arrays: lo x y z, hi x y z
    std::vector<Item> next;
    while (clusters.size() > 1) {
        const int m = (int)clusters.size();
        for (int k = 0; k < 6; ++k) bx[k].resize(m);
        for (int i = 0; i < m; ++i) {
            const Aabb& b = clusters[i].box;
            bx[0][i] = b.lo.x; bx[1][i] = b.lo.y; bx[2][i] = b.lo.z;
            bx[3][i] = b.hi.x; bx[4][i] = b.hi.y; bx[5][i] = b.hi.z;
        }
        nn.assign(m, -1);
        nnArea.assign(m, FLT_MAX);
        // Each pair (i, j), i < j <= i + radius, is costed once and offered to both ends.
        // Ties go to the lower index, the same rule from both sides.
        for (int i = 0; i < m; ++i) {
            const int jEnd = std::min(m - 1, i + kRadius);
            for (int j = i + 1; j <= jEnd; ++j) {
                const float dx = std::max(bx[3][i], bx[3][j]) - std::min(bx[0][i], bx[0][j]);
                const float dy = std::max(bx[4][i], bx[4][j]) - std::min(bx[1][i], bx[1][j]);
                const float dz = std::max(bx[5][i], bx[5][j]) - std::min(bx[2][i], bx[2][j]);
                const float a = dx * dy + dy * dz + dz * dx;  // half the surface area: same order
                if (a < nnArea[i]) { nnArea[i] = a; nn[i] = j; }
                if (a < nnArea[j] || (a == nnArea[j] && i < nn[j])) { nnArea[j] = a; nn[j] = i; }
            }
        }
        next.clear();
        for (int i = 0; i < m; ++i) {
            const int j = nn[i];
            if (nn[j] == i) {          // mutual pair
                if (i < j) {
                    MergeNode node;
                    node.box = clusters[i].box;
                    node.box.grow(clusters[j].box);
                    node.child[0] = clusters[i].ref;
                    node.child[1] = clusters[j].ref;
                    nodes.push_back(node);
                    next.push_back({node.box, (int64_t)nodes.size() - 1});
                }                      // i > j: already merged into j's slot
            } else {
                next.push_back(clusters[i]);
            }
        }
        if ((int)next.size() == m) {  // ties left no mutual pair: merge the first two (never seen, but keeps the loop finite)
            MergeNode node;
            node.box = next[0].box;
            node.box.grow(next[1].box);
            node.child[0] = next[0].ref;
            node.child[1] = next[1].ref;
            nodes.push_back(node);
            next[1] = {node.box, (int64_t)nodes.size() - 1};
            next.erase(next.begin());
        }
        clusters.swap(next);
    }
    return finishMergeTree(input, boxes, nodes, clusters[0], options);
}

}  // namespace ttu
