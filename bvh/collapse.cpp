#include "collapse.hpp"

#include <algorithm>
#include <cfloat>

namespace ttu {

namespace {

// A reference to a binary-tree node: an internal node or a leaf (one sorted triangle).
struct Ref {
    bool leaf;
    uint32_t index;
};

struct Tree {
    const std::vector<BinaryNode>& binary;
    const std::vector<Aabb>& leafBoxes;
    uint32_t first(Ref r) const { return r.leaf ? r.index : binary[r.index].first; }
    uint32_t count(Ref r) const { return r.leaf ? 1 : binary[r.index].last - binary[r.index].first + 1; }
    const Aabb& box(Ref r) const { return r.leaf ? leafBoxes[r.index] : binary[r.index].box; }
    Ref child(Ref r, int c) const { return {binary[r.index].childIsLeaf[c], binary[r.index].child[c]}; }
};

uint32_t pushNode(std::vector<BvhNode>& out, const Aabb& box) {
    const uint32_t self = (uint32_t)out.size();
    out.push_back({});
    out[self].lo = box.lo;
    out[self].hi = box.hi;
    return self;
}

// ---------------------------------------------------------------------------------- optimal
// cost[n][i], i = 1..K: cheapest representation of internal node n's subtree using at most i roots.
//   cost[n][1] = min(leaf:     area(n) * triCost * count(n)        if count(n) <= maxLeafSize,
//                    internal: area(n) * nodeCost + dist[n][K])
//   cost[n][i] = min(cost[n][i-1], dist[n][i])                      for i >= 2
//   dist[n][j] = min over k of  cost(left, k) + cost(right, j - k)  (left and right as roots)
// A binary leaf (one triangle) costs area * triCost for any i.
struct Optimal : Tree {
    uint32_t K, maxLeafSize;
    float nodeCost, triCost;
    std::vector<BvhNode>& out;

    std::vector<float> cost, dist;     // [n * (K + 1) + i]
    std::vector<uint8_t> split;        // best k for dist[n][j]
    std::vector<uint8_t> useFewer;     // cost[n][i] (i >= 2) came from cost[n][i - 1]
    std::vector<uint8_t> isLeaf;       // cost[n][1] is the leaf option

    float c(Ref r, uint32_t i) const {
        return r.leaf ? leafBoxes[r.index].area() * triCost : cost[r.index * (K + 1) + i];
    }

    void solve() {
        const size_t n = binary.size();
        cost.assign(n * (K + 1), FLT_MAX);
        dist.assign(n * (K + 1), FLT_MAX);
        split.assign(n * (K + 1), 0);
        useFewer.assign(n * (K + 1), 0);
        isLeaf.assign(n, 0);
        // Post-order without recursion (node indices need not be topologically ordered).
        std::vector<uint32_t> order;
        order.reserve(n);
        std::vector<uint32_t> stack = {0};
        while (!stack.empty()) {
            const uint32_t v = stack.back();
            stack.pop_back();
            order.push_back(v);
            for (int k = 0; k < 2; ++k)
                if (!binary[v].childIsLeaf[k]) stack.push_back(binary[v].child[k]);
        }
        for (size_t o = order.size(); o-- > 0;) {
            const uint32_t v = order[o];
            const Ref l = child({false, v}, 0), r = child({false, v}, 1);
            const size_t base = (size_t)v * (K + 1);
            for (uint32_t j = 2; j <= K; ++j) {
                for (uint32_t k = 1; k < j; ++k) {
                    const float d = c(l, k) + c(r, j - k);
                    if (d < dist[base + j]) { dist[base + j] = d; split[base + j] = (uint8_t)k; }
                }
            }
            const float area = binary[v].box.area();
            const float internal = area * nodeCost + dist[base + K];
            const uint32_t cnt = count({false, v});
            const float leaf = cnt <= maxLeafSize ? area * triCost * cnt : FLT_MAX;
            isLeaf[v] = leaf <= internal;
            cost[base + 1] = std::min(leaf, internal);
            for (uint32_t i = 2; i <= K; ++i) {
                if (cost[base + i - 1] <= dist[base + i]) { cost[base + i] = cost[base + i - 1]; useFewer[base + i] = 1; }
                else cost[base + i] = dist[base + i];
            }
        }
    }

    // The roots that represent r with at most i slots (cost[r][i]'s choice).
    void roots(Ref r, uint32_t i, std::vector<Ref>& outRoots) const {
        if (r.leaf || i == 1) { outRoots.push_back(r); return; }
        const size_t base = (size_t)r.index * (K + 1);
        while (i > 1 && useFewer[base + i]) --i;
        if (i == 1) { outRoots.push_back(r); return; }
        distRoots(r, i, outRoots);
    }
    void distRoots(Ref r, uint32_t j, std::vector<Ref>& outRoots) const {
        const uint32_t k = split[(size_t)r.index * (K + 1) + j];
        roots(child(r, 0), k, outRoots);
        roots(child(r, 1), j - k, outRoots);
    }

    uint32_t emit(Ref r) {
        const uint32_t self = pushNode(out, box(r));
        if (r.leaf || isLeaf[r.index]) {
            out[self].triStart = first(r);
            out[self].triCount = count(r);
            return self;
        }
        std::vector<Ref> kids;
        distRoots(r, K, kids);
        std::sort(kids.begin(), kids.end(), [&](Ref a, Ref b) { return first(a) < first(b); });
        for (Ref k : kids) {
            const uint32_t ch = emit(k);  // may reallocate out
            out[self].children.push_back(ch);
        }
        return self;
    }
};

}  // namespace

void collapseToWide(const std::vector<BinaryNode>& binary, const std::vector<Aabb>& leafBoxes,
                    const BuildOptions& options, std::vector<BvhNode>& out) {
    out.clear();
    if (leafBoxes.empty()) return;
    const Ref root = binary.empty() ? Ref{true, 0} : Ref{false, 0};  // one triangle: the root is that leaf
    if (binary.empty()) {  // one triangle: a single leaf
        out.push_back({});
        out[0].lo = leafBoxes[0].lo;
        out[0].hi = leafBoxes[0].hi;
        out[0].triCount = 1;
        return;
    }
    Optimal o{{binary, leafBoxes}, options.maxChildren, options.maxLeafSize, options.nodeCost, options.triCost, out};
    o.solve();
    o.emit(root);
}

}  // namespace ttu
