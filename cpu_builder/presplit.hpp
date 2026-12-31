// Triangle pre-splitting pass (after Karras & Aila 2013, "Fast Parallel Construction of
// High-Quality BVHs", section 5). Large, badly fitting triangles are split into several references,
// each with a tight box around its piece, before any builder runs. Works with every builder.
#pragma once
#include <vector>

#include "../rt_format/geometry.hpp"

namespace ttu {

// Returns the references: the input plus at most budget * n extra pieces (a cap; it usually stops
// sooner). Only pieces that fill their box badly (fill = 2 * axis-plane shadows / box area < 0.3)
// and whose box is over 4x the median triangle box get split, largest waste first, until no piece
// qualifies or a split would shrink the boxes by under 10%. Each cut is at the coarsest power-of-two
// grid plane of the scene that crosses the box on its longest axis, so the pieces line up with
// Morton cells and top-down splits. Pieces keep their triangle's vertices and primId.
std::vector<Triangle> presplitTriangles(const std::vector<Triangle>& input, float budget = 0.3f);

}  // namespace ttu
