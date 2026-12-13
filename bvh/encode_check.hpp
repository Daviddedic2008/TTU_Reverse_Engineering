// Checking tool for the encoder: a CPU walk of the ENCODED bytes, following the same rules the
// RT unit does (quantized child boxes, child groups, leaf windows, end markers, leaf blocks).
// Not used by the encoder itself.
#pragma once
#include <vector>

#include "bvh_check.hpp"
#include "encode.hpp"

namespace ttu {

// Decodes one leaf block back into its triangles.
std::vector<Triangle> decodeTriangleBlock(const layout::TriangleBlock& block);

// Closest hit along orig + t*dir, t > 0, found by walking the encoded structure.
Hit traceEncoded(const EncodedBlas& blas, vec3 orig, vec3 dir);

}  // namespace ttu
