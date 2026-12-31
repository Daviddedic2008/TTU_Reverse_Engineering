// Builds a BVH from triangles, encodes it, and uploads it to GPU memory.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "bvh.hpp"
#include "../rt_format/geometry.hpp"

namespace ttu {

struct DeviceBlas {
    void* ptr = nullptr;          // device pointer from cudaMalloc; the root complet is at offset 0
    size_t size = 0;              // bytes
    uint32_t numComplets = 0;
    uint32_t numBlocks = 0;
    uint32_t leafSectionOffset = 0;  // offset of the first leaf block (= numComplets * 128)
};

// buildPLOC -> encodeBVH -> cudaMalloc -> cudaMemcpy. Returns the device allocation (ptr is null
// for an empty input). Throws std::runtime_error on a CUDA error. Free it with freeDeviceBlas.
// The encoded structure uses only relative offsets, so it works at whatever address it lands.
DeviceBlas uploadBlas(const std::vector<Triangle>& tris, const BuildOptions& options = {});

void freeDeviceBlas(DeviceBlas& blas);

}  // namespace ttu
