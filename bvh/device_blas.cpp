#include "device_blas.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "encode.hpp"

namespace ttu {

static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

DeviceBlas uploadBlas(const std::vector<Triangle>& tris, const BuildOptions& options) {
    DeviceBlas out;
    if (tris.empty()) return out;

    const EncodedBlas enc = encodeBVH(buildPLOC(tris, options));

    // cudaMalloc returns 256-byte aligned memory, which satisfies the 128-byte node alignment.
    check(cudaMalloc(&out.ptr, enc.bytes.size()), "cudaMalloc");
    const cudaError_t copied = cudaMemcpy(out.ptr, enc.bytes.data(), enc.bytes.size(), cudaMemcpyHostToDevice);
    if (copied != cudaSuccess) {
        cudaFree(out.ptr);
        out.ptr = nullptr;
        check(copied, "cudaMemcpy");
    }

    out.size = enc.bytes.size();
    out.numComplets = enc.numComplets;
    out.numBlocks = enc.numBlocks;
    out.leafSectionOffset = enc.leafSectionOffset;
    return out;
}

void freeDeviceBlas(DeviceBlas& blas) {
    if (blas.ptr) cudaFree(blas.ptr);
    blas = {};
}

}  // namespace ttu
