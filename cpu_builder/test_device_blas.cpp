// Uploads a BVH and reads it back to check the device copy matches the encoder's bytes.
//
//   nvcc -O2 -std=c++17 test_device_blas.cpp device_blas.cpp encode.cpp ../rt_format/blas.cpp ploc_build.cpp morton.cpp presplit.cpp collapse.cpp -o test_device_blas.exe
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <vector>

#include "device_blas.hpp"
#include "encode.hpp"

using namespace ttu;

int main() {
    std::vector<Triangle> tris;
    for (int j = 0; j < 64; ++j)
        for (int i = 0; i < 64; ++i) {
            const float x = (float)i, y = (float)j;
            tris.push_back({{{x, y, 0}, {x + 1, y, 0}, {x, y + 1, 0}}, (uint32_t)tris.size()});
            tris.push_back({{{x + 1, y, 0}, {x + 1, y + 1, 0}, {x, y + 1, 0}}, (uint32_t)tris.size()});
        }

    DeviceBlas blas = uploadBlas(tris);
    printf("uploaded %zu triangles: device ptr %p, %zu bytes, %u complets, %u blocks\n", tris.size(), blas.ptr,
           blas.size, blas.numComplets, blas.numBlocks);

    const EncodedBlas expected = encodeBVH(buildPLOC(tris));
    std::vector<uint8_t> back(blas.size);
    cudaMemcpy(back.data(), blas.ptr, blas.size, cudaMemcpyDeviceToHost);
    const bool same = back.size() == expected.bytes.size() && memcmp(back.data(), expected.bytes.data(), back.size()) == 0;
    printf("device copy %s the encoded bytes\n", same ? "matches" : "DOES NOT MATCH");

    freeDeviceBlas(blas);
    return same ? 0 : 1;
}
