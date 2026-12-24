#pragma once
// OptiX GAS builds take their vertices with a 16-byte stride: optix_types.h recommends "an 16-byte
// stride (and buffer alignment) ... for vertices of format OPTIX_VERTEX_FORMAT_FLOAT3 for GAS build
// performance". pad16 copies a packed float3 soup (3 floats a vertex) into float4s (w = 0); set
// triangleArray.vertexStrideInBytes = 16 on the build input. cudaMalloc'd buffers are 256-byte aligned.
#include <cuda_runtime.h>

__global__ void pad16Kernel(const float* __restrict__ v, float4* __restrict__ o, size_t nv) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < nv) o[i] = make_float4(v[3 * i], v[3 * i + 1], v[3 * i + 2], 0.0f);
}
// nv vertices from v (device) into o (device, nv * 16 bytes)
inline void pad16(const float* v, float4* o, size_t nv, cudaStream_t st = 0) {
    pad16Kernel<<<(unsigned)((nv + 255) / 256), 256, 0, st>>>(v, o, nv);
}
