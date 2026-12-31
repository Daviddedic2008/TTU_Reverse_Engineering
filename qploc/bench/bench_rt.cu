// OptiX programs for bench --optix: one ray per launch index, read from the same 8-float ray buffer
// the TTU kernel uses (origin, tmin, direction, tmax); closest hit -> primitive index and t, written
// to the same hit / distance arrays (miss: 0xffffffff), so bench's timing and checks are unchanged.
//   nvcc --optix-ir -arch=compute_89 -std=c++17 -I<OptiX>/include bench/bench_rt.cu -o compiled/bench_rt.optixir
#include <optix.h>

struct Params {
    OptixTraversableHandle handle;
    const float* rays;
    unsigned* hit;
    float* dist;
    unsigned n;
};

extern "C" __constant__ Params params;

extern "C" __global__ void __raygen__rg() {
    const unsigned i = optixGetLaunchIndex().x;
    if (i >= params.n) return;
    const float4 a = reinterpret_cast<const float4*>(params.rays)[2 * i];
    const float4 b = reinterpret_cast<const float4*>(params.rays)[2 * i + 1];
    unsigned prim = 0xffffffffu, t = 0;
    optixTrace(params.handle, make_float3(a.x, a.y, a.z), make_float3(b.x, b.y, b.z), a.w, b.w, 0.0f,
               OptixVisibilityMask(255), OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0, prim, t);
    params.hit[i] = prim;
    params.dist[i] = __uint_as_float(t);
}

extern "C" __global__ void __miss__ms() { optixSetPayload_0(0xffffffffu); }

extern "C" __global__ void __closesthit__ch() {
    optixSetPayload_0(optixGetPrimitiveIndex());
    optixSetPayload_1(__float_as_uint(optixGetRayTmax()));
}
