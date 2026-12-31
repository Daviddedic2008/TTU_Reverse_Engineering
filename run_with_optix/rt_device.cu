// OptiX programs for rt_trace: one ray per launch index, closest hit -> (hit, t, primitive index).
#include <optix.h>

struct Ray { float ox, oy, oz, dx, dy, dz; };
struct Result { unsigned hit; float t; unsigned prim; unsigned pad; };
struct Params {
    OptixTraversableHandle handle;
    const Ray* rays;
    Result* results;
    unsigned n;
};

extern "C" __constant__ Params params;

extern "C" __global__ void __raygen__rg() {
    const unsigned i = optixGetLaunchIndex().x;
    if (i >= params.n) return;
    const Ray r = params.rays[i];
    unsigned hit = 0, t = 0, prim = 0;
    optixTrace(params.handle, make_float3(r.ox, r.oy, r.oz), make_float3(r.dx, r.dy, r.dz), 0.0f, 1e30f, 0.0f,
               OptixVisibilityMask(255), OPTIX_RAY_FLAG_NONE, 0, 1, 0, hit, t, prim);
    params.results[i] = {hit, __uint_as_float(t), prim, 0};
}

extern "C" __global__ void __miss__ms() { optixSetPayload_0(0u); }

extern "C" __global__ void __closesthit__ch() {
    optixSetPayload_0(1u);
    optixSetPayload_1(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_2(optixGetPrimitiveIndex());
}
