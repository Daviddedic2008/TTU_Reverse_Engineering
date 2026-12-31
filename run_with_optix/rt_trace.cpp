// rt_trace: runs OUR BVH (cpu_builder/ builder + encoder) on the RT core.
//
// OptiX's own traversal code does the TTU calls: we build a normal OptiX GAS for the same
// triangles only to borrow its 0x280-byte header, then put our encoded complets and leaf blocks
// behind that header in a new buffer, point a traversable handle at it and call optixTrace.
// Hits are compared with a CPU brute-force trace and with the driver's own GAS.
//
//   rt_trace [scene]        scene = grid<N> | random<N>   (default grid32)
#define NOMINMAX
#include <cuda.h>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "../cpu_builder/bvh_check.hpp"
#include "../cpu_builder/encode.hpp"
#include "../cpu_builder/encode_check.hpp"

using namespace ttu;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s: %s\n", #x, cudaGetErrorString(e_)); exit(2); } } while (0)
#define OX(x) do { OptixResult r_ = (x); if (r_ != OPTIX_SUCCESS) { \
    fprintf(stderr, "OptiX %s: %s\n", #x, optixGetErrorName(r_)); exit(2); } } while (0)

struct Ray { float ox, oy, oz, dx, dy, dz; };
struct Result { unsigned hit; float t; unsigned prim; unsigned pad; };
struct Params { OptixTraversableHandle handle; const Ray* rays; Result* results; unsigned n; };

// ---- scenes (primId = index, which is what optixGetPrimitiveIndex reports) ----------------------
static std::vector<Triangle> makeScene(const std::string& name) {
    std::vector<Triangle> t;
    if (name.rfind("grid", 0) == 0) {
        const int n = atoi(name.c_str() + 4);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                const float x = (float)i, y = (float)j;
                t.push_back({{{x, y, 0}, {x + 1, y, 0}, {x, y + 1, 0}}, (uint32_t)t.size()});
                t.push_back({{{x + 1, y, 0}, {x + 1, y + 1, 0}, {x, y + 1, 0}}, (uint32_t)t.size()});
            }
    } else if (name.rfind("random", 0) == 0) {
        const int n = atoi(name.c_str() + 6);
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> pos(-10, 10), off(-0.4f, 0.4f);
        for (int i = 0; i < n; ++i) {
            const vec3 c = {pos(rng), pos(rng), pos(rng)};
            t.push_back({{c + vec3{off(rng), off(rng), off(rng)}, c + vec3{off(rng), off(rng), off(rng)},
                          c + vec3{off(rng), off(rng), off(rng)}}, (uint32_t)i});
        }
    }
    if (t.empty()) { fprintf(stderr, "unknown scene %s (use gridN or randomN)\n", name.c_str()); exit(1); }
    return t;
}

// ---- OptiX setup ---------------------------------------------------------------------------------
template <typename T> struct Rec { __align__(OPTIX_SBT_RECORD_ALIGNMENT) char h[OPTIX_SBT_RECORD_HEADER_SIZE]; T d; };
struct Empty {};

struct Pipeline { OptixPipeline pipe; OptixShaderBindingTable sbt{}; };

static Pipeline makePipeline(OptixDeviceContext ctx, const std::string& irPath) {
    std::ifstream f(irPath, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot open %s\n", irPath.c_str()); exit(2); }
    std::stringstream ss; ss << f.rdbuf(); const std::string ir = ss.str();

    OptixModuleCompileOptions mo{};
    OptixPipelineCompileOptions po{};
    po.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    po.numPayloadValues = 3;
    po.numAttributeValues = 2;
    po.pipelineLaunchParamsVariableName = "params";
    po.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
    char log[4096]; size_t ls = sizeof log;
    OptixModule m;
    OX(optixModuleCreate(ctx, &mo, &po, ir.data(), ir.size(), log, &ls, &m));
    OptixProgramGroupOptions go{};
    OptixProgramGroupDesc d[3] = {};
    d[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;   d[0].raygen.module = m; d[0].raygen.entryFunctionName = "__raygen__rg";
    d[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;     d[1].miss.module = m;   d[1].miss.entryFunctionName = "__miss__ms";
    d[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP; d[2].hitgroup.moduleCH = m; d[2].hitgroup.entryFunctionNameCH = "__closesthit__ch";
    OptixProgramGroup g[3];
    ls = sizeof log; OX(optixProgramGroupCreate(ctx, d, 3, &go, log, &ls, g));
    OptixPipelineLinkOptions lo{}; lo.maxTraceDepth = 1;
    Pipeline p;
    ls = sizeof log; OX(optixPipelineCreate(ctx, &po, &lo, g, 3, log, &ls, &p.pipe));

    Rec<Empty> rg, ms, hg;
    OX(optixSbtRecordPackHeader(g[0], &rg)); OX(optixSbtRecordPackHeader(g[1], &ms)); OX(optixSbtRecordPackHeader(g[2], &hg));
    CUdeviceptr drg, dms, dhg;
    CK(cudaMalloc((void**)&drg, sizeof rg)); CK(cudaMemcpy((void*)drg, &rg, sizeof rg, cudaMemcpyHostToDevice));
    CK(cudaMalloc((void**)&dms, sizeof ms)); CK(cudaMemcpy((void*)dms, &ms, sizeof ms, cudaMemcpyHostToDevice));
    CK(cudaMalloc((void**)&dhg, sizeof hg)); CK(cudaMemcpy((void*)dhg, &hg, sizeof hg, cudaMemcpyHostToDevice));
    p.sbt.raygenRecord = drg;
    p.sbt.missRecordBase = dms; p.sbt.missRecordStrideInBytes = sizeof ms; p.sbt.missRecordCount = 1;
    p.sbt.hitgroupRecordBase = dhg; p.sbt.hitgroupRecordStrideInBytes = sizeof hg; p.sbt.hitgroupRecordCount = 1;
    return p;
}

// Driver GAS for the triangles: returns the buffer, its size and its handle.
static CUdeviceptr buildDriverGas(OptixDeviceContext ctx, const std::vector<Triangle>& tris, size_t& size, OptixTraversableHandle& h) {
    std::vector<float> v;
    for (const Triangle& t : tris) for (const vec3& p : t.v) { v.push_back(p.x); v.push_back(p.y); v.push_back(p.z); }
    CUdeviceptr dv;
    CK(cudaMalloc((void**)&dv, v.size() * 4));
    CK(cudaMemcpy((void*)dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    unsigned flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
    OptixBuildInput bi{};
    bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    bi.triangleArray.numVertices = (unsigned)(v.size() / 3);
    bi.triangleArray.vertexBuffers = &dv;
    bi.triangleArray.flags = &flags;
    bi.triangleArray.numSbtRecords = 1;
    OptixAccelBuildOptions ao{}; ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes bs{};
    OX(optixAccelComputeMemoryUsage(ctx, &ao, &bi, 1, &bs));
    CUdeviceptr tmp, gas;
    CK(cudaMalloc((void**)&tmp, bs.tempSizeInBytes));
    CK(cudaMalloc((void**)&gas, bs.outputSizeInBytes));
    OX(optixAccelBuild(ctx, 0, &ao, &bi, 1, tmp, bs.tempSizeInBytes, gas, bs.outputSizeInBytes, &h, nullptr, 0));
    CK(cudaDeviceSynchronize());
    cudaFree((void*)tmp);
    size = bs.outputSizeInBytes;
    return gas;
}

static std::vector<Result> trace(const Pipeline& p, OptixTraversableHandle h, const std::vector<Ray>& rays) {
    Ray* dr; Result* dres;
    CK(cudaMalloc((void**)&dr, rays.size() * sizeof(Ray)));
    CK(cudaMemcpy(dr, rays.data(), rays.size() * sizeof(Ray), cudaMemcpyHostToDevice));
    CK(cudaMalloc((void**)&dres, rays.size() * sizeof(Result)));
    CK(cudaMemset(dres, 0xff, rays.size() * sizeof(Result)));
    Params prm{h, dr, dres, (unsigned)rays.size()};
    CUdeviceptr dp;
    CK(cudaMalloc((void**)&dp, sizeof prm));
    CK(cudaMemcpy((void*)dp, &prm, sizeof prm, cudaMemcpyHostToDevice));
    OX(optixLaunch(p.pipe, 0, dp, sizeof prm, &p.sbt, (unsigned)rays.size(), 1, 1));
    CK(cudaDeviceSynchronize());
    std::vector<Result> out(rays.size());
    CK(cudaMemcpy(out.data(), dres, out.size() * sizeof(Result), cudaMemcpyDeviceToHost));
    cudaFree(dr); cudaFree(dres); cudaFree((void*)dp);
    return out;
}

int main(int argc, char** argv) {
    const std::string sceneName = argc > 1 ? argv[1] : "grid32";
    const std::vector<Triangle> tris = makeScene(sceneName);

    CK(cudaFree(0));
    OX(optixInit());
    OptixDeviceContext ctx;
    OptixDeviceContextOptions co{};
    OX(optixDeviceContextCreate(0, &co, &ctx));
    std::string exe = argv[0], dir = exe.substr(0, exe.find_last_of("/\\") + 1);
    const Pipeline pipe = makePipeline(ctx, dir + "rt_device.optixir");

    // 1. The driver's GAS: our reference, and the source of the header.
    size_t gasSize = 0;
    OptixTraversableHandle driverHandle;
    const CUdeviceptr gas = buildDriverGas(ctx, tris, gasSize, driverHandle);
    std::vector<uint8_t> header(0x280);
    CK(cudaMemcpy(header.data(), (void*)gas, header.size(), cudaMemcpyDeviceToHost));
    uint32_t rootOffset;
    memcpy(&rootOffset, &header[0x20], 4);
    if (rootOffset != 0x280 || driverHandle - gas != 0xc) {
        fprintf(stderr, "driver GAS layout not as expected (root 0x%x, handle - gas 0x%llx)\n", rootOffset,
                (unsigned long long)(driverHandle - gas));
        return 2;
    }

    // 2. Our BVH: build + encode, then header + our bytes in one buffer.
    BuildOptions opt;  // MAXCHILD / MAXLEAF environment variables override the defaults (experiments)
    if (const char* e = getenv("MAXCHILD")) opt.maxChildren = (uint32_t)atoi(e);
    if (const char* e = getenv("MAXLEAF")) opt.maxLeafSize = (uint32_t)atoi(e);
    const Bvh bvh = buildPLOC(tris, opt);
    const EncodedBlas enc = encodeBVH(bvh);
    std::vector<uint8_t> ours(header);
    ours.insert(ours.end(), enc.bytes.begin(), enc.bytes.end());
    CUdeviceptr buf;
    CK(cudaMalloc((void**)&buf, ours.size()));
    const uint32_t total = (uint32_t)ours.size(), leafSection = 0x280 + enc.leafSectionOffset;
    const uint64_t self = buf;
    memcpy(&ours[0x08], &total, 4);              // total size
    memcpy(&ours[0x10], &leafSection, 4);        // leaf section offset
    memcpy(&ours[0x58], &enc.numComplets, 4);    // complet count
    memcpy(&ours[0xd0], &self, 8);               // own device address
    CK(cudaMemcpy((void*)buf, ours.data(), ours.size(), cudaMemcpyHostToDevice));
    const OptixTraversableHandle ourHandle = buf + 0xc;  // same handle form as the driver's GAS

    printf("scene %s: %zu triangles\n", sceneName.c_str(), tris.size());
    printf("driver GAS: %zu bytes   ours: %zu bytes (%u complets, %u blocks)\n", gasSize, ours.size(), enc.numComplets, enc.numBlocks);

    // 3. Rays: from around the scene towards random points in it.
    Aabb box;
    for (const Triangle& t : tris) box.grow(bounds(t));
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(0, 1);
    std::vector<Ray> rays(65536);
    for (Ray& r : rays) {
        const vec3 target = {box.lo.x + u(rng) * (box.hi.x - box.lo.x), box.lo.y + u(rng) * (box.hi.y - box.lo.y),
                             box.lo.z + u(rng) * (box.hi.z - box.lo.z)};
        const vec3 o = target + vec3{u(rng) - 0.5f, u(rng) - 0.5f, u(rng) - 0.5f} * 60.0f;
        const vec3 d = target - o;
        r = {o.x, o.y, o.z, d.x, d.y, d.z};
    }

    // PERTRI=1: one ray per triangle, aimed at its centroid along its normal, and a breakdown of
    // the leaf-block parameters of the triangles the RT core misses (diagnostic).
    if (getenv("PERTRI")) {
        rays.clear();
        for (const Triangle& t : tris) {
            const vec3 c = centroid(t), nrm = cross(t.v[1] - t.v[0], t.v[2] - t.v[0]);
            const vec3 o = c + nrm * 0.5f;
            rays.push_back({o.x, o.y, o.z, -nrm.x, -nrm.y, -nrm.z});
        }
        const std::vector<Result> res = trace(pipe, ourHandle, rays);
        // which block holds each prim, and that block's parameters
        struct Info { uint32_t block, n, kx, ky, kz, shift, w, pos; };
        std::vector<Info> info(tris.size());
        const auto* blocks = reinterpret_cast<const layout::TriangleBlock*>(enc.bytes.data() + enc.leafSectionOffset);
        for (uint32_t b = 0; b < enc.numBlocks; ++b) {
            const auto& h = blocks[b].header;
            const std::vector<Triangle> bt = decodeTriangleBlock(blocks[b]);
            for (uint32_t k = 0; k < bt.size(); ++k)
                info[bt[k].primId] = {b, (uint32_t)bt.size(), h.kxMinus1 + 1u, h.kyMinus1 + 1u, h.kzMinus1 + 1u, h.shift, h.primBitsMinus1 + 1u, k};
        }
        int missed = 0;
        for (size_t i = 0; i < tris.size(); ++i) {
            const bool ok = res[i].hit == 1 && res[i].prim == tris[i].primId;
            if (ok) continue;
            if (++missed <= 12) {
                const Info& f = info[tris[i].primId];
                printf("  prim %6u: got hit %u prim %u | block %u (n %u, pos %u) k %u %u %u shift %u w %u, prim word base %u\n",
                       tris[i].primId, res[i].hit, res[i].prim, f.block, f.n, f.pos, f.kx, f.ky, f.kz, f.shift, f.w,
                       (unsigned)blocks[f.block].triangle0PrimId);
            }
        }
        printf("per-triangle rays: %d of %zu triangles not found correctly\n", missed, tris.size());
        // block-level table: a block passes if all its triangles were found
        std::vector<int> blockOk(enc.numBlocks, 1);
        for (size_t i = 0; i < tris.size(); ++i)
            if (!(res[i].hit == 1 && res[i].prim == tris[i].primId)) blockOk[info[tris[i].primId].block] = 0;
        int byW[33][2] = {}, byN[17][2] = {}, byBits[2][2] = {};
        for (uint32_t b = 0; b < enc.numBlocks; ++b) {
            const auto& h = blocks[b].header;
            const uint32_t w = h.primBitsMinus1 + 1, n = h.trianglesMinus1 + 1;
            byW[w][blockOk[b]]++;
            byN[n][blockOk[b]]++;
            byBits[(blocks[b].triangle0PrimId + 0) >= 4096][blockOk[b]]++;
        }
        printf("  w   fail  pass\n");
        for (int w = 1; w <= 32; ++w) if (byW[w][0] + byW[w][1]) printf("  %2d %5d %5d\n", w, byW[w][0], byW[w][1]);
        printf("  n   fail  pass\n");
        for (int n = 1; n <= 16; ++n) if (byN[n][0] + byN[n][1]) printf("  %2d %5d %5d\n", n, byN[n][0], byN[n][1]);
        printf("  base prim >= 4096: fail %d pass %d   (< 4096: fail %d pass %d)\n", byBits[1][0], byBits[1][1], byBits[0][0], byBits[0][1]);
        return 0;
    }

    // 4. Trace both structures on the RT core.
    const std::vector<Result> drv = trace(pipe, driverHandle, rays);
    const std::vector<Result> our = trace(pipe, ourHandle, rays);

    // 5. Compare: ours vs driver (same RT core), and ours vs CPU brute force.
    int hitsOur = 0, hitsDrv = 0, diffDrv = 0, diffCpu = 0, cpuChecked = 0;
    for (size_t i = 0; i < rays.size(); ++i) {
        hitsOur += our[i].hit == 1;
        hitsDrv += drv[i].hit == 1;
        const bool same = our[i].hit == drv[i].hit && (!our[i].hit || our[i].t == drv[i].t);
        diffDrv += !same;
        if (!same && diffDrv <= 5)
            printf("  ray %zu: ours hit %u t %g prim %u | driver hit %u t %g prim %u\n", i, our[i].hit, our[i].t, our[i].prim,
                   drv[i].hit, drv[i].t, drv[i].prim);
        if (i < 4096) {  // brute force is slow: check a subset
            const Ray& r = rays[i];
            const Hit c = traceBruteForce(tris, {r.ox, r.oy, r.oz}, {r.dx, r.dy, r.dz});
            ++cpuChecked;
            const bool ok = (c.hit == (our[i].hit == 1)) && (!c.hit || std::fabs(c.t - our[i].t) <= 1e-5f * std::max(1.0f, c.t));
            diffCpu += !ok;
        }
    }
    printf("RT core, our BVH:    %d / %zu rays hit\n", hitsOur, rays.size());
    printf("RT core, driver GAS: %d / %zu rays hit\n", hitsDrv, rays.size());
    printf("ours vs driver (hit and t, all rays): %d differ\n", diffDrv);
    printf("ours vs CPU brute force (%d rays):     %d differ\n", cpuChecked, diffCpu);
    printf(diffDrv == 0 && diffCpu == 0 ? "PASS: the RT core traverses our BVH correctly\n" : "MISMATCH\n");
    return diffDrv == 0 && diffCpu == 0 ? 0 : 1;
}
