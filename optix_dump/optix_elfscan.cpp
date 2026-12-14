// Build an OptiX pipeline from an .optixir (the SDK path tracer's payload layout), then scan this
// process's memory for CUDA ELF images (e_machine 190) and write each distinct one to disk. OptiX
// links the final pipeline code (with the TTU traversal) at pipeline creation; the image passes
// through host memory on its way to the driver, so this recovers the code optixTrace becomes.
//
//   nvcc -std=c++17 -I<OptiX>/include -I<OptiX>/SDK -I<OptiX>/SDK/support -I<OptiX>/SDK/optixPathTracer
//        optix_elfscan.cpp -o optix_elfscan.exe -lcuda
//   optix_elfscan <module.optixir> <outdir> [--launch]
#define NOMINMAX
#include <windows.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <sutil/vec_math.h>
#include <optixPathTracer.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

#define OX(x) do { OptixResult r_ = (x); if (r_ != OPTIX_SUCCESS) { fprintf(stderr, "%s:%d optix %d\n", __FILE__, __LINE__, (int)r_); return 1; } } while (0)

// size of an ELF64 image from its header (end of the section header table), 0 if implausible
static size_t elfSize(const uint8_t* p, size_t avail) {
    if (avail < 64 || memcmp(p, "\x7f" "ELF", 4) || p[4] != 2) return 0;
    uint16_t machine; memcpy(&machine, p + 18, 2);
    if (machine != 190) return 0;  // EM_CUDA
    uint64_t shoff; uint16_t shentsize, shnum;
    memcpy(&shoff, p + 0x28, 8); memcpy(&shentsize, p + 0x3A, 2); memcpy(&shnum, p + 0x3C, 2);
    const uint64_t end = shoff + (uint64_t)shentsize * shnum;
    if (shentsize != 64 || shnum == 0 || end > avail || end > (256u << 20)) return 0;
    return (size_t)end;
}

static int scan(const std::string& outDir, const char* tag, std::set<uint64_t>& seen) {
    int n = 0;
    MEMORY_BASIC_INFORMATION mbi;
    for (uint8_t* a = nullptr; VirtualQuery(a, &mbi, sizeof mbi) == sizeof mbi; a = (uint8_t*)mbi.BaseAddress + mbi.RegionSize) {
        if (mbi.State != MEM_COMMIT || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) ||
            !(mbi.Protect & (PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE))) continue;
        const uint8_t* base = (const uint8_t*)mbi.BaseAddress;
        for (size_t i = 0; i + 64 <= mbi.RegionSize; i += 8) {  // ELF images are 8-aligned
            if (base[i] != 0x7f) continue;
            const size_t sz = elfSize(base + i, mbi.RegionSize - i);
            if (!sz) continue;
            uint64_t h = 1469598103934665603ull;  // FNV-1a: keep each distinct image once
            for (size_t k = 0; k < sz; ++k) h = (h ^ base[i + k]) * 1099511628211ull;
            if (!seen.insert(h).second) continue;
            char name[512];
            snprintf(name, sizeof name, "%s/%s_%02d_%zu.cubin", outDir.c_str(), tag, n, sz);
            FILE* f = fopen(name, "wb"); fwrite(base + i, 1, sz, f); fclose(f);
            printf("  %s\n", name);
            ++n;
        }
    }
    return n;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: optix_elfscan <module.optixir> <outdir> [--launch]\n"); return 1; }
    const std::string outDir = argv[2];
    std::set<uint64_t> seen;
    cudaFree(nullptr);
    OX(optixInit());
    OptixDeviceContext ctx; OX(optixDeviceContextCreate(0, nullptr, &ctx));
    OX(optixDeviceContextSetCacheEnabled(ctx, 0));  // compile fresh, nothing from the disk cache
    printf("before pipeline: %d images\n", scan(outDir, "pre", seen));

    std::ifstream f(argv[1], std::ios::binary);
    std::string ir((std::istreambuf_iterator<char>(f)), {});
    OptixPayloadType pt{}; pt.numPayloadValues = sizeof(radiancePayloadSemantics) / 4; pt.payloadSemantics = radiancePayloadSemantics;
    OptixModuleCompileOptions mo{}; mo.numPayloadTypes = 1; mo.payloadTypes = &pt;
    OptixPipelineCompileOptions po{}; po.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    po.numAttributeValues = 2; po.pipelineLaunchParamsVariableName = "params"; po.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
    OptixModule m; OX(optixModuleCreate(ctx, &mo, &po, ir.data(), ir.size(), nullptr, nullptr, &m));
    printf("after module: %d new images\n", scan(outDir, "mod", seen));
    OptixProgramGroupDesc d[3] = {};
    d[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN; d[0].raygen.module = m; d[0].raygen.entryFunctionName = "__raygen__rg";
    d[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS; d[1].miss.module = m; d[1].miss.entryFunctionName = "__miss__radiance";
    d[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP; d[2].hitgroup.moduleCH = m; d[2].hitgroup.entryFunctionNameCH = "__closesthit__radiance";
    OptixProgramGroupOptions go{}; OptixProgramGroup g[3];
    OX(optixProgramGroupCreate(ctx, d, 3, &go, nullptr, nullptr, g));
    OptixPipelineLinkOptions lo{}; lo.maxTraceDepth = 2;
    OptixPipeline pipe; OX(optixPipelineCreate(ctx, &po, &lo, g, 3, nullptr, nullptr, &pipe));
    printf("after pipeline: %d new images\n", scan(outDir, "pipe", seen));
    return 0;
}
