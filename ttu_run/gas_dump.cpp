// gas_dump: build an OptiX GAS from a few triangles and save its raw bytes, so the driver's
// SM89 BVH format can be compared with our own builder. Host-side only: no pipeline, no
// launch, no TTU instructions are run.
//
//   gas_dump <scene> <out.bin> [ias [N]] [fast_trace|fast_build]
//       scene = tri1 | tri2 | grid<N> (N x N quads, 2N^2 triangles) | <mesh.raw> (9 floats per line)
//
// Prints the buffer's device address, the traversable handle and a hex dump. The address is
// needed because the GAS stores absolute pointers to itself.
#define NOMINMAX
#include <cuda.h>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s: %s\n", #x, cudaGetErrorString(e_)); exit(2); } } while (0)
#define OX(x) do { OptixResult r_ = (x); if (r_ != OPTIX_SUCCESS) { \
    fprintf(stderr, "OptiX %s: %s\n", #x, optixGetErrorName(r_)); exit(2); } } while (0)

static std::vector<float> scene(const std::string& name) {
    std::vector<float> v;
    auto tri = [&](float ax, float ay, float az, float bx, float by, float bz, float cx, float cy, float cz) {
        float t[9] = {ax, ay, az, bx, by, bz, cx, cy, cz};
        v.insert(v.end(), t, t + 9);
    };
    if (name == "tri1") {
        tri(-0.5f, -0.5f, 0, 0.5f, -0.5f, 0, 0, 0.5f, 0);
    } else if (name == "tri2") {
        tri(-0.5f, -0.5f, 0, 0.5f, -0.5f, 0, 0, 0.5f, 0);
        tri(2.0f, 2.0f, 1, 3.0f, 2.0f, 1, 2.5f, 3.0f, 1);
    } else if (name.rfind("grid", 0) == 0) {
        const int n = atoi(name.c_str() + 4);
        if (n <= 0) { fprintf(stderr, "grid needs a size, e.g. grid4\n"); exit(1); }
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                const float x = (float)i, y = (float)j;
                tri(x, y, 0, x + 1, y, 0, x, y + 1, 0);
                tri(x + 1, y, 0, x + 1, y + 1, 0, x, y + 1, 0);
            }
    } else if (name.size() > 4 && name.substr(name.size() - 4) == ".raw") {
        std::ifstream f(name);
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream in(line);
            float t[9];
            if (in >> t[0] >> t[1] >> t[2] >> t[3] >> t[4] >> t[5] >> t[6] >> t[7] >> t[8]) v.insert(v.end(), t, t + 9);
        }
        if (v.empty()) { fprintf(stderr, "no triangles in %s\n", name.c_str()); exit(1); }
    } else {
        fprintf(stderr, "unknown scene %s\n", name.c_str());
        exit(1);
    }
    return v;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: gas_dump <tri1|tri2|gridN> <out.bin>\n"); return 1; }
    const std::vector<float> verts = scene(argv[1]);
    const unsigned nv = (unsigned)(verts.size() / 3);

    CK(cudaFree(0));
    OX(optixInit());
    OptixDeviceContext ctx;
    OptixDeviceContextOptions co{};
    OX(optixDeviceContextCreate(0, &co, &ctx));

    CUdeviceptr dv;
    CK(cudaMalloc((void**)&dv, verts.size() * 4));
    CK(cudaMemcpy((void*)dv, verts.data(), verts.size() * 4, cudaMemcpyHostToDevice));
    unsigned flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;  // opaque triangles
    OptixBuildInput bi{};
    bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    bi.triangleArray.numVertices = nv;
    bi.triangleArray.vertexBuffers = &dv;
    bi.triangleArray.flags = &flags;
    bi.triangleArray.numSbtRecords = 1;

    OptixAccelBuildOptions ao{};
    ao.buildFlags = OPTIX_BUILD_FLAG_NONE;
    for (int a = 3; a < argc; ++a) {
        if (std::string(argv[a]) == "fast_trace") ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        if (std::string(argv[a]) == "fast_build") ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_BUILD;
    }
    ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes bs{};
    OX(optixAccelComputeMemoryUsage(ctx, &ao, &bi, 1, &bs));
    CUdeviceptr tmp, gas;
    CK(cudaMalloc((void**)&tmp, bs.tempSizeInBytes));
    CK(cudaMalloc((void**)&gas, bs.outputSizeInBytes));
    CK(cudaMemset((void*)gas, 0xcd, bs.outputSizeInBytes));  // marks bytes the build never writes
    OptixTraversableHandle h;
    OX(optixAccelBuild(ctx, 0, &ao, &bi, 1, tmp, bs.tempSizeInBytes, gas, bs.outputSizeInBytes, &h, nullptr, 0));
    CK(cudaDeviceSynchronize());

    if (argc > 3 && std::string(argv[3]) == "ias") {
        // N instances of the GAS (gas_dump <scene> <out> ias [N], default 1), saved as <out>.ias.
        // Instance i: rotation about z, scale 2, translation (10 + 3i, 20 + 2(i % 5), 30 - i),
        // instance id 100 + i, sbt offset i, mask cycling 0xff 0x0f 0xf0 0x01.
        const int numInst = argc > 4 ? atoi(argv[4]) : 1;
        const unsigned masks[4] = {0xff, 0x0f, 0xf0, 0x01};
        std::vector<OptixInstance> insts(numInst);
        for (int i = 0; i < numInst; ++i) {
            OptixInstance& inst = insts[i];
            inst = {};
            const float c = 0.8f, s = 0.6f;
            const float m[12] = {c * 2, -s * 2, 0, 10.0f + 3 * i, s * 2, c * 2, 0, 20.0f + 2 * (i % 5), 0, 0, 2, 30.0f - i};
            memcpy(inst.transform, m, sizeof m);
            inst.instanceId = 100 + i;
            inst.sbtOffset = numInst == 1 ? 0 : i;
            inst.visibilityMask = numInst == 1 ? 0xff : masks[i % 4];
            inst.flags = OPTIX_INSTANCE_FLAG_NONE;
            inst.traversableHandle = h;
        }
        CUdeviceptr di;
        CK(cudaMalloc((void**)&di, insts.size() * sizeof(OptixInstance)));
        CK(cudaMemcpy((void*)di, insts.data(), insts.size() * sizeof(OptixInstance), cudaMemcpyHostToDevice));
        OptixBuildInput ib{};
        ib.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
        ib.instanceArray.instances = di;
        ib.instanceArray.numInstances = numInst;
        OptixAccelBufferSizes is{};
        OX(optixAccelComputeMemoryUsage(ctx, &ao, &ib, 1, &is));
        CUdeviceptr itmp, ias;
        CK(cudaMalloc((void**)&itmp, is.tempSizeInBytes));
        CK(cudaMalloc((void**)&ias, is.outputSizeInBytes));
        CK(cudaMemset((void*)ias, 0xcd, is.outputSizeInBytes));
        OptixTraversableHandle hi;
        OX(optixAccelBuild(ctx, 0, &ao, &ib, 1, itmp, is.tempSizeInBytes, ias, is.outputSizeInBytes, &hi, nullptr, 0));
        CK(cudaDeviceSynchronize());
        std::vector<unsigned char> ib2(is.outputSizeInBytes);
        CK(cudaMemcpy(ib2.data(), (void*)ias, ib2.size(), cudaMemcpyDeviceToHost));
        const std::string ipath = std::string(argv[2]) + ".ias";
        FILE* fi = fopen(ipath.c_str(), "wb");
        fwrite(ib2.data(), 1, ib2.size(), fi);
        fclose(fi);
        printf("ias 0x%llx size %zu handle 0x%llx (handle - ias = 0x%llx), saved %s\n", (unsigned long long)ias,
               ib2.size(), (unsigned long long)hi, (unsigned long long)(hi - ias), ipath.c_str());
        for (size_t i = 0; i < ib2.size(); i += 16) {
            bool cd = true;
            for (size_t k = i; k < i + 16 && k < ib2.size(); ++k) cd &= (ib2[k] == 0xcd);
            if (cd) continue;
            printf("I%05zx:", i);
            for (size_t k = i; k < i + 16 && k < ib2.size(); k += 4) {
                unsigned w;
                memcpy(&w, &ib2[k], 4);
                printf(" %08x", w);
            }
            printf("\n");
        }
    }

    std::vector<unsigned char> b(bs.outputSizeInBytes);
    CK(cudaMemcpy(b.data(), (void*)gas, b.size(), cudaMemcpyDeviceToHost));
    FILE* f = fopen(argv[2], "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", argv[2]); return 2; }
    fwrite(b.data(), 1, b.size(), f);
    fclose(f);

    printf("scene %s: %u triangles\n", argv[1], nv / 3);
    printf("gas 0x%llx size %zu handle 0x%llx (handle - gas = 0x%llx)\n", (unsigned long long)gas, b.size(),
           (unsigned long long)h, (unsigned long long)(h - gas));
    printf("saved %s\n", argv[2]);
    for (size_t i = 0; i < b.size(); i += 16) {
        bool cd = true;
        for (size_t k = i; k < i + 16 && k < b.size(); ++k) cd &= (b[k] == 0xcd);
        if (cd) continue;  // never written by the build
        printf("%05zx:", i);
        for (size_t k = i; k < i + 16 && k < b.size(); k += 4) {
            unsigned w;
            memcpy(&w, &b[k], 4);
            printf(" %08x", w);
        }
        printf("\n");
    }
    return 0;
}
