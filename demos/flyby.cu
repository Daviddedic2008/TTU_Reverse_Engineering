// flyby: interactive flythrough on the RT core. Builds three BVHs for a scene (PLOC = ours, OptiX fast
// build, OptiX fast trace), flies a looping camera path through it and draws every frame in a plain
// Win32 window: camera rays generated on the GPU, traced on the RT core (by the patched TTU kernel or
// by OptiX's optixTrace), drawn as a depth mask with shadow rays toward the sun, copied to the window.
//
//   flyby [scene.bin] [path.txt]    defaults: ..\qploc\scenes\bistro.bin  ..\qploc\scenes\bistro_fly.txt
//   keys: 1 PLOC  2 fast build  3 fast trace   O TTU kernel / OptiX   S shadows   R unfinished-ray retry   Space pause
//         + / - speed   Left / Right step   Esc quit
// Needs ttu_trace_status.cubin (the TTU kernel, exporting result slot 0x380 for the retry) and
// bench_rt.optixir in ../qploc/compiled.
//   nvcc -O3 -std=c++17 -arch=sm_89 -I<OptiX>/include flyby.cu ../qploc/qploc_builder.cu -o flyby.exe
//        -lcuda -luser32 -lgdi32 -ladvapi32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../qploc/qploc_builder.hpp"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)
#define CU(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_; cuGetErrorName(r_, &s_); \
    fprintf(stderr, "CU %s: %s\n", #x, s_); exit(2); } } while (0)
#define OX(x) do { OptixResult r_ = (x); if (r_ != OPTIX_SUCCESS) { \
    fprintf(stderr, "OptiX %s: %s\n", #x, optixGetErrorName(r_)); exit(2); } } while (0)

// ---------------------------------------------------------------- GPU kernels
struct Cam { float e[3], f[3], r[3], u[3], th, aspect, tmax; };

__global__ void cameraRays(float* rays, Cam c, int w, int h) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= w * h) return;
    const int i = k % w, j = k / w;
    const float x = ((i + 0.5f) / w * 2 - 1) * c.th * c.aspect, y = (1 - (j + 0.5f) / h * 2) * c.th;
    float d[3] = {c.f[0] + x * c.r[0] + y * c.u[0], c.f[1] + x * c.r[1] + y * c.u[1], c.f[2] + x * c.r[2] + y * c.u[2]};
    const float l = rsqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    float4* o = reinterpret_cast<float4*>(rays) + 2 * (size_t)k;
    o[0] = make_float4(c.e[0], c.e[1], c.e[2], 0.0f);
    o[1] = make_float4(d[0] * l, d[1] * l, d[2] * l, c.tmax);
}

__device__ inline float3 triNormal(const float* tri, uint32_t prim, float3 d) {
    const float* v = tri + 9 * (size_t)prim;
    const float3 a = make_float3(v[3] - v[0], v[4] - v[1], v[5] - v[2]), b = make_float3(v[6] - v[0], v[7] - v[1], v[8] - v[2]);
    float3 n = make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
    const float l = rsqrtf(fmaxf(n.x * n.x + n.y * n.y + n.z * n.z, 1e-30f));
    n = make_float3(n.x * l, n.y * l, n.z * l);
    if (n.x * d.x + n.y * d.y + n.z * d.z > 0) n = make_float3(-n.x, -n.y, -n.z);
    return n;
}

// Shadow rays toward the sun from every lit-side hit; other pixels get a zero-length ray.
__global__ void shadowRays(const float* rays, const uint32_t* hit, const float* dist, int n, uint32_t primMask,
                           const float* tri, float3 sun, float eps, float tmax, float* out) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const float4 a = reinterpret_cast<const float4*>(rays)[2 * k], b = reinterpret_cast<const float4*>(rays)[2 * k + 1];
    float4* o = reinterpret_cast<float4*>(out) + 2 * (size_t)k;
    if (hit[k] == 0xffffffffu) { o[0] = make_float4(a.x, a.y, a.z, 0); o[1] = make_float4(0, 1, 0, 1e-30f); return; }
    const float t = dist[k];
    const float3 d = make_float3(b.x, b.y, b.z);
    const float3 nn = triNormal(tri, hit[k] & primMask, d);
    const bool lit = nn.x * sun.x + nn.y * sun.y + nn.z * sun.z > 0;
    o[0] = make_float4(a.x + t * d.x + eps * nn.x, a.y + t * d.y + eps * nn.y, a.z + t * d.z + eps * nn.z, 0);
    o[1] = make_float4(sun.x, sun.y, sun.z, lit ? tmax : 1e-30f);
}

// Depth mask with shadows, no lighting: brightness from hit distance (log scale, near bright, far
// dark), halved where the shadow ray toward the sun is blocked or the surface faces away from it.
__global__ void shade(const float* rays, const uint32_t* hit, const float* dist, const uint32_t* shHit, int n, uint32_t primMask,
                      const float* tri, float3 sun, float nearD, float farD, bool shadows, uint32_t* px) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    if (hit[k] == 0xffffffffu) { px[k] = 0xff000000u | (20u << 16) | (30u << 8) | 70u; return; }  // sky: dark blue
    const float v = 1.0f - fminf(fmaxf((__logf(dist[k] + 1) - nearD) / (farD - nearD), 0.0f), 1.0f);
    float g = 40.0f + 215.0f * v;
    if (shadows) {
        const float4 b = reinterpret_cast<const float4*>(rays)[2 * k + 1];
        const float3 nn = triNormal(tri, hit[k] & primMask, make_float3(b.x, b.y, b.z));
        if (nn.x * sun.x + nn.y * sun.y + nn.z * sun.z <= 0 || shHit[k] != 0xffffffffu) g *= 0.45f;
    }
    const uint32_t q = (uint32_t)(g + 0.5f);
    px[k] = 0xff000000u | (q << 16) | (q << 8) | q;
}

// Unfinished-traversal retry. The RT core can stop a query early: it then hands back a non-zero
// result slot 0x380 (a node reference + flags), and slot 0x300 holds only what was found so far
// (usually "miss"). The status kernel exports 0x380 words 0-1 in place of u, v; rays with a non-zero
// status are gathered, traced again from the root, and their results written back, until none remain.
__global__ void gatherUnfinished(const uint32_t* s0, const uint32_t* s1, int n, const float* rays, int* count, int* idx, float* out) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n || (s0[k] | s1[k]) == 0) return;
    const int j = atomicAdd(count, 1);
    idx[j] = k;
    reinterpret_cast<float4*>(out)[2 * j] = reinterpret_cast<const float4*>(rays)[2 * k];
    reinterpret_cast<float4*>(out)[2 * j + 1] = reinterpret_cast<const float4*>(rays)[2 * k + 1];
}
__global__ void scatterRetried(int m, const int* idx, const uint32_t* h, const float* d, const uint32_t* r0, const uint32_t* r1,
                               uint32_t* H, float* D, uint32_t* S0, uint32_t* S1) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m) return;
    const int k = idx[j];
    H[k] = h[j]; D[k] = d[j]; S0[k] = r0[j]; S1[k] = r1[j];
}

// ---------------------------------------------------------------- OptiX pipeline (bench_rt.optixir)
struct RtParams { OptixTraversableHandle handle; const float* rays; unsigned* hit; float* dist; unsigned n; };
template <typename T> struct SbtRec { __align__(OPTIX_SBT_RECORD_ALIGNMENT) char h[OPTIX_SBT_RECORD_HEADER_SIZE]; T d; };
struct SbtEmpty {};
struct RtPipe { OptixPipeline pipe = nullptr; OptixShaderBindingTable sbt{}; };
static RtPipe makeRtPipeline(OptixDeviceContext ctx, const std::string& irPath) {
    std::ifstream f(irPath, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot open %s\n", irPath.c_str()); exit(2); }
    std::string ir((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    OptixModuleCompileOptions mo{};
    OptixPipelineCompileOptions po{};
    po.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    po.numPayloadValues = 2;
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
    RtPipe p;
    ls = sizeof log; OX(optixPipelineCreate(ctx, &po, &lo, g, 3, log, &ls, &p.pipe));
    SbtRec<SbtEmpty> rec[3];
    for (int k = 0; k < 3; ++k) OX(optixSbtRecordPackHeader(g[k], &rec[k]));
    CUdeviceptr dr;
    CK(cudaMalloc((void**)&dr, sizeof rec));
    CK(cudaMemcpy((void*)dr, rec, sizeof rec, cudaMemcpyHostToDevice));
    p.sbt.raygenRecord = dr;
    p.sbt.missRecordBase = dr + sizeof(rec[0]); p.sbt.missRecordStrideInBytes = sizeof(rec[0]); p.sbt.missRecordCount = 1;
    p.sbt.hitgroupRecordBase = dr + 2 * sizeof(rec[0]); p.sbt.hitgroupRecordStrideInBytes = sizeof(rec[0]); p.sbt.hitgroupRecordCount = 1;
    return p;
}

// ---------------------------------------------------------------- window
static bool g_quit = false;
static std::vector<int> g_keys;
static LRESULT CALLBACK wndProc(HWND w, UINT m, WPARAM wp, LPARAM lp) {
    switch (m) {
        case WM_CLOSE: g_quit = true; return 0;
        case WM_KEYDOWN: g_keys.push_back((int)wp); return 0;
        case WM_CHAR: if (wp == '+' || wp == '-' || wp == '=') g_keys.push_back(wp == '=' ? '+' : (int)wp); return 0;
    }
    return DefWindowProcA(w, m, wp, lp);
}

struct V3 { float x, y, z; };
static V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static V3 norm(V3 a) { const float l = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); return a * (1 / l); }
static V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

int main(int argc, char** argv) {
    std::string exe = argv[0], dir = exe.substr(0, exe.find_last_of("/\\") + 1);
    if (exe.find_last_of("/\\") == std::string::npos) dir = "";
    // --shot out.ppm keyframe [bvh 1-3] [o]: render one frame (shadows on; o = via OptiX) to a file, no window
    std::vector<std::string> args;
    std::string shotPath; double shotPos = 0; int shotBvh = 0; bool shotOptix = false;
    double diffPos = -1; int diffReps = 0;  // --diff keyframe reps: TTU kernel vs OptiX on one frame, repeated
    for (int a = 1; a < argc; ++a) {
        if (std::string(argv[a]) == "--shot" && a + 2 < argc) {
            shotPath = argv[++a]; shotPos = atof(argv[++a]);
            if (a + 1 < argc && argv[a + 1][0] >= '1' && argv[a + 1][0] <= '3' && !argv[a + 1][1]) shotBvh = argv[++a][0] - '1';
            if (a + 1 < argc && std::string(argv[a + 1]) == "o") { shotOptix = true; ++a; }
        } else if (std::string(argv[a]) == "--diff" && a + 2 < argc) { diffPos = atof(argv[++a]); diffReps = atoi(argv[++a]); }
        else args.push_back(argv[a]);
    }
    const std::string scenePath = args.size() > 0 ? args[0] : dir + "..\\qploc\\scenes\\bistro.bin";
    const std::string pathPath = args.size() > 1 ? args[1] : dir + "..\\qploc\\scenes\\bistro_fly.txt";

    // scene
    std::vector<float> verts;
    {
        FILE* f = fopen(scenePath.c_str(), "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", scenePath.c_str()); return 1; }
        _fseeki64(f, 0, SEEK_END); const long long bytes = _ftelli64(f); _fseeki64(f, 0, SEEK_SET);
        verts.resize((size_t)(bytes / 36) * 9);
        if (fread(verts.data(), 4, verts.size(), f) != verts.size()) { fprintf(stderr, "short read\n"); return 1; }
        fclose(f);
    }
    const uint32_t n = (uint32_t)(verts.size() / 9);
    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
    for (size_t i = 0; i < verts.size(); ++i) { lo[i % 3] = std::min(lo[i % 3], verts[i]); hi[i % 3] = std::max(hi[i % 3], verts[i]); }
    const float diag = std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]) + (hi[2] - lo[2]) * (hi[2] - lo[2]));

    // camera path
    std::vector<V3> P, F;
    {
        std::ifstream f(pathPath);
        if (!f) { fprintf(stderr, "cannot open %s\n", pathPath.c_str()); return 1; }
        std::string line, name;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream in(line);
            V3 e, d;
            if (in >> name >> e.x >> e.y >> e.z >> d.x >> d.y >> d.z) { P.push_back(e); F.push_back(norm(d)); }
        }
        if (P.size() < 4) { fprintf(stderr, "path needs at least 4 frames\n"); return 1; }
    }
    printf("scene %s: %u triangles; path %zu keyframes\n", scenePath.c_str(), n, P.size());

    // GPU, builds
    CK(cudaFree(0));
    float* dVerts;
    CK(cudaMalloc((void**)&dVerts, verts.size() * 4));
    CK(cudaMemcpy(dVerts, verts.data(), verts.size() * 4, cudaMemcpyHostToDevice));
    OX(optixInit());
    OptixDeviceContext octx;
    OptixDeviceContextOptions co{};
    OX(optixDeviceContextCreate(0, &co, &octx));

    struct Bvh { const char* name; CUdeviceptr base = 0, root = 0; OptixTraversableHandle handle = 0; float buildMs = 0; size_t bytes = 0; };
    Bvh bvh[3] = {{"PLOC (ours)"}, {"OptiX fast build"}, {"OptiX fast trace"}};
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto timed = [&](auto fn) { fn(); CK(cudaDeviceSynchronize()); CK(cudaEventRecord(e0)); fn(); CK(cudaEventRecord(e1));
                                CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); return ms; };
    CUdeviceptr dv = (CUdeviceptr)dVerts;
    unsigned gflags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
    OptixBuildInput bi{};
    bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    bi.triangleArray.numVertices = n * 3;
    bi.triangleArray.vertexBuffers = &dv;
    bi.triangleArray.flags = &gflags;
    bi.triangleArray.numSbtRecords = 1;
    for (int k = 1; k <= 2; ++k) {
        OptixAccelBuildOptions ao{};
        ao.buildFlags = (k == 1 ? OPTIX_BUILD_FLAG_PREFER_FAST_BUILD : OPTIX_BUILD_FLAG_PREFER_FAST_TRACE) | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
        ao.operation = OPTIX_BUILD_OPERATION_BUILD;
        OptixAccelBufferSizes bs{};
        OX(optixAccelComputeMemoryUsage(octx, &ao, &bi, 1, &bs));
        CUdeviceptr tmp, gas, dSize;
        OptixTraversableHandle h;
        CK(cudaMalloc((void**)&tmp, bs.tempSizeInBytes)); CK(cudaMalloc((void**)&gas, bs.outputSizeInBytes)); CK(cudaMalloc((void**)&dSize, 8));
        OptixAccelEmitDesc em{dSize, OPTIX_PROPERTY_TYPE_COMPACTED_SIZE};
        bvh[k].buildMs = timed([&] { OX(optixAccelBuild(octx, 0, &ao, &bi, 1, tmp, bs.tempSizeInBytes, gas, bs.outputSizeInBytes, &h, &em, 1)); });
        uint64_t csize = 0;
        CK(cudaMemcpy(&csize, (void*)dSize, 8, cudaMemcpyDeviceToHost));
        CK(cudaMalloc((void**)&bvh[k].base, csize));
        OX(optixAccelCompact(octx, 0, h, bvh[k].base, csize, &bvh[k].handle));
        CK(cudaDeviceSynchronize());
        uint32_t rootOff = 0;
        CK(cudaMemcpy(&rootOff, (void*)(bvh[k].base + 0x20), 4, cudaMemcpyDeviceToHost));
        bvh[k].root = bvh[k].base + rootOff;
        bvh[k].bytes = csize;
        for (CUdeviceptr p : {tmp, gas, dSize}) CK(cudaFree((void*)p));
    }
    {   // PLOC, then wrapped behind a copy of fast build's GAS header so OptiX can trace it too
        ttu::QplocOptions opt;
        opt.outputBytesPerTri = 96.0f;
        ttu::QplocBuilder hb(n, opt);
        bvh[0].buildMs = timed([&] { hb.build(dVerts, n); });
        if (hb.overflowed()) { fprintf(stderr, "PLOC output buffer too small\n"); return 3; }
        const size_t used = hb.usedBytes();
        uint32_t complets = hb.completCount(), rootOff = 0;
        CK(cudaMemcpy(&rootOff, (void*)(bvh[1].base + 0x20), 4, cudaMemcpyDeviceToHost));
        std::vector<uint8_t> hdr(rootOff);
        CK(cudaMemcpy(hdr.data(), (void*)bvh[1].base, rootOff, cudaMemcpyDeviceToHost));
        CK(cudaMalloc((void**)&bvh[0].base, rootOff + used));
        const uint32_t total = (uint32_t)(rootOff + used);
        const uint64_t self = bvh[0].base;
        memcpy(&hdr[0x08], &total, 4); memcpy(&hdr[0x10], &rootOff, 4); memcpy(&hdr[0x58], &complets, 4); memcpy(&hdr[0xd0], &self, 8);
        CK(cudaMemcpy((void*)bvh[0].base, hdr.data(), rootOff, cudaMemcpyHostToDevice));
        CK(cudaMemcpy((void*)(bvh[0].base + rootOff), hb.bvh(), used, cudaMemcpyDeviceToDevice));
        bvh[0].root = bvh[0].base + rootOff;
        bvh[0].handle = bvh[0].base + (bvh[1].handle - bvh[1].base);
        bvh[0].bytes = used;
    }
    for (auto& b : bvh) printf("  %-17s build %7.2f ms   %6.1f MB\n", b.name, b.buildMs, b.bytes / 1048576.0);

    // trace paths
    const std::string cubinPath = getenv("FLYBY_CUBIN") ? getenv("FLYBY_CUBIN") : dir + "..\\qploc\\compiled\\ttu_trace_status.cubin";  // u, v = slot 0x380 w0, w1
    std::ifstream cf(cubinPath, std::ios::binary);
    std::vector<char> cubin((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    if (cubin.empty()) { fprintf(stderr, "cannot read %s\n", cubinPath.c_str()); return 1; }
    CUmodule mod; CUfunction fn;
    CU(cuModuleLoadData(&mod, cubin.data()));
    CU(cuModuleGetFunction(&fn, mod, "ttu_bvh_trace"));
    const RtPipe rtp = makeRtPipeline(octx, dir + "..\\qploc\\compiled\\bench_rt.optixir");

    // window
    const int W = 1280, H = 720, N = W * H;
    WNDCLASSA wc{};
    wc.lpfnWndProc = wndProc; wc.hInstance = GetModuleHandleA(nullptr); wc.lpszClassName = "flyby"; wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    RegisterClassA(&wc);
    RECT rc{0, 0, W, H};
    AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW & ~WS_THICKFRAME & ~WS_MAXIMIZEBOX, FALSE);
    HWND hwnd = shotPath.size() ? nullptr : CreateWindowA("flyby", "flyby", (WS_OVERLAPPEDWINDOW & ~WS_THICKFRAME & ~WS_MAXIMIZEBOX) | WS_VISIBLE, CW_USEDEFAULT, CW_USEDEFAULT,
                              rc.right - rc.left, rc.bottom - rc.top, nullptr, nullptr, wc.hInstance, nullptr);
    HDC hdc = GetDC(hwnd);
    BITMAPINFO bmi{};
    bmi.bmiHeader.biSize = sizeof bmi.bmiHeader; bmi.bmiHeader.biWidth = W; bmi.bmiHeader.biHeight = -H;
    bmi.bmiHeader.biPlanes = 1; bmi.bmiHeader.biBitCount = 32; bmi.bmiHeader.biCompression = BI_RGB;

    // buffers
    float *dRays, *dShRays, *dDist, *dShDist;
    uint32_t *dHit, *dShHit, *dU, *dV, *dPx;
    CK(cudaMalloc((void**)&dRays, (size_t)N * 32)); CK(cudaMalloc((void**)&dShRays, (size_t)N * 32));
    for (uint32_t** p : {&dHit, &dShHit, &dU, &dV, &dPx}) CK(cudaMalloc((void**)p, (size_t)N * 4));
    CK(cudaMalloc((void**)&dDist, (size_t)N * 4)); CK(cudaMalloc((void**)&dShDist, (size_t)N * 4));
    uint32_t* hPx;
    CK(cudaMallocHost((void**)&hPx, (size_t)N * 4));
    CUdeviceptr dPrm[3][2];  // per BVH: primary, shadow
    for (int b = 0; b < 3; ++b)
        for (int s = 0; s < 2; ++s) {
            RtParams prm{bvh[b].handle, s ? dShRays : dRays, s ? dShHit : dHit, s ? dShDist : dDist, (unsigned)N};
            CK(cudaMalloc((void**)&dPrm[b][s], sizeof prm));
            CK(cudaMemcpy((void*)dPrm[b][s], &prm, sizeof prm, cudaMemcpyHostToDevice));
        }
    // retry buffers (sized for every ray; in practice ~1 in 10^5 needs a retry)
    float *dRtRays, *dRtDist;
    uint32_t *dRtHit, *dRtU, *dRtV;
    int *dRtIdx, *dRtCount;
    CK(cudaMalloc((void**)&dRtRays, (size_t)N * 32)); CK(cudaMalloc((void**)&dRtDist, (size_t)N * 4));
    for (uint32_t** p : {&dRtHit, &dRtU, &dRtV}) CK(cudaMalloc((void**)p, (size_t)N * 4));
    CK(cudaMalloc((void**)&dRtIdx, (size_t)N * 4)); CK(cudaMalloc((void**)&dRtCount, 4));
    bool retry = true;
    long long retriedRays = 0, retryRounds = 0;
    auto launchTtu = [&](int b, float* rays, uint32_t* hit, float* dist, uint32_t* u, uint32_t* v, int cnt) {
        unsigned long long r = (unsigned long long)bvh[b].root | (0x10000000ull << 32);
        unsigned long long a1 = (unsigned long long)rays, a2 = (unsigned long long)hit, a3 = (unsigned long long)dist,
                           a4 = (unsigned long long)u, a5 = (unsigned long long)v;
        void* params[] = {&r, &a1, &a2, &a3, &a4, &a5, &cnt};
        CU(cuLaunchKernel(fn, (cnt + 31) / 32, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr));
    };
    auto trace = [&](int b, bool optix, int s) {
        if (optix) { OX(optixLaunch(rtp.pipe, 0, dPrm[b][s], sizeof(RtParams), &rtp.sbt, (unsigned)N, 1, 1)); return; }
        float* rays = s ? dShRays : dRays;
        uint32_t* hit = s ? dShHit : dHit;
        float* dist = s ? dShDist : dDist;
        launchTtu(b, rays, hit, dist, dU, dV, N);
        for (int round = 0; retry && round < 16; ++round) {
            CK(cudaMemsetAsync(dRtCount, 0, 4));
            gatherUnfinished<<<(N + 255) / 256, 256>>>(dU, dV, N, rays, dRtCount, dRtIdx, dRtRays);
            int m = 0;
            CK(cudaMemcpy(&m, dRtCount, 4, cudaMemcpyDeviceToHost));
            if (!m) break;
            retriedRays += m; ++retryRounds;
            launchTtu(b, dRtRays, dRtHit, dRtDist, dRtU, dRtV, m);
            scatterRetried<<<(m + 255) / 256, 256>>>(m, dRtIdx, dRtHit, dRtDist, dRtU, dRtV, hit, dist, dU, dV);
        }
    };

    if (diffReps > 0) {
        retry = !getenv("FLYBY_NORETRY");
        printf("unfinished-ray retry: %s\n", retry ? "on" : "off");
        // One frame's camera rays (and shadow rays from OptiX's hits), traced by the TTU kernel diffReps
        // times per BVH, each pass compared with OptiX on the same BVH: bad rays, their runs along the
        // ray index, alignment to 32-ray warps, and raw kernel output words.
        const int K = (int)P.size();
        const int i1 = (int)diffPos % K, i2 = (i1 + 1) % K;
        const V3 e = P[i1], fw = norm(F[i1]);
        const V3 rt = norm(cross(fw, {0, 1, 0})), up = cross(rt, fw);
        Cam c{{e.x, e.y, e.z}, {fw.x, fw.y, fw.z}, {rt.x, rt.y, rt.z}, {up.x, up.y, up.z}, std::tan(0.5f * 70.0f * 3.14159265f / 180.0f), (float)W / H, 4 * diag};
        (void)i2;
        cameraRays<<<(N + 255) / 256, 256>>>(dRays, c, W, H);
        std::vector<uint32_t> rh(N), h(N), u(N), v(N), sh(N);
        std::vector<float> rd(N), d(N), sd(N);
        float3 sun2 = make_float3(0.35f, 0.8f, 0.3f);
        { const float l = 1 / std::sqrt(sun2.x * sun2.x + sun2.y * sun2.y + sun2.z * sun2.z); sun2.x *= l; sun2.y *= l; sun2.z *= l; }
        for (int b = 0; b < 3; ++b) {
            for (int s = 0; s < 2; ++s) {
                if (s == 1) {  // shadow rays from OptiX's camera hits, so both paths trace identical rays
                    trace(b, true, 0); CK(cudaDeviceSynchronize());
                    shadowRays<<<(N + 255) / 256, 256>>>(dRays, dHit, dDist, N, 0xffffffffu, dVerts, sun2, 1e-5f * diag, 4 * diag, dShRays);
                }
                trace(b, true, s); CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(rh.data(), s ? dShHit : dHit, N * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(rd.data(), s ? dShDist : dDist, N * 4, cudaMemcpyDeviceToHost));
                long long badTotal = 0; int badPasses = 0, runs = 0, runs32 = 0, aligned = 0, maxRun = 0, printed = 0;
                std::map<std::pair<uint32_t, uint32_t>, long long> wBad, wMiss, wHit;  // last two output words, by class
                std::vector<int> runLen;
                for (int rep = 0; rep < diffReps; ++rep) {
                    CK(cudaMemset(s ? dShHit : dHit, 0xcd, N * 4));
                    trace(b, false, s); CK(cudaDeviceSynchronize());
                    CK(cudaMemcpy(h.data(), s ? dShHit : dHit, N * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(d.data(), s ? dShDist : dDist, N * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(u.data(), dU, N * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(v.data(), dV, N * 4, cudaMemcpyDeviceToHost));
                    int bad = 0, run = 0;
                    for (int q = 0; q <= N; ++q) {
                        bool isBad = false;
                        if (q < N) {
                            const bool a0 = rh[q] != 0xffffffffu, a1 = h[q] != 0xffffffffu;
                            isBad = a0 != a1 || (a0 && std::fabs(rd[q] - d[q]) > 1e-4f * std::max(1.0f, std::fabs(rd[q])));
                        }
                        if (q < N && s == 0) {
                            auto& m = isBad ? wBad : (h[q] == 0xffffffffu ? wMiss : wHit);
                            if (isBad || m.size() < 64 || m.count({u[q], v[q]})) ++m[{u[q], v[q]}];
                        }
                        if (isBad) {
                            ++bad; ++run;
                            if (printed < 6) {
                                printf("    bad ray %7d (px %4d,%3d, lane %2d): optix prim %08x t %-10g | ttu word %08x t %-10g u %08x v %08x\n", q, q % W, q / W, q % 32,
                                       rh[q], rd[q], h[q], d[q], u[q], v[q]);
                                ++printed;
                            }
                        } else if (run) {
                            ++runs; runLen.push_back(run); maxRun = std::max(maxRun, run);
                            runs32 += run >= 32; aligned += ((q - run) % 32 == 0);
                            run = 0;
                        }
                    }
                    badTotal += bad; badPasses += bad > 0;
                }
                if (s == 0) {  // a genuine miss for comparison, and which triangles the bad rays should have hit
                    for (int q = 0; q < N; ++q) if (rh[q] == 0xffffffffu && h[q] == 0xffffffffu) {
                        printf("    genuine miss %d: ttu word %08x t %08x u %08x v %08x\n", q, h[q], *(uint32_t*)&d[q], u[q], v[q]); break; }
                }
                if (s == 0)
                    for (auto* pm : {&wBad, &wMiss, &wHit}) {
                        std::vector<std::pair<long long, std::pair<uint32_t, uint32_t>>> top;
                        for (auto& kv : *pm) top.push_back({kv.second, kv.first});
                        std::sort(top.rbegin(), top.rend());
                        printf("    %s words 3,4:", pm == &wBad ? "BAD  " : pm == &wMiss ? "miss " : "hit  ");
                        for (size_t t = 0; t < top.size() && t < 6; ++t) printf("  %08x %08x x%lld", top[t].second.first, top[t].second.second, top[t].first);
                        printf("%s\n", top.size() > 6 ? "  ..." : "");
                    }
                std::sort(runLen.begin(), runLen.end());
                printf("    retried %lld rays in %lld rounds so far\n", retriedRays, retryRounds);
                printf("%-17s %s rays: %d passes, %d with bad rays, %lld bad rays total; %d runs (median %d, max %d rays), %d runs start on a warp boundary, %d runs >= 32\n",
                       bvh[b].name, s ? "shadow" : "camera", diffReps, badPasses, badTotal, runs, runLen.empty() ? 0 : runLen[runLen.size() / 2], maxRun, aligned, runs32);
            }
        }
        return 0;
    }

    printf("\nkeys: 1 PLOC  2 fast build  3 fast trace   O TTU kernel / OptiX   S shadows   R unfinished-ray retry   Space pause\n"
           "      + / - speed   Left / Right step   Esc quit\n");
    float3 sun = make_float3(0.35f, 0.8f, 0.3f);
    { const float l = 1 / std::sqrt(sun.x * sun.x + sun.y * sun.y + sun.z * sun.z); sun.x *= l; sun.y *= l; sun.z *= l; }
    int cur = shotBvh;
    bool optix = shotOptix, shadows = true, paused = shotPath.size() > 0;
    double speed = 5.0, pos = shotPos;  // keyframes per second; position along the path in keyframes
    double emaTrace = 0, emaFrame = 0;
    cudaEvent_t t0, t1, t2;
    CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1)); CK(cudaEventCreate(&t2));
    auto last = std::chrono::steady_clock::now();
    double titleTimer = 0;
    const int K = (int)P.size();
    while (!g_quit) {
        MSG msg;
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) { TranslateMessage(&msg); DispatchMessageA(&msg); }
        for (int k : g_keys) {
            if (k == '1' || k == '2' || k == '3') cur = k - '1';
            else if (k == 'O') optix = !optix;
            else if (k == 'S') shadows = !shadows;
            else if (k == 'R') retry = !retry;
            else if (k == VK_SPACE) paused = !paused;
            else if (k == '+' || k == VK_ADD || k == VK_OEM_PLUS) speed = std::min(speed * 1.25, 60.0);
            else if (k == '-' || k == VK_SUBTRACT || k == VK_OEM_MINUS) speed = std::max(speed / 1.25, 0.25);
            else if (k == VK_RIGHT) pos += 1;
            else if (k == VK_LEFT) pos -= 1;
            else if (k == VK_ESCAPE) g_quit = true;
        }
        g_keys.clear();
        const auto now = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double>(now - last).count();
        last = now;
        if (!paused) pos += dt * speed;
        pos = std::fmod(pos, (double)K); if (pos < 0) pos += K;

        // camera: Catmull-Rom through the eye keyframes, forward interpolated and renormalized
        const int i1 = (int)pos, i0 = (i1 + K - 1) % K, i2 = (i1 + 1) % K, i3 = (i1 + 2) % K;
        const float u = (float)(pos - i1), u2 = u * u, u3 = u2 * u;
        const V3 e = (P[i1] * 2 + (P[i2] - P[i0]) * u + (P[i0] * 2 - P[i1] * 5 + P[i2] * 4 - P[i3]) * u2 + (P[i1] * 3 - P[i0] - P[i2] * 3 + P[i3]) * u3) * 0.5f;
        const V3 fw = norm(F[i1] * (1 - u) + F[i2] * u);
        const V3 rt = norm(cross(fw, {0, 1, 0})), up = cross(rt, fw);
        Cam c{{e.x, e.y, e.z}, {fw.x, fw.y, fw.z}, {rt.x, rt.y, rt.z}, {up.x, up.y, up.z}, std::tan(0.5f * 70.0f * 3.14159265f / 180.0f), (float)W / H, 4 * diag};

        const uint32_t primMask = optix ? 0xffffffffu : 0x0fffffffu;
        cameraRays<<<(N + 255) / 256, 256>>>(dRays, c, W, H);
        CK(cudaEventRecord(t0));
        trace(cur, optix, 0);
        CK(cudaEventRecord(t1));
        if (shadows) {
            shadowRays<<<(N + 255) / 256, 256>>>(dRays, dHit, dDist, N, primMask, dVerts, sun, 1e-5f * diag, 4 * diag, dShRays);
            trace(cur, optix, 1);
        }
        CK(cudaEventRecord(t2));
        shade<<<(N + 255) / 256, 256>>>(dRays, dHit, dDist, dShHit, N, primMask, dVerts, sun, std::log(0.004f * diag + 1), std::log(0.35f * diag + 1), shadows, dPx);
        CK(cudaMemcpy(hPx, dPx, (size_t)N * 4, cudaMemcpyDeviceToHost));
        if (shotPath.size()) {
            FILE* fo = fopen(shotPath.c_str(), "wb");
            if (!fo) { fprintf(stderr, "cannot write %s\n", shotPath.c_str()); return 1; }
            fprintf(fo, "P6\n%d %d\n255\n", W, H);
            for (int k = 0; k < N; ++k) { const uint8_t rgb[3] = {(uint8_t)(hPx[k] >> 16), (uint8_t)(hPx[k] >> 8), (uint8_t)hPx[k]}; fwrite(rgb, 1, 3, fo); }
            fclose(fo);
            printf("wrote %s\n", shotPath.c_str());
            return 0;
        }
        SetDIBitsToDevice(hdc, 0, 0, W, H, 0, 0, 0, H, hPx, &bmi, DIB_RGB_COLORS);

        float msPrim = 0, msShadow = 0;
        CK(cudaEventElapsedTime(&msPrim, t0, t1));
        if (shadows) CK(cudaEventElapsedTime(&msShadow, t1, t2));
        const double a = 0.1;
        emaTrace = emaTrace ? emaTrace * (1 - a) + (msPrim + msShadow) * a : msPrim + msShadow;
        emaFrame = emaFrame ? emaFrame * (1 - a) + dt * 1000 * a : dt * 1000;
        titleTimer += dt;
        if (titleTimer > 0.2) {
            titleTimer = 0;
            char t[256];
            char rt[64] = "";
            if (!optix) snprintf(rt, sizeof rt, "  |  retry %s (%lld rays so far)", retry ? "on" : "OFF", retriedRays);
            snprintf(t, sizeof t, "flyby  |  [%d] %s via %s  |  trace %.2f ms (camera %.2f + shadow %.2f)  |  %.0f fps  |  %s%s%s",
                     cur + 1, bvh[cur].name, optix ? "OptiX" : "TTU kernel", emaTrace, msPrim, msShadow, 1000.0 / emaFrame,
                     shadows ? "shadows on" : "shadows off", rt, paused ? "  |  PAUSED" : "");
            SetWindowTextA(hwnd, t);
        }
    }
    return 0;
}
