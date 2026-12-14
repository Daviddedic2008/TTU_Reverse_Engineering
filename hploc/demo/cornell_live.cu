// Live Cornell box: three mirror dragons and an orbiting sphere light, path traced with the OptiX SDK
// path tracer (bench/pt_cornell.cu built with -DCUBE_LIGHT). The light cube is geometry, so the
// whole BVH (~2.6M triangles) is rebuilt with H-PLOC every frame.
//
//   nvcc --optix-ir -arch=compute_89 -DCUBE_LIGHT -use_fast_math -I<OptiX>/include -I<OptiX>/SDK -I<OptiX>/SDK/cuda
//        -I<OptiX>/SDK/support -I<OptiX>/SDK/optixPathTracer bench/pt_cornell.cu -o pt_cube.optixir
//   nvcc -O3 -std=c++17 -arch=sm_89 -I<OptiX>/include -I<OptiX>/SDK -I<OptiX>/SDK/support -I<OptiX>/SDK/optixPathTracer
//        demo/cornell_live.cu hploc_builder.cu -o cornell_live.exe -lcuda -luser32 -lgdi32
//   cornell_live <cornell_dragons.bin>     (e.g. ../scenes/cornell_simple.bin from demo/mkcornell_simple.py; needs <scene>.mat and pt_cube.optixir in the working dir)
// Each displayed frame is a fresh average of 20 launches; the light loops in position and colour every 8 s.
// Keys: Space pause light, +/- spp per launch, Esc quit.
#include <windows.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <sutil/vec_math.h>
#include <optixPathTracer.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include "../hploc_builder.hpp"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#define OX(x) do { OptixResult r_ = (x); if (r_ != OPTIX_SUCCESS) { fprintf(stderr, "%s:%d optix %d\n", __FILE__, __LINE__, (int)r_); exit(1); } } while (0)

template <class T> struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Rec { char h[OPTIX_SBT_RECORD_HEADER_SIZE]; T d; };
static bool gKeys[256];
static LRESULT CALLBACK wndProc(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_DESTROY) { PostQuitMessage(0); return 0; }
    if (m == WM_KEYDOWN && w < 256) gKeys[w] = true;
    return DefWindowProcA(h, m, w, l);
}
// RGBA (bottom-up rows from the SDK raygen) -> BGRA for GDI
__global__ void toBgra(const uchar4* in, uint32_t* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const uchar4 c = in[i]; out[i] = (uint32_t)c.z | ((uint32_t)c.y << 8) | ((uint32_t)c.x << 16); }
}
// objects bob: vertex = rest + (0, amp * (0.5 - 0.5 cos(phase)), 0), phase per object; walls stay put
constexpr int kMaxObj = 8;
struct Bob { uint32_t first[kMaxObj + 1]; float phase[kMaxObj], ax[kMaxObj], ay[kMaxObj]; int count; };  // ax: side-to-side, ay: bob up
__global__ void bobObjects(const float* rest, float* v3, float4* v4, Bob b) {
    const uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x, tri = vi / 3;
    if (tri < b.first[0] || tri >= b.first[b.count]) return;
    int o = 0;
    while (tri >= b.first[o + 1]) ++o;
    const float x = rest[vi * 3] + b.ax[o] * sinf(b.phase[o]);
    const float y = rest[vi * 3 + 1] + b.ay[o] * (0.5f - 0.5f * cosf(b.phase[o]));
    v3[vi * 3] = x; v3[vi * 3 + 1] = y; v4[vi].x = x; v4[vi].y = y;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: cornell_live <cornell_dragons.bin> [spp]\n"); return 1; }

    // scene + materials; the SDK ceiling light becomes a white panel, the light sphere appended
    std::vector<float> v;
    { std::ifstream f(argv[1], std::ios::binary); std::string b((std::istreambuf_iterator<char>(f)), {}); v.resize(b.size() / 4); memcpy(v.data(), b.data(), b.size()); }
    const uint32_t n0 = (uint32_t)(v.size() / 9), n = n0;
    std::vector<uint8_t> mat(n, 0);
    { FILE* fm = fopen((std::string(argv[1]) + ".mat").c_str(), "rb"); if (!fm) { fprintf(stderr, "no .mat\n"); return 1; } fread(mat.data(), 1, n0, fm); fclose(fm); }
    v.resize((size_t)n * 9, 0.f);
    std::vector<float4> v4((size_t)n * 3);
    for (size_t i = 0; i < (size_t)n * 3; ++i) v4[i] = make_float4(v[i * 3], v[i * 3 + 1], v[i * 3 + 2], (float)mat[i / 3]);
    float* dV; float4* dV4;
    CK(cudaMalloc((void**)&dV, v.size() * 4)); CK(cudaMemcpy(dV, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc((void**)&dV4, v4.size() * 16)); CK(cudaMemcpy(dV4, v4.data(), v4.size() * 16, cudaMemcpyHostToDevice));
    // object ranges (from <scene>.parts) and a device copy of the rest positions
    Bob bob{}; float* dRest;
    {
        std::vector<uint32_t> parts(kMaxObj + 1, 0);
        FILE* fp = fopen((std::string(argv[1]) + ".parts").c_str(), "rb");
        if (!fp) { fprintf(stderr, "no .parts\n"); return 1; }
        const size_t np = fread(parts.data(), 4, kMaxObj + 1, fp); fclose(fp);
        bob.count = (int)np - 1; bob.first[0] = parts[0];
        for (int o = 0; o < bob.count; ++o) bob.first[o + 1] = bob.first[o] + parts[o + 1];
        CK(cudaMalloc((void**)&dRest, v.size() * 4)); CK(cudaMemcpy(dRest, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    }

    // OptiX: context, one fast-build GAS for its header, the path tracer pipeline
    CK(cudaFree(nullptr)); OX(optixInit());
    OptixDeviceContext octx; OX(optixDeviceContextCreate(0, nullptr, &octx));
    std::vector<uint8_t> hdr; uint64_t handleLow;
    {
        CUdeviceptr dv = (CUdeviceptr)dV; uint32_t gf = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
        OptixBuildInput bi{}; bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3; bi.triangleArray.numVertices = n * 3;
        bi.triangleArray.vertexBuffers = &dv; bi.triangleArray.flags = &gf; bi.triangleArray.numSbtRecords = 1;
        OptixAccelBuildOptions ao{}; ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_BUILD; ao.operation = OPTIX_BUILD_OPERATION_BUILD;
        OptixAccelBufferSizes bs{}; OX(optixAccelComputeMemoryUsage(octx, &ao, &bi, 1, &bs));
        CUdeviceptr tmp, gas; OptixTraversableHandle h;
        CK(cudaMalloc((void**)&tmp, bs.tempSizeInBytes)); CK(cudaMalloc((void**)&gas, bs.outputSizeInBytes));
        OX(optixAccelBuild(octx, 0, &ao, &bi, 1, tmp, bs.tempSizeInBytes, gas, bs.outputSizeInBytes, &h, nullptr, 0));
        CK(cudaDeviceSynchronize());
        uint32_t rootOff; CK(cudaMemcpy(&rootOff, (void*)(gas + 0x20), 4, cudaMemcpyDeviceToHost));
        hdr.resize(rootOff); CK(cudaMemcpy(hdr.data(), (void*)gas, rootOff, cudaMemcpyDeviceToHost));
        handleLow = h - gas;
        CK(cudaFree((void*)tmp)); CK(cudaFree((void*)gas));
    }
    OptixPipeline pipe; OptixShaderBindingTable sbt{};
    {
        std::ifstream f("pt_cube.optixir", std::ios::binary);
        std::string ir((std::istreambuf_iterator<char>(f)), {});
        if (ir.empty()) { fprintf(stderr, "cannot read pt_cube.optixir\n"); return 1; }
        OptixPayloadType pt{}; pt.numPayloadValues = sizeof(radiancePayloadSemantics) / 4; pt.payloadSemantics = radiancePayloadSemantics;
        OptixModuleCompileOptions mo{}; mo.numPayloadTypes = 1; mo.payloadTypes = &pt;
        OptixPipelineCompileOptions po{}; po.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        po.numAttributeValues = 2; po.pipelineLaunchParamsVariableName = "params"; po.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
        OptixModule m; OX(optixModuleCreate(octx, &mo, &po, ir.data(), ir.size(), nullptr, nullptr, &m));
        OptixProgramGroupDesc d[3] = {};
        d[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN; d[0].raygen.module = m; d[0].raygen.entryFunctionName = "__raygen__rg";
        d[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS; d[1].miss.module = m; d[1].miss.entryFunctionName = "__miss__radiance";
        d[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP; d[2].hitgroup.moduleCH = m; d[2].hitgroup.entryFunctionNameCH = "__closesthit__radiance";
        OptixProgramGroupOptions go{}; OptixProgramGroup g[3];
        OX(optixProgramGroupCreate(octx, d, 3, &go, nullptr, nullptr, g));
        OptixPipelineLinkOptions lo{}; lo.maxTraceDepth = 2;
        OX(optixPipelineCreate(octx, &po, &lo, g, 3, nullptr, nullptr, &pipe));
        OX(optixPipelineSetStackSize(pipe, 0, 0, 16 * 1024, 1));
        Rec<char> rg; Rec<MissData> ms; Rec<HitGroupData> hg;
        OX(optixSbtRecordPackHeader(g[0], &rg)); OX(optixSbtRecordPackHeader(g[1], &ms)); OX(optixSbtRecordPackHeader(g[2], &hg));
        ms.d.bg_color = make_float4(0.f); hg.d.vertices = dV4; hg.d.diffuse_color = make_float3(0.8f); hg.d.emission_color = make_float3(0.f);
        CUdeviceptr r[3];
        CK(cudaMalloc((void**)&r[0], sizeof rg)); CK(cudaMemcpy((void*)r[0], &rg, sizeof rg, cudaMemcpyHostToDevice));
        CK(cudaMalloc((void**)&r[1], sizeof ms)); CK(cudaMemcpy((void*)r[1], &ms, sizeof ms, cudaMemcpyHostToDevice));
        CK(cudaMalloc((void**)&r[2], sizeof hg)); CK(cudaMemcpy((void*)r[2], &hg, sizeof hg, cudaMemcpyHostToDevice));
        sbt.raygenRecord = r[0];
        sbt.missRecordBase = r[1]; sbt.missRecordStrideInBytes = sizeof ms; sbt.missRecordCount = 1;
        sbt.hitgroupRecordBase = r[2]; sbt.hitgroupRecordStrideInBytes = sizeof hg; sbt.hitgroupRecordCount = 1;
    }

    // H-PLOC, wrapped behind the GAS header (size, leaf section, complets, self address patched per build)
    ttu::HplocOptions opt; opt.outputBytesPerTri = 96.0f;
    ttu::HplocBuilder hb(n, opt);
    const size_t rootOff = hdr.size(), maxBytes = (size_t)(96.0 * n) + (1 << 20);
    CUdeviceptr gasBuf; CK(cudaMalloc((void**)&gasBuf, rootOff + maxBytes));
    const OptixTraversableHandle handle = gasBuf + handleLow;
    auto rebuild = [&] {
        hb.build(dV, n);
        const size_t used = hb.usedBytes();
        const uint32_t total = (uint32_t)(rootOff + used), ro = (uint32_t)rootOff, complets = hb.completCount();
        const uint64_t self = gasBuf;
        memcpy(&hdr[0x08], &total, 4); memcpy(&hdr[0x10], &ro, 4); memcpy(&hdr[0x58], &complets, 4); memcpy(&hdr[0xd0], &self, 8);
        CK(cudaMemcpyAsync((void*)gasBuf, hdr.data(), rootOff, cudaMemcpyHostToDevice));
        CK(cudaMemcpyAsync((void*)(gasBuf + rootOff), hb.bvh(), used, cudaMemcpyDeviceToDevice));
    };

    // window
    const int W = 1280, H = 720, N = W * H;
    WNDCLASSA wc{}; wc.lpfnWndProc = wndProc; wc.hInstance = GetModuleHandleA(nullptr); wc.lpszClassName = "cornell"; wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    RegisterClassA(&wc);
    const DWORD style = (WS_OVERLAPPEDWINDOW & ~WS_THICKFRAME & ~WS_MAXIMIZEBOX) | WS_VISIBLE;
    RECT rc{0, 0, W, H}; AdjustWindowRect(&rc, style, FALSE);
    HWND hwnd = CreateWindowA("cornell", "cornell", style, CW_USEDEFAULT, CW_USEDEFAULT, rc.right - rc.left, rc.bottom - rc.top, nullptr, nullptr, wc.hInstance, nullptr);
    HDC hdc = GetDC(hwnd);
    BITMAPINFO bmi{}; bmi.bmiHeader.biSize = sizeof bmi.bmiHeader; bmi.bmiHeader.biWidth = W; bmi.bmiHeader.biHeight = H;  // bottom-up
    bmi.bmiHeader.biPlanes = 1; bmi.bmiHeader.biBitCount = 32; bmi.bmiHeader.biCompression = BI_RGB;

    Params P{};
    P.width = W; P.height = H;
    const float th = tanf(0.5f * 35.f * 3.14159265f / 180.f);
    P.eye = make_float3(278.f, 273.f, -900.f); P.W = make_float3(0, 0, 1); P.V = make_float3(0, th, 0); P.U = make_float3(-th * W / H, 0, 0);
    // the SDK's ceiling light: fixed place and luminance, only its colour changes
    P.light.corner = make_float3(343.0f, 548.5f, 227.0f); P.light.v1 = make_float3(0, 0, 105.0f); P.light.v2 = make_float3(-130.0f, 0, 0);
    P.light.normal = normalize(cross(P.light.v1, P.light.v2));
    P.handle = handle;
    CK(cudaMalloc((void**)&P.accum_buffer, (size_t)N * 16)); CK(cudaMalloc((void**)&P.frame_buffer, (size_t)N * 4));
    constexpr int kSub = 64;  // most launches per displayed frame (ring size); the live count is nSub  // launch-parameter ring (synchronised every kSub launches)
    CUdeviceptr dP; CK(cudaMalloc((void**)&dP, kSub * sizeof P));
    uint32_t *dPx, *hPx; CK(cudaMalloc((void**)&dPx, (size_t)N * 4)); CK(cudaMallocHost((void**)&hPx, (size_t)N * 4));
    cudaEvent_t e[3]; for (auto& x : e) CK(cudaEventCreate(&x));

    // interactive: every displayed frame is a fresh average of kSub launches (no blending across frames)
    auto hue = [](double u) {  // fully saturated hue wheel, u in [0, 1)
        const double h = 6.0 * (u - std::floor(u));
        const float x = (float)(1.0 - std::fabs(std::fmod(h, 2.0) - 1.0));
        const int k = (int)h;
        return k == 0 ? make_float3(1, x, 0) : k == 1 ? make_float3(x, 1, 0) : k == 2 ? make_float3(0, 1, x)
             : k == 3 ? make_float3(0, x, 1) : k == 4 ? make_float3(x, 0, 1) : make_float3(1, 0, x);
    };
    constexpr double kPeriod = 8.0;  // seconds per light loop (position and colour loop together)
    bool paused = false;
    int spp = 1, nSub = 16;  // live: nSub launches x spp samples per displayed frame
    double t = 0, fpsAcc = 0, bAcc = 0, rAcc = 0; int fpsN = 0;
    unsigned frame = 0, accumBase = 0, accumN = 0;  // paused: progressive average of up to kAccum launches
    constexpr unsigned kAccum = 2048;
    auto last = std::chrono::steady_clock::now();
    for (MSG msg;;) {
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) { if (msg.message == WM_QUIT) return 0; TranslateMessage(&msg); DispatchMessageA(&msg); }
        if (gKeys[VK_ESCAPE]) return 0;
        if (gKeys[VK_SPACE]) {
            paused = !paused;
            frame = (frame / (kAccum * 5) + 1) * (kAccum * 5);  // multiple of kAccum and kSub (lcm 10240): clean reset either way
            accumBase = frame; accumN = 0;
        }
        if (gKeys[VK_OEM_PLUS] || gKeys[VK_ADD]) spp = std::min(64, spp * 2);
        if (gKeys[VK_OEM_MINUS] || gKeys[VK_SUBTRACT]) spp = std::max(1, spp / 2);
        if (gKeys[VK_OEM_6]) { nSub = std::min(kSub, nSub * 2); frame = (frame / 10240u + 1) * 10240u; }  // ]  (10240: multiple of every nSub)
        if (gKeys[VK_OEM_4]) { nSub = std::max(1, nSub / 2); frame = (frame / 10240u + 1) * 10240u; }     // [
        memset(gKeys, 0, sizeof gKeys);
        const auto now = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double>(now - last).count(); last = now;
        if (!paused) t += dt;
        const double u = t / kPeriod;
        CK(cudaEventRecord(e[0]));
        if (!paused || accumN == 0) {
            for (int o = 0; o < bob.count; ++o) bob.phase[o] = (float)(6.283185307179586 * u * (o % 2 ? 2 : 1) + 2.1 * o);
            for (int o = 0; o < bob.count; ++o) { const bool slide = o == 2; bob.ax[o] = slide ? 150.f : 0.f; bob.ay[o] = slide ? 0.f : 110.f; }  // torus slides sideways
            bobObjects<<<(n * 3 + 255) / 256, 256>>>(dRest, dV, dV4, bob);
            rebuild();
        }
        CK(cudaEventRecord(e[1]));
        {   // constant warm light, fixed luminance
            const float3 h = make_float3(1.0f, 0.78f, 0.52f);  // constant warm white (~3200 K)
            const float lum = 0.2126f * h.x + 0.7152f * h.y + 0.0722f * h.z;
            P.light.emission = h * (13.f / lum);
        }
        P.samples_per_launch = (unsigned)spp | ((paused ? kAccum : (unsigned)nSub) << 8);  // spp | accumulation cycle << 8
        const int launches = paused ? (int)std::min<unsigned>(kSub, kAccum - accumN) : nSub;
        for (int k = 0; k < launches; ++k) {
            P.subframe_index = paused ? accumBase + accumN++ : frame++;  // global count: fresh seeds; the shader resets at multiples of kSub
            CK(cudaMemcpyAsync((void*)(dP + k * sizeof P), &P, sizeof P, cudaMemcpyHostToDevice));
            OX(optixLaunch(pipe, 0, dP + k * sizeof P, sizeof P, &sbt, W, H, 1));
        }
        CK(cudaEventRecord(e[2]));
        toBgra<<<(N + 255) / 256, 256>>>(P.frame_buffer, dPx, N);
        CK(cudaMemcpy(hPx, dPx, (size_t)N * 4, cudaMemcpyDeviceToHost));
        StretchDIBits(hdc, 0, 0, W, H, 0, 0, W, H, hPx, &bmi, DIB_RGB_COLORS, SRCCOPY);
        if (const char* shot = getenv("CORNELL_SHOT"); shot && t > 1.0) {  // debug: save the frame (PPM) and quit
            FILE* fo = fopen(shot, "wb"); fprintf(fo, "P6\n%d %d\n255\n", W, H);
            for (int y = H - 1; y >= 0; --y) for (int x = 0; x < W; ++x) { const uint32_t q = hPx[(size_t)y * W + x]; fputc(q >> 16 & 255, fo); fputc(q >> 8 & 255, fo); fputc(q & 255, fo); }
            fclose(fo);
            float bm, rm; CK(cudaEventElapsedTime(&bm, e[0], e[1])); CK(cudaEventElapsedTime(&rm, e[1], e[2]));
            printf("last frame: rebuild %.2f ms, path trace %.2f ms (%d x %d spp), frame %.1f ms\n", bm, rm, nSub, spp, dt * 1e3);
            return 0;
        }
        float bm, rm; CK(cudaEventElapsedTime(&bm, e[0], e[1])); CK(cudaEventElapsedTime(&rm, e[1], e[2]));
        fpsAcc += dt; bAcc += bm; rAcc += rm; ++fpsN;
        if (fpsAcc > 0.5) {
            char title[256];
            snprintf(title, sizeof title, "Cornell live | %.0f fps | H-PLOC rebuild %.2f ms (%u tris) | path trace %.1f ms (%d x %d spp) | %s %u/%u | Space pause, +/- spp, [ ] launches",
                     fpsN / fpsAcc, bAcc / fpsN, n, rAcc / fpsN, nSub, spp, paused ? (accumN < kAccum ? "paused, accumulating" : "paused, converged") : "moving", paused ? accumN : 0u, kAccum);
            SetWindowTextA(hwnd, title);
            fpsAcc = bAcc = rAcc = 0; fpsN = 0;
        }
    }
}
