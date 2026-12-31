// QPLOC builder vs OptiX fast build: build time, then RT-core trace time of both trees.
//
//   bench <scene.bin | scene.raw> <patched.cubin> [rays=1048576] [--qploc | --fploc] [--indexed] [--overlap w] [--fasttrace] [--order BTP] [--views file [--flyhot laps [--optix]]] [--bounces B] [--suite seed]
//         [--cam ex ey ez tx ty tz ux uy uz fov | --views file [--depth dir]]
//
// Scenes: .bin = float32, 9 per triangle; otherwise text, 9 numbers per line. Ray sets: ortho (a
// grid of parallel rays along the longest axis) and camera (a pinhole, 70 degree FOV inside the
// front face, or --cam), or one set per line of --views ("name ex ey ez fx fy fz ux uy uz fovY").
// --depth writes each set's reference hit distances (float32, -1 = miss).
//
// Both trees are traced by the same EOSS-patched TTU kernel (ttu_bvh_trace), so trace times
// compare trees, not OptiX's pipeline. Timing: CUDA events, work submitted at once
// (cudaStreamQuery, see Timer); before every timed launch the L2 is flushed with a 256 MB memset.
// Builds: median of 10 after a warm-up; traces: median of 20, interleaved. "differ" counts rays
// whose hit or t differs from OptiX's tree.
//
//   nvcc -O3 -std=c++17 -arch=sm_89 -I"<OptiX SDK>/include" bench/bench.cu qploc_builder.cu -o bench.exe -lcuda -ladvapi32
//   Linux: remote/build.sh
#define NOMINMAX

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
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_map>

#include "../qploc_builder.hpp"
#include "../optix_vertex16.cuh"
#include <sutil/vec_math.h>
#include <optixPathTracer.h>  // OptiX SDK sample (Params, HitGroupData, payload semantics); -I<SDK>/SDK/optixPathTracer

#ifndef _WIN32
#define _ftelli64 ftello
#endif

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)
#define CU(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_; cuGetErrorName(r_, &s_); \
    fprintf(stderr, "CU %s: %s\n", #x, s_); exit(2); } } while (0)
#define OX(x) do { OptixResult r_ = (x); if (r_ != OPTIX_SUCCESS) { \
    fprintf(stderr, "OptiX %s: %s\n", #x, optixGetErrorName(r_)); exit(2); } } while (0)

struct View { std::string name; float e[3], f[3], u[3], fov; };  // eye, forward, up, vertical FOV
struct Rays { std::string name; std::vector<float> data; };       // 8 floats per ray: o, tmin, d, tmax

static std::vector<View> loadViews(const std::string& path) {
    std::vector<View> out;
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream in(line);
        View v;
        if (in >> v.name >> v.e[0] >> v.e[1] >> v.e[2] >> v.f[0] >> v.f[1] >> v.f[2] >> v.u[0] >> v.u[1] >> v.u[2] >> v.fov) out.push_back(v);
    }
    return out;
}

static std::vector<float> loadScene(const std::string& name) {
    std::vector<float> v;
    if (name.size() > 4 && name.substr(name.size() - 4) == ".bin") {
        FILE* fb = fopen(name.c_str(), "rb");
        if (!fb) { fprintf(stderr, "cannot open %s\n", name.c_str()); exit(1); }
        fseek(fb, 0, SEEK_END);
        const long long bytes = _ftelli64(fb);
        fseek(fb, 0, SEEK_SET);
        v.resize((size_t)(bytes / 36) * 9);
        if (fread(v.data(), 4, v.size(), fb) != v.size()) { fprintf(stderr, "short read %s\n", name.c_str()); exit(1); }
        fclose(fb);
        return v;
    }
    std::ifstream f(name);
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream in(line);
        float t[9];
        if (in >> t[0] >> t[1] >> t[2] >> t[3] >> t[4] >> t[5] >> t[6] >> t[7] >> t[8]) v.insert(v.end(), t, t + 9);
    }
    return v;
}

static float g_jit[2] = {0.5f, 0.5f};  // where in its pixel a camera ray goes (--suite: by seed)
static void normalize(float* x) { const float l = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]); for (int k = 0; k < 3; ++k) x[k] /= l; }

// Pinhole camera, square image of side x side: eye e, forward f, up hint up, vertical FOV in degrees.
static void pinhole(std::vector<float>& out, const float e[3], const float fwd[3], const float up[3], float fov, int side, float tmax) {
    float f[3] = {fwd[0], fwd[1], fwd[2]};
    normalize(f);
    float r[3] = {f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]};
    normalize(r);
    const float u[3] = {r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]};
    const float th = std::tan(0.5f * fov * 3.14159265f / 180.0f);
    for (int j = 0; j < side; ++j)
        for (int i = 0; i < side; ++i) {
            const float x = ((i + g_jit[0]) / side * 2 - 1) * th, y = (1 - (j + g_jit[1]) / side * 2) * th;
            float d[3] = {f[0] + x * r[0] + y * u[0], f[1] + x * r[1] + y * u[1], f[2] + x * r[2] + y * u[2]};
            normalize(d);
            out.insert(out.end(), {e[0], e[1], e[2], 0.0f, d[0], d[1], d[2], tmax});
        }
}

static std::vector<Rays> makeRays(const std::vector<float>& v, int nrays, const std::vector<View>& views, const float* cam) {
    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
    for (size_t i = 0; i < v.size(); ++i) { lo[i % 3] = std::min(lo[i % 3], v[i]); hi[i % 3] = std::max(hi[i % 3], v[i]); }
    float ext[3], c[3];
    for (int a = 0; a < 3; ++a) { ext[a] = hi[a] - lo[a]; c[a] = 0.5f * (lo[a] + hi[a]); }
    const float diag = std::sqrt(ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]), tmax = 4 * diag;
    const int side = (int)std::sqrt((double)nrays);
    std::vector<Rays> out;
    if (!views.empty()) {
        for (const View& w : views) {
            const float dist = std::sqrt((w.e[0] - c[0]) * (w.e[0] - c[0]) + (w.e[1] - c[1]) * (w.e[1] - c[1]) + (w.e[2] - c[2]) * (w.e[2] - c[2]));
            out.push_back({w.name, {}});
            pinhole(out.back().data, w.e, w.f, w.u, w.fov, side, dist + 2 * diag);  // crosses the box from any eye
        }
        return out;
    }
    const int ax = ext[0] >= ext[1] && ext[0] >= ext[2] ? 0 : ext[1] >= ext[2] ? 1 : 2;  // look along the longest axis
    const int ua = ax == 1 ? 2 : 1, ra = 3 - ax - ua;                                   // up and right axes
    out.push_back({"ortho", {}});  // a side x side grid of parallel rays covering the box's cross-section
    for (int j = 0; j < side; ++j)
        for (int i = 0; i < side; ++i) {
            float o[3];
            o[ax] = lo[ax] - 0.01f * ext[ax];
            o[ra] = lo[ra] + (i + 0.5f) / side * ext[ra];
            o[ua] = lo[ua] + (j + 0.5f) / side * ext[ua];
            out.back().data.insert(out.back().data.end(), {o[0], o[1], o[2], 0.0f, (float)(ax == 0), (float)(ax == 1), (float)(ax == 2), tmax});
        }
    out.push_back({"camera", {}});  // path-tracer primary rays
    if (cam) {
        const float f[3] = {cam[3] - cam[0], cam[4] - cam[1], cam[5] - cam[2]};
        pinhole(out.back().data, cam, f, cam + 6, cam[9], side, tmax);
    } else {  // 70 degree FOV, eye near the box's front face, looking along the longest axis
        const float t = std::tan(35.0f * 3.14159265f / 180.0f);
        for (int j = 0; j < side; ++j)
            for (int i = 0; i < side; ++i) {
                float o[3] = {c[0], c[1], c[2]}, d[3];
                o[ax] = c[ax] - 0.45f * ext[ax];
                d[ax] = 1;
                d[ra] = ((i + 0.5f) / side * 2 - 1) * t;
                d[ua] = ((j + 0.5f) / side * 2 - 1) * t;
                normalize(d);
                out.back().data.insert(out.back().data.end(), {o[0], o[1], o[2], 0.0f, d[0], d[1], d[2], tmax});
            }
    }
    return out;
}

struct Timer {
    cudaEvent_t a, b;
    Timer() { CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); }
    void start() { CK(cudaEventRecord(a)); }
    // cudaStreamQuery submits the queued work at once: under Windows WDDM the driver otherwise
    // batches launches until the synchronizing call and the idle wait lands in the measurement.
    float stop() { (void)cudaStreamQuery(0); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms, a, b)); return ms; }
};

static void* g_flush = nullptr;
static const size_t kFlushBytes = 256u << 20;
static void flushL2() {
    static unsigned k = 0;
    CK(cudaMemsetAsync(g_flush, (int)(++k & 0xff), kFlushBytes));
    CK(cudaDeviceSynchronize());
}
// A laptop GPU drops to a lower clock state when idle; ~150 ms of spinning before each timed
// series brings it back up, so every BVH is timed in the same state.
// Pinhole camera rays on the GPU (same model as pinhole() below): one ray per thread, 8 floats.
struct Cam { float e[3], f[3], r[3], u[3], th, tmax; };
__global__ void pinholeKernel(float* rays, Cam c, int side) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= side * side) return;
    const int i = k % side, j = k / side;
    const float x = ((i + 0.5f) / side * 2 - 1) * c.th, y = (1 - (j + 0.5f) / side * 2) * c.th;
    float d[3] = {c.f[0] + x * c.r[0] + y * c.u[0], c.f[1] + x * c.r[1] + y * c.u[1], c.f[2] + x * c.r[2] + y * c.u[2]};
    const float l = rsqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    float* o = rays + 8 * (size_t)k;
    o[0] = c.e[0]; o[1] = c.e[1]; o[2] = c.e[2]; o[3] = 0.0f;
    o[4] = d[0] * l; o[5] = d[1] * l; o[6] = d[2] * l; o[7] = c.tmax;
}
// Secondary rays from hits (wavefront path tracer step): for every ray that hit, a diffuse bounce ray
// (cosine-weighted about the normal, facing the incoming ray) and, if the surface faces the sun, a
// shadow ray toward it; both start just off the surface and are compacted (atomic counters).
__host__ __device__ inline uint32_t pcg(uint32_t v) { v = v * 747796405u + 2891336453u; v = ((v >> ((v >> 28) + 4)) ^ v) * 277803737u; return (v >> 22) ^ v; }
__device__ __forceinline__ void bounceRay(const float* r, uint32_t hit, float t, const float* tri, float eps, uint32_t id, uint32_t seed, float3& o, float3& nn, float3& w) {
    const float3 d = make_float3(r[4], r[5], r[6]);
    const float3 p = make_float3(r[0] + t * d.x, r[1] + t * d.y, r[2] + t * d.z);
    const float* v = tri + 9 * (size_t)(hit & 0x0fffffffu);
    const float3 e1 = make_float3(v[3] - v[0], v[4] - v[1], v[5] - v[2]), e2 = make_float3(v[6] - v[0], v[7] - v[1], v[8] - v[2]);
    nn = make_float3(e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x);
    float l = rsqrtf(fmaxf(nn.x * nn.x + nn.y * nn.y + nn.z * nn.z, 1e-30f));
    nn = make_float3(nn.x * l, nn.y * l, nn.z * l);
    if (nn.x * d.x + nn.y * d.y + nn.z * d.z > 0) nn = make_float3(-nn.x, -nn.y, -nn.z);  // face the incoming ray
    o = make_float3(p.x + eps * nn.x, p.y + eps * nn.y, p.z + eps * nn.z);
    // bounce: cosine-weighted hemisphere about nn
    uint32_t h = pcg(id ^ pcg(seed));
    const float u1 = (h & 0xffffff) / 16777216.0f; h = pcg(h);
    const float u2 = (h & 0xffffff) / 16777216.0f;
    const float rr = sqrtf(u1), ph = 6.2831853f * u2;
    const float3 a = fabsf(nn.x) > 0.9f ? make_float3(0, 1, 0) : make_float3(1, 0, 0);
    float3 b1 = make_float3(a.y * nn.z - a.z * nn.y, a.z * nn.x - a.x * nn.z, a.x * nn.y - a.y * nn.x);
    l = rsqrtf(b1.x * b1.x + b1.y * b1.y + b1.z * b1.z); b1 = make_float3(b1.x * l, b1.y * l, b1.z * l);
    const float3 b2 = make_float3(nn.y * b1.z - nn.z * b1.y, nn.z * b1.x - nn.x * b1.z, nn.x * b1.y - nn.y * b1.x);
    const float x = rr * cosf(ph), y = rr * sinf(ph), z = sqrtf(fmaxf(0.0f, 1 - u1));
    w = make_float3(x * b1.x + y * b2.x + z * nn.x, x * b1.y + y * b2.y + z * nn.y, x * b1.z + y * b2.z + z * nn.z);
}
__global__ void spawnKernel(const float* rays, const uint32_t* hit, const float* dist, int n, const float* tri, float eps,
                            float3 sun, float tmax, uint32_t seed, float* bounce, float* shadow, int* counts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || hit[i] == 0xffffffffu) return;
    float3 o, nn, w;
    bounceRay(rays + 8 * (size_t)i, hit[i], dist[i], tri, eps, i, seed, o, nn, w);
    float* ob = bounce + 8 * (size_t)atomicAdd(&counts[0], 1);
    ob[0] = o.x; ob[1] = o.y; ob[2] = o.z; ob[3] = 0.0f; ob[4] = w.x; ob[5] = w.y; ob[6] = w.z; ob[7] = tmax;
    if (nn.x * sun.x + nn.y * sun.y + nn.z * sun.z > 0) {
        float* os = shadow + 8 * (size_t)atomicAdd(&counts[1], 1);
        os[0] = o.x; os[1] = o.y; os[2] = o.z; os[3] = 0.0f; os[4] = sun.x; os[5] = sun.y; os[6] = sun.z; os[7] = tmax;
    }
}
// --suite: rays of one kind from every hit (0 bounce, 1 shadow toward L with a 0.3 degree spread, 2 ambient occlusion), each kept with probability keep, appended
// to out (nullptr: only count).
__global__ void suiteKernel(const float* rays, const uint32_t* hit, const float* dist, int n, const float* tri, float eps, int kind, float3 L, float tmax, uint32_t seed, float keep, float* out, int cap, int* count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || hit[i] == 0xffffffffu) return;
    float3 o, nn, w;
    bounceRay(rays + 8 * (size_t)i, hit[i], dist[i], tri, eps, i, seed, o, nn, w);
    if (kind == 1) {
        if (nn.x * L.x + nn.y * L.y + nn.z * L.z <= 0) return;
        w = make_float3(L.x + 0.005f * w.x, L.y + 0.005f * w.y, L.z + 0.005f * w.z);
        const float l = rsqrtf(w.x * w.x + w.y * w.y + w.z * w.z); w = make_float3(w.x * l, w.y * l, w.z * l);
        if (nn.x * w.x + nn.y * w.y + nn.z * w.z <= 0) w = L;
    }
    if (out && (pcg(pcg(i) ^ (seed * 2654435761u)) & 0xffffff) >= keep * 16777216.0f) return;
    const int j = atomicAdd(count, 1);
    if (!out || j >= cap) return;
    float* q = out + 8 * (size_t)j;
    q[0] = o.x; q[1] = o.y; q[2] = o.z; q[3] = 0.0f; q[4] = w.x; q[5] = w.y; q[6] = w.z; q[7] = tmax;
}
// --fan F: F bounce rays from every camera hit. Ray first + j of nHits x F: grouped = all F of a hit side by side, else one per hit, F times over.
__global__ void fanKernel(const float* rays, const uint32_t* hit, const float* dist, const int* list, int nHits, int F, bool grouped, long long first, int n, const float* tri, float eps, float tmax, uint32_t seed, float* out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const long long g = first + j;
    const int i = list[grouped ? g / F : g % nHits], s = (int)(grouped ? g % F : g / nHits);
    float3 o, nn, w;
    bounceRay(rays + 8 * (size_t)i, hit[i], dist[i], tri, eps, i, seed + s, o, nn, w);
    float* q = out + 8 * (size_t)j;
    q[0] = o.x; q[1] = o.y; q[2] = o.z; q[3] = 0.0f; q[4] = w.x; q[5] = w.y; q[6] = w.z; q[7] = tmax;
}
__global__ void compareKernel(const uint32_t* h, const float* t, const uint32_t* rh, const float* rt, int n, int* c) {  // c: hits, wrong
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const bool a = rh[i] != 0xffffffffu, b = h[i] != 0xffffffffu;
    if (b) atomicAdd(c, 1);
    if (a != b || (a && fabsf(rt[i] - t[i]) > 1e-4f * fmaxf(1.0f, fabsf(rt[i])))) atomicAdd(c + 1, 1);
}

// Unfinished-traversal retry (as demos/flyby.cu). The RT core can stop a query early: result slot 0x380 is
// then non-zero and slot 0x300 holds only a partial result. Such rays are traced again from the root.
// c: [0] unfinished rays, [1] unfinished with a triangle index out of range, [2] finished with one.
__global__ void gatherUnfinished(const uint32_t* hit, const uint32_t* s0, const uint32_t* s1, int n, uint32_t nTri, const float* rays, int* c, int* idx, float* out) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const bool bad = hit[k] != 0xffffffffu && (hit[k] & 0x0fffffffu) >= nTri, open = (s0[k] | s1[k]) != 0;
    if (bad) atomicAdd(&c[open ? 1 : 2], 1);
    if (!open) return;
    const int j = atomicAdd(&c[0], 1);
    idx[j] = k;
    for (int q = 0; q < 8; ++q) out[8 * (size_t)j + q] = rays[8 * (size_t)k + q];
}
__global__ void scatterRetried(int m, const int* idx, const uint32_t* h, const uint32_t* d, const uint32_t* r0, const uint32_t* r1,
                               uint32_t* H, uint32_t* D, uint32_t* S0, uint32_t* S1) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < m) { const int k = idx[j]; H[k] = h[j]; D[k] = d[j]; S0[k] = r0[j]; S1[k] = r1[j]; }
}
struct Retry {
    CUfunction fn = nullptr; uint32_t nTri = 0; int cap = 0; bool on = true;
    float* rays = nullptr; uint32_t* o[4] = {}; int *idx = nullptr, *cnt = nullptr;
    long long traced = 0, stopped = 0, badOpen = 0, badDone = 0, left = 0; int maxRounds = 0;
    void launch(unsigned long long root, float* r, void* h, void* d, void* u, void* v, int n) {
        unsigned long long R = root | (0x10000000ull << 32), a1 = (unsigned long long)r, a2 = (unsigned long long)h, a3 = (unsigned long long)d, a4 = (unsigned long long)u, a5 = (unsigned long long)v;
        void* params[] = {&R, &a1, &a2, &a3, &a4, &a5, &n};
        CU(cuLaunchKernel(fn, (n + 31) / 32, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr));
    }
    // after a launch of n rays: finish the unfinished ones; returns how many there were
    int finish(unsigned long long root, float* r, void* h, void* d, uint32_t* u, uint32_t* v, int n) {
        if (n > cap) {
            for (void* p : {(void*)rays, (void*)o[0], (void*)o[1], (void*)o[2], (void*)o[3], (void*)idx, (void*)cnt}) if (p) CK(cudaFree(p));
            cap = n; CK(cudaMalloc((void**)&rays, (size_t)n * 32)); for (auto& p : o) CK(cudaMalloc((void**)&p, (size_t)n * 4)); CK(cudaMalloc((void**)&idx, (size_t)n * 4)); CK(cudaMalloc((void**)&cnt, 12));
        }
        traced += n;
        int first = 0;
        for (int round = 0; ; ++round) {
            int c[3];
            CK(cudaMemset(cnt, 0, 12));
            gatherUnfinished<<<(n + 255) / 256, 256>>>((uint32_t*)h, u, v, n, nTri, r, cnt, idx, rays);
            CK(cudaMemcpy(c, cnt, 12, cudaMemcpyDeviceToHost));
            if (!round) { first = c[0]; stopped += c[0]; badOpen += c[1]; }
            badDone += c[2];
            if (c[2]) {  // diagnosis: what a finished ray with an impossible triangle index looks like, and what a second trace gives
                std::vector<uint32_t> H(n), D(n), U(n), V(n); std::vector<float> Q((size_t)n * 8);
                CK(cudaMemcpy(H.data(), h, (size_t)n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(D.data(), d, (size_t)n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(U.data(), u, (size_t)n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(V.data(), v, (size_t)n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(Q.data(), r, (size_t)n * 32, cudaMemcpyDeviceToHost));
                for (int k = 0; k < n; ++k) if (H[k] != 0xffffffffu && (H[k] & 0x0fffffffu) >= nTri) {
                    float tt; memcpy(&tt, &D[k], 4); const float* q = &Q[(size_t)k * 8];
                    CK(cudaMemcpy(rays, q, 32, cudaMemcpyHostToDevice)); launch(root, rays, o[0], o[1], o[2], o[3], 1); uint32_t h2, d2; CK(cudaMemcpy(&h2, o[0], 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&d2, o[1], 4, cudaMemcpyDeviceToHost)); float t2; memcpy(&t2, &d2, 4);
                    printf("BADINDEX round %d ray %d of %d root %llx: hit %08x t %g status %08x %08x | o %.9g %.9g %.9g tmin %g d %.9g %.9g %.9g tmax %g | traced again: hit %08x t %g\n", round, k, n, root, H[k], tt, U[k], V[k], q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], h2, t2);
                    fflush(stdout);
                }
                CK(cudaMemset(cnt, 0, 12)); gatherUnfinished<<<(n + 255) / 256, 256>>>((uint32_t*)h, u, v, n, nTri, r, cnt, idx, rays);  // rays[] was borrowed
            }
            maxRounds = std::max(maxRounds, round);
            if (!c[0] || !on) break;
            if (round == 16) { left += c[0]; break; }
            launch(root, rays, o[0], o[1], o[2], o[3], c[0]);
            scatterRetried<<<(c[0] + 255) / 256, 256>>>(c[0], idx, o[0], o[1], o[2], o[3], (uint32_t*)h, (uint32_t*)d, u, v);
        }
        return first;
    }
    void report() const { printf("RETRY %s: %lld rays checked, %lld unfinished (%lld of them with a bad triangle index), finished with a bad index %lld, most rounds %d, left unfinished %lld\n", on ? "on" : "OFF", traced, stopped, badOpen, badDone, maxRounds, left); }
};
__global__ void spinKernel(long long cycles) {
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) {}
}
static void warmClocks() {
    static int blocks = 0;
    if (!blocks) { int d = 0; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&blocks, cudaDevAttrMultiProcessorCount, d)); blocks = std::max(64, 4 * blocks); }  // every SM busy
    static bool woken = false;  // the first time, about 2 s of compute and memory traffic: loading a scene leaves the GPU idle, and
    for (int i = 0; i < 12 && !woken; ++i) {  // 0.15 s of spinning left whichever builder was timed first up to 25% slow (dragon)
        spinKernel<<<blocks, 128>>>(300000000ll);
        for (int k = 0; k < 40; ++k) flushL2();
    }
    woken = true;
    spinKernel<<<blocks, 128>>>(300000000ll);
    CK(cudaDeviceSynchronize());
}
static float median(std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

// Median of 10 timed calls after one warm-up, each after an L2 flush.
template <typename F>
static float timeBuild(Timer& tm, F&& build) {
    std::vector<float> ms;
    warmClocks();
    for (int r = 0; r < 11; ++r) {
        flushL2();
        tm.start();
        build();
        const float t = tm.stop();
        if (r) ms.push_back(t);
    }
    return median(ms);
}

struct Tree { std::string name; CUdeviceptr root; float buildMs; std::string note; unsigned long long handle = 0; CUdeviceptr base = 0; };

// --optix: trace through a real OptiX pipeline (bench_rt.cu) instead of the patched TTU kernel.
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
    if (optixModuleCreate(ctx, &mo, &po, ir.data(), ir.size(), log, &ls, &m) != OPTIX_SUCCESS) { fprintf(stderr, "module: %s\n", log); exit(2); }
    OptixProgramGroupOptions go{};
    OptixProgramGroupDesc d[3] = {};
    d[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;   d[0].raygen.module = m; d[0].raygen.entryFunctionName = "__raygen__rg";
    d[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;     d[1].miss.module = m;   d[1].miss.entryFunctionName = "__miss__ms";
    d[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP; d[2].hitgroup.moduleCH = m; d[2].hitgroup.entryFunctionNameCH = "__closesthit__ch";
    OptixProgramGroup g[3];
    ls = sizeof log;
    if (optixProgramGroupCreate(ctx, d, 3, &go, log, &ls, g) != OPTIX_SUCCESS) { fprintf(stderr, "groups: %s\n", log); exit(2); }
    OptixPipelineLinkOptions lo{}; lo.maxTraceDepth = 1;
    RtPipe p;
    ls = sizeof log;
    if (optixPipelineCreate(ctx, &po, &lo, g, 3, log, &ls, &p.pipe) != OPTIX_SUCCESS) { fprintf(stderr, "pipeline: %s\n", log); exit(2); }
    SbtRec<SbtEmpty> rec[3];
    for (int k = 0; k < 3; ++k) optixSbtRecordPackHeader(g[k], &rec[k]);
    CUdeviceptr dr;
    cudaMalloc((void**)&dr, sizeof rec);
    cudaMemcpy((void*)dr, rec, sizeof rec, cudaMemcpyHostToDevice);
    p.sbt.raygenRecord = dr;
    p.sbt.missRecordBase = dr + sizeof(rec[0]); p.sbt.missRecordStrideInBytes = sizeof(rec[0]); p.sbt.missRecordCount = 1;
    p.sbt.hitgroupRecordBase = dr + 2 * sizeof(rec[0]); p.sbt.hitgroupRecordStrideInBytes = sizeof(rec[0]); p.sbt.hitgroupRecordCount = 1;
    return p;
}

// BENCH_DUMP=prefix: also write each built tree to <prefix>_<tree>.bin (run_with_optix/bvh_sah.py reads them).
static void dumpTree(const char* tree, CUdeviceptr p, size_t bytes) {
    const char* pre = getenv("BENCH_DUMP");
    if (!pre) return;
    std::vector<char> h(bytes);
    CK(cudaMemcpy(h.data(), (void*)p, bytes, cudaMemcpyDeviceToHost));
    const std::string path = std::string(pre) + "_" + tree + ".bin";
    FILE* f = fopen(path.c_str(), "wb");
    if (f) { fwrite(h.data(), 1, bytes, f); fclose(f); printf("  dumped %s (%.1f MB)\n", path.c_str(), bytes / 1048576.0); }
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: see bench.cu\n"); return 1; }
    const std::string sceneName = argv[1];
    int nrays = 1 << 20;
    ttu::QplocOptions opt;
    opt.outputBytesPerTri = 54.0f;  // as OptiX fast build reserves
    std::vector<View> views;
    std::string depthDir;
    float cam[10];
    bool camSet = false, fastTrace = false;
    std::string order = "BTP";
    int flyLaps = 0;
    int ptFrames = 0, ptSpp = 0;  // --pathtrace frames spp: the OptiX SDK's optixPathTracer on each BVH (pt_sdk.optixir)
    bool hpIndexed = false;  // --indexed: our builder reads the same deduplicated vertices + index buffer as fast build
    bool fplocMode = false;  // --fploc: the fast-build preset (QplocOptions::fploc)
    bool qplocMode = false;  // --qploc: the quality preset (QplocOptions::qploc)
    bool useOptix = false;  // --optix (with --flyhot): trace via optixTrace (bench_rt.optixir next to the cubin)
    int suite = -1;  // --suite SEED: per view about 1M rays of each kind (camera, ambient occlusion, shadow, bounce 1-3), new rays for every seed
    int fan = 0;  // --fan F: per view, F bounce rays from every camera hit, all trees, in both launch orders
    int bounces = 0;  // --bounces B: primary + B diffuse bounces + shadow rays per hit, per view (or default camera)  // --flyhot laps: each BVH flies the whole --views path on its own, caches hot
    for (int a = 3; a < argc; ++a) {
        const std::string s = argv[a];
        if (s == "--overlap" && a + 1 < argc) opt.overlapWeight = (float)atof(argv[++a]);
        else if (s == "--fasttrace") fastTrace = true;
        else if (s == "--indexed") hpIndexed = true;
        else if (s == "--flat") hpIndexed = false;
        else if (s == "--qploc") {  // an explicit --overlap before it wins
            if (opt.overlapWeight == 0.0f) opt.overlapWeight = ttu::QplocOptions::qploc().overlapWeight;
            qplocMode = hpIndexed = true;  // vertex ids by default, like fast build (--flat after it: plain triangles)
        }
        else if (s == "--fploc") { opt = ttu::QplocOptions::fploc(); opt.outputBytesPerTri = 96.0f; fplocMode = true; }
        else if (s == "--aploc") { opt = ttu::QplocOptions::aploc(); opt.outputBytesPerTri = 96.0f; fplocMode = true; }
        else if (s == "--order" && a + 1 < argc) order = argv[++a];
        else if (s == "--flyhot" && a + 1 < argc) flyLaps = atoi(argv[++a]);
        else if (s == "--bounces" && a + 1 < argc) bounces = atoi(argv[++a]);
        else if (s == "--suite" && a + 1 < argc) suite = atoi(argv[++a]);
        else if (s == "--fan" && a + 1 < argc) fan = atoi(argv[++a]);
        else if (s == "--optix") useOptix = true;
        else if (s == "--pathtrace" && a + 2 < argc) { useOptix = true; ptFrames = atoi(argv[++a]); ptSpp = atoi(argv[++a]); }
        else if (s == "--views" && a + 1 < argc) views = loadViews(argv[++a]);
        else if (s == "--depth" && a + 1 < argc) depthDir = argv[++a];
        else if (s == "--cam" && a + 10 < argc) { camSet = true; for (int k = 0; k < 10; ++k) cam[k] = (float)atof(argv[++a]); }
        else nrays = atoi(argv[a]);
    }
    const std::vector<float> verts = loadScene(sceneName);
    const uint32_t n = (uint32_t)(verts.size() / 9);
    printf("scene %s: %u triangles, %d rays per set\n", sceneName.c_str(), n, nrays);

    CK(cudaFree(0));
    CK(cudaMalloc(&g_flush, kFlushBytes));
    float* dVerts;
    CK(cudaMalloc((void**)&dVerts, verts.size() * 4));
    CK(cudaMemcpy(dVerts, verts.data(), verts.size() * 4, cudaMemcpyHostToDevice));
    Timer tm;
    std::vector<Tree> trees;
    char note[384];

    // ---- OptiX: fast build (the reference), and fast trace with --fasttrace
    OX(optixInit());
    OptixDeviceContext octx;
    OptixDeviceContextOptions co{};
    OX(optixDeviceContextCreate(0, &co, &octx));
    // OptiX input layout per builder, the fastest measured on this GPU / driver (sweep_logs/optix_layouts.py,
    // 6 scenes): fast build = deduplicated vertices + uint3 index buffer (its leaf blocks then share
    // vertices: ~35% smaller trees, 4-14% faster traces, builds level or faster than the soup);
    // fast trace = the packed float3 soup (same tree for every layout, fastest build). The inputs
    // are made once, untimed, as an application would store them, and freed before our builder runs.
    // BENCH_OPTIX_LAYOUT=12 | 16 | idx forces one layout for both (16 = 16-byte stride, optix_types.h's
    // recommendation: 3-6% slower builds here).
    const char* lay = getenv("BENCH_OPTIX_LAYOUT");
    const std::string layB = lay ? lay : "idx", layT = lay ? lay : "12";
    for (const std::string& l : {layB, layT})
        if (l != "12" && l != "16" && l != "idx") { fprintf(stderr, "BENCH_OPTIX_LAYOUT: 12, 16 or idx\n"); return 2; }
    float4* dV16 = nullptr;
    float* dVu = nullptr;
    uint32_t* dIdx = nullptr;
    uint32_t nUnique = 0;
    if (layB == "16" || layT == "16") {
        CK(cudaMalloc((void**)&dV16, (size_t)n * 3 * 16));
        pad16(dVerts, dV16, (size_t)n * 3);
        CK(cudaDeviceSynchronize());
    }
    if (layB == "idx" || layT == "idx" || hpIndexed) {
        struct K { uint32_t x, y, z; bool operator==(const K& o) const { return x == o.x && y == o.y && z == o.z; } };
        struct H { size_t operator()(const K& k) const { return (k.x * 0x9E3779B1u) ^ (k.y * 0x85EBCA77u) ^ (k.z * 0xC2B2AE3Du); } };
        std::unordered_map<K, uint32_t, H> map;
        map.reserve((size_t)n * 2);
        std::vector<float> uv;
        std::vector<uint32_t> idx((size_t)n * 3);
        for (size_t v = 0; v < (size_t)n * 3; ++v) {
            K k;
            memcpy(&k, &verts[3 * v], 12);
            auto it = map.try_emplace(k, (uint32_t)(uv.size() / 3));
            if (it.second) uv.insert(uv.end(), &verts[3 * v], &verts[3 * v] + 3);
            idx[v] = it.first->second;
        }
        nUnique = (uint32_t)(uv.size() / 3);
        CK(cudaMalloc((void**)&dVu, uv.size() * 4));
        CK(cudaMalloc((void**)&dIdx, idx.size() * 4));
        CK(cudaMemcpy(dVu, uv.data(), uv.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dIdx, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice));
    }
    printf("OPTIX INPUT fast build: %s, fast trace: %s%s\n", layB.c_str(), layT.c_str(),
           nUnique ? (" (" + std::to_string(nUnique) + " unique vertices)").c_str() : "");
    auto freeLayout = [&] { for (void* p : {(void*)dV16, (void*)dVu, (void*)dIdx}) if (p) CK(cudaFree(p)); dV16 = nullptr; dVu = nullptr; dIdx = nullptr; };
    unsigned flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
    CUdeviceptr dvSoup = (CUdeviceptr)dVerts, dv16 = 0, dvIdx = 0;
    auto makeInput = [&](const std::string& l) {
        dv16 = (CUdeviceptr)dV16; dvIdx = (CUdeviceptr)dVu;
        OptixBuildInput in{};
        in.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        in.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        in.triangleArray.numVertices = l == "idx" ? nUnique : n * 3;
        in.triangleArray.vertexBuffers = l == "16" ? &dv16 : l == "idx" ? &dvIdx : &dvSoup;
        in.triangleArray.vertexStrideInBytes = l == "16" ? 16 : 12;
        if (l == "idx") {
            in.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
            in.triangleArray.indexBuffer = (CUdeviceptr)dIdx;
            in.triangleArray.numIndexTriplets = n;
        }
        in.triangleArray.flags = &flags;
        in.triangleArray.numSbtRecords = 1;
        return in;
    };
    const OptixBuildInput biB = makeInput(layB), biT = makeInput(layT);
    auto inputFor = [&](char c) -> const OptixBuildInput& { return c == 'B' ? biB : biT; };
    // OptiX builds use ALLOW_COMPACTION (as an application that compacts would) and the trees are
    // traced compacted; compaction is timed separately. One builder at a time holds its working
    // buffers (allocate, warm up, time, compact, free), so the peak stays low: on a 6 GB GPU, all of
    // them at once pushed WDDM to evict allocations to system memory on the largest scene.
    size_t memFree = 0, memTotal = 0, minFree = ~(size_t)0;
    auto memMark = [&] { CK(cudaDeviceSynchronize()); CK(cudaMemGetInfo(&memFree, &memTotal)); minFree = std::min(minFree, memFree); };
    auto optixOpts = [](char c) {
        OptixAccelBuildOptions ao{};
        ao.buildFlags = (c == 'B' ? OPTIX_BUILD_FLAG_PREFER_FAST_BUILD : OPTIX_BUILD_FLAG_PREFER_FAST_TRACE) | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
        ao.operation = OPTIX_BUILD_OPERATION_BUILD;
        return ao;
    };

    // ---- our builder: built and traced without leaving the GPU
    // qploc = the qploc() preset exactly; hploc = plain H-PLOC, the default options (no --qploc / --fploc / --aploc); changed options show up as +option
    std::string name = fplocMode ? (opt.groupGrowth > 0.0f ? "aploc" : "fploc") : qplocMode ? "qploc" : "hploc";
    const ttu::QplocOptions q = ttu::QplocOptions::qploc();
    if (hpIndexed != qplocMode) name += hpIndexed ? "+idx" : "+flat";
    if (opt.overlapWeight > 0.0f && !((qplocMode || fplocMode) && opt.overlapWeight == q.overlapWeight)) { char b[32]; snprintf(b, sizeof b, "+ov%g", opt.overlapWeight); name += b; }
    // The builder holds its working buffers and a worst-case output reservation (1.2 GB at 12.8M
    // triangles); after timing, its tree is copied out (all offsets are relative) and it is freed.
    std::unique_ptr<ttu::QplocBuilder> hb;
    CUdeviceptr qplocTree = 0;
    uint32_t qplocComplets = 0;
    size_t qplocBytes = 0;

    // Process warm-up before anything is timed: every builder once on a slice of the scene (first-call
    // setup in CUDA's lazy module loading and in OptiX otherwise lands on whichever builder runs first).
    {
        const uint32_t ns = std::min<uint32_t>(n, 1u << 16);

        for (char c : order) {
            if (c == 'P') { ttu::QplocBuilder w(ns, opt); w.build(hpIndexed ? dVu : dVerts, ns, 0, hpIndexed ? dIdx : nullptr); CK(cudaDeviceSynchronize()); continue; }
            if (c == 'T' && !fastTrace) continue;
            OptixAccelBuildOptions ao = optixOpts(c);
            OptixBuildInput bs1 = inputFor(c);  // a slice: the first ns triangles
            if (bs1.triangleArray.indexBuffer) bs1.triangleArray.numIndexTriplets = ns;
            else bs1.triangleArray.numVertices = ns * 3;
            OptixAccelBufferSizes bs{};
            OX(optixAccelComputeMemoryUsage(octx, &ao, &bs1, 1, &bs));
            CUdeviceptr tmp, gas;
            OptixTraversableHandle h;
            CK(cudaMalloc((void**)&tmp, bs.tempSizeInBytes));
            CK(cudaMalloc((void**)&gas, bs.outputSizeInBytes));
            OX(optixAccelBuild(octx, 0, &ao, &bs1, 1, tmp, bs.tempSizeInBytes, gas, bs.outputSizeInBytes, &h, nullptr, 0));
            CK(cudaDeviceSynchronize());
            CK(cudaFree((void*)tmp));
            CK(cudaFree((void*)gas));
        }
    }

    // Builders in --order (B fast build, T fast trace, P ours; default BTP): each warmed up on the
    // full scene, then timed (timeBuild also drops its own first build).
    for (char c : order) {
        if (c == 'P') {
            // no OptiX build after this one: free the 16-byte copy before our builder's own peak
            if (!hpIndexed && order.find_first_of("BT", order.find('P')) == std::string::npos) freeLayout();
            hb = std::make_unique<ttu::QplocBuilder>(n, opt);
            const float* hv = hpIndexed ? dVu : dVerts;
            const uint32_t* hix = hpIndexed ? dIdx : nullptr;
            hb->build(hv, n, 0, hix);
            memMark();
            const float ms = timeBuild(tm, [&] { hb->build(hv, n, 0, hix); });
            if (hb->overflowed()) { fprintf(stderr, "%s: output buffer too small\n", name.c_str()); return 3; }
            snprintf(note, sizeof note, "%u complets, %u blocks, %.1f MB", hb->completCount(), hb->blockCount(), hb->usedBytes() / 1048576.0);
            CK(cudaMalloc((void**)&qplocTree, hb->usedBytes()));
            CK(cudaMemcpy((void*)qplocTree, hb->bvh(), hb->usedBytes(), cudaMemcpyDeviceToDevice));
            qplocComplets = hb->completCount();
            qplocBytes = hb->usedBytes();
            hb.reset();
            dumpTree("qploc", qplocTree, qplocBytes);
            trees.push_back({name, qplocTree, ms, note});
            continue;
        }
        if (c == 'T' && !fastTrace) continue;
        OptixAccelBuildOptions ao = optixOpts(c);
        OptixAccelBufferSizes bs{};
        const OptixBuildInput& bi = inputFor(c);
        OX(optixAccelComputeMemoryUsage(octx, &ao, &bi, 1, &bs));
        CUdeviceptr tmp, gas, dSize, cgas;
        OptixTraversableHandle h, ch;
        CK(cudaMalloc((void**)&tmp, bs.tempSizeInBytes));
        CK(cudaMalloc((void**)&gas, bs.outputSizeInBytes));
        CK(cudaMalloc((void**)&dSize, 8));
        auto build = [&](const OptixAccelEmitDesc* em) {
            OX(optixAccelBuild(octx, 0, &ao, &bi, 1, tmp, bs.tempSizeInBytes, gas, bs.outputSizeInBytes, &h, em, em ? 1 : 0));
        };
        // (test switch BENCH_OPTIX_NOCOMPACT: the timed builds without ALLOW_COMPACTION; the traced tree
        // is still built with it and compacted)
        const unsigned cflags = ao.buildFlags;
        if (getenv("BENCH_OPTIX_NOCOMPACT")) ao.buildFlags &= ~(unsigned)OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
        build(nullptr);
        memMark();
        const float ms = timeBuild(tm, [&] { build(nullptr); });
        ao.buildFlags = cflags;
        OptixAccelEmitDesc em{dSize, OPTIX_PROPERTY_TYPE_COMPACTED_SIZE};
        build(&em);
        uint64_t csize = 0;
        CK(cudaMemcpy(&csize, (void*)dSize, 8, cudaMemcpyDeviceToHost));
        CK(cudaMalloc((void**)&cgas, csize));
        memMark();
        const float compactMs = timeBuild(tm, [&] { OX(optixAccelCompact(octx, 0, h, cgas, csize, &ch)); });
        uint32_t rootOff = 0;  // header word +0x20: offset of the root complet (metadata read, after timing)
        CK(cudaMemcpy(&rootOff, (void*)(cgas + 0x20), 4, cudaMemcpyDeviceToHost));
        // BENCH_OPTIX_RAW: also time build + size readback + compact end to end (compacted buffer already
        // allocated), and keep a tree built without ALLOW_COMPACTION to trace as "optix_uncompacted"
        const bool raw = getenv("BENCH_OPTIX_RAW") != nullptr;
        float fullMs = 0, rawMs = 0;
        uint32_t rawOff = 0;
        OptixTraversableHandle rh = 0;
        if (raw) {
            fullMs = timeBuild(tm, [&] {
                build(&em);
                uint64_t z = 0;
                CK(cudaMemcpy(&z, (void*)dSize, 8, cudaMemcpyDeviceToHost));
                OX(optixAccelCompact(octx, 0, h, cgas, z, &ch));
            });
            ao.buildFlags &= ~(unsigned)OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
            rawMs = timeBuild(tm, [&] { build(nullptr); });
            rh = h;
            CK(cudaMemcpy(&rawOff, (void*)(gas + 0x20), 4, cudaMemcpyDeviceToHost));
        }
        for (CUdeviceptr p : {tmp, dSize}) CK(cudaFree((void*)p));
        if (!raw) CK(cudaFree((void*)gas));
        snprintf(note, sizeof note, "%.1f MB compacted, %.1f MB built, compaction %.3f ms", csize / 1048576.0,
                 bs.outputSizeInBytes / 1048576.0, compactMs);
        dumpTree(c == 'B' ? "fast_build" : "fast_trace", cgas, csize);
        trees.push_back({c == 'B' ? "optix_fast_build" : "optix_fast_trace", cgas + rootOff, ms, note, ch, cgas});
        if (raw) {
            printf("BUILDCOMPACT %s %.4f\n", c == 'B' ? "optix_fast_build" : "optix_fast_trace", fullMs);
            if (c == 'B') { snprintf(note, sizeof note, "%.1f MB, built without ALLOW_COMPACTION", bs.outputSizeInBytes / 1048576.0); trees.push_back({"optix_uncompacted", gas + rawOff, rawMs, note, rh, gas}); }
            else CK(cudaFree((void*)gas));
        }
    }
    freeLayout();

    // trees[] in B, T, P order (B is the reference); the trace rotation starts in --order.
    auto rank = [&](const Tree& t) { return t.name == "optix_fast_build" || t.name == "optix_uncompacted" ? 0 : t.name == "optix_fast_trace" ? 1 : 2; };
    std::vector<size_t> tracePerm;
    std::stable_sort(trees.begin(), trees.end(), [&](const Tree& a, const Tree& b) { return rank(a) < rank(b); });
    for (char c : order)
        for (size_t k = 0; k < trees.size(); ++k)
            if (rank(trees[k]) == (c == 'B' ? 0 : c == 'T' ? 1 : 2)) tracePerm.push_back(k);
    if (order[0] == 'P') std::reverse(tracePerm.begin(), tracePerm.end());  // so the two fast-build trees also swap places
    memMark();
    printf("MEM free %.0f MB at peak, %.0f MB while tracing, of %.0f MB\n", minFree / 1048576.0, memFree / 1048576.0, memTotal / 1048576.0);
    if (minFree < (256u << 20)) printf("WARNING: GPU memory nearly full: WDDM may have moved allocations to system memory\n");
    printf("ORDER %s\nBUILD (ms, median of 10)\n", order.c_str());
    for (auto& t : trees) printf("  %-18s %10.3f ms   %s\n", t.name.c_str(), t.buildMs, t.note.c_str());

    // --optix: OptiX trees use their compacted handles. PLOC's tree goes behind a copy of fast build's
    // 0x280-byte GAS header (as run_with_optix/rt_trace does), with size, leaf-section offset, complet count and
    // own address patched; its handle has the same form as the driver's (buffer + the same low bits).
    RtPipe rtp;
    if (useOptix) {
        std::string cub = argv[2], dir = cub.substr(0, cub.find_last_of("/\\") + 1);
        rtp = makeRtPipeline(octx, (cub.find_last_of("/\\") == std::string::npos ? "" : dir) + "bench_rt.optixir");
        const Tree* ref = nullptr;
        for (auto& t : trees) if (t.handle) { ref = &t; break; }
        for (auto& t : trees) {
            if (t.handle || !ref) continue;
            uint32_t rootOff = 0;
            CK(cudaMemcpy(&rootOff, (void*)(ref->base + 0x20), 4, cudaMemcpyDeviceToHost));
            std::vector<uint8_t> hdr(rootOff);
            CK(cudaMemcpy(hdr.data(), (void*)ref->base, rootOff, cudaMemcpyDeviceToHost));
            CUdeviceptr buf;
            CK(cudaMalloc((void**)&buf, rootOff + qplocBytes));
            const uint32_t total = (uint32_t)(rootOff + qplocBytes), leafSection = rootOff;
            const uint64_t self = buf;
            memcpy(&hdr[0x08], &total, 4);
            memcpy(&hdr[0x10], &leafSection, 4);
            memcpy(&hdr[0x58], &qplocComplets, 4);
            memcpy(&hdr[0xd0], &self, 8);
            CK(cudaMemcpy((void*)buf, hdr.data(), rootOff, cudaMemcpyHostToDevice));
            CK(cudaMemcpy((void*)(buf + rootOff), (void*)t.root, qplocBytes, cudaMemcpyDeviceToDevice));
            CK(cudaFree((void*)t.root));
            t.root = buf + rootOff;
            t.base = buf;
            t.handle = buf + (ref->handle - ref->base);
        }
        printf("TRACE PATH optix (optixTrace through bench_rt.optixir)\n");
    }
    if (ptFrames > 0) {  // ---- the SDK path tracer, unmodified device code, on every BVH
        std::string cub = argv[2], dir = cub.substr(0, cub.find_last_of("/\\") + 1);
        std::vector<uint8_t> mats;  // <scene>.mat: per-triangle material -> the material-aware shader
        if (FILE* fm = fopen((std::string(argv[1]) + ".mat").c_str(), "rb")) { mats.resize(n); fread(mats.data(), 1, n, fm); fclose(fm); }
        std::ifstream f(dir + (mats.empty() ? "pt_sdk.optixir" : "pt_cornell.optixir"), std::ios::binary);
        std::string ir((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        OptixPayloadType pt{};
        pt.numPayloadValues = sizeof(radiancePayloadSemantics) / sizeof(radiancePayloadSemantics[0]);
        pt.payloadSemantics = radiancePayloadSemantics;
        OptixModuleCompileOptions mo{}; mo.numPayloadTypes = 1; mo.payloadTypes = &pt;
        OptixPipelineCompileOptions po{};
        po.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        po.numAttributeValues = 2; po.pipelineLaunchParamsVariableName = "params";
        po.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
        char log[4096]; size_t ls = sizeof log;
        OptixModule m;
        if (optixModuleCreate(octx, &mo, &po, ir.data(), ir.size(), log, &ls, &m) != OPTIX_SUCCESS) { fprintf(stderr, "pt module: %s\n", log); return 2; }
        OptixProgramGroupOptions go{};
        OptixProgramGroupDesc d[3] = {};
        d[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN; d[0].raygen.module = m; d[0].raygen.entryFunctionName = "__raygen__rg";
        d[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS; d[1].miss.module = m; d[1].miss.entryFunctionName = "__miss__radiance";
        d[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP; d[2].hitgroup.moduleCH = m; d[2].hitgroup.entryFunctionNameCH = "__closesthit__radiance";
        OptixProgramGroup g[3];
        ls = sizeof log;
        if (optixProgramGroupCreate(octx, d, 3, &go, log, &ls, g) != OPTIX_SUCCESS) { fprintf(stderr, "pt groups: %s\n", log); return 2; }
        OptixPipelineLinkOptions lo{}; lo.maxTraceDepth = 2;
        OptixPipeline pipe;
        ls = sizeof log;
        if (optixPipelineCreate(octx, &po, &lo, g, 3, log, &ls, &pipe) != OPTIX_SUCCESS) { fprintf(stderr, "pt pipeline: %s\n", log); return 2; }
        OX(optixPipelineSetStackSize(pipe, 0, 0, 16 * 1024, 1));
        // scene: float4 vertices for the closest-hit normal, one grey diffuse material, sky background
        std::vector<float> v4(n * 12);
        for (size_t i = 0; i < (size_t)n * 3; ++i) { v4[4 * i] = verts[3 * i]; v4[4 * i + 1] = verts[3 * i + 1]; v4[4 * i + 2] = verts[3 * i + 2]; v4[4 * i + 3] = mats.empty() ? 1.f : (float)mats[i / 3]; }
        CUdeviceptr dV4; CK(cudaMalloc((void**)&dV4, v4.size() * 4)); CK(cudaMemcpy((void*)dV4, v4.data(), v4.size() * 4, cudaMemcpyHostToDevice));
        SbtRec<char> rg; SbtRec<MissData> ms; SbtRec<HitGroupData> hg;
        OX(optixSbtRecordPackHeader(g[0], &rg)); OX(optixSbtRecordPackHeader(g[1], &ms)); OX(optixSbtRecordPackHeader(g[2], &hg));
        ms.d.bg_color = make_float4(0.55f, 0.65f, 0.85f, 0);
        hg.d.emission_color = make_float3(0, 0, 0); hg.d.diffuse_color = make_float3(0.7f, 0.7f, 0.7f); hg.d.vertices = (float4*)dV4;
        CUdeviceptr dRg, dMs, dHg;
        CK(cudaMalloc((void**)&dRg, sizeof rg)); CK(cudaMalloc((void**)&dMs, sizeof ms)); CK(cudaMalloc((void**)&dHg, sizeof hg));
        CK(cudaMemcpy((void*)dRg, &rg, sizeof rg, cudaMemcpyHostToDevice)); CK(cudaMemcpy((void*)dMs, &ms, sizeof ms, cudaMemcpyHostToDevice));
        CK(cudaMemcpy((void*)dHg, &hg, sizeof hg, cudaMemcpyHostToDevice));
        OptixShaderBindingTable sbt{};
        sbt.raygenRecord = dRg; sbt.missRecordBase = dMs; sbt.missRecordStrideInBytes = sizeof ms; sbt.missRecordCount = 1;
        sbt.hitgroupRecordBase = dHg; sbt.hitgroupRecordStrideInBytes = sizeof hg; sbt.hitgroupRecordCount = 1;
        // camera: the first --views entry; light: a square above the scene's centre
        const unsigned W = 1280, H = 720;
        float lo3[3] = {1e30f, 1e30f, 1e30f}, hi3[3] = {-1e30f, -1e30f, -1e30f};
        for (size_t i = 0; i < verts.size(); ++i) { lo3[i % 3] = std::min(lo3[i % 3], verts[i]); hi3[i % 3] = std::max(hi3[i % 3], verts[i]); }
        const float ex = hi3[0] - lo3[0], ez = hi3[2] - lo3[2];
        Params P{};
        P.width = W; P.height = H; P.samples_per_launch = ptSpp;
        const View& vw = views.at(0);
        const float th = std::tan(0.5f * vw.fov * 3.14159265f / 180.0f);
        float3 fw = make_float3(vw.f[0], vw.f[1], vw.f[2]), up = make_float3(vw.u[0], vw.u[1], vw.u[2]);
        float3 rt = normalize(cross(fw, up)); up = cross(rt, fw);
        P.eye = make_float3(vw.e[0], vw.e[1], vw.e[2]); P.W = fw; P.V = up * th; P.U = rt * (th * W / H);
        P.light.corner = make_float3(lo3[0] + 0.35f * ex, hi3[1] - 0.001f * (hi3[1] - lo3[1]), lo3[2] + 0.35f * ez);
        P.light.v1 = make_float3(0, 0, 0.3f * ez); P.light.v2 = make_float3(0.3f * ex, 0, 0);
        P.light.normal = normalize(cross(P.light.v1, P.light.v2));
        P.light.emission = make_float3(6, 5.5f, 4.5f);
        if (!mats.empty()) {  // the SDK's Cornell light
            P.light.corner = make_float3(343.0f, 548.5f, 227.0f); P.light.v1 = make_float3(0, 0, 105.0f); P.light.v2 = make_float3(-130.0f, 0, 0);
            P.light.normal = normalize(cross(P.light.v1, P.light.v2)); P.light.emission = make_float3(15.0f, 15.0f, 5.0f);
            ms.d.bg_color = make_float4(0, 0, 0, 0); CK(cudaMemcpy((void*)dMs, &ms, sizeof ms, cudaMemcpyHostToDevice));
        }
        CK(cudaMalloc((void**)&P.accum_buffer, (size_t)W * H * 16)); CK(cudaMalloc((void**)&P.frame_buffer, (size_t)W * H * 4));
        CUdeviceptr dP; CK(cudaMalloc((void**)&dP, sizeof P));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        std::vector<uchar4> img((size_t)W * H);
        for (auto& t : trees) {
            P.handle = t.handle;
            std::vector<float> ms_;
            for (int fr = -2; fr < ptFrames; ++fr) {  // two untimed warm-up frames, then accumulate from 0
                P.subframe_index = fr < 0 ? 0 : fr;
                CK(cudaMemcpy((void*)dP, &P, sizeof P, cudaMemcpyHostToDevice));
                CK(cudaEventRecord(e0));
                OX(optixLaunch(pipe, 0, dP, sizeof P, &sbt, W, H, 1));
                CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                float x; CK(cudaEventElapsedTime(&x, e0, e1));
                if (fr >= 0) ms_.push_back(x);
            }
            std::sort(ms_.begin(), ms_.end());
            double avg = 0; for (float x : ms_) avg += x; avg /= ms_.size();
            printf("PT %s frames %d spp %d avg %.3f median %.3f min %.3f max %.3f Mpaths/s %.1f\n", t.name.c_str(), ptFrames, ptSpp, avg,
                   ms_[ms_.size() / 2], ms_.front(), ms_.back(), (double)W * H * ptSpp / (avg * 1e3));
            if (const char* o = getenv("PT_OUT")) {
                CK(cudaMemcpy(img.data(), P.frame_buffer, img.size() * 4, cudaMemcpyDeviceToHost));
                FILE* fo = fopen((std::string(o) + "_" + t.name + ".ppm").c_str(), "wb");
                fprintf(fo, "P6\n%u %u\n255\n", W, H);
                for (int y = H - 1; y >= 0; --y) for (unsigned x = 0; x < W; ++x) { const uchar4 c = img[(size_t)y * W + x]; fputc(c.x, fo); fputc(c.y, fo); fputc(c.z, fo); }
                fclose(fo);
            }
        }
        return 0;
    }

    // ---- trace: patched TTU kernel
    // ttu_trace_status.cubin is the same kernel exporting result slot 0x380 in place of u, v (for the retry)
    std::string cubPath = argv[2];
    { const std::string from = "ttu_trace.cubin"; const size_t p = cubPath.rfind(from); if (p != std::string::npos && p + from.size() == cubPath.size()) cubPath.replace(p, from.size(), "ttu_trace_status.cubin"); }
    std::ifstream cf(cubPath, std::ios::binary);
    std::vector<char> cubin((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    if (cubin.empty()) { fprintf(stderr, "cannot read %s\n", cubPath.c_str()); return 1; }
    CUmodule mod;
    CUfunction fn;
    CU(cuModuleLoadData(&mod, cubin.data()));
    CU(cuModuleGetFunction(&fn, mod, "ttu_bvh_trace"));
    Retry retry;
    retry.fn = fn; retry.nTri = n; retry.on = !getenv("BENCH_NORETRY");

    if (bounces > 0 || fan > 0 || suite >= 0) {
        // Path-tracer workload. Per view: primary rays, then from fast build's hits a shadow set and a
        // bounce set; repeat from the bounce set B times. All BVHs trace the same ray sets. Then per BVH
        // (in --order): one untimed pass over all sets, 5 timed laps (event-timed launches, no flushes:
        // hot, as inside a render loop), median per set. Correctness: each set's hits vs fast build's.
        const int laps = 5;
        float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
        for (size_t i = 0; i < verts.size(); ++i) { lo[i % 3] = std::min(lo[i % 3], verts[i]); hi[i % 3] = std::max(hi[i % 3], verts[i]); }
        const float diag = std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]) + (hi[2] - lo[2]) * (hi[2] - lo[2]));
        const float eps = 1e-5f * diag, tmax = 4 * diag;
        float3 sun = make_float3(0.35f, 1.0f, 0.25f);
        { const float l = 1 / std::sqrt(sun.x * sun.x + sun.y * sun.y + sun.z * sun.z); sun.x *= l; sun.y *= l; sun.z *= l; }
        float* dTri;
        CK(cudaMalloc((void**)&dTri, verts.size() * 4));
        CK(cudaMemcpy(dTri, verts.data(), verts.size() * 4, cudaMemcpyHostToDevice));
        size_t ref = 0;
        for (size_t b = 0; b < trees.size(); ++b) if (trees[b].name == "optix_fast_build") ref = b;
        const int maxR = nrays;
        uint32_t *dHit, *dU, *dV; float* dDist; int* dCnt;
        CK(cudaMalloc((void**)&dHit, maxR * 4)); CK(cudaMalloc((void**)&dDist, maxR * 4));
        CK(cudaMalloc((void**)&dU, maxR * 4)); CK(cudaMalloc((void**)&dV, maxR * 4)); CK(cudaMalloc((void**)&dCnt, 8));
        auto trace = [&](CUdeviceptr root, float* rays, int nr) {
            unsigned long long r = (unsigned long long)root | (0x10000000ull << 32);
            unsigned long long a1 = (unsigned long long)rays, a2 = (unsigned long long)dHit, a3 = (unsigned long long)dDist,
                               a4 = (unsigned long long)dU, a5 = (unsigned long long)dV;
            int cnt = nr;
            void* params[] = {&r, &a1, &a2, &a3, &a4, &a5, &cnt};
            CU(cuLaunchKernel(fn, (nr + 31) / 32, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr));
        };
        auto finish = [&](CUdeviceptr root, float* rays, int nr) { return retry.finish((unsigned long long)root, rays, dHit, dDist, dU, dV, nr); };
        struct Set { std::string name; float* d; int n; };
        printf("\nBOUNCES %d diffuse bounces + shadow rays (sun), %d timed laps per BVH, hot\n", bounces, laps);
        if (suite >= 0) { g_jit[0] = (pcg(2 * suite + 1) & 0xffff) / 65536.0f; g_jit[1] = (pcg(2 * suite + 2) & 0xffff) / 65536.0f; }
        std::vector<Rays> prim;
        for (Rays& rs : makeRays(verts, nrays, views, camSet ? cam : nullptr)) if (rs.name != "ortho") prim.push_back(std::move(rs));
        std::vector<cudaEvent_t> ev;
        uint32_t seed = 1;
        if (suite >= 0) {
            // Per view and kind one batch of about 1M rays (at least 1M unless the view has under 4000 hits): hits are reused with new random numbers until there
            // are enough, then thinned evenly. Every tree traces the same batch: order A B, then B A, each time one untimed trace and 4 timed; median of the 8.
            const int cap = nrays, target = (int)(0.9565 * nrays), maxPass = 256;  // (the rays argument; 1M by default, more for a big card)
            int batch = suite;
            std::vector<size_t> T; bool raw = false;
            for (const Tree& t : trees) raw = raw || t.name == "optix_uncompacted";
            for (size_t b : tracePerm) if (!raw || trees[b].name != "optix_fast_build") T.push_back(b);  // the uncompacted fast-build tree stands for both (same speed)
            for (size_t b : T) if (trees[b].name == "optix_uncompacted") ref = b;
            float3 Ls[4] = {make_float3(0.35f, 1.0f, 0.25f), make_float3(-0.6f, 0.8f, 0.4f), make_float3(0.7f, 0.45f, -0.6f), make_float3(-0.5f, 0.3f, -0.8f)};
            for (float3& q : Ls) { const float l = 1 / std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z); q = make_float3(q.x * l, q.y * l, q.z * l); }
            struct Hits { float* rays; uint32_t* hit; float* dist; int n; } H[2]; float *cur, *rt; uint32_t* rh; int* cc;
            for (Hits& h : H) { CK(cudaMalloc((void**)&h.rays, cap * 32ull)); CK(cudaMalloc((void**)&h.hit, cap * 4ull)); CK(cudaMalloc((void**)&h.dist, cap * 4ull)); h.n = 0; }
            CK(cudaMalloc((void**)&cur, cap * 32ull)); CK(cudaMalloc((void**)&rt, cap * 4ull)); CK(cudaMalloc((void**)&rh, cap * 4ull)); CK(cudaMalloc((void**)&cc, 8));
            auto measure = [&](const char* view, const char* kind, int passes, int nr, Hits* keepHits) {
                if (!nr) { printf("  SUITE %s %s none\n", view, kind); return; }
                trace(trees[ref].root, cur, nr); finish(trees[ref].root, cur, nr);
                CK(cudaMemcpy(rh, dHit, nr * 4ull, cudaMemcpyDeviceToDevice)); CK(cudaMemcpy(rt, dDist, nr * 4ull, cudaMemcpyDeviceToDevice));
                if (keepHits) { CK(cudaMemcpy(keepHits->rays, cur, nr * 32ull, cudaMemcpyDeviceToDevice)); CK(cudaMemcpy(keepHits->hit, dHit, nr * 4ull, cudaMemcpyDeviceToDevice)); CK(cudaMemcpy(keepHits->dist, dDist, nr * 4ull, cudaMemcpyDeviceToDevice)); keepHits->n = nr; }
                std::vector<std::vector<float>> ms(trees.size()); ++batch;
                for (int half = 0; half < 2; ++half)
                    for (size_t k = 0; k < T.size(); ++k) {
                        const size_t b = T[(batch + half) & 1 ? T.size() - 1 - k : k];
                        trace(trees[b].root, cur, nr); CK(cudaDeviceSynchronize());
                        for (int lap = 0; lap < 4; ++lap) { tm.start(); trace(trees[b].root, cur, nr); ms[b].push_back(tm.stop()); }
                        if (half) {
                            const int open = finish(trees[b].root, cur, nr); int c[2]; CK(cudaMemset(cc, 0, 8)); compareKernel<<<(nr + 255) / 256, 256>>>(dHit, dDist, rh, rt, nr, cc); CK(cudaMemcpy(c, cc, 8, cudaMemcpyDeviceToHost));
                            printf("  SUITE %s %s %s rays %d passes %d hits %d ms %.5f differ %d unfinished %d\n", view, kind, trees[b].name.c_str(), nr, passes, c[0], median(ms[b]), c[1], open);
                        }
                    }
            };
            int passes = 0;
            auto fill = [&](const Hits& h, int kind, int light, float tm_) {  // cur = the next batch; returns its size
                int have[4] = {}, L = kind == 1 ? 4 : 1; long long sum = 0;
                for (int l = 0; l < L; ++l) { CK(cudaMemset(cc, 0, 8)); suiteKernel<<<(h.n + 255) / 256, 256>>>(h.rays, h.hit, h.dist, h.n, dTri, eps, kind, Ls[(light + l) & 3], tm_, 0, 1.0f, nullptr, cap, cc); CK(cudaMemcpy(&have[l], cc, 4, cudaMemcpyDeviceToHost)); }
                for (passes = 0; passes < maxPass && sum < target; ++passes) sum += have[passes % L];
                if (!sum) return 0;
                const float keep = sum > target ? (float)((double)target / sum) : 1.0f; CK(cudaMemset(cc, 0, 8));
                for (int q = 0; q < passes; ++q) suiteKernel<<<(h.n + 255) / 256, 256>>>(h.rays, h.hit, h.dist, h.n, dTri, eps, kind, Ls[(light + q) & 3], tm_, seed++, keep, cur, cap, cc);
                int c; CK(cudaMemcpy(&c, cc, 4, cudaMemcpyDeviceToHost)); return std::min(c, cap);
            };
            warmClocks();
            for (size_t v = 0; v < prim.size(); ++v) {
                const char* nm = prim[v].name.c_str(); const int np = (int)(prim[v].data.size() / 8), light = (int)v + suite; seed = 1 + 1000003u * (uint32_t)suite + 7919u * (uint32_t)v;
                CK(cudaMemcpy(cur, prim[v].data.data(), np * 32ull, cudaMemcpyHostToDevice));
                measure(nm, "camera", 1, np, &H[0]);
                int m = fill(H[0], 2, 0, 0.05f * diag); measure(nm, "ao", passes, m, nullptr);
                m = fill(H[0], 1, light, tmax); measure(nm, "shadow1", passes, m, nullptr);
                m = fill(H[0], 0, 0, tmax); measure(nm, "bounce1", passes, m, &H[1]);
                m = m ? fill(H[1], 1, light, tmax) : 0; measure(nm, "shadow2", passes, m, nullptr);
                m = H[1].n ? fill(H[1], 0, 0, tmax) : 0; measure(nm, "bounce2", passes, m, &H[0]);
                m = m ? fill(H[0], 0, 0, tmax) : 0; measure(nm, "bounce3", passes, m, nullptr);
                H[0].n = H[1].n = 0;
            }
            retry.report();
            return 0;
        }
        for (const Rays& pr : prim) {
            if (fan > 0) {
                // batches of up to nrays rays; per batch every tree (order swaps from batch to batch): one untimed trace, 3 timed, median. Same rays for all.
                const int np = (int)(pr.data.size() / 8); const uint32_t base = getenv("FAN_SEED") ? (uint32_t)atoi(getenv("FAN_SEED")) * 100003u : 0;
                float *pd, *pt, *fd, *rt; uint32_t *ph, *rh; int *list, *cc;
                CK(cudaMalloc((void**)&pd, np * 32ull)); CK(cudaMalloc((void**)&pt, np * 4ull)); CK(cudaMalloc((void**)&ph, np * 4ull)); CK(cudaMalloc((void**)&list, np * 4ull)); CK(cudaMalloc((void**)&fd, maxR * 32ull)); CK(cudaMalloc((void**)&rt, maxR * 4ull)); CK(cudaMalloc((void**)&rh, maxR * 4ull)); CK(cudaMalloc((void**)&cc, 8));
                CK(cudaMemcpy(pd, pr.data.data(), np * 32ull, cudaMemcpyHostToDevice));
                trace(trees[ref].root, pd, np); finish(trees[ref].root, pd, np);
                CK(cudaMemcpy(ph, dHit, np * 4ull, cudaMemcpyDeviceToDevice)); CK(cudaMemcpy(pt, dDist, np * 4ull, cudaMemcpyDeviceToDevice));
                std::vector<uint32_t> hh(np); CK(cudaMemcpy(hh.data(), ph, np * 4ull, cudaMemcpyDeviceToHost)); std::vector<int> l; for (int i = 0; i < np; ++i) if (hh[i] != 0xffffffffu) l.push_back(i);
                const int nh = (int)l.size(); const long long total = (long long)nh * fan; if (nh) CK(cudaMemcpy(list, l.data(), nh * 4ull, cudaMemcpyHostToDevice));
                warmClocks();
                for (int grouped = 0; grouped < 2 && nh; ++grouped) {
                    std::vector<double> sum(trees.size(), 0.0); std::vector<long long> wrong(trees.size(), 0), hits(trees.size(), 0); int batch = 0;
                    for (long long first = 0; first < total; first += maxR, ++batch) {
                        const int nr = (int)std::min<long long>(maxR, total - first);
                        fanKernel<<<(nr + 255) / 256, 256>>>(pd, ph, pt, list, nh, fan, grouped != 0, first, nr, dTri, eps, tmax, base + 1, fd);
                        trace(trees[ref].root, fd, nr); finish(trees[ref].root, fd, nr); CK(cudaMemcpy(rh, dHit, nr * 4ull, cudaMemcpyDeviceToDevice)); CK(cudaMemcpy(rt, dDist, nr * 4ull, cudaMemcpyDeviceToDevice));
                        for (size_t k = 0; k < trees.size(); ++k) {
                            const size_t b = tracePerm[batch & 1 ? trees.size() - 1 - k : k]; std::vector<float> ms;
                            trace(trees[b].root, fd, nr); CK(cudaDeviceSynchronize());
                            for (int lap = 0; lap < 3; ++lap) { tm.start(); trace(trees[b].root, fd, nr); ms.push_back(tm.stop()); }
                            sum[b] += median(ms); finish(trees[b].root, fd, nr); int c[2]; CK(cudaMemset(cc, 0, 8)); compareKernel<<<(nr + 255) / 256, 256>>>(dHit, dDist, rh, rt, nr, cc); CK(cudaMemcpy(c, cc, 8, cudaMemcpyDeviceToHost)); hits[b] += c[0]; wrong[b] += c[1];
                        }
                    }
                    for (size_t b = 0; b < trees.size(); ++b) printf("  FAN %s %s %s rays %lld hits %lld ms %.3f differ %lld\n", pr.name.c_str(), grouped ? "grouped" : "passes", trees[b].name.c_str(), total, hits[b], sum[b], wrong[b]);
                    fflush(stdout);
                }
                for (void* q : {(void*)pd, (void*)pt, (void*)ph, (void*)list, (void*)fd, (void*)rt, (void*)rh, (void*)cc}) CK(cudaFree(q));
                if (!bounces) continue;
            }
            std::vector<Set> sets;
            Set p0{"primary", nullptr, (int)(pr.data.size() / 8)};
            CK(cudaMalloc((void**)&p0.d, pr.data.size() * 4));
            CK(cudaMemcpy(p0.d, pr.data.data(), pr.data.size() * 4, cudaMemcpyHostToDevice));
            sets.push_back(p0);
            Set cur = p0;
            for (int depth = 1; depth <= bounces; ++depth) {
                trace(trees[ref].root, cur.d, cur.n); finish(trees[ref].root, cur.d, cur.n);
                Set bs{"bounce" + std::to_string(depth), nullptr, 0}, ss{"shadow" + std::to_string(depth), nullptr, 0};
                CK(cudaMalloc((void**)&bs.d, (size_t)cur.n * 32)); CK(cudaMalloc((void**)&ss.d, (size_t)cur.n * 32));
                CK(cudaMemset(dCnt, 0, 8));
                spawnKernel<<<(cur.n + 255) / 256, 256>>>(cur.d, dHit, dDist, cur.n, dTri, eps, sun, tmax, seed++, bs.d, ss.d, dCnt);
                int c[2]; CK(cudaMemcpy(c, dCnt, 8, cudaMemcpyDeviceToHost));
                bs.n = c[0]; ss.n = c[1];
                sets.push_back(ss); sets.push_back(bs); cur = bs;
                if (!cur.n) break;
            }
            if (const char* rf = getenv("BENCH_RAYS")) {  // every 32nd ray of each set, for prof/treeprof.cpp
                FILE* f = fopen(rf, &pr == &prim[0] ? "wb" : "ab");
                for (const Set& st : sets) {
                    std::vector<float> h((size_t)st.n * 8), o; if (st.n) CK(cudaMemcpy(h.data(), st.d, h.size() * 4, cudaMemcpyDeviceToHost));
                    for (size_t q = 0; q < (size_t)st.n; q += 32) o.insert(o.end(), &h[8 * q], &h[8 * q] + 8);
                    char nm[16] = {}; strncpy(nm, st.name.c_str(), 15); const int m = (int)(o.size() / 8); fwrite(nm, 1, 16, f); fwrite(&m, 4, 1, f); fwrite(o.data(), 4, o.size(), f);
                }
                fclose(f);
            }
            while (ev.size() < 2 * sets.size()) { cudaEvent_t e; CK(cudaEventCreate(&e)); ev.push_back(e); }
            // reference hits per set
            std::vector<std::vector<uint32_t>> rh(sets.size()); std::vector<std::vector<float>> rt(sets.size());
            for (size_t k = 0; k < sets.size(); ++k) {
                if (!sets[k].n) continue;
                trace(trees[ref].root, sets[k].d, sets[k].n); finish(trees[ref].root, sets[k].d, sets[k].n);
                rh[k].resize(sets[k].n); rt[k].resize(sets[k].n);
                CK(cudaMemcpy(rh[k].data(), dHit, sets[k].n * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(rt[k].data(), dDist, sets[k].n * 4, cudaMemcpyDeviceToHost));
            }
            for (size_t b : tracePerm) {
                warmClocks();
                for (const Set& st : sets) if (st.n) trace(trees[b].root, st.d, st.n);
                CK(cudaDeviceSynchronize());
                std::vector<std::vector<float>> ms(sets.size());
                for (int lap = 0; lap < laps; ++lap) {
                    for (size_t k = 0; k < sets.size(); ++k) {
                        if (!sets[k].n) continue;
                        CK(cudaEventRecord(ev[2 * k])); trace(trees[b].root, sets[k].d, sets[k].n); CK(cudaEventRecord(ev[2 * k + 1]));
                    }
                    CK(cudaDeviceSynchronize());
                    for (size_t k = 0; k < sets.size(); ++k) if (sets[k].n) { float t; CK(cudaEventElapsedTime(&t, ev[2 * k], ev[2 * k + 1])); ms[k].push_back(t); }
                }
                for (size_t k = 0; k < sets.size(); ++k) {
                    if (!sets[k].n) continue;
                    int diff[2] = {}, hits = 0, stopped = 0;  // wrong rays before and after the retry
                    trace(trees[b].root, sets[k].d, sets[k].n);
                    std::vector<uint32_t> h(sets[k].n); std::vector<float> t(sets[k].n);
                    for (int pass = 0; pass < 2; ++pass) {
                        if (pass) stopped = finish(trees[b].root, sets[k].d, sets[k].n);
                        CK(cudaMemcpy(h.data(), dHit, sets[k].n * 4, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(t.data(), dDist, sets[k].n * 4, cudaMemcpyDeviceToHost));
                        hits = 0;
                        for (int q = 0; q < sets[k].n; ++q) {
                            const bool a0 = rh[k][q] != 0xffffffffu, a1 = h[q] != 0xffffffffu;
                            hits += a1;
                            diff[pass] += a0 != a1 || (a0 && std::fabs(rt[k][q] - t[q]) > 1e-4f * std::max(1.0f, std::fabs(rt[k][q])));
                        }
                    }
                    printf("  BOUNCE %s %s %s rays %d hits %d ms %.4f differ %d (before retry %d, unfinished %d)\n", pr.name.c_str(), sets[k].name.c_str(), trees[b].name.c_str(),
                           sets[k].n, hits, median(ms[k]), diff[1], diff[0], stopped);
                }
            }
            for (Set& st : sets) CK(cudaFree(st.d));
        }
        retry.report();
        for (auto& t : trees) printf("BUILDRESULT %s %s %.4f\n", sceneName.c_str(), t.name.c_str(), t.buildMs);
        return 0;
    }

    if (flyLaps > 0 && !views.empty()) {
        // Hot flythrough, as a render loop would run: per BVH (in --order), one untimed lap, then
        // flyLaps timed laps; each frame = ray generation on the GPU + one trace launch, back to
        // back on one stream with no flushes and no host sync inside a lap. Per-frame trace times
        // come from events around the trace launch; FLY lines give the median over laps.
        float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
        for (size_t i = 0; i < verts.size(); ++i) { lo[i % 3] = std::min(lo[i % 3], verts[i]); hi[i % 3] = std::max(hi[i % 3], verts[i]); }
        float c[3], ext[3];
        for (int a = 0; a < 3; ++a) { ext[a] = hi[a] - lo[a]; c[a] = 0.5f * (lo[a] + hi[a]); }
        const float diag = std::sqrt(ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]);
        const int side = (int)std::sqrt((double)nrays), nr = side * side, nf = (int)views.size();
        std::vector<Cam> cams(nf);
        for (int k = 0; k < nf; ++k) {
            const View& w = views[k];
            Cam& m = cams[k];
            for (int a = 0; a < 3; ++a) { m.e[a] = w.e[a]; m.f[a] = w.f[a]; }
            normalize(m.f);
            const float* up = w.u;
            m.r[0] = m.f[1] * up[2] - m.f[2] * up[1]; m.r[1] = m.f[2] * up[0] - m.f[0] * up[2]; m.r[2] = m.f[0] * up[1] - m.f[1] * up[0];
            normalize(m.r);
            m.u[0] = m.r[1] * m.f[2] - m.r[2] * m.f[1]; m.u[1] = m.r[2] * m.f[0] - m.r[0] * m.f[2]; m.u[2] = m.r[0] * m.f[1] - m.r[1] * m.f[0];
            m.th = std::tan(0.5f * w.fov * 3.14159265f / 180.0f);
            const float dist = std::sqrt((w.e[0] - c[0]) * (w.e[0] - c[0]) + (w.e[1] - c[1]) * (w.e[1] - c[1]) + (w.e[2] - c[2]) * (w.e[2] - c[2]));
            m.tmax = dist + 2 * diag;
        }
        float* dRays;
        uint32_t *dHit, *dDist, *dU, *dV;
        CK(cudaMalloc((void**)&dRays, (size_t)nr * 32));
        for (uint32_t** p : {&dHit, &dDist, &dU, &dV}) CK(cudaMalloc((void**)p, (size_t)nr * 4));
        std::vector<CUdeviceptr> dPrm(trees.size(), 0);
        if (useOptix)
            for (size_t b = 0; b < trees.size(); ++b) {
                RtParams prm{trees[b].handle, dRays, dHit, (float*)dDist, (unsigned)nr};
                CK(cudaMalloc((void**)&dPrm[b], sizeof prm));
                CK(cudaMemcpy((void*)dPrm[b], &prm, sizeof prm, cudaMemcpyHostToDevice));
            }
        auto traceLaunch = [&](size_t b) {
            if (useOptix) { OX(optixLaunch(rtp.pipe, 0, dPrm[b], sizeof(RtParams), &rtp.sbt, (unsigned)nr, 1, 1)); return; }
            unsigned long long r = (unsigned long long)trees[b].root | (0x10000000ull << 32);
            unsigned long long a1 = (unsigned long long)dRays, a2 = (unsigned long long)dHit, a3 = (unsigned long long)dDist,
                               a4 = (unsigned long long)dU, a5 = (unsigned long long)dV;
            int cnt = nr;
            void* params[] = {&r, &a1, &a2, &a3, &a4, &a5, &cnt};
            CU(cuLaunchKernel(fn, (nr + 31) / 32, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr));
        };
        auto frame = [&](int k, size_t b) {
            pinholeKernel<<<(nr + 255) / 256, 256>>>(dRays, cams[k], side);
            if (getenv("FLY_SYNC")) CK(cudaDeviceSynchronize());
            traceLaunch(b);
        };
        printf("\nFLYHOT %d frames, %d rays each, %d timed laps per BVH (median per frame)\n", nf, nr, flyLaps);
        std::vector<cudaEvent_t> ev(2 * nf);
        for (auto& e : ev) CK(cudaEventCreate(&e));
        cudaEvent_t lap0, lap1;
        CK(cudaEventCreate(&lap0)); CK(cudaEventCreate(&lap1));
        for (size_t b : tracePerm) {
            warmClocks();
            for (int k = 0; k < nf; ++k) { frame(k, b); (void)cudaStreamQuery(0); }  // untimed lap
            CK(cudaDeviceSynchronize());
            std::vector<std::vector<float>> ms(nf);
            std::vector<float> lapMs;
            for (int lap = 0; lap < flyLaps; ++lap) {
                CK(cudaEventRecord(lap0));
                for (int k = 0; k < nf; ++k) {
                    pinholeKernel<<<(nr + 255) / 256, 256>>>(dRays, cams[k], side);
                    CK(cudaEventRecord(ev[2 * k]));
                    traceLaunch(b);
                    CK(cudaEventRecord(ev[2 * k + 1]));
                    (void)cudaStreamQuery(0);
                }
                CK(cudaEventRecord(lap1));
                CK(cudaEventSynchronize(lap1));
                for (int k = 0; k < nf; ++k) { float t; CK(cudaEventElapsedTime(&t, ev[2 * k], ev[2 * k + 1])); ms[k].push_back(t); }
                float t; CK(cudaEventElapsedTime(&t, lap0, lap1)); lapMs.push_back(t);
            }
            for (int k = 0; k < nf; ++k) printf("  FLY %s %s %.4f\n", trees[b].name.c_str(), views[k].name.c_str(), median(ms[k]));
            printf("  FLYLAP %s %.3f ms per lap (ray generation + trace, median of %d)\n", trees[b].name.c_str(), median(lapMs), flyLaps);
        }
        // Correctness, untimed: every frame through every BVH, hits compared with the first (fast build).
        // A last pass re-traces fast build (the reference) itself, to catch a flaky reference.
        std::vector<int> differ(trees.size() + 1, 0);
        std::vector<uint32_t> h0(nr), h1(nr);
        std::vector<float> t0(nr), t1(nr);
        for (int k = 0; k < nf; ++k)
            for (size_t b = 0; b <= trees.size(); ++b) {
                CK(cudaMemset(dHit, 0xcd, (size_t)nr * 4));
                frame(k, b % trees.size());
                if (!useOptix) retry.finish((unsigned long long)trees[b % trees.size()].root, dRays, dHit, dDist, dU, dV, nr);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(b ? h1.data() : h0.data(), dHit, nr * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(b ? t1.data() : t0.data(), dDist, nr * 4, cudaMemcpyDeviceToHost));
                if (!b) continue;
                for (int q = 0; q < nr; ++q) {
                    const bool a0 = h0[q] != 0xffffffffu, a1 = h1[q] != 0xffffffffu;
                    const int d = a0 != a1 || (a0 && std::fabs(t0[q] - t1[q]) > 1e-4f * std::max(1.0f, std::fabs(t0[q])));
                    differ[b] += d;
                    if (d && differ[b] <= 3)
                        printf("  DIFFRAY %s frame %d ray %d ref hit %08x t %g, got hit %08x t %g\n", b < trees.size() ? trees[b].name.c_str() : "fast_build_again",
                               k, q, h0[q], t0[q], h1[q], t1[q]);
                }
            }
        for (size_t b = 0; b < trees.size(); ++b) printf("  FLYDIFFER %s %d\n", trees[b].name.c_str(), differ[b]);
        printf("  FLYDIFFER fast_build_again %d\n", differ[trees.size()]);
        if (!useOptix) retry.report();
        for (auto& t : trees) printf("BUILDRESULT %s %s %.4f\n", sceneName.c_str(), t.name.c_str(), t.buildMs);
        return 0;
    }

    printf("\nTRACE (ms, median of 20; differ = rays whose hit or t differs from optix_fast_build)\n");
    for (const Rays& rs : makeRays(verts, nrays, views, camSet ? cam : nullptr)) {
        const int nr = (int)(rs.data.size() / 8);
        float* dRays;
        uint32_t *dHit, *dDist, *dU, *dV;
        CK(cudaMalloc((void**)&dRays, rs.data.size() * 4));
        CK(cudaMemcpy(dRays, rs.data.data(), rs.data.size() * 4, cudaMemcpyHostToDevice));
        for (uint32_t** p : {&dHit, &dDist, &dU, &dV}) CK(cudaMalloc((void**)p, nr * 4));
        auto launch = [&](CUdeviceptr root) {
            unsigned long long r = (unsigned long long)root | (0x10000000ull << 32);
            unsigned long long a1 = (unsigned long long)dRays, a2 = (unsigned long long)dHit, a3 = (unsigned long long)dDist,
                               a4 = (unsigned long long)dU, a5 = (unsigned long long)dV;
            int cnt = nr;
            void* params[] = {&r, &a1, &a2, &a3, &a4, &a5, &cnt};
            CU(cuLaunchKernel(fn, (nr + 31) / 32, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr));
        };
        auto run = [&](const Tree& t, std::vector<uint32_t>& hit, std::vector<float>& dist) {
            CK(cudaMemset(dHit, 0xcd, nr * 4));
            launch(t.root);
            retry.finish((unsigned long long)t.root, dRays, dHit, dDist, dU, dV, nr);
            hit.resize(nr);
            dist.resize(nr);
            CK(cudaMemcpy(hit.data(), dHit, nr * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(dist.data(), dDist, nr * 4, cudaMemcpyDeviceToHost));
        };
        std::vector<uint32_t> refHit, hit;
        std::vector<float> refT, t;
        run(trees[0], refHit, refT);
        {  // scene metrics of this ray set, from the reference: hits, distinct triangles hit, hit distances
            std::vector<uint8_t> seen(n, 0);
            std::vector<float> ts;
            int uniq = 0;
            for (int k = 0; k < nr; ++k) {
                if (refHit[k] == 0xffffffffu) continue;
                const uint32_t prim = refHit[k] & 0x0fffffffu;  // flag bits above the index (bit 30 or 29 seen)
                if (prim < n && !seen[prim]) { seen[prim] = 1; ++uniq; }
                ts.push_back(refT[k]);
            }
            std::sort(ts.begin(), ts.end());
            auto pct = [&](double q) { return ts.empty() ? 0.0f : ts[std::min(ts.size() - 1, (size_t)(q * ts.size()))]; };
            printf("  METRIC %s %s rays %d hits %zu hitrate %.1f%% uniquetris %d p10t %.0f p50t %.0f p90t %.0f\n", sceneName.c_str(),
                   rs.name.c_str(), nr, ts.size(), 100.0 * ts.size() / nr, uniq, pct(0.1), pct(0.5), pct(0.9));
            if (!depthDir.empty()) {
                std::vector<float> img(nr);
                for (int k = 0; k < nr; ++k) img[k] = refHit[k] == 0xffffffffu ? -1.0f : refT[k];
                FILE* fo = fopen((depthDir + "/" + rs.name + ".f32").c_str(), "wb");
                if (fo) { fwrite(img.data(), 4, nr, fo); fclose(fo); }
            }
        }
        std::vector<int> differ(trees.size()), hits(trees.size());
        for (size_t b = 0; b < trees.size(); ++b) {
            run(trees[b], hit, t);
            for (int k = 0; k < nr; ++k) {
                const bool h0 = refHit[k] != 0xffffffffu, h1 = hit[k] != 0xffffffffu;
                hits[b] += h1;
                differ[b] += h0 != h1 || (h0 && std::fabs(refT[k] - t[k]) > 1e-4f * std::max(1.0f, std::fabs(refT[k])));
            }
        }
        for (size_t k : tracePerm) { flushL2(); launch(trees[k].root); }  // warm-up
        warmClocks();
        std::vector<std::vector<float>> ms(trees.size());
        for (int r = 0; r < 20; ++r)
            for (size_t k = 0; k < trees.size(); ++k) {
                const size_t b = tracePerm[r % 2 ? trees.size() - 1 - k : k];
                flushL2();
                tm.start();
                launch(trees[b].root);
                ms[b].push_back(tm.stop());
            }
        printf("  [%s]\n", rs.name.c_str());
        for (size_t b = 0; b < trees.size(); ++b) {
            const float med = median(ms[b]);
            std::vector<float> dev;
            for (float x : ms[b]) dev.push_back(std::fabs(x - med));
            printf("  RESULT %s %s %s %.4f +-%.4f hits %d differ %d\n", sceneName.c_str(), rs.name.c_str(), trees[b].name.c_str(),
                   med, median(dev), hits[b], differ[b]);
        }
        for (void* p : {(void*)dRays, (void*)dHit, (void*)dDist, (void*)dU, (void*)dV}) CK(cudaFree(p));
    }
    retry.report();
    for (auto& t : trees) printf("BUILDRESULT %s %s %.4f\n", sceneName.c_str(), t.name.c_str(), t.buildMs);
    return 0;
}
