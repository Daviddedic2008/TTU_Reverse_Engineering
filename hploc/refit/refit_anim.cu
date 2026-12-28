// refit_anim <scene> <ttu_trace_status.cubin> <views file> <out.csv> [rounds = 6] [frames per loop = 60] [loops = 2] [movements = 0123]: animated mesh, QPLOC against OptiX fast build.
// Every frame both refit their tree of the rest pose, and both also rebuild. Same vertices + index buffer. All four trees trace the frame's camera rays
// (8 views of 512 x 512) and the bounce rays from their hits; hits must match the rebuilt OptiX tree's. Each loop ends in the rest pose.
#include <cuda.h>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>
#include "../hploc_builder.hpp"
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
#define CU(x) do { CUresult e = (x); if (e != CUDA_SUCCESS) { printf("%s: cuda error %d\n", #x, (int)e); exit(1); } } while (0)
#define OX(x) do { OptixResult e = (x); if (e != OPTIX_SUCCESS) { printf("%s: optix error %d\n", #x, (int)e); exit(1); } } while (0)

struct Move { int kind; float c[3], y0, h, s, cs, sn, t[3]; };  // kind 0 rest pose, 1 bend, 2 rotate about y, 3 twist, 4 translate by t; s: angle at the top
__global__ void moveKernel(const float* in, float* out, uint32_t nv, Move m) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nv) return;
    float p[3] = {in[3 * i], in[3 * i + 1], in[3 * i + 2]};
    const float x = p[0] - m.c[0], z = p[2] - m.c[2], h = p[1] - m.y0;
    if (m.kind == 4) { for (int k = 0; k < 3; ++k) p[k] += m.t[k]; }
    else if (m.kind == 1) {  // the vertical axis becomes an arc
        const float k = m.s / m.h, a = k * h, r = sinf(0.5f * a);
        p[0] = m.c[0] + 2 * r * r / k + x * cosf(a); p[1] = m.y0 + sinf(a) / k - x * sinf(a);
    } else if (m.kind) {
        const float a = m.s * h / m.h, cs = m.kind == 2 ? m.cs : cosf(a), sn = m.kind == 2 ? m.sn : sinf(a);
        p[0] = m.c[0] + cs * x - sn * z; p[2] = m.c[2] + sn * x + cs * z;
    }
    for (int k = 0; k < 3; ++k) out[3 * i + k] = p[k];
}
struct Cam { float e[3], f[3], r[3], u[3], th, tmax; };
__global__ void cameraKernel(float* rays, Cam c, int side) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= side * side) return;
    const float x = ((k % side + 0.5f) / side * 2 - 1) * c.th, y = (1 - (k / side + 0.5f) / side * 2) * c.th;
    float d[3], l = 0;
    for (int a = 0; a < 3; ++a) { d[a] = c.f[a] + x * c.r[a] + y * c.u[a]; l += d[a] * d[a]; }
    l = 1 / sqrtf(l);
    for (int a = 0; a < 3; ++a) { rays[8 * k + a] = c.e[a]; rays[8 * k + 4 + a] = d[a] * l; }
    rays[8 * k + 3] = 0; rays[8 * k + 7] = c.tmax;
}
__device__ uint32_t rng(uint32_t& s) { s = s * 747796405u + 2891336453u; const uint32_t w = ((s >> ((s >> 28) + 4)) ^ s) * 277803737u; return (w >> 22) ^ w; }
__global__ void bounceKernel(const float* rays, const uint32_t* id, const float* t, const float* v, const uint32_t* ix, int n, float eps, float tmax, uint32_t seed, float* out, uint32_t* count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || id[i] == ~0u) return;
    const float* r = rays + 8 * i; const uint32_t* f = ix + 3 * (size_t)(id[i] & 0x0fffffffu);  // (top bits: flags)
    const float *a = v + 3 * f[0], *b = v + 3 * f[1], *c = v + 3 * f[2];
    const float e[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, g[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    float N[3] = {e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0]};
    float l = sqrtf(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]);
    if (!(l > 0)) return;
    l = (N[0] * r[4] + N[1] * r[5] + N[2] * r[6] > 0 ? -1 : 1) / l;
    uint32_t s = seed ^ (i * 2654435761u); rng(s);
    const float z = 1 - 2 * (rng(s) * 2.3283064e-10f), ph = 6.2831853f * (rng(s) * 2.3283064e-10f), q = sqrtf(fmaxf(0, 1 - z * z));
    float d[3] = {q * cosf(ph), q * sinf(ph), z}, m = 0;  // normal + point on the sphere: cosine-weighted
    for (int k = 0; k < 3; ++k) { N[k] *= l; d[k] += N[k]; m += d[k] * d[k]; }
    if (!(m > 1e-8f)) return;
    m = 1 / sqrtf(m);
    float* o = out + 8 * (size_t)atomicAdd(count, 1u);
    for (int k = 0; k < 3; ++k) { o[k] = r[k] + t[i] * r[4 + k] + eps * N[k]; o[4 + k] = d[k] * m; }
    o[3] = 0; o[7] = tmax;
}
__global__ void checkKernel(const uint32_t* id, const float* t, const uint32_t* s0, const uint32_t* s1, const uint32_t* rid, const float* rt, int n, float eps, uint32_t* c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (s0[i] | s1[i]) atomicAdd(c, 1u);  // stopped early
    const bool a = id[i] != ~0u, b = rid[i] != ~0u;
    if (a != b || (a && fabsf(t[i] - rt[i]) > eps)) atomicAdd(c + 1, 1u);
}
__global__ void spinKernel(long long cycles) { const long long t0 = clock64(); while (clock64() - t0 < cycles) {} }

static cudaEvent_t ea, eb;
static void* flushBuf;
static void flushL2() { static int k = 0; CK(cudaMemsetAsync(flushBuf, ++k & 255, 256u << 20)); CK(cudaDeviceSynchronize()); }
template <class F> static float timed(F&& f) {
    CK(cudaEventRecord(ea)); f(); (void)cudaStreamQuery(0); CK(cudaEventRecord(eb)); CK(cudaEventSynchronize(eb)); float m; CK(cudaEventElapsedTime(&m, ea, eb)); return m;
}
template <class F> static float cold(F&& f) { spinKernel<<<64, 128>>>(3000000ll); flushL2(); return timed(f); }  // 1 ms of work first: full clocks

static CUfunction fnTrace;
static uint32_t *oId, *oS0, *oS1, *rId, *dCount; static float *oT, *rT;
static long long g_left = 0;
struct Traced { float ms; uint32_t differ; };
static Traced trace(CUdeviceptr bvh, float* rays, int n, float eps, bool ref) {
    unsigned long long R = bvh | (0x10000000ull << 32); void* prm[] = {&R, &rays, &oId, &oT, &oS0, &oS1, &n};
    auto go = [&] { CU(cuLaunchKernel(fnTrace, (n + 31) / 32, 1, 1, 32, 1, 1, 0, nullptr, prm, nullptr)); };
    go(); float m[3]; for (float& x : m) x = timed(go); std::sort(m, m + 3);
    uint32_t c[2];
    for (int k = 0;; ++k) {  // the RT core can stop early when the GPU is shared: trace again (not timed)
        CK(cudaMemset(dCount, 0, 8)); checkKernel<<<(n + 127) / 128, 128>>>(oId, oT, oS0, oS1, ref ? oId : rId, ref ? oT : rT, n, eps, dCount); CK(cudaMemcpy(c, dCount, 8, cudaMemcpyDeviceToHost));
        if (!c[0]) break;
        if (k == 16) { g_left += c[0]; break; }
        go();
    }
    if (ref) { CK(cudaMemcpy(rId, oId, n * 4ull, cudaMemcpyDeviceToDevice)); CK(cudaMemcpy(rT, oT, n * 4ull, cudaMemcpyDeviceToDevice)); }
    return {m[1], c[1]};
}

struct Optix {  // fast build, not compacted
    OptixDeviceContext ctx; OptixAccelBuildOptions ao{}; OptixBuildInput in{}; OptixAccelBufferSizes bs{}; CUdeviceptr tmp, out, dV; unsigned gf = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT; OptixTraversableHandle h{};
    Optix(OptixDeviceContext c, CUdeviceptr v, uint32_t nv, CUdeviceptr ix, uint32_t n, bool upd) : ctx(c), dV(v) {
        in.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES; auto& t = in.triangleArray; t.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3; t.numVertices = nv; t.vertexBuffers = &dV; t.vertexStrideInBytes = 12;
        t.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3; t.indexBuffer = ix; t.numIndexTriplets = n; t.flags = &gf; t.numSbtRecords = 1;
        ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_BUILD | (upd ? OPTIX_BUILD_FLAG_ALLOW_UPDATE : 0); ao.operation = OPTIX_BUILD_OPERATION_BUILD; OX(optixAccelComputeMemoryUsage(ctx, &ao, &in, 1, &bs));
        CK(cudaMalloc((void**)&tmp, std::max(bs.tempSizeInBytes, bs.tempUpdateSizeInBytes))); CK(cudaMalloc((void**)&out, bs.outputSizeInBytes));
    }
    Optix(const Optix&) = delete;
    void run(bool update) { ao.operation = update ? OPTIX_BUILD_OPERATION_UPDATE : OPTIX_BUILD_OPERATION_BUILD; OX(optixAccelBuild(ctx, 0, &ao, &in, 1, tmp, update ? bs.tempUpdateSizeInBytes : bs.tempSizeInBytes, out, bs.outputSizeInBytes, &h, nullptr, 0)); }
    CUdeviceptr root() { uint32_t o; CK(cudaMemcpy(&o, (void*)(out + 0x20), 4, cudaMemcpyDeviceToHost)); return out + o; }
};

int main(int argc, char** argv) {
    if (argc < 5) { printf("refit_anim <scene> <ttu_trace_status.cubin> <views> <out.csv> [rounds] [frames]\n"); return 1; }
    const int rounds = argc > 5 ? atoi(argv[5]) : 6, frames = argc > 6 ? atoi(argv[6]) : 60, loops = argc > 7 ? atoi(argv[7]) : 2, side = 512; const std::string moves = argc > 8 ? argv[8] : "0123"; const int nm = (int)moves.size();
    std::vector<float> V; { std::string f = argv[1]; if (f.substr(f.size() - 4) == ".bin") { std::ifstream b(f, std::ios::binary | std::ios::ate); V.resize((size_t)b.tellg() / 36 * 9); b.seekg(0); b.read((char*)V.data(), V.size() * 4); } else { std::ifstream b(f); float x; while (b >> x) V.push_back(x); V.resize(V.size() / 9 * 9); } }
    const uint32_t n = (uint32_t)(V.size() / 9); if (n < 2) { printf("cannot read %s\n", argv[1]); return 1; }
    std::vector<uint32_t> I(n * 3ull); std::vector<float> U; { std::map<std::tuple<float, float, float>, uint32_t> m; for (uint32_t i = 0; i < n * 3; ++i) { auto r = m.emplace(std::make_tuple(V[3 * i], V[3 * i + 1], V[3 * i + 2]), (uint32_t)(U.size() / 3)); if (r.second) U.insert(U.end(), &V[3 * i], &V[3 * i] + 3); I[i] = r.first->second; } }
    const uint32_t nv = (uint32_t)(U.size() / 3); float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f}, D = 0; for (size_t i = 0; i < U.size(); ++i) { lo[i % 3] = std::min(lo[i % 3], U[i]); hi[i % 3] = std::max(hi[i % 3], U[i]); }
    for (int a = 0; a < 3; ++a) D += (hi[a] - lo[a]) * (hi[a] - lo[a]); D = std::sqrt(D);
    float *dU0, *dU; uint32_t* dI; CK(cudaMalloc((void**)&dU0, U.size() * 4)); CK(cudaMalloc((void**)&dU, U.size() * 4)); CK(cudaMalloc((void**)&dI, I.size() * 4)); CK(cudaMemcpy(dU0, U.data(), U.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dI, I.data(), I.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&flushBuf, 256u << 20)); CK(cudaEventCreate(&ea)); CK(cudaEventCreate(&eb));
    // rays: fixed cameras
    std::vector<Cam> cams; { std::ifstream f(argv[3]); std::string l, nm; while (std::getline(f, l)) { if (l.empty() || l[0] == '#') continue; std::stringstream s(l); float e[3], d[3], u[3], fov; if (!(s >> nm >> e[0] >> e[1] >> e[2] >> d[0] >> d[1] >> d[2] >> u[0] >> u[1] >> u[2] >> fov)) continue;
        auto nrm = [](float* a) { const float k = 1 / std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); for (int i = 0; i < 3; ++i) a[i] *= k; }; auto crs = [](const float* a, const float* b, float* o) { o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0]; };
        Cam c; nrm(d); for (int i = 0; i < 3; ++i) { c.e[i] = e[i]; c.f[i] = d[i]; } crs(d, u, c.r); nrm(c.r); crs(c.r, c.f, c.u); c.th = std::tan(fov * 0.5f * 3.14159265f / 180); c.tmax = 10 * D; cams.push_back(c); } }
    const int nc = (int)cams.size() * side * side; if (!nc) { printf("no views\n"); return 1; }
    float *dCam, *dBnc; CK(cudaMalloc((void**)&dCam, nc * 32ull)); CK(cudaMalloc((void**)&dBnc, nc * 32ull)); for (size_t i = 0; i < cams.size(); ++i) cameraKernel<<<(side * side + 127) / 128, 128>>>(dCam + i * side * side * 8, cams[i], side);
    for (void** p : {(void**)&oId, (void**)&oT, (void**)&oS0, (void**)&oS1, (void**)&rId, (void**)&rT}) CK(cudaMalloc(p, nc * 4ull)); CK(cudaMalloc((void**)&dCount, 16));
    std::ifstream cf(argv[2], std::ios::binary); std::vector<char> cub((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>()); CUmodule mod; CU(cuModuleLoadData(&mod, cub.data())); CU(cuModuleGetFunction(&fnTrace, mod, "ttu_bvh_trace"));
    OX(optixInit()); OptixDeviceContext ctx; OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx));
    Optix oR(ctx, (CUdeviceptr)dU, nv, (CUdeviceptr)dI, n, true), oB(ctx, (CUdeviceptr)dU, nv, (CUdeviceptr)dI, n, false); ttu::HplocBuilder qR(n, ttu::HplocOptions::qploc()), qB(n, ttu::HplocOptions::qploc());
    printf("%u triangles, %u vertices, %d camera rays, %d rounds x %d movements x %d frames\n", n, nv, nc, rounds, nm, frames * loops);
    for (int i = 0; i < 12; ++i) { spinKernel<<<64, 128>>>(300000000ll); for (int k = 0; k < 40; ++k) flushL2(); }
    FILE* csv = fopen(argv[4], "w"); if (!csv) { printf("cannot write %s\n", argv[4]); return 1; }
    fprintf(csv, "round,move,frame,q_first,refit_q,refit_o,build_q,build_o,repacked,complets,mb_q,cam_rq,cam_ro,cam_bq,cam_bo,bnc_rq,bnc_ro,bnc_bq,bnc_bo,ncam,nbnc,differ\n");
    const char* names[] = {"bend", "rotate", "twist", "translate"}; const auto t0 = std::chrono::steady_clock::now(); long long bad = 0; int done = 0;
    for (int r = 0; r < rounds; ++r) for (int kk = 0; kk < nm; ++kk) {
        const int kind = moves[r & 1 ? nm - 1 - kk : kk] - '0'; Move m{}; for (int a = 0; a < 3; ++a) m.c[a] = 0.5f * (lo[a] + hi[a]); m.y0 = lo[1]; m.h = hi[1] - lo[1];
        auto pose = [&](int kd) { Move q = m; q.kind = kd; moveKernel<<<(nv + 127) / 128, 128>>>(dU0, dU, nv, q); CK(cudaDeviceSynchronize()); };
        pose(0); qR.build(dU, n, 0, dI); oR.run(false); qB.build(dU, n, 0, dI); oB.run(false); CK(cudaDeviceSynchronize());
        float worst = 0, sq = 0, so = 0; uint32_t df = 0;
        for (int f = 1; f <= frames * loops; ++f) {
            const double ph = 2 * 3.14159265358979 * f / frames; m.s = (float)((kind == 0 ? 0.7854 : 1.5708) * std::sin(ph)); m.cs = (float)std::cos(ph); m.sn = (float)std::sin(ph);
            const bool rest = f % frames == 0; m.t[0] = rest ? 0 : (float)(D * std::sin(ph)); m.t[1] = rest ? 0 : (float)(0.5 * D * std::sin(2 * ph)); m.t[2] = rest ? 0 : (float)(D * (1 - std::cos(ph)));  // a loop 2 diagonals wide; the cameras follow
            for (size_t i = 0; i < cams.size(); ++i) { Cam c = cams[i]; if (kind == 3) for (int a = 0; a < 3; ++a) c.e[a] += m.t[a]; cameraKernel<<<(side * side + 127) / 128, 128>>>(dCam + i * side * side * 8, c, side); }
            pose(f % frames == 0 || (kind == 0 && std::fabs(m.s) < 1e-6f) ? 0 : kind + 1);  // bend up to 45 degrees at the top, rotate 360, twist up to 90 at the top
            const bool qf = (r + f) & 1; float tq, to, bq, bo;  // who goes first swaps every frame
            auto fq = [&] { tq = cold([&] { qR.refit(dU, 0, dI); }); }; auto fo = [&] { to = cold([&] { oR.run(true); }); };
            if (qf) { fq(); fo(); } else { fo(); fq(); }
            auto gq = [&] { bq = cold([&] { qB.build(dU, n, 0, dI); }); }; auto go = [&] { bo = cold([&] { oB.run(false); }); };
            if (qf) { gq(); go(); } else { go(); gq(); }
            if (qR.overflowed()) { printf("QPLOC refit overflowed\n"); return 1; }
            const CUdeviceptr T[4] = {(CUdeviceptr)qR.bvh(), oR.root(), (CUdeviceptr)qB.bvh(), oB.root()}; Traced c[4], b[4]; uint32_t nb = 0;
            const float eps = 1e-5f * D;
            trace(T[3], dCam, nc, eps, true);  // reference hits, and the bounce rays that leave them
            CK(cudaMemset(dCount, 0, 4)); bounceKernel<<<(nc + 127) / 128, 128>>>(dCam, rId, rT, dU, dI, nc, 1e-4f * D, 10 * D, 1234u + f, dBnc, dCount); CK(cudaMemcpy(&nb, dCount, 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < 4; ++i) { const int k = qf ? i : 3 - i; c[k] = trace(T[k], dCam, nc, eps, false); }
            trace(T[3], dBnc, (int)nb, eps, true);
            for (int i = 0; i < 4; ++i) { const int k = qf ? i : 3 - i; b[k] = trace(T[k], dBnc, (int)nb, eps, false); }
            uint32_t d = 0; for (int k = 0; k < 4; ++k) d += c[k].differ + b[k].differ; bad += d; df += d; sq += tq; so += to; worst = std::max(worst, tq);
            fprintf(csv, "%d,%s,%d,%d,%.4f,%.4f,%.4f,%.4f,%u,%u,%.2f", r, names[kind], f, (int)qf, tq, to, bq, bo, qR.repackedCount(), qB.completCount(), qR.usedBytes() / 1048576.0);
            for (auto* a : {c, b}) for (int k = 0; k < 4; ++k) fprintf(csv, ",%.4f", a[k].ms);
            fprintf(csv, ",%d,%u,%u\n", nc, nb, d); fflush(csv);
        }
        ++done; const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[%d/%d] %4.0f s, ETA %4.0f s | round %d %-6s  mean refit QPLOC %.3f ms (worst %.3f), OptiX %.3f ms  differ %u\n", done, rounds * nm, el, el / done * (rounds * nm - done), r + 1, names[kind], sq / (frames * loops), worst, so / (frames * loops), df); fflush(stdout);
    }
    fclose(csv); printf("wrong hits %lld, rays never finished %lld\n", bad, g_left); return bad != 0;
}
