// refit <scene.raw|scene.bin>: how OptiX leaves room for refits. Builds with ALLOW_UPDATE off / on, refits after moving the
// vertices, and decodes the raw trees: block fill, stored vs needed coordinate widths, free bits, leaf box looseness.
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "../../bvh/blas.hpp"
#include "../../bvh/encode_check.hpp"
using namespace ttu; using namespace ttu::layout;
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
#define OX(x) do { OptixResult e = (x); if (e != OPTIX_SUCCESS) { printf("%s: optix error %d\n", #x, (int)e); exit(1); } } while (0)
static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static int hb(uint32_t v) { int n = 0; while (v) { ++n; v >>= 1; } return n; }
struct Box { float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
    void grow(const vec3& p) { const float q[3] = {p.x, p.y, p.z}; for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], q[a]); hi[a] = std::max(hi[a], q[a]); } }
    double area() const { double x = hi[0] - lo[0], y = hi[1] - lo[1], z = hi[2] - lo[2]; return x * y + y * z + z * x; } };
struct Info { std::vector<uint32_t> layout; };  // per block, in walk order: hash of what a refit could keep (triangle count, indices, IDs)

static void analyse(const char* name, const std::vector<uint8_t>& B, const std::vector<float>& V, const std::vector<uint32_t>& I) {
    uint32_t root = 0; memcpy(&root, &B[0x20], 4);
    if (root % 128) { printf("  root offset %u not 128-aligned\n", root); return; }
    const size_t nTri = I.size() / 3; std::vector<uint8_t> seen(nTri, 0); std::unordered_map<int64_t, std::vector<Triangle>> dec;
    std::map<int, long long> modes, types, np_h, nt_h; std::map<std::string, long long> kh;
    long long comp = 0, leaves = 0, tris = 0, blocks = 0, wrongV = 0, bad = 0, outside = 0; double freeB = 0, stored = 0, need = 0, boxA = 0, tightA = 0, unq = 0, maxErr = 0; long long full = 0;
    struct It { int64_t c; }; std::vector<int64_t> st = {(int64_t)root / 128}; const int64_t N128 = B.size() / 128;
    while (!st.empty()) {
        const int64_t c = st.back(); st.pop_back(); if (c < 0 || c >= N128) { ++bad; continue; } ++comp;
        const InternalNode& n = *(const InternalNode*)&B[c * 128]; ++types[n.type]; if (n.type != kCompletType && n.type != 0x40) { ++bad; continue; }  // 0x40: seen in the driver's uncompacted trees
        const float o[3] = {n.cx, n.cy, n.cz}; const uint8_t ex[3] = {n.ex, n.ey, n.ez};
        int64_t blk = c + (int32_t)n.leafWindowOffset / 128; uint32_t pos = n.firstTriangleInLeaf, rank = 0;
        for (int k = 0; k < 12; ++k) {
            const ChildRecord& r = n.childRecords[k]; const uint8_t q[6] = {r.xlo, r.xhi, r.ylo, r.yhi, r.zlo, r.zhi};
            if (q[0] > q[1] || q[2] > q[3] || q[4] > q[5]) continue;
            if (!r.endTriangleIdx && !r.triangleBlocksCovered) { st.push_back(c + (int32_t)n.childGroupOffset + rank++); continue; }
            ++leaves; Box L, T; for (int a = 0; a < 3; ++a) { const float s = ex[a] ? ldexpf(1, ex[a] - 135) : 0; L.lo[a] = o[a] + q[2 * a] * s; L.hi[a] = o[a] + (q[2 * a + 1] + 1) * s; }
            const int64_t eb = blk + r.triangleBlocksCovered; const uint32_t et = r.endTriangleIdx;
            const bool toEnd = et == 15;  // the last child may say 15: to the end of block eb
            while (blk != eb || pos != et) {
                if (toEnd && blk > eb) break;
                if (blk < 0 || blk >= N128 || blk > eb) { ++bad; blk = eb; pos = et; break; }
                const TriangleBlock& b = *(const TriangleBlock*)&B[blk * 128];
                auto f = dec.find(blk);
                if (f == dec.end()) {
                    ++blocks; ++modes[b.header.mode]; f = dec.emplace(blk, std::vector<Triangle>()).first;
                    if (b.header.mode == 1) {
                        f->second = decodeTriangleBlock(b); const auto& t = f->second; const int nt = (int)t.size(), k[3] = {(int)b.header.kxMinus1 + 1, (int)b.header.kyMinus1 + 1, (int)b.header.kzMinus1 + 1}, w = b.header.primBitsMinus1 + 1;
                        int mx = 2; for (int j = 1; j < nt; ++j) for (int s : {2, 6, 10}) { uint32_t e = 0; const int at = (int)kPayloadTriTop - 14 * j; for (int z = 0; z < 4; ++z) e |= ((b.payload[(at + s + z) / 8] >> ((at + s + z) % 8)) & 1) << z; mx = std::max(mx, (int)e); }
                        const int np = mx + 1, used = (np - 1) * (k[0] + k[1] + k[2]) + 2 + (nt - 1) * (14 + w); freeB += 864 - used; full += used + 14 + w + (k[0] + k[1] + k[2]) > 864;
                        uint32_t d[3] = {}; std::unordered_set<std::string> u; for (auto& x : t) for (auto& p : x.v) { d[0] |= bits(p.x) ^ bits(b.vx); d[1] |= bits(p.y) ^ bits(b.vy); d[2] |= bits(p.z) ^ bits(b.vz); u.insert(std::string((const char*)&p, 12)); }
                        uint32_t all = d[0] | d[1] | d[2]; int sh = 0; while (all && !((all >> sh) & 1)) ++sh;
                        for (int a = 0; a < 3; ++a) { stored += k[a]; need += std::max(1, hb(d[a]) - sh); } unq += np; (void)u; ++np_h[np]; ++nt_h[nt];
                        char s[32]; snprintf(s, sizeof s, "%d/%d/%d", k[0], k[1], k[2]); ++kh[s];
                    }
                }
                if (b.header.mode != 1) { blk = eb; pos = et; break; }
                const auto& t = f->second; if (pos >= t.size()) { ++blk; pos = 0; continue; }
                const Triangle& x = t[pos++]; ++tris; if (x.primId >= nTri) { ++bad; continue; } ++seen[x.primId];
                bool same[3] = {true, true, true};  // the block may start at any corner
                for (int rot = 0; rot < 3; ++rot) for (int v = 0; v < 3; ++v) same[rot] = same[rot] && !memcmp(&x.v[(v + rot) % 3], &V[3 * (size_t)I[3 * x.primId + v]], 12);
                wrongV += !(same[0] || same[1] || same[2]);
                for (auto& p : x.v) { T.grow(p); const float g[3] = {p.x, p.y, p.z}; bool in = true; for (int a = 0; a < 3; ++a) in = in && g[a] >= L.lo[a] && g[a] <= L.hi[a]; outside += !in; }
            }
            if (T.lo[0] < 1e29f) { boxA += L.area(); tightA += T.area(); }
        }
    }
    long long miss = 0, dup = 0, flat = 0;
    for (size_t t = 0; t < nTri; ++t) {
        miss += !seen[t]; dup += seen[t] > 1; if (seen[t]) continue;
        const float *a = &V[3 * (size_t)I[3 * t]], *b = &V[3 * (size_t)I[3 * t + 1]], *c = &V[3 * (size_t)I[3 * t + 2]];
        const vec3 x = cross({b[0] - a[0], b[1] - a[1], b[2] - a[2]}, {c[0] - a[0], c[1] - a[1], c[2] - a[2]}); flat += dot(x, x) == 0.0f;
    }
    printf("  %-26s complets %6lld  leaves %6lld  blocks %6lld | tris/block %5.2f  verts/block %5.2f | width bits/axis stored %5.2f needed %5.2f | free bits/block %5.1f of 864, blocks with no room for one more %4.1f%% | leaf box / tight box %.4f\n", name, comp, leaves, blocks,
           (double)tris / blocks, unq / blocks, stored / blocks / 3, need / blocks / 3, freeB / blocks, 100.0 * full / blocks, boxA / tightA);
    printf("  %26s modes:", ""); for (auto& m : modes) printf(" %d x%lld", m.first, m.second);
    printf(" types:"); for (auto& m : types) printf(" %02x x%lld", m.first, m.second);
    printf("  missing %lld (%lld zero-area) dup %lld wrong verts %lld outside box %lld bad %lld\n", miss, flat, dup, wrongV, outside, bad);
    std::vector<std::pair<long long, std::string>> top; for (auto& x : kh) top.push_back({x.second, x.first}); std::sort(top.rbegin(), top.rend());
    printf("  %26s kx/ky/kz top:", ""); for (size_t i = 0; i < top.size() && i < 4; ++i) printf(" %s %.0f%%", top[i].second.c_str(), 100.0 * top[i].first / blocks);
    printf(" | tris/block:"); for (auto& x : nt_h) if (100.0 * x.second / blocks >= 3) printf(" %d:%.0f%%", x.first, 100.0 * x.second / blocks); printf("\n");
}
int main(int argc, char** argv) {
    std::vector<float> soup; const std::string s = argv[1];
    if (s.substr(s.size() - 4) == ".bin") { FILE* f = fopen(argv[1], "rb"); _fseeki64(f, 0, SEEK_END); soup.resize(_ftelli64(f) / 4); rewind(f); fread(soup.data(), 4, soup.size(), f); fclose(f); }
    else { FILE* f = fopen(argv[1], "r"); float x; while (fscanf(f, "%f", &x) == 1) soup.push_back(x); fclose(f); }
    std::unordered_map<std::string, uint32_t> map; std::vector<float> V; std::vector<uint32_t> I;
    for (size_t i = 0; i < soup.size() / 3; ++i) { auto r = map.try_emplace(std::string((const char*)&soup[3 * i], 12), (uint32_t)(V.size() / 3)); if (r.second) V.insert(V.end(), &soup[3 * i], &soup[3 * i] + 3); I.push_back(r.first->second); }
    const uint32_t nv = (uint32_t)(V.size() / 3), nt = (uint32_t)(I.size() / 3); float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
    for (size_t i = 0; i < V.size(); ++i) { lo[i % 3] = std::min(lo[i % 3], V[i]); hi[i % 3] = std::max(hi[i % 3], V[i]); }
    const float ext = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]}); printf("%u triangles, %u vertices, extent %g\n", nt, nv, ext);
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContext ctx; OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx));
    CUdeviceptr dV, dI; CK(cudaMalloc((void**)&dV, V.size() * 4)); CK(cudaMalloc((void**)&dI, I.size() * 4)); CK(cudaMemcpy((void*)dI, I.data(), I.size() * 4, cudaMemcpyHostToDevice));
    auto up = [&](const std::vector<float>& v) { CK(cudaMemcpy((void*)dV, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); };
    unsigned gf = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT; OptixBuildInput in{}; in.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES; auto& ta = in.triangleArray;
    ta.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3; ta.numVertices = nv; ta.vertexBuffers = &dV; ta.vertexStrideInBytes = 12; ta.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3; ta.indexBuffer = dI; ta.numIndexTriplets = nt; ta.flags = &gf; ta.numSbtRecords = 1;
    std::mt19937 g(1); std::uniform_real_distribution<float> U(-1, 1);
    std::vector<std::pair<std::string, std::vector<float>>> moves; moves.push_back({"same vertices", V});
    for (float a : {1e-4f, 1e-2f}) { auto m = V; for (auto& x : m) x += a * ext * U(g); char b[40]; snprintf(b, sizeof b, "jitter %g%% of extent", a * 100); moves.push_back({b, m}); }
    { auto m = V; for (size_t i = 0; i < m.size(); ++i) m[i] = U(g) * ext * powf(2.f, 20 * U(g)); moves.push_back({"random, wild exponents", m}); }
    for (unsigned pref : {OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, OPTIX_BUILD_FLAG_PREFER_FAST_TRACE}) for (int upd = 0; upd < 2; ++upd) {
        OptixAccelBuildOptions ao{}; ao.buildFlags = pref | (upd ? OPTIX_BUILD_FLAG_ALLOW_UPDATE : 0); ao.operation = OPTIX_BUILD_OPERATION_BUILD; OptixAccelBufferSizes bs{}; OX(optixAccelComputeMemoryUsage(ctx, &ao, &in, 1, &bs));
        CUdeviceptr tmp, out; CK(cudaMalloc((void**)&tmp, std::max(bs.tempSizeInBytes, bs.tempUpdateSizeInBytes))); CK(cudaMalloc((void**)&out, bs.outputSizeInBytes)); OptixTraversableHandle h; cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        auto go = [&](OptixBuildOperation op) { ao.operation = op; std::vector<float> ms; for (int r = 0; r < 9; ++r) { CK(cudaEventRecord(e0)); OX(optixAccelBuild(ctx, 0, &ao, &in, 1, tmp, op == OPTIX_BUILD_OPERATION_BUILD ? bs.tempSizeInBytes : bs.tempUpdateSizeInBytes, out, bs.outputSizeInBytes, &h, nullptr, 0)); CK(cudaEventRecord(e1)); CK(cudaDeviceSynchronize()); float t; CK(cudaEventElapsedTime(&t, e0, e1)); ms.push_back(t); } std::sort(ms.begin(), ms.end()); return ms[4]; };
        auto dump = [&] { std::vector<uint8_t> b(bs.outputSizeInBytes); CK(cudaMemcpy(b.data(), (void*)out, b.size(), cudaMemcpyDeviceToHost)); return b; };
        up(V); const float tb = go(OPTIX_BUILD_OPERATION_BUILD); printf("\n== %s, ALLOW_UPDATE %s: output %.1f MB, temp %.1f MB, update temp %.1f MB, build %.3f ms\n", pref == OPTIX_BUILD_FLAG_PREFER_FAST_BUILD ? "fast build" : "fast trace", upd ? "ON" : "off", bs.outputSizeInBytes / 1048576.0, bs.tempSizeInBytes / 1048576.0, bs.tempUpdateSizeInBytes / 1048576.0, tb);
        const auto base = dump(); analyse("build", base, V, I);
        if (upd) for (auto& m : moves) { up(V); go(OPTIX_BUILD_OPERATION_BUILD); up(m.second); const float tr = go(OPTIX_BUILD_OPERATION_UPDATE); auto d = dump(); size_t ch = 0; for (size_t i = 0; i < d.size(); ++i) ch += d[i] != base[i]; printf(" refit, %s: %.3f ms, %.1f%% of bytes changed\n", m.first.c_str(), tr, 100.0 * ch / d.size()); analyse("", d, m.second, I); }
        CK(cudaFree((void*)tmp)); CK(cudaFree((void*)out));
    }
}
