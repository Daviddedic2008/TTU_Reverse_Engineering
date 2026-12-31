// Encoder test: build -> encode -> trace through the encoded bytes, compared with brute force.
//
//   nvcc -O2 -std=c++17 test_encode.cpp encode.cpp encode_check.cpp ../rt_format/blas.cpp ploc_build.cpp morton.cpp presplit.cpp collapse.cpp bvh_check.cpp -o test_encode.exe
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "encode.hpp"
#include "encode_check.hpp"

using namespace ttu;

static std::vector<Triangle> gridScene(int n) {
    std::vector<Triangle> t;
    uint32_t id = 0;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            const float x = (float)i, y = (float)j;
            t.push_back({{{x, y, 0}, {x + 1, y, 0}, {x, y + 1, 0}}, id++});
            t.push_back({{{x + 1, y, 0}, {x + 1, y + 1, 0}, {x, y + 1, 0}}, id++});
        }
    return t;
}

static std::vector<Triangle> randomScene(int n, float size, std::mt19937& rng) {
    std::uniform_real_distribution<float> pos(-10, 10), off(-size, size);
    std::vector<Triangle> t;
    for (int i = 0; i < n; ++i) {
        const vec3 c = {pos(rng), pos(rng), pos(rng)};
        t.push_back({{c + vec3{off(rng), off(rng), off(rng)}, c + vec3{off(rng), off(rng), off(rng)},
                      c + vec3{off(rng), off(rng), off(rng)}}, (uint32_t)i * 7 + 3});
    }
    return t;
}

static bool run(const std::string& name, const std::vector<Triangle>& tris, std::mt19937& rng) {
    const Bvh bvh = buildPLOC(tris);
    const EncodedBlas blas = encodeBVH(bvh);

    Aabb scene;
    for (const Triangle& t : tris) scene.grow(bounds(t));
    std::uniform_real_distribution<float> u(0, 1);
    int rays = 2000, hits = 0, wrong = 0;
    for (int r = 0; r < rays; ++r) {
        const vec3 target = {scene.lo.x + u(rng) * (scene.hi.x - scene.lo.x), scene.lo.y + u(rng) * (scene.hi.y - scene.lo.y),
                             scene.lo.z + u(rng) * (scene.hi.z - scene.lo.z)};
        const vec3 orig = target + vec3{u(rng) - 0.5f, u(rng) - 0.5f, u(rng) - 0.5f} * 40.0f;
        const vec3 dir = target - orig;
        const Hit a = traceEncoded(blas, orig, dir), b = traceBruteForce(tris, orig, dir);
        hits += b.hit;
        if (a.hit != b.hit || (a.hit && (a.t != b.t))) ++wrong;
    }
    const double triPerBlock = blas.numBlocks ? (double)tris.size() / blas.numBlocks : 0;
    printf("%-13s %6zu tris -> %5u complets, %5u blocks (%.1f tris/block), %8zu bytes   %4d/%d rays hit, %d differ\n",
           name.c_str(), tris.size(), blas.numComplets, blas.numBlocks, triPerBlock, blas.bytes.size(), hits, rays, wrong);
    return wrong == 0;
}

int main() {
    std::mt19937 rng(2);
    bool ok = true;
    ok &= run("1 triangle", {gridScene(1)[0]}, rng);
    ok &= run("grid 2x2", gridScene(2), rng);
    ok &= run("grid 8x8", gridScene(8), rng);
    ok &= run("grid 32x32", gridScene(32), rng);
    ok &= run("grid 128x128", gridScene(128), rng);
    ok &= run("random 10k", randomScene(10000, 0.3f, rng), rng);
    ok &= run("random 100k", randomScene(100000, 0.1f, rng), rng);
    printf(ok ? "ALL OK\n" : "FAILURES\n");
    return ok ? 0 : 1;
}
