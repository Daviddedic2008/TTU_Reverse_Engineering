// PLOC-CPU test: builds BVHs for several scenes, with and without pre-splitting, validates them,
// compares a BVH ray trace with brute force on random rays, and prints each tree's SAH cost.
//
//   nvcc -O2 -std=c++17 test_bvh.cpp ploc_build.cpp morton.cpp presplit.cpp collapse.cpp bvh_check.cpp -o test_bvh.exe
#include <chrono>
#include <cmath>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "bvh.hpp"
#include "bvh_check.hpp"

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
                      c + vec3{off(rng), off(rng), off(rng)}}, (uint32_t)i});
    }
    return t;
}

static std::vector<Triangle> duplicateScene(int copies) {  // identical centroids: equal Morton codes
    std::vector<Triangle> t;
    for (int i = 0; i < copies; ++i) t.push_back({{{0, 0, 0}, {1, 0, 0}, {0, 1, (float)i * 1e-3f}}, (uint32_t)i});
    return t;
}

// SAH cost of the wide tree relative to the root's area, with the collapse's cost model:
// nodeCost (1.0) per visited wide node plus triCost (0.3) per tested triangle.
static double sahCost(const Bvh& bvh, const BuildOptions& o) {
    if (bvh.nodes.empty()) return 0;
    const double rootArea = Aabb{bvh.nodes[0].lo, bvh.nodes[0].hi}.area();
    if (rootArea <= 0) return 0;
    double cost = 0;
    for (const BvhNode& n : bvh.nodes) {
        const double p = Aabb{n.lo, n.hi}.area() / rootArea;
        cost += p * (n.isLeaf() ? o.triCost * n.triCount : o.nodeCost);
    }
    return cost;
}

// RAW mesh: one triangle per line, 9 floats (x y z of three vertices).
static std::vector<Triangle> loadRaw(const char* path) {
    std::vector<Triangle> t;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream in(line);
        Triangle tri{};
        if (in >> tri.v[0].x >> tri.v[0].y >> tri.v[0].z >> tri.v[1].x >> tri.v[1].y >> tri.v[1].z >> tri.v[2].x >> tri.v[2].y >> tri.v[2].z) {
            tri.primId = (uint32_t)t.size();
            t.push_back(tri);
        }
    }
    return t;
}

static int g_rays = 2000;
static bool argScene = false;
static float g_split = 0.0f;   // pre-split budget (0 = off)

static bool run(const std::string& name, const std::vector<Triangle>& tris, std::mt19937& rng) {
    BuildOptions opt;
    opt.splitBudget = g_split;
    const auto t0 = std::chrono::steady_clock::now();
    const Bvh bvh = buildPLOC(tris, opt);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    const std::string problem = validateBvh(bvh, opt);
    const BvhStats s = bvhStats(bvh);

    // Random rays from a box around the scene towards random points in it.
    Aabb scene;
    for (const Triangle& t : tris) scene.grow(bounds(t));
    std::uniform_real_distribution<float> u(0, 1);
    auto inside = [&]() { return vec3{scene.lo.x + u(rng) * (scene.hi.x - scene.lo.x), scene.lo.y + u(rng) * (scene.hi.y - scene.lo.y),
                                      scene.lo.z + u(rng) * (scene.hi.z - scene.lo.z)}; };
    const vec3 ext = scene.hi - scene.lo;
    const float spread = 2.0f * std::sqrt(dot(ext, ext));  // ray origins up to one scene diagonal away
    int rays = g_rays, hits = 0, wrong = 0;
    for (int r = 0; r < rays; ++r) {
        const vec3 target = inside();
        const vec3 orig = target + vec3{u(rng) - 0.5f, u(rng) - 0.5f, u(rng) - 0.5f} * (tris.size() > 1 && argScene ? spread : 40.0f);
        const vec3 dir = target - orig;
        const Hit a = traceBvh(bvh, orig, dir), b = traceBruteForce(tris, orig, dir);
        hits += b.hit;
        if (a.hit != b.hit || (a.hit && a.t != b.t)) ++wrong;  // same t = same closest distance
    }
    printf("%-14s %-8s %-7s %6zu tris  %8.2f ms  SAH %7.2f  %5u internal  %5u leaves  depth %2u  %.1f children/node  %.2f tris/leaf  "
           "%4d/%d rays hit, %d differ  %s\n",
           name.c_str(), "ploc", g_split > 0 ? "split" : "plain", bvh.tris.size(), ms, sahCost(bvh, opt), s.internalNodes, s.leaves, s.maxDepth, s.avgChildren, s.avgLeafSize, hits, rays,
           wrong, problem.empty() ? "valid" : ("INVALID: " + problem).c_str());
    return problem.empty() && wrong == 0;
}

int main(int argc, char** argv) {
    bool ok = true;
    if (argc > 1) {  // test_bvh <mesh.raw> [rays]: PLOC-CPU with and without pre-splitting on one file scene
        const std::vector<Triangle> tris = loadRaw(argv[1]);
        if (tris.empty()) { fprintf(stderr, "no triangles in %s\n", argv[1]); return 1; }
        g_rays = argc > 2 ? atoi(argv[2]) : 500;
        argScene = true;
        for (float split : {0.0f, 0.3f}) {
            std::mt19937 rng(1);
            g_split = split;
            ok &= run(argv[1], tris, rng);
        }
        printf(ok ? "ALL OK\n" : "FAILURES\n");
        return ok ? 0 : 1;
    }
    for (float split : {0.0f, 0.3f}) {
        g_split = split;
        std::mt19937 rng(1);
        ok &= run("1 triangle", randomScene(1, 1.0f, rng), rng);
        ok &= run("grid 2x2", gridScene(2), rng);
        ok &= run("grid 32x32", gridScene(32), rng);
        ok &= run("grid 256x256", gridScene(256), rng);
        ok &= run("duplicates", duplicateScene(100), rng);
        ok &= run("random 10k", randomScene(10000, 0.3f, rng), rng);
        ok &= run("random 200k", randomScene(200000, 0.1f, rng), rng);
        printf("\n");
    }
    printf(ok ? "ALL OK\n" : "FAILURES\n");
    return ok ? 0 : 1;
}
