// Writes the PLOC-CPU encoded BLAS (complets + leaf blocks, root at offset 0) for a RAW mesh,
// for run_with_optix/bvh_sah.py.
//
//   dump_blas <mesh.raw> <out.bin> [split=0.3]
//
//   nvcc -O2 -std=c++17 dump_blas.cpp encode.cpp ../rt_format/blas.cpp ploc_build.cpp morton.cpp presplit.cpp collapse.cpp -o dump_blas.exe
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

#include "encode.hpp"

using namespace ttu;

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: dump_blas <mesh.raw> <out.bin> [split=0.3]\n"); return 1; }
    std::vector<Triangle> tris;
    std::ifstream f(argv[1]);
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream in(line);
        Triangle t{};
        if (in >> t.v[0].x >> t.v[0].y >> t.v[0].z >> t.v[1].x >> t.v[1].y >> t.v[1].z >> t.v[2].x >> t.v[2].y >> t.v[2].z) {
            t.primId = (uint32_t)tris.size();
            tris.push_back(t);
        }
    }
    if (tris.empty()) { fprintf(stderr, "no triangles in %s\n", argv[1]); return 1; }
    BuildOptions opt;
    for (int a = 3; a < argc; ++a)
        if (std::strncmp(argv[a], "split=", 6) == 0) opt.splitBudget = (float)atof(argv[a] + 6);
    const auto t0 = std::chrono::steady_clock::now();
    const Bvh bvh = buildPLOC(tris, opt);
    const EncodedBlas enc = encodeBVH(bvh);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    FILE* o = fopen(argv[2], "wb");
    if (!o) { fprintf(stderr, "cannot write %s\n", argv[2]); return 2; }
    fwrite(enc.bytes.data(), 1, enc.bytes.size(), o);
    fclose(o);
    printf("%s: %zu tris, %zu refs, %u complets, %u blocks, %zu bytes, build+encode %.1f ms\n", argv[2], tris.size(), bvh.tris.size(),
           enc.numComplets, enc.numBlocks, enc.bytes.size(), ms);
    return 0;
}
