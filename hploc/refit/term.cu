// term: what sets the grid term? The switch point q* for p = 0.2 and a few s, under one change at a time.
#define FINE_LIB
#include "fine.cu"
int main() {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx));
    auto run = [&](const char* nm, float box, double Y, double Z, double sc, int st, double p = 0.2) { std::vector<std::array<double, 2>> P; for (int i = 0; i < 16; ++i) P.push_back({p, 0.68 + 0.02 * i}); const auto r = solve(P, box, Y, Z, sc, st); printf("%-44s", nm); for (int i = 0; i < 16; i += 1) printf(" %.4f", r[i]); double sl = (r[14] - r[8]) / 0.12; printf(" | slope %.4f = extra %.3f\n", sl, 2 * box / sl - 4 * box); fflush(stdout); };
    run("base: box .05, y z .3, subcell 1/4", 0.05f, 0.3, 0.3, 0.25, 1); run("y z .1", 0.05f, 0.1, 0.1, 0.25, 1); run("y z .2", 0.05f, 0.2, 0.2, 0.25, 1); run("y z .4", 0.05f, 0.4, 0.4, 0.25, 1); run("y .1 z .4", 0.05f, 0.1, 0.4, 0.25, 1); run("y z .8", 0.05f, 0.8, 0.8, 0.25, 1);
    run("subcell 1/8", 0.05f, 0.3, 0.3, 0.125, 1); run("subcell 1/2", 0.05f, 0.3, 0.3, 0.5, 1); run("subcell 1/16", 0.05f, 0.3, 0.3, 0.0625, 1); run("p .1", 0.05f, 0.3, 0.3, 0.25, 1, 0.1); run("p .3", 0.05f, 0.3, 0.3, 0.25, 1, 0.3); run("p .4", 0.05f, 0.3, 0.3, 0.25, 1, 0.4); run("box .1", 0.1f, 0.3, 0.3, 0.25, 1); run("box .3", 0.3f, 0.5, 0.5, 0.25, 1);
}
