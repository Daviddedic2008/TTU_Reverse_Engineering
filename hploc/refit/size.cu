// size: switch points q*(p = 0.2, s) when the boxes have length along the line; the shift from the point case shows how length enters the cost.
#define FINE_LIB
#include "fine.cu"
int main() {
    CK(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions co{}; OX(optixDeviceContextCreate(0, &co, &ctx));
    for (float b : {0.05f, 0.1f}) for (double p : {0.2, 0.3}) { std::vector<std::array<double, 2>> P; for (int i = 0; i < 16; ++i) P.push_back({p, 0.70 + 0.018 * i}); printf("box %.2f, p %.2f\n lengths p q s |", b, p); for (auto& x : P) printf(" %.3f ", x[1]); printf("\n");
        const double S[][3] = {{1e-5, 1e-5, 1e-5}, {0.02, 1e-5, 1e-5}, {0.04, 1e-5, 1e-5}, {1e-5, 0.02, 1e-5}, {1e-5, 0.04, 1e-5}, {1e-5, 1e-5, 0.02}, {1e-5, 1e-5, 0.04}, {0.04, 0.04, 0.04}, {0.1, 0.1, 0.1}};
        for (auto& x : S) { for (int k = 0; k < 3; ++k) SX[k] = x[k]; const auto r = solve(P, b, 0.3, 0.3); printf(" %.2f %.2f %.2f |", x[0], x[1], x[2]); for (double q : r) printf(" %.4f", q); printf("\n"); fflush(stdout); } }
}
