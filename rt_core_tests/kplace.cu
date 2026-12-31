// Where do n CTAs of 32 threads land? Each CTA records %smid, then spins ~200 us so all n are
// resident at once (as the trace CTAs would be). Prints per n: SMs used, TPCs used (smid / 2),
// and the largest number of CTAs on one SM and on one TPC.
//   kplace [maxCtas=40]
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

__global__ void place(int* sm) {
    unsigned id; asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
    if (threadIdx.x == 0) sm[blockIdx.x] = (int)id;
    const long long t0 = clock64();
    while (clock64() - t0 < 400000) {}
}

int main(int argc, char** argv) {
    const int maxN = argc > 1 ? atoi(argv[1]) : 40;
    int* d; cudaMalloc(&d, maxN * 4);
    place<<<1, 32>>>(d); cudaDeviceSynchronize();
    for (int n = 1; n <= maxN; ++n) {
        place<<<n, 32>>>(d);
        std::vector<int> sm(n);
        cudaMemcpy(sm.data(), d, n * 4, cudaMemcpyDeviceToHost);
        std::map<int, int> perSm, perTpc;
        for (int s : sm) { ++perSm[s]; ++perTpc[s / 2]; }
        int maxSm = 0, maxTpc = 0;
        for (auto& p : perSm) maxSm = std::max(maxSm, p.second);
        for (auto& p : perTpc) maxTpc = std::max(maxTpc, p.second);
        printf("PLACE n %2d sms %2zu tpcs %2zu max/sm %d max/tpc %d  smids", n, perSm.size(), perTpc.size(), maxSm, maxTpc);
        for (int s : sm) printf(" %d", s);
        printf("\n");
    }
    return 0;
}
