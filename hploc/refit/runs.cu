#define VAR_LIB
#include "var.cu"
int main(int ac, char** av) { for (int i = 1; i < ac; ++i) { const Prep P = prep(boxes(loadV(av[i]))); const u32 n = (u32)P.O.size(); std::map<int, int> rh; u32 run = 1, mx = 1; for (u32 i = 1; i <= n; ++i) { if (i < n && P.O[i].first == P.O[i - 1].first) ++run; else { mx = std::max(mx, run); int k = 0; while (run >> k) ++k; ++rh[k]; run = 1; } } printf("%s longest %u:", av[i], mx); for (auto& e : rh) printf(" %d:%d", 1 << (e.first - 1), e.second); printf("\n"); } }
