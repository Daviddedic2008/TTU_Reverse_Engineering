// core <file...> : nodes every summing order gets wrong, smallest first
#define FIT_LIB
#include "fit.cu"
int main(int ac, char** av) { auto R = loadHard(ac, av, 1); std::vector<int> c(R.size()); const std::vector<int> so = {0, 2, 4, 5, 6, 7, 12, 13, 14, 15, 17, 18, 22, 23, 1, 3, 8, 9}; for (size_t i = 0; i < R.size(); ++i) for (int s : so) { gSo = s; std::vector<char> lf; std::vector<float> C; const auto open = collapseCosts(R[i].t, C, lf); auto k = open(0); std::sort(k.begin(), k.end()); c[i] += k != R[i].kid; }
    std::map<int, int> h; for (int x : c) ++h[x]; for (auto& [a, b] : h) printf("wrong in %d of %zu orders: %d nodes\n", a, so.size(), b); std::vector<int> id; for (size_t i = 0; i < R.size(); ++i) if (c[i] == (int)so.size()) id.push_back((int)i); std::sort(id.begin(), id.end(), [&](int a, int b) { return R[a].t.N[0].n < R[b].t.N[0].n; }); for (int x : id) printf("#%d n %u\n", x, R[x].t.N[0].n); }
