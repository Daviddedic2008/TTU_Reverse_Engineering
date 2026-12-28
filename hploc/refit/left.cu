// left <file...> : nodes the current model still gets wrong, with the first pick that differs
#define FIT_LIB
#include "fit.cu"
int main(int ac, char** av) { auto R = loadHard(ac, av, 1); for (size_t i = 0; i < R.size(); ++i) { Tree& t = R[i].t; std::vector<char> lf; std::vector<float> C; const auto open = collapseCosts(t, C, lf); auto k = open(0); std::sort(k.begin(), k.end()); if (k == R[i].kid) continue; std::unordered_set<int> B(R[i].kid.begin(), R[i].kid.end()), want; std::function<bool(int)> go = [&](int x) -> bool { if (B.count(x)) return true; if (t.N[x].l < 0) return false; const bool a = go(t.N[x].l), b = go(t.N[x].r); if (a || b) want.insert(x); return a || b; }; go(0); printf("=== #%zu file %d\n", i, R[i].f); gWant = &want; open(0); gWant = nullptr; } }
