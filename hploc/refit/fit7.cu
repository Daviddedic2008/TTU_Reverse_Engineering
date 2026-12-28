// fit7 <show> <file...> : separate area formulas for wide nodes, leaves and triangles x summing order
#define FIT_LIB
#include "fit.cu"
struct J { int w, l, t, so; int bad = 0; };
int main(int ac, char** av) { auto R = loadHard(ac, av, 2); std::vector<J> js; for (int w = 0; w <= 10; ++w) for (int l = 0; l <= 10; ++l) for (int t = 0; t <= 10; ++t) for (int so : {0, 2, 4, 12}) js.push_back({w, l, t, so}); std::atomic<int> nx{0}; std::vector<std::thread> th;
    for (int w = 0; w < 14; ++w) th.emplace_back([&] { for (int q; (q = nx++) < (int)js.size();) { gAw = js[q].w; gAl = js[q].l; gAt = js[q].t; gSo = js[q].so; for (size_t i = 0; i < R.size(); ++i) { std::vector<char> lf; std::vector<float> C; const auto open = collapseCosts(R[i].t, C, lf); auto k = open(0); std::sort(k.begin(), k.end()); js[q].bad += k != R[i].kid; } } }); for (auto& x : th) x.join();
    std::stable_sort(js.begin(), js.end(), [](const J& a, const J& b) { return a.bad < b.bad; }); for (int i = 0; i < atoi(av[1]); ++i) printf("%5d wrong | wide %d leaf %d tri %d sum %d\n", js[i].bad, js[i].w, js[i].l, js[i].t, js[i].so); }
