// fit8 <show> <from> <to> <file...> : range of summing orders (gSo)
#define FIT_LIB
#include "fit.cu"
struct J { int so; int bad = 0; };
int main(int ac, char** av) { auto R = loadHard(ac, av, 4); std::vector<J> js; for (int s = atoi(av[2]); s < atoi(av[3]); ++s) js.push_back({s}); std::atomic<int> nx{0}; std::vector<std::thread> th;
    for (int w = 0; w < 14; ++w) th.emplace_back([&] { for (int q; (q = nx++) < (int)js.size();) { gSo = js[q].so; for (size_t i = 0; i < R.size(); ++i) { std::vector<char> lf; std::vector<float> C; const auto open = collapseCosts(R[i].t, C, lf); auto k = open(0); std::sort(k.begin(), k.end()); js[q].bad += k != R[i].kid; } } }); for (auto& x : th) x.join();
    std::stable_sort(js.begin(), js.end(), [](const J& a, const J& b) { return a.bad < b.bad; }); for (int i = 0; i < atoi(av[1]); ++i) { const int q = js[i].so - 20000; printf("%5d wrong | sum %d (reducer %d, holds %d, lanes %d)\n", js[i].bad, js[i].so, q % 122, q / 122 % 10, q / 1220); } }
