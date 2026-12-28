// fit <show> <file...> : tries every combination of operation orders on the sensitive nodes collected by hard.cu
#define VAR_LIB
#include "var.cu"
#include <thread>
#include <atomic>
#include <mutex>
struct H { Tree t; std::vector<int> kid; int f; };
static std::vector<H> loadHard(int ac, char** av, int a0) { std::vector<H> r; for (int a = a0; a < ac; ++a) { FILE* f = fopen(av[a], "rb"); int h[2]; while (fread(h, 4, 2, f) == 2) { H x; x.f = a - a0; x.t.root = 0; x.t.N.resize(h[0]); for (auto& d : x.t.N) { int q[3]; fread(q, 4, 3, f); fread(&d.b, sizeof(Bx), 1, f); d.l = q[0]; d.r = q[1]; d.n = q[2]; } x.kid.resize(h[1]); fread(x.kid.data(), 4, h[1], f); std::sort(x.kid.begin(), x.kid.end()); r.push_back(std::move(x)); } fclose(f); } return r; }
#ifndef FIT_LIB
int main(int ac, char** av) { auto R = loadHard(ac, av, 2); printf("%zu nodes\n", R.size()); struct J { int g, so, sm; int bad = 0; std::vector<int> w; }; std::vector<J> js; for (int g : {0, 1, 2}) { for (int so : {4, 12, 18, 3088, 5002, 5003, 5005}) js.push_back({g, so, 1}); for (int o : {5, 9, 10}) for (int r = 0; r < 7; ++r) for (int f : {0, 1}) for (int a : {0, 1}) js.push_back({g, 100 + o + 16 * r + 256 * f + 512 * a, 1}); } std::atomic<int> nx{0}; std::vector<std::thread> th;
    for (int w = 0; w < 14; ++w) th.emplace_back([&] { for (int q; (q = nx++) < (int)js.size();) { gGo = 6; gTb = js[q].g; gSo = js[q].so; gSm = js[q].sm; for (size_t i = 0; i < R.size(); ++i) { std::vector<char> lf; std::vector<float> C; const auto open = collapseCosts(R[i].t, C, lf); auto k = open(0); std::sort(k.begin(), k.end()); if (k != R[i].kid) { ++js[q].bad; js[q].w.push_back((int)i); } } } }); for (auto& x : th) x.join();
    std::sort(js.begin(), js.end(), [](const J& a, const J& b) { return a.bad < b.bad; }); for (int i = 0; i < atoi(av[1]); ++i) printf("%5d wrong | tie %d sum %d\n", js[i].bad, js[i].g, js[i].so); std::map<int, int> in; for (int i = 0; i < 8; ++i) for (int x : js[i].w) ++in[x]; printf("wrong in all of the best 8:"); for (auto& [x, c] : in) if (c == 8) printf(" #%d(f%d n%u)", x, R[x].f, R[x].t.N[0].n); printf("\n"); }
#endif
