// sub <node> <x> <y> : prints two subtrees with bits
#define FIT_LIB
#include "fit.cu"
int main(int ac, char** av) { char* files[] = {(char*)"", (char*)"data/hard_pp.bin"}; auto R = loadHard(2, files, 1); gSo = 12; Tree& t = R[atoi(av[1])].t; std::vector<char> lf; std::vector<float> C; collapseCosts(t, C, lf); auto bits = [](float f) { u32 u; memcpy(&u, &f, 4); return u; };
    for (int a = 2; a < ac; ++a) { printf("--- %s\n", av[a]); std::function<void(int, int)> f = [&](int x, int d) { const Nd& q = t.N[x]; printf("%*s%d n%u A %08x C %08x%s dims %.9g %.9g %.9g lo %.9g %.9g %.9g\n", 2 * d, "", x, q.n, bits(areaV(q.b, 1)), bits(C[x]), lf[x] ? " leaf" : "", q.b.h[0] - q.b.l[0], q.b.h[1] - q.b.l[1], q.b.h[2] - q.b.l[2], q.b.l[0], q.b.l[1], q.b.l[2]); if (q.l >= 0 && d < 4) { f(q.l, d + 1); f(q.r, d + 1); } }; f(atoi(av[a]), 0); } }
