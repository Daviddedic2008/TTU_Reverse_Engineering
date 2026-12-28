// signs : which summing schemes give the sign of the saving that OptiX must have seen
#define FIT_LIB
#include "fit.cu"
int main() { char* files[] = {(char*)"", (char*)"data/hard_pp.bin"}; auto R = loadHard(2, files, 1); struct Q { int i, x, want; }; const Q q[] = {{549, 20, 1}, {945, 25, 1}, {49, 21, 0}}; std::map<std::string, std::vector<int>> pat; std::vector<int> so; for (int i = 0; i < 24; ++i) so.push_back(i); for (int o = 0; o < 9; ++o) for (int r = 0; r < 7; ++r) for (int e = 0; e < 4; ++e) so.push_back(100 + o + 16 * r + 256 * e);
    for (int sm : {0, 1}) for (int s : so) { gSo = s; gSm = sm; std::string p; for (auto& a : q) { std::vector<char> lf; std::vector<float> C; collapseCosts(R[a.i].t, C, lf); const float g = gain(a.x, C, R[a.i].t.N); p += g > 0 ? '+' : g < 0 ? '-' : '0'; } pat[p].push_back(s + 10000 * sm); }
    printf("wanted: + + and (0 or -)\n"); for (auto& [p, v] : pat) { printf("%s: %zu schemes:", p.c_str(), v.size()); for (size_t i = 0; i < v.size() && i < 14; ++i) printf(" %d", v[i]); printf("\n"); } }
