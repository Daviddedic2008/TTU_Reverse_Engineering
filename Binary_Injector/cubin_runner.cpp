// cubin_runner -- load a (patched) cubin with the CUDA Driver API and launch one kernel.
//
// Build:  nvcc -O2 cubin_runner.cpp -o cubin_runner.exe -lcuda
//
// Usage:  cubin_runner <file.cubin> [options]
//   --kernel NAME       kernel (mangled) name; default: the only/first kernel in the module
//   --grid  X[,Y[,Z]]   grid dims   (default 32)
//   --block X[,Y[,Z]]   block dims  (default 2)
//   --smem  BYTES       dynamic shared memory (default 0)
//   --arg   SPEC        kernel argument, in signature order (repeatable):
//                         i32:V u32:V i64:V u64:V f32:V f64:V   scalar by value
//                         buf:T[N]                              device buffer of N elems of T, zeroed
//                         buf:T[N]=V                            ... filled with V
//                       (T is one of i32 u32 i64 u64 f32 f64)
//   --print N           print at most N elements per buffer (default 64, 0 = all)
//   --list              list kernels in the module and exit
//
// With no --arg, defaults to testKernel's add<<<32,2>>>(5.0f, 6.0f, float[64]).
//
// Exit codes: 0 ok, 1 usage, 2 module load failed, 3 launch failed, 4 kernel fault (sync error).

#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

enum class Ty { I32, U32, I64, U64, F32, F64 };

struct Arg {
    bool is_buf = false;
    Ty ty = Ty::F32;
    uint64_t scalar = 0;      // raw bits of the scalar value
    size_t count = 0;         // buffer element count
    bool has_fill = false;
    uint64_t fill = 0;        // raw bits of the fill value
    CUdeviceptr dptr = 0;
    std::string spec;
};

static size_t ty_size(Ty t) {
    return (t == Ty::I32 || t == Ty::U32 || t == Ty::F32) ? 4 : 8;
}

static bool parse_ty(const std::string& s, Ty& out) {
    if (s == "i32") out = Ty::I32;
    else if (s == "u32") out = Ty::U32;
    else if (s == "i64") out = Ty::I64;
    else if (s == "u64") out = Ty::U64;
    else if (s == "f32") out = Ty::F32;
    else if (s == "f64") out = Ty::F64;
    else return false;
    return true;
}

// Parse a textual value of type t into its raw little-endian bits.
static bool parse_value(Ty t, const std::string& s, uint64_t& bits) {
    char* end = nullptr;
    bits = 0;
    switch (t) {
    case Ty::I32: { int32_t v = (int32_t)strtol(s.c_str(), &end, 0); memcpy(&bits, &v, 4); break; }
    case Ty::U32: { uint32_t v = (uint32_t)strtoul(s.c_str(), &end, 0); memcpy(&bits, &v, 4); break; }
    case Ty::I64: { int64_t v = strtoll(s.c_str(), &end, 0); memcpy(&bits, &v, 8); break; }
    case Ty::U64: { uint64_t v = strtoull(s.c_str(), &end, 0); memcpy(&bits, &v, 8); break; }
    case Ty::F32: { float v = strtof(s.c_str(), &end); memcpy(&bits, &v, 4); break; }
    case Ty::F64: { double v = strtod(s.c_str(), &end); memcpy(&bits, &v, 8); break; }
    }
    return end && *end == '\0' && !s.empty();
}

static bool parse_arg(const std::string& spec, Arg& a) {
    a.spec = spec;
    size_t colon = spec.find(':');
    if (colon == std::string::npos) return false;
    std::string kind = spec.substr(0, colon), rest = spec.substr(colon + 1);
    if (kind != "buf") {
        a.is_buf = false;
        return parse_ty(kind, a.ty) && parse_value(a.ty, rest, a.scalar);
    }
    // buf:T[N] or buf:T[N]=V
    a.is_buf = true;
    size_t lb = rest.find('['), rb = rest.find(']');
    if (lb == std::string::npos || rb == std::string::npos || rb < lb) return false;
    if (!parse_ty(rest.substr(0, lb), a.ty)) return false;
    a.count = strtoull(rest.substr(lb + 1, rb - lb - 1).c_str(), nullptr, 0);
    if (a.count == 0) return false;
    std::string tail = rest.substr(rb + 1);
    if (tail.empty()) return true;
    if (tail[0] != '=') return false;
    a.has_fill = true;
    return parse_value(a.ty, tail.substr(1), a.fill);
}

static bool parse_dim3(const std::string& s, unsigned d[3]) {
    d[0] = d[1] = d[2] = 1;
    size_t pos = 0;
    for (int i = 0; i < 3 && pos <= s.size(); ++i) {
        size_t comma = s.find(',', pos);
        std::string part = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        char* end = nullptr;
        unsigned long v = strtoul(part.c_str(), &end, 0);
        if (part.empty() || *end || v == 0) return false;
        d[i] = (unsigned)v;
        if (comma == std::string::npos) return true;
        pos = comma + 1;
    }
    return false;  // more than three components
}

static const char* err_name(CUresult r) {
    const char* s = nullptr;
    cuGetErrorName(r, &s);
    return s ? s : "UNKNOWN";
}

static const char* err_str(CUresult r) {
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    return s ? s : "";
}

#define CHECK(call, code)                                                         \
    do {                                                                          \
        CUresult _r = (call);                                                     \
        if (_r != CUDA_SUCCESS) {                                                 \
            fprintf(stderr, "[FAIL] %s -> %s (%s)\n", #call, err_name(_r),        \
                    err_str(_r));                                                 \
            return code;                                                          \
        }                                                                         \
    } while (0)

static void print_elem(Ty t, const unsigned char* p) {
    switch (t) {
    case Ty::I32: { int32_t v; memcpy(&v, p, 4); printf("%d", v); break; }
    case Ty::U32: { uint32_t v; memcpy(&v, p, 4); printf("%u (0x%08x)", v, v); break; }
    case Ty::I64: { int64_t v; memcpy(&v, p, 8); printf("%lld", (long long)v); break; }
    case Ty::U64: { uint64_t v; memcpy(&v, p, 8); printf("%llu (0x%016llx)", (unsigned long long)v, (unsigned long long)v); break; }
    case Ty::F32: { float v; uint32_t b; memcpy(&v, p, 4); memcpy(&b, p, 4); printf("%g (0x%08x)", v, b); break; }
    case Ty::F64: { double v; memcpy(&v, p, 8); printf("%.17g", v); break; }
    }
}

static void usage() {
    fprintf(stderr,
            "usage: cubin_runner <file.cubin> [--kernel NAME] [--grid X[,Y,Z]] [--block X[,Y,Z]]\n"
            "                    [--smem BYTES] [--arg SPEC]... [--print N] [--list]\n"
            "  SPEC: i32:V u32:V i64:V u64:V f32:V f64:V | buf:T[N] | buf:T[N]=V\n");
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);  // keep stdout/stderr interleaved when piped
    if (argc < 2) { usage(); return 1; }

    std::string path = argv[1], kernel_name;
    unsigned grid[3] = {32, 1, 1}, block[3] = {2, 1, 1};
    unsigned smem = 0;
    size_t print_max = 64;
    bool list_only = false;
    std::vector<Arg> args;

    for (int i = 2; i < argc; ++i) {
        std::string o = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", o.c_str()); exit(1); }
            return argv[++i];
        };
        if (o == "--kernel") kernel_name = next();
        else if (o == "--grid") { if (!parse_dim3(next(), grid)) { fprintf(stderr, "bad --grid\n"); return 1; } }
        else if (o == "--block") { if (!parse_dim3(next(), block)) { fprintf(stderr, "bad --block\n"); return 1; } }
        else if (o == "--smem") smem = (unsigned)strtoul(next().c_str(), nullptr, 0);
        else if (o == "--print") print_max = strtoull(next().c_str(), nullptr, 0);
        else if (o == "--list") list_only = true;
        else if (o == "--arg") {
            Arg a;
            std::string s = next();
            if (!parse_arg(s, a)) { fprintf(stderr, "bad --arg '%s'\n", s.c_str()); usage(); return 1; }
            args.push_back(a);
        } else if (o == "-h" || o == "--help") { usage(); return 0; }
        else { fprintf(stderr, "unknown option %s\n", o.c_str()); usage(); return 1; }
    }

    if (args.empty() && !list_only) {
        // testKernel.cu: add(float a, float b, float* store) launched <<<32, 2>>>
        for (const char* s : {"f32:5", "f32:6", "buf:f32[64]"}) {
            Arg a;
            parse_arg(s, a);
            args.push_back(a);
        }
        printf("[info] no --arg given, using testKernel defaults: f32:5 f32:6 buf:f32[64]\n");
    }

    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "[FAIL] cannot open %s\n", path.c_str()); return 1; }
    std::vector<char> image((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    CHECK(cuInit(0), 2);
    CUdevice dev;
    CHECK(cuDeviceGet(&dev, 0), 2);
    char dev_name[256] = {0};
    int cc_major = 0, cc_minor = 0;
    cuDeviceGetName(dev_name, sizeof dev_name, dev);
    cuDeviceGetAttribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    cuDeviceGetAttribute(&cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    printf("[info] device: %s (sm_%d%d)\n", dev_name, cc_major, cc_minor);

    CUcontext ctx;
    CHECK(cuCtxCreate(&ctx, 0, dev), 2);

    // Capture the JIT/loader log: a corrupt patch usually fails here with a reason.
    char info_log[8192] = {0}, error_log[8192] = {0};
    CUjit_option opts[] = {CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
                           CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
    void* vals[] = {info_log, (void*)(uintptr_t)sizeof info_log,
                    error_log, (void*)(uintptr_t)sizeof error_log};
    CUmodule mod;
    CUresult lr = cuModuleLoadDataEx(&mod, image.data(), 4, opts, vals);
    if (lr != CUDA_SUCCESS) {
        fprintf(stderr, "[FAIL] cuModuleLoadDataEx(%s) -> %s (%s)\n", path.c_str(), err_name(lr), err_str(lr));
        if (error_log[0]) fprintf(stderr, "       loader log: %s\n", error_log);
        return 2;
    }
    printf("[info] loaded %s (%zu bytes)\n", path.c_str(), image.size());

    unsigned nfuncs = 0;
    CHECK(cuModuleGetFunctionCount(&nfuncs, mod), 2);
    std::vector<CUfunction> funcs(nfuncs);
    if (nfuncs) CHECK(cuModuleEnumerateFunctions(funcs.data(), nfuncs, mod), 2);

    if (list_only) {
        for (CUfunction fn : funcs) {
            const char* n = nullptr;
            cuFuncGetName(&n, fn);
            printf("  %s\n", n ? n : "?");
        }
        return 0;
    }

    CUfunction fn = nullptr;
    if (!kernel_name.empty()) {
        CHECK(cuModuleGetFunction(&fn, mod, kernel_name.c_str()), 2);
    } else {
        if (nfuncs == 0) { fprintf(stderr, "[FAIL] module has no kernels\n"); return 2; }
        fn = funcs[0];
        const char* n = nullptr;
        cuFuncGetName(&n, fn);
        kernel_name = n ? n : "?";
        if (nfuncs > 1)
            printf("[warn] %u kernels in module, using the first; pass --kernel to choose (see --list)\n", nfuncs);
    }

    // Allocate/initialise buffers and build the kernelParams array.
    std::vector<void*> params;
    for (Arg& a : args) {
        if (a.is_buf) {
            size_t bytes = a.count * ty_size(a.ty);
            CHECK(cuMemAlloc(&a.dptr, bytes), 3);
            if (!a.has_fill) {
                CHECK(cuMemsetD8(a.dptr, 0, bytes), 3);
            } else if (ty_size(a.ty) == 4) {
                CHECK(cuMemsetD32(a.dptr, (unsigned)a.fill, a.count), 3);
            } else {
                std::vector<uint64_t> host(a.count, a.fill);
                CHECK(cuMemcpyHtoD(a.dptr, host.data(), bytes), 3);
            }
            params.push_back(&a.dptr);
        } else {
            params.push_back(&a.scalar);  // little-endian: low bytes hold 4-byte types
        }
    }

    printf("[info] launch %s <<<(%u,%u,%u), (%u,%u,%u), smem=%u>>> with %zu arg(s)\n",
           kernel_name.c_str(), grid[0], grid[1], grid[2], block[0], block[1], block[2], smem, args.size());

    CHECK(cuLaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], smem, nullptr,
                         params.empty() ? nullptr : params.data(), nullptr), 3);
    CUresult sr = cuCtxSynchronize();
    if (sr != CUDA_SUCCESS) {
        // Sticky errors (illegal instruction, misaligned address, ...) poison the context:
        // nothing can be read back after this.
        fprintf(stderr, "[FAULT] kernel execution -> %s (%s)\n", err_name(sr), err_str(sr));
        return 4;
    }
    printf("[ok] kernel completed\n");

    for (size_t i = 0; i < args.size(); ++i) {
        const Arg& a = args[i];
        if (!a.is_buf) continue;
        size_t esz = ty_size(a.ty), bytes = a.count * esz;
        std::vector<unsigned char> host(bytes);
        CHECK(cuMemcpyDtoH(host.data(), a.dptr, bytes), 4);
        size_t n = (print_max == 0 || print_max > a.count) ? a.count : print_max;
        printf("\n-- arg %zu (%s): %zu element(s)%s\n", i, a.spec.c_str(), a.count,
               n < a.count ? ", truncated" : "");
        for (size_t k = 0; k < n; ++k) {
            printf("  [%4zu] ", k);
            print_elem(a.ty, host.data() + k * esz);
            printf("\n");
        }
    }

    for (Arg& a : args)
        if (a.is_buf) cuMemFree(a.dptr);
    cuModuleUnload(mod);
    cuCtxDestroy(ctx);
    return 0;
}
