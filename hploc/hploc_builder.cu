// H-PLOC builder: see hploc_builder.hpp. Host side: buffers, kernel choice, the pipeline.
#include "hploc_builder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include <cub/device/device_merge_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include "kernels/collapse.cuh"
#include "kernels/hploc.cuh"
#include "kernels/fploc.cuh"
#include "kernels/aploc.cuh"
#include "kernels/refit.cuh"
#include "kernels/setup.cuh"
#ifdef HPLOC_RESORT
#include "kernels/resort.cuh"
#endif
#ifdef QPLOC_ABSORB
#include "kernels/absorb.cuh"
#endif
#ifdef QPLOC_GROUPS
#include "kernels/qgroup.cuh"
#endif
#ifdef HPLOC_DYNR
#include "kernels/dynr.cuh"
#endif
#ifdef FPLOC_KARY
#include "kernels/kary.cuh"
#endif

#define HCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "H-PLOC %s: %s\n", #x, cudaGetErrorString(e_)); exit(2); } } while (0)

namespace ttu {
using namespace hploc;
namespace {

inline unsigned grid(uint32_t n) { return (n + kBlock - 1) / kBlock; }
// CUB's radix sort does up to 4,864 keys in one small kernel; above that its passes have a fixed cost of about 0.1 ms, and a merge sort is
// faster up to about 80,000 keys (RTX 4050). Both are stable, so the order is the same.
constexpr uint32_t kMergeMin = 4865, kMergeMax = 80000;
struct Less { __host__ __device__ bool operator()(uint32_t a, uint32_t b) const { return a < b; } };
#if defined(HPLOC_RESORT) || defined(QPLOC_ABSORB) || defined(QPLOC_GROUPS) || defined(HPLOC_DYNR) || defined(FPLOC_KARY)
constexpr bool kExperiments = true;  // their kernels read the leaves' boxes from the binary tree
#else
constexpr bool kExperiments = false;
#endif

using CollapseFn = decltype(&collapseKernel<false>);
CollapseFn collapseFor(bool indexed) { return indexed ? collapseKernel<true> : collapseKernel<false>; }

#ifdef HPLOC_RESORT
int rsEnv(const char* k, int d) { const char* e = getenv(k); return e ? atoi(e) : d; }
// RS_EVERY: merge passes per sort (0: never sort again = plain PLOC). RS_RADIUS, RS_BITS (per axis, for the re-sorts), RS_LOCAL=32 / 128: sort only inside windows of that width. RS_FIRST=1: also sort the triangles again with RS_BITS.
void resortPloc(Node* nodes, uint32_t* cnt, uint32_t* cl, uint32_t* counters, uint64_t* slots, uint32_t* info, uint32_t n, uint32_t maxN, cudaStream_t st) {
    static const int every = rsEnv("RS_EVERY", 1), radius = rsEnv("RS_RADIUS", 8), bits = rsEnv("RS_BITS", 20), first = rsEnv("RS_FIRST", 0), local = rsEnv("RS_LOCAL", 0);
    static uint64_t *kA, *kB; static uint32_t *vB, *nn, *keep, *flag, *pos; static Node* box; static void *tS, *tP; static size_t bS, bP; static uint32_t room = 0;
    if (maxN > room) {  // the warm-up build is small
        HCK(cudaStreamSynchronize(st)); for (void* p : {(void*)kA, (void*)kB, (void*)vB, (void*)nn, (void*)keep, (void*)flag, (void*)pos, (void*)box, tS, tP}) if (p) cudaFree(p);
        room = maxN;
        HCK(cudaMalloc(&kA, maxN * 8ull)); HCK(cudaMalloc(&kB, maxN * 8ull)); HCK(cudaMalloc(&vB, maxN * 4ull)); HCK(cudaMalloc(&nn, maxN * 4ull)); HCK(cudaMalloc(&keep, maxN * 4ull));
        HCK(cudaMalloc(&flag, maxN * 4ull + 4)); HCK(cudaMalloc(&pos, maxN * 4ull + 4)); HCK(cudaMalloc(&box, maxN * sizeof(Node)));
        cub::DeviceRadixSort::SortPairs(nullptr, bS, kA, kB, cl, vB, (int)maxN, 0, 3 * bits); HCK(cudaMalloc(&tS, bS));
        cub::DeviceScan::ExclusiveSum(nullptr, bP, flag, pos, (int)maxN + 1); HCK(cudaMalloc(&tP, bP));
    }
    uint32_t m = n; int pass = 0, sorts = 0;
    for (; m > 1; ++pass) {
        const bool turn = every > 0 && pass % every == 0 && (pass > 0 || first);
        if (!local && every > 0 && pass % every == 0 && (pass > 0 || first)) {
            rsKeyKernel<<<grid(m), kBlock, 0, st>>>(nodes, cl, m, counters, bits, kA);
            size_t b = bS; cub::DeviceRadixSort::SortPairs(tS, b, kA, kB, cl, vB, (int)m, 0, 3 * bits, st);
            HCK(cudaMemcpyAsync(cl, vB, m * 4ull, cudaMemcpyDeviceToDevice, st)); ++sorts;
        }
        if (local && turn) {  // RS_LOCAL = window width, 32 or 128
            const uint32_t shift = sorts++ & 1 ? local / 2 : 0, blocks = (m + shift + local - 1) / local;
            if (local == 32) rsLocalKernel<32><<<blocks, 32, 0, st>>>(nodes, cl, m, counters, bits, shift, box);
            else rsLocalKernel<128><<<blocks, 128, 0, st>>>(nodes, cl, m, counters, bits, shift, box);
        } else rsGatherKernel<<<grid(m), kBlock, 0, st>>>(nodes, cl, m, box);
        rsSearchKernel<<<grid(m), kBlock, 0, st>>>(box, m, radius, nn);
        rsMergeKernel<<<grid(m), kBlock, 0, st>>>(nodes, cnt, n, box, nn, cl, m, counters, keep);
        rsFlagKernel<<<grid(m + 1), kBlock, 0, st>>>(keep, m, flag);
        size_t b = bP; cub::DeviceScan::ExclusiveSum(tP, b, flag, pos, (int)m + 1, st);
        rsCompactKernel<<<grid(m), kBlock, 0, st>>>(keep, pos, m, cl);
        uint32_t next = 0; HCK(cudaMemcpyAsync(&next, pos + m, 4, cudaMemcpyDeviceToHost, st)); HCK(cudaStreamSynchronize(st));
        if (next >= m) { fprintf(stderr, "RESORT: pass %d merged nothing at %u clusters\n", pass, m); exit(3); }
        m = next;
    }
    rsRootKernel<<<1, 1, 0, st>>>(cl, info, slots);
    static uint32_t told = 0; if (told != n) { told = n; fprintf(stderr, "RESORT passes %d sorts %d (n %u)\n", pass, sorts, n); }
}
// RS_SAH=1: the binary tree's summed node area over the root's, internal nodes only (once per process).
void printSah(const Node* nodes, uint32_t n, cudaStream_t st) {
    static uint32_t told = 0; if (told == n || !getenv("RS_SAH")) return; told = n;
    std::vector<Node> h(n - 1); HCK(cudaStreamSynchronize(st)); HCK(cudaMemcpy(h.data(), nodes + n, (n - 1) * sizeof(Node), cudaMemcpyDeviceToHost));
    double s = 0, top = 0; for (const Node& x : h) { const double a = x.hi[0] - x.lo[0], b = x.hi[1] - x.lo[1], c = x.hi[2] - x.lo[2], A = a * b + b * c + c * a; s += A; top = std::max(top, A); }
    fprintf(stderr, "BINSAH %.4f (n %u)\n", s / top, n);
}
#endif

}  // namespace

HplocBuilder::HplocBuilder(uint32_t maxTris, const HplocOptions& options) : opt_(options), maxTris_(maxTris) {
    if (maxTris < 2 || maxTris >= (1u << 26)) throw std::runtime_error("H-PLOC: 2 <= n < 2^26");
    const size_t n = maxTris;
    capUnits_ = 2 * maxTris + 1;  // worst case: every leaf its own block, n - 1 complets
    if (opt_.outputBytesPerTri > 0.0f)
        capUnits_ = (uint32_t)std::min<double>(capUnits_, std::ceil(opt_.outputBytesPerTri * maxTris / 128.0) + 64);
    int dev = 0, sms = 0, perSm = 0;
    HCK(cudaGetDevice(&dev));
    HCK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    HCK(cudaMalloc(&out_, bvhBytes()));
    // Sort scratch: radix for all of it, merge for the small scenes.
    size_t mb = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, cubTempBytes_, codesA_, codesB_, ids_, clusters_, (int)n, 0, kMortonBits);
    if (maxTris >= kMergeMin) cub::DeviceMergeSort::StableSortPairs(nullptr, mb, codesB_, clusters_, (int)std::min(maxTris, kMergeMax), Less());
    cubTempBytes_ = std::max(cubTempBytes_, mb);
    compact_ = !opt_.packFirst && !kExperiments;
    if (compact_) {
        // Arrays that are never needed at the same time share memory:
        //   the binary tree (merges only, written from H-PLOC on) holds the centroids, unsorted codes and IDs, and the sort's scratch before that,
        //   and one box per output unit in refits;
        //   the sorted codes, H-PLOC's lists and its parents (done after H-PLOC) hold the collapse's info, and refit's two lists.
        const size_t early = (n * 20 + 255) / 256 * 256;
        HCK(cudaMalloc(&nodes_, std::max(std::max<size_t>(n, capUnits_) * sizeof(Node), early + cubTempBytes_)));
        cen_ = static_cast<float*>(nodes_);
        codesA_ = reinterpret_cast<uint32_t*>(cen_ + 3 * n);
        ids_ = codesA_ + n;
        cubTemp_ = static_cast<char*>(nodes_) + early;
        HCK(cudaMalloc((void**)&codesB_, 3 * n * 4));
        clusters_ = codesB_ + n;
        parent_ = clusters_ + n;
        info_ = codesB_;                // up to 2 n + 1 entries
        starts_ = info_ + 2 * n + 1;    // refit: at most n - 1 complets
        HCK(cudaMalloc((void**)&cnt_, n * 4));  // merges only: a leaf's count is 1
        HCK(cudaMalloc((void**)&slots_, maxSlots(maxTris) * 8ull));
    } else {
        HCK(cudaMalloc((void**)&codesA_, n * 4));
        HCK(cudaMalloc((void**)&codesB_, n * 4));
        HCK(cudaMalloc((void**)&ids_, n * 4));
        HCK(cudaMalloc((void**)&cen_, n * 12));
        HCK(cudaMalloc((void**)&slots_, n * 8));
        HCK(cudaMalloc((void**)&info_, (2 * n + 1) * 4));
        HCK(cudaMalloc(&nodes_, 2 * n * sizeof(Node)));
        HCK(cudaMalloc((void**)&cnt_, 2 * n * 4));
        HCK(cudaMalloc((void**)&clusters_, n * 4));
        HCK(cudaMalloc((void**)&parent_, n * 4));
        HCK(cudaMalloc(&cubTemp_, cubTempBytes_));
        starts_ = codesA_;
    }
    if (opt_.packFirst) {
        capStage_ = (maxTris < (1u << 20) ? maxTris / 2 : maxTris / 4) + 64;
        if (capStage_ > 1u << kStageBits) throw std::runtime_error("FPLOC: at most 2^25 triangles");
        HCK(cudaMalloc(&runs_, (size_t)capStage_ * kMaxRuns * sizeof(Run)));
        HCK(cudaMalloc((void**)&stage_, (size_t)capStage_ * 128));
        cub::DeviceScan::ExclusiveSum(nullptr, scanBytes_, ids_, codesA_, (int)((n + kWin - 1) / kWin));
        HCK(cudaMalloc(&scanTemp_, scanBytes_));
    }
    // the collapse kernel is persistent: one wave of blocks
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, collapseFor(false), kBlock, 0));
    int perSmIdx = 0;  // the indexed variant: the smaller residency of the two (persistent grid)
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSmIdx, collapseFor(true), kBlock, 0));
    perSm = std::min(perSm, perSmIdx);
    collapseBlocks_ = sms * (perSm > 0 ? perSm : 1);
    shards_ = getenv("HPLOC_SHARDS") ? atoi(getenv("HPLOC_SHARDS")) : (collapseBlocks_ + kBlocksPerShard - 1) / kBlocksPerShard;  // (the variable: tests only)
    HCK(cudaMalloc((void**)&counters_, shardAt(shards_) * 4));
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, blockCollapseKernel, kBlock, 0));
    blockCollapseBlocks_ = sms * (perSm > 0 ? perSm : 1);
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, aplocCollapseKernel, kBlock, 0));
    aplocCollapseBlocks_ = sms * (perSm > 0 ? perSm : 1);
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, refitKernel<false>, kBlock, 0));
    refitBlocks_ = sms * (perSm > 0 ? perSm : 1);
    HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, repackKernel<false>, kBlock, 0));
    repackBlocks_ = sms * (perSm > 0 ? perSm : 1);
}

HplocBuilder::~HplocBuilder() {
    if (compact_) cen_ = nullptr, codesA_ = ids_ = clusters_ = parent_ = info_ = nullptr, cubTemp_ = nullptr;  // parts of other arrays
    for (void* p : {out_, (void*)codesA_, (void*)codesB_, (void*)ids_, (void*)cen_, (void*)slots_, (void*)info_, nodes_,
                    (void*)cnt_, (void*)clusters_, (void*)parent_, (void*)counters_, cubTemp_, (void*)stage_, runs_, scanTemp_})
        if (p) cudaFree(p);
}

void HplocBuilder::build(const float* dVerts, uint32_t n, cudaStream_t st, const uint32_t* dIdx) {
    if (n < 2 || n > maxTris_) throw std::runtime_error("H-PLOC: bad triangle count");
    // compact: merges only, numbered from n (a leaf's box comes from its vertices, its count is 1)
    Node* nodes = compact_ ? static_cast<Node*>(nodes_) - n : static_cast<Node*>(nodes_);
    uint32_t* cnt = compact_ ? cnt_ - n : cnt_;
    const bool merge = n >= kMergeMin && n <= kMergeMax;  // this sort works in place: the keys go straight to the output arrays
    uint32_t bits = 12;  // triangle-index width class of the blocks
    while (bits < 28 && ((n - 1) >> bits) != 0) bits += 4;
    const uint32_t cls = (28 - bits) / 4;
    size_t tb = cubTempBytes_;
    built_ = 0;
    prepared_ = false;
    const bool fploc = opt_.packFirst && n > 16;  // more than one block
    if (fploc && dIdx) throw std::runtime_error("FPLOC: flat triangle lists only");

    // HPLOC_STAGES=1: print per-stage GPU times (setup+keys, sort, H-PLOC, collapse); syncs, debug only
    static const bool stages = getenv("HPLOC_STAGES") != nullptr;
    cudaEvent_t ev[5] = {}, evPack = nullptr;
    auto mark = [&](int k) { if (stages) { if (!ev[k]) HCK(cudaEventCreate(&ev[k])); HCK(cudaEventRecord(ev[k], st)); } };
    for (auto& e : ev) e = nullptr;
    mark(0);
    // 1. setup
    initKernel<<<1, 32 + shards_, 0, st>>>(counters_, n);
    if (dIdx) boundsKernel<true><<<grid(n), kBlock, 0, st>>>(dVerts, n, counters_, compact_ ? nullptr : nodes, cen_, dIdx);
    else boundsKernel<false><<<grid(n), kBlock, 0, st>>>(dVerts, n, counters_, compact_ || fploc ? nullptr : nodes, cen_, nullptr);
    keyKernel<<<grid(n), kBlock, 0, st>>>(cen_, n, counters_, merge ? codesB_ : codesA_, merge ? clusters_ : ids_, parent_, slots_);
    mark(1);
    // 2. sort (stable: equal codes keep index order; leaves start as the sorted IDs)
    if (merge) cub::DeviceMergeSort::StableSortPairs(cubTemp_, tb, codesB_, clusters_, (int)n, Less(), st);
    else cub::DeviceRadixSort::SortPairs(cubTemp_, tb, codesA_, codesB_, ids_, clusters_, (int)n, 0, kMortonBits, st);
    mark(2);
    if (fploc) {
        // 3. pack blocks window by window, order them by Morton code, and build the binary tree over the m blocks
        const uint32_t W = (n + kWin - 1) / kWin;
        Run* runs = static_cast<Run*>(runs_);
        packKernel<<<(W + kGroupsPerBlock - 1) / kGroupsPerBlock, kBlock, 0, st>>>(clusters_, codesB_, dVerts, n, cls, nodes + n, ids_, counters_, stage_, capStage_, runs);
        size_t sb = scanBytes_;
        cub::DeviceScan::ExclusiveSum(scanTemp_, sb, ids_, codesA_, (int)W, st);
        placeKernel<<<grid(n), kBlock, 0, st>>>(nodes + n, n, ids_, codesA_, nodes, codesB_, clusters_);
        uint32_t m = 0;
        HCK(cudaMemcpyAsync(&m, counters_ + cStage, 4, cudaMemcpyDeviceToHost, st));
        HCK(cudaStreamSynchronize(st));
        if (m > capStage_) throw std::runtime_error("FPLOC: too many blocks (" + std::to_string(m) + ", room for " + std::to_string(capStage_) + "); use QPLOC");
        setNodesKernel<<<1, 1, 0, st>>>(counters_, m);
        HCK(cudaMemsetAsync(slots_, 0xff, (size_t)maxBlockSlots(m) * 8, st));
        if (stages) { HCK(cudaEventCreate(&evPack)); HCK(cudaEventRecord(evPack, st)); }
#ifdef FPLOC_KARY
        static const char* ke = getenv("KARY"); static float tau = 0; static int passes = 0, maxK = 2, direct = 0, lim = 0, rule = 0; static uint32_t* kids = nullptr; static size_t room = 0;
        if (ke && !passes && !kids) sscanf(ke, "%f,%d,%d,%d,%d,%d", &tau, &passes, &maxK, &direct, &lim, &rule);
        if (ke && room < m) { HCK(cudaStreamSynchronize(st)); if (kids) cudaFree(kids); room = m; HCK(cudaMalloc(&kids, room * kWide * 4)); }
        if (ke) {
            auto big = [&](auto kern, int B) { kern<<<(m + B - 1) / B, B, 0, st>>>(codesB_, nodes, clusters_, parent_, counters_, slots_, info_, m, kids, tau, passes, (uint32_t)maxK, (uint32_t)lim, rule); };
            if (lim > 32) big(bigKernel<128>, 128); else if (lim > 16) big(bigKernel<64>, 64); else if (lim) big(bigKernel<32>, 32);
            else karyKernel<<<(m + kHplocBlock - 1) / kHplocBlock, kHplocBlock, 0, st>>>(codesB_, nodes, cnt_, clusters_, parent_, counters_, slots_, info_, m, kids, tau, passes, (uint32_t)maxK, rule);
            mark(3);
            static uint32_t told = 0; if (getenv("KARY_STAT") && told != n) { told = n; HCK(cudaStreamSynchronize(st)); fprintf(stderr, "KARY blocks %u nodes %u children per node %.2f\n", m, counter(cNodes) - m, (double)(counter(cNodes) - 1) / (counter(cNodes) - m)); }
            karyCollapseKernel<<<blockCollapseBlocks_, kBlock, 0, st>>>(nodes, slots_, info_, stage_, counters_, static_cast<uint32_t*>(out_), capUnits_, m, opt_.overlapWeight, runs, kids, direct != 0);
        } else {
#endif
        if (opt_.groupGrowth > 0.0f) {  // APLOC; the child lists go in cnt_ (2 n entries, at most 1.5 m used)
            aplocKernel<<<(m + kHplocBlock - 1) / kHplocBlock, kHplocBlock, 0, st>>>(codesB_, nodes, cnt_, clusters_, parent_, counters_, slots_, info_, m, opt_.groupGrowth);
            mark(3);
            aplocCollapseKernel<<<aplocCollapseBlocks_, kBlock, 0, st>>>(nodes, slots_, info_, stage_, counters_, static_cast<uint32_t*>(out_), capUnits_, m, opt_.overlapWeight, runs, cnt_);
        } else {
        hplocKernel<kStoredBoxes><<<(m + kHplocBlock - 1) / kHplocBlock, kHplocBlock, 0, st>>>(codesB_, nodes, cnt_, clusters_, parent_, counters_, slots_, info_, m, nullptr, nullptr);
        mark(3);
        // 4. collapse; the blocks are copied into place
        blockCollapseKernel<<<blockCollapseBlocks_, kBlock, 0, st>>>(nodes, slots_, info_, stage_, counters_, static_cast<uint32_t*>(out_), capUnits_, m, opt_.overlapWeight, runs);
        }
#ifdef FPLOC_KARY
        }
#endif
    } else {
    // 3. H-PLOC
#ifdef HPLOC_RESORT
    if (getenv("RS_EVERY")) resortPloc(nodes, cnt_, clusters_, counters_, slots_, info_, n, maxTris_, st);
    else
#endif
#ifdef QPLOC_ABSORB
    static const char* ae = getenv("ABSORB");
    if (ae) {
        static float tau = 1; static int direct = 0, blocks[2] = {0, 0};
        if (!blocks[0]) {
            sscanf(ae, "%f,%d", &tau, &direct); int dev = 0, sms = 0; HCK(cudaGetDevice(&dev)); HCK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
            HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks[0], absorbCollapseKernel<false, false>, kBlock, 0)); HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks[1], absorbCollapseKernel<false, true>, kBlock, 0));
            blocks[0] *= sms; blocks[1] *= sms;
        }
        if (dIdx) throw std::runtime_error("ABSORB: flat triangles only");
        absorbKernel<<<(n + kHplocBlock - 1) / kHplocBlock, kHplocBlock, 0, st>>>(codesB_, nodes, cnt_, clusters_, parent_, counters_, slots_, info_, n, tau);
        mark(3);
        if (direct) absorbCollapseKernel<false, true><<<blocks[1], kBlock, 0, st>>>(nodes, cnt_, slots_, info_, dVerts, cls, counters_, static_cast<uint32_t*>(out_), capUnits_, n, opt_.overlapWeight, dIdx);
        else absorbCollapseKernel<false, false><<<blocks[0], kBlock, 0, st>>>(nodes, cnt_, slots_, info_, dVerts, cls, counters_, static_cast<uint32_t*>(out_), capUnits_, n, opt_.overlapWeight, dIdx);
    } else {
#endif
#ifdef QPLOC_GROUPS
    static const char* qe = getenv("QGROUP"); static float qg = 0; static int qr = 1, qk = 12, ql = 1, blocks = 0;
    if (qe) {  // child lists: cen_ (3 n words, no longer needed; at most 1.5 n used)
        if (!blocks) {
            sscanf(qe, "%f,%d,%d,%d", &qg, &qr, &qk, &ql); int dev = 0, sms = 0;
            HCK(cudaGetDevice(&dev)); HCK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
            HCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, groupTriCollapseKernel<false>, kBlock, 0)); if (getenv("QGROUP_STAT")) fprintf(stderr, "QGROUP blocks per SM %d (collapse %d)\n", blocks, collapseBlocks_ / sms); blocks *= sms;
        }
        uint32_t* lists = reinterpret_cast<uint32_t*>(cen_);
        HCK(cudaMemsetAsync(counters_ + cLists, 0, 4, st));
        groupTriKernel<<<(n + kHplocBlock - 1) / kHplocBlock, kHplocBlock, 0, st>>>(codesB_, nodes, lists, clusters_, parent_, counters_, slots_, info_, n, cnt_, qg, qr, (uint32_t)qk, ql != 0);
        mark(3);
        static uint32_t toldQ = 0; if (getenv("QGROUP_STAT") && toldQ != n) { toldQ = n; HCK(cudaStreamSynchronize(st)); fprintf(stderr, "QGROUP n %u nodes %u children per node %.2f list words %u\n", n, counter(cNodes) - n, (double)(counter(cNodes) - 1) / (counter(cNodes) - n), counter(cLists)); }
        if (dIdx) throw std::runtime_error("QGROUP: flat triangles only");
        groupTriCollapseKernel<false><<<blocks, kBlock, 0, st>>>(nodes, cnt_, slots_, info_, dVerts, cls, counters_, static_cast<uint32_t*>(out_), capUnits_, n, opt_.overlapWeight, dIdx, lists);
    } else {
#endif
#ifdef HPLOC_DYNR
    static const char* de = getenv("DYNR"); static uint32_t dr[5] = {8, 0, 8, 0, 0}; static uint32_t told = 0;
    if (de) {
        sscanf(de, "%u,%u,%u,%u,%u", dr, dr + 1, dr + 2, dr + 3, dr + 4);
        if (getenv("DYNR_HIST") && told != n) {
            told = n; uint32_t* h; uint32_t v[19]; HCK(cudaMalloc(&h, sizeof v)); HCK(cudaMemset(h, 0, sizeof v));
            hplocDynKernel<true><<<(n + kHplocBlock - 1) / kHplocBlock, kHplocBlock, 0, st>>>(codesB_, nodes, cnt_, clusters_, parent_, counters_, slots_, info_, n, dr[0], dr[1], dr[2], dr[3], dr[4] != 0, h);
            HCK(cudaStreamSynchronize(st)); HCK(cudaMemcpy(v, h, sizeof v, cudaMemcpyDeviceToHost)); cudaFree(h);
            fprintf(stderr, "DYNRHIST n %u rounds", n); for (uint32_t x : v) fprintf(stderr, " %u", x); fprintf(stderr, "\n");
        } else hplocDynKernel<false><<<(n + kHplocBlock - 1) / kHplocBlock, kHplocBlock, 0, st>>>(codesB_, nodes, cnt_, clusters_, parent_, counters_, slots_, info_, n, dr[0], dr[1], dr[2], dr[3], dr[4] != 0, nullptr);
    } else
#endif
    (dIdx ? hplocKernel<kIndexedTris> : hplocKernel<kFlatTris>)<<<(n + kHplocBlock - 1) / kHplocBlock, kHplocBlock, 0, st>>>(codesB_, nodes, cnt, clusters_, parent_, counters_, slots_, info_, n, dVerts, dIdx);
    mark(3);
#ifdef HPLOC_RESORT
    printSah(nodes, n, st);
#endif
    // 4. collapse + encode
    collapseFor(dIdx != nullptr)<<<collapseBlocks_, kBlock, 0, st>>>(nodes, cnt, slots_, info_, dVerts, cls, counters_,
                                                                     static_cast<uint32_t*>(out_), capUnits_, n, opt_.overlapWeight, dIdx, shards_);
#ifdef QPLOC_GROUPS
    }
#endif
#ifdef QPLOC_ABSORB
    }
#endif
    }
    HCK(cudaGetLastError());
    built_ = n;
    mark(4);
    if (stages) {
        HCK(cudaEventSynchronize(ev[4]));
        float t[4];
        for (int k = 0; k < 4; ++k) HCK(cudaEventElapsedTime(&t[k], ev[k], ev[k + 1]));
        fprintf(stderr, "STAGES setup %.3f sort %.3f hploc %.3f collapse %.3f ms (leaves %u)\n", t[0], t[1], t[2], t[3], n);
        if (evPack) { float p; HCK(cudaEventElapsedTime(&p, ev[2], evPack)); fprintf(stderr, "PACK %.3f of the hploc time\n", p); cudaEventDestroy(evPack); }
        for (auto e : ev) cudaEventDestroy(e);
    }
    // Submit now: under Windows WDDM the driver otherwise holds the batch back until the next
    // synchronizing call, which costs ~1.4 ms of idle GPU on the dragon. Does not block.
    (void)cudaStreamQuery(st);
}

void HplocBuilder::refit(const float* dVerts, cudaStream_t st, const uint32_t* dIdx) {
    if (!built_) throw std::runtime_error("H-PLOC: refit before build");
    // build scratch, free by now: boxes in the binary nodes, start list and repack list in the sort's arrays (compact: the repack list replaces info, which only
    // prepareKernel reads)
    Node* box = static_cast<Node*>(nodes_);
    uint32_t* out = static_cast<uint32_t*>(out_);
    refitInitKernel<<<1, 1, 0, st>>>(counters_, !prepared_);
    if (!prepared_) prepareKernel<<<refitBlocks_, kBlock, 0, st>>>(out, capUnits_, info_, box, starts_, counters_);
    prepared_ = true;
    (dIdx ? refitKernel<true> : refitKernel<false>)<<<refitBlocks_, kBlock, 0, st>>>(out, box, starts_, counters_, dVerts, dIdx, codesB_);
    (dIdx ? repackKernel<true> : repackKernel<false>)<<<repackBlocks_, kBlock, 0, st>>>(out, capUnits_, box, counters_, dVerts, dIdx, codesB_);
    HCK(cudaGetLastError());
    (void)cudaStreamQuery(st);  // submit now, as in build()
}

uint32_t HplocBuilder::counter(int i) const {
    uint32_t c = 0;
    HCK(cudaMemcpy(&c, counters_ + i, 4, cudaMemcpyDeviceToHost));
    return c;
}
uint32_t HplocBuilder::completCount() const { return counter(cAlloc) - blockCount(); }
uint32_t HplocBuilder::blockCount() const {  // cBlocks: FPLOC, APLOC and refits
    uint32_t c = counter(cBlocks);
    for (int s = 0; s < shards_; ++s) c += counter(shardAt(s) + sBlocks);
    return c;
}
uint32_t HplocBuilder::repackedCount() const { return counter(cRepack); }
bool HplocBuilder::overflowed() const { return counter(cOverflow) != 0; }
size_t HplocBuilder::usedBytes() const { return (size_t)counter(cAlloc) * 128; }

}  // namespace ttu
