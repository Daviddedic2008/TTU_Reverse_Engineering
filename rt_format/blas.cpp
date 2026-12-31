#include "blas.hpp"
#include <cstring>
#include <vector>
using namespace ttu::layout;

namespace ttu::layout {

static uint32_t floatBits(float f) {
	uint32_t u;
	memcpy(&u, &f, 4);
	return u;
}

// Writes the low n bits of value into p starting at bit position `bit`.
static void setBits(uint8_t* p, uint32_t bit, uint32_t n, uint32_t value) {
	for (uint32_t i = 0; i < n; ++i) {
		uint8_t mask = uint8_t(1u << ((bit + i) % 8));
		if ((value >> i) & 1) p[(bit + i) / 8] |= mask;
		else                  p[(bit + i) / 8] &= ~mask;
	}
}

static int highestBit(uint32_t x) { int b = -1; while (x) { ++b; x >>= 1; } return b; }
static int lowestBit(uint32_t x)  { int b = 0;  while (!(x & 1)) { ++b; x >>= 1; } return b; }  // x != 0

bool buildTriangleBlock(const std::vector<Triangle>& tris, TriangleBlock& out, uint32_t primIdClass) {
	const uint32_t n = (uint32_t)tris.size();
	if (n == 0 || n > 16) return false;
	for (const Triangle& t : tris)
		if (primIdBits(primIdClass) < 32 && (t.primId >> primIdBits(primIdClass)) != 0) return false;  // ID too wide for the class

	// 1. Vertex pool. Triangle 0's vertices are always 0, 1, 2; every other vertex is reused
	//    if an identical one is already in the pool.
	std::vector<vec3> pool = { tris[0].v[0], tris[0].v[1], tris[0].v[2] };
	std::vector<uint32_t> idx(n * 3);  // idx[t * 3 + c] = pool index of triangle t's corner c
	idx[0] = 0; idx[1] = 1; idx[2] = 2;
	for (uint32_t t = 1; t < n; ++t) {
		for (int c = 0; c < 3; ++c) {
			const vec3& v = tris[t].v[c];
			uint32_t i = 0;
			while (i < pool.size() && memcmp(&pool[i], &v, sizeof v) != 0) ++i;
			if (i == pool.size()) pool.push_back(v);
			idx[t * 3 + c] = i;
		}
	}
	if (pool.size() > 16) return false;

	// 2. shift and k: which bits differ from the anchor (vertex 0) on each axis.
	const uint32_t anchor[3] = { floatBits(pool[0].x), floatBits(pool[0].y), floatBits(pool[0].z) };
	uint32_t diff[3] = { 0, 0, 0 };
	for (size_t v = 1; v < pool.size(); ++v) {
		diff[0] |= floatBits(pool[v].x) ^ anchor[0];
		diff[1] |= floatBits(pool[v].y) ^ anchor[1];
		diff[2] |= floatBits(pool[v].z) ^ anchor[2];
	}
	const uint32_t diffAll = diff[0] | diff[1] | diff[2];
	const uint32_t shift = diffAll ? lowestBit(diffAll) : 0;
	uint32_t k[3];
	for (int a = 0; a < 3; ++a) k[a] = diff[a] ? highestBit(diff[a]) - shift + 1 : 1;

	// 3. Primitive-ID field width: enough low bits to cover every ID's difference from triangle 0's.
	uint32_t primDiff = 0;
	for (uint32_t t = 1; t < n; ++t) primDiff |= tris[t].primId ^ tris[0].primId;
	const uint32_t w = primDiff ? highestBit(primDiff) + 1 : 1;

	// 4. Does it fit? Vertices grow up from payload bit 0, triangles + prim fields grow down from 864.
	const uint32_t vertexBits = (uint32_t)(pool.size() - 1) * (k[0] + k[1] + k[2]);
	const uint32_t triangleBits = 2 + (n - 1) * (kTriEntryBits + w);
	if (vertexBits + triangleBits > 864) return false;

	// 5. Write it.
	memset(&out, 0, sizeof out);
	out.vx = pool[0].x;
	out.vy = pool[0].y;
	out.vz = pool[0].z;

	uint32_t bit = 0;
	for (size_t v = 1; v < pool.size(); ++v) {
		const uint32_t c[3] = { floatBits(pool[v].x), floatBits(pool[v].y), floatBits(pool[v].z) };
		for (int a = 0; a < 3; ++a) {
			setBits(out.payload, bit, k[a], c[a] >> shift);
			bit += k[a];
		}
	}

	// Triangle 0: 2 flag bits at 862, left 0. Triangles 1..n-1: 14-bit entries going down.
	for (uint32_t t = 1; t < n; ++t) {
		const uint32_t entry = (idx[t * 3 + 0] << kTriI0Shift) | (idx[t * 3 + 1] << kTriI1Shift) | (idx[t * 3 + 2] << kTriI2Shift);
		setBits(out.payload, kPayloadTriTop - kTriEntryBits * t, kTriEntryBits, entry);
	}
	const uint32_t primTop = kPayloadTriTop - kTriEntryBits * (n - 1);
	for (uint32_t t = 1; t < n; ++t)
		setBits(out.payload, primTop - t * w, w, tris[t].primId);

	out.triangle0PrimId = tris[0].primId;
	out.primIdClass = primIdClass;

	out.header.kxMinus1 = k[0] - 1;
	out.header.kyMinus1 = k[1] - 1;
	out.header.kzMinus1 = k[2] - 1;
	out.header.primBitsMinus1 = w - 1;
	out.header.trianglesMinus1 = n - 1;
	out.header.shift = shift;
	out.header.mode = kLeafModeTriangles;
	return true;
}

}  // namespace ttu::layout
