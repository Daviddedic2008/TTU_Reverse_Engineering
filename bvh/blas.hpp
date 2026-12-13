// TTU triangle BLAS: the node and leaf formats the RT unit walks, as structs, plus the few
// constant values and bit positions the structs can't express.
//
// Target: SM89 (RTX 4050, driver 616.56), decoded from OptiX-built BLAS dumps on that machine.
// All multi-byte fields are little-endian.
#pragma once
#include <cstdint>
#include <vector>

#include "geometry.hpp"

namespace ttu::layout {

// ============================================================================================
// Constant values
// ============================================================================================

// Child box quantization (per axis, on the parent complet's grid):
//   step     = 2^(exponent - 135)
//   lo plane = origin + q_lo * step
//   hi plane = origin + (q_hi + 1) * step        (round bounds outward when encoding)
//   exponent = smallest e with origin + 2^(e - 127) >= max on that axis; 0 for a flat axis
//              (on a flat axis store children as q_lo = 0, q_hi = 255)
constexpr int kStepExponentBias = 135;

constexpr uint8_t kCompletType = 0x60;     // InternalNode::type, every triangle-BLAS complet
constexpr uint8_t kRootSlot = 15;          // InternalNode::slotInParent of the root
constexpr int32_t kNoChildGroup = 1;       // InternalNode::childGroupOffset when there are no internal children

constexpr uint8_t kChildUsed = 0xff;       // ChildRecord::meta of a used slot (0x00 when empty)
constexpr uint8_t kEmptySlotZlo = 0xff;    // empty slot: all bytes 0 except zlo = 0xff (lo > hi)

constexpr uint32_t kLeafModeTriangles = 1; // TriangleBlockHeader::mode

// ============================================================================================
// TriangleBlock::payload bit positions (payload bit 0 = block bit 96)
// ============================================================================================
// Vertex pool, growing UP from payload bit 0: vertices 1..n-1 (vertex 0 is the anchor), each
// x (kx bits), y (ky bits), z (kz bits), LSB first. Each field replaces bits [shift, shift+k)
// of the anchor's coordinate. The vertex count is not stored: highest index used, plus 1.
//
// Triangles, growing DOWN from payload bit 864:
//   triangle 0:      2 flag bits at [862, 864); vertices are implicitly 0, 1, 2
//   triangle k >= 1: 14 bits at 862 - 14k, LSB first: flags (2) | i0 (4) | i1 (4) | i2 (4)
// Primitive IDs, directly below the triangles:
//   triangle k >= 1: w bits at 862 - 14(n-1) - k*w     (n = triangle count, w = primBitsMinus1 + 1)
//   prim_k = (triangle0PrimId & ~((1 << w) - 1)) | field_k
// Flag bits were 0 for every (opaque) triangle in the dumps.
constexpr uint32_t kPayloadTriTop = 862;   // triangle 0's flags; triangle k's entry is 14k below
constexpr uint32_t kTriEntryBits = 14;
constexpr uint32_t kTriI0Shift = 2;
constexpr uint32_t kTriI1Shift = 6;
constexpr uint32_t kTriI2Shift = 10;

// ============================================================================================
// Structs
// ============================================================================================
#pragma pack(push, 1)

typedef struct{
	// quantized bounds on parent's coordinate system
	uint8_t xlo, xhi;
	uint8_t ylo, yhi;
	uint8_t zlo, zhi;
	uint8_t meta; // just set to 0xFF for used children, 0x0 for unused, unsure of functionality for now
	uint8_t triangleBlocksCovered : 3; // how many blocks the triangle record spans. limited to 7, so the max. number of triangle blocks per child record is 8.
		// ENFORCES PRACTICAL LIMIT OF 60-70 TRIANGLES PER LEAF CHILD
	uint8_t endTriangleIdx : 4;
	uint8_t isLeaf : 1; // always 0 on SM89: a leaf is endTriangleIdx/triangleBlocksCovered != 0
}ChildRecord;

typedef struct{
	uint8_t type;
	uint8_t ex, ey, ez;
	// prob done like this to enforce 32 bit alignment? ok.
	float cx, cy, cz;
	uint32_t leafWindowOffset;
	uint8_t undecoded[3]; // strange..... figure out later!!
	uint8_t firstTriangleInLeaf : 4;
	uint8_t slotInParent : 4;
	uint32_t parentBackOffset;
	uint32_t childGroupOffset; // points to where the actual child nodes start
	ChildRecord childRecords[12];
}InternalNode;

typedef struct{
	// k fields are how many bits the actual nodes use per quantization, minus 1. so kx being 0 is 1 bit masked
	uint32_t kxMinus1 : 5;
	uint32_t kyMinus1 : 5;
	uint32_t kzMinus1 : 5;

	// primBitsMinus1 is similar to k fields
	// stores how many bits have to be masked to quantize the primitive ID. bottom PBM1 bits are masked, same as k fields
	uint32_t primBitsMinus1 : 5;

	// num of triangles stored in said block, -1. ranges from 1 - 16
	uint32_t trianglesMinus1 : 4;

	// THE LEAST SIGNIFICANT BIT BEING MASKED!
	// sounds counterintuitive to use 5 bits to store this but many geometries are snapped to gridlock, which causes repeating low significance bits
	// quantized masks start at least significant bit SHIFT and go Ki bits higher.
	// example: shift = 5, k = 4. start at bit 5, mask up to bit 8 (inclusive)
	uint32_t shift : 5;

	// mode:
	// 1: compressed triangles (what we use)
	// other values can trigger diff primitive storage(eg. spheres on blackwell)
	uint32_t mode : 3;
}TriangleBlockHeader;

typedef struct{
	float vx, vy, vz; // only full-precision vertex
	uint8_t payload[108];
	uint32_t triangle0PrimId : 29; // triangle 0's primitive ID (only its low primIdBits(primIdClass) bits)
	uint32_t primIdClass : 3;      // ID width for the WHOLE BLAS: 4 = 12 bits, 3 = 16, 2 = 20, 1 = 24, 0 = 28.
	                               // Every block must use the class that fits the largest ID in the BLAS.
	TriangleBlockHeader header;
}TriangleBlock;

#pragma pack(pop)

static_assert(sizeof(ChildRecord) == 8, "child record must be 8 bytes");
static_assert(sizeof(InternalNode) == 128, "complet must be 128 bytes");
static_assert(sizeof(TriangleBlockHeader) == 4, "leaf header must be one 32-bit word");
static_assert(sizeof(TriangleBlock) == 128, "leaf block must be 128 bytes");

// ============================================================================================
// Building
// ============================================================================================
// vec3 and Triangle come from geometry.hpp (namespace ttu, visible here).

// Packs up to 16 triangles into one leaf block. Returns false if they don't fit
// (more than 16 triangles, more than 16 unique vertices, or not enough bits).
// primIdClass: from primIdClassFor(largest primId in the whole BLAS).
bool buildTriangleBlock(const std::vector<Triangle>& tris, TriangleBlock& out, uint32_t primIdClass);

// Smallest ID class whose width holds maxPrimId (IDs up to 2^28 - 1).
inline uint32_t primIdClassFor(uint32_t maxPrimId) {
	uint32_t bits = 12;
	while (bits < 28 && (maxPrimId >> bits) != 0) bits += 4;
	return (28 - bits) / 4;
}
inline uint32_t primIdBits(uint32_t primIdClass) { return 28 - 4 * primIdClass; }

}  // namespace ttu::layout
