#include "tlas.hpp"

#include <cmath>
#include <cstring>

namespace ttu {

namespace {

// Single-instance TLAS layout, as the SM89 driver (616.56) writes it for an OptiX instance AS.
constexpr size_t kOffSelfAddress = 0xd0;  // header: u64 own device address
constexpr size_t kOffMaskTable = 0x180;   // driver table: u8 mask, u8 0, u32 0x12 at +4
constexpr size_t kOffObjToWorld = 0x280;  // driver table: 3x4 object-to-world
constexpr size_t kOffRecord = 0x600;      // the instance record traversal reads
constexpr size_t kOffBoxTable = 0x680;    // driver table: 1, 0, -xlo -xhi -ylo -yhi -zlo -zhi
constexpr size_t kOffRoot = 0x700;        // root complet

constexpr uint64_t kBlasRootTag = 0x0400ull << 48;  // tag in the record's BLAS-root pointer

// Header as the driver writes it for one instance (own address filled in at +0xd0).
const uint32_t kHeader[0x100 / 4] = {
    0x00080003, 0x00000008, 0x00000800, 0, 0, 0, 0, 0,
    0x00000700, 0, 0, 0, 0x00000180, 0, 0x00000600, 0,
    0xffffffff, 0xffffffff, 0x00000680, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 1, 1, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 1, 0, 0, 0, 0, 0,
    0, 0, 1, 0, 0, 0, 0x00010000, 0x01010101,
    0xf9f2c479, 0x788e9f53, 0x0b8e3242, 0xfb540ae3, 0, 0, 0, 0,
};

// Instance box: origin -2^100, exponent 228 (span 2^(228-127) = 2^101), child bounds 0..255.
constexpr int kBoxPow = 100;
constexpr uint8_t kBoxExponent = 127 + kBoxPow + 1;

const float kIdentity[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};

template <typename T>
void put(uint8_t* b, size_t off, T v) {
    std::memcpy(b + off, &v, sizeof(T));
}

}  // namespace

void constructTLAS(std::vector<uint8_t>& structure, uint64_t blasRoot, uint64_t tlasAddress) {
    uint8_t t[kTlasSize] = {};

    // Header.
    std::memcpy(t, kHeader, sizeof kHeader);
    put<uint64_t>(t, kOffSelfAddress, tlasAddress);

    // Driver-side tables, filled for the constant instance.
    const float lo = -std::ldexp(1.0f, kBoxPow), hi = std::ldexp(1.0f, kBoxPow);
    t[kOffMaskTable] = 0xff;
    put<uint32_t>(t, kOffMaskTable + 4, 0x12);
    std::memcpy(t + kOffObjToWorld, kIdentity, sizeof kIdentity);
    put<uint32_t>(t, kOffBoxTable, 1);
    for (int a = 0; a < 3; ++a) {
        put<float>(t, kOffBoxTable + 8 + 8 * a, -lo);
        put<float>(t, kOffBoxTable + 12 + 8 * a, -hi);
    }

    // Instance record: {1, 0, tagged BLAS root pointer, world-to-object 3x4}.
    put<uint32_t>(t, kOffRecord + 0x00, 1);
    put<uint32_t>(t, kOffRecord + 0x04, 0);
    put<uint64_t>(t, kOffRecord + 0x08, (blasRoot & 0x0000ffffffffffffull) | kBlasRootTag);
    std::memcpy(t + kOffRecord + 0x10, kIdentity, sizeof kIdentity);

    // Root complet: one leaf child (the instance) covering the whole box.
    uint8_t* r = t + kOffRoot;
    r[0x00] = 0xa0;                                                    // TLAS complet type
    r[0x01] = r[0x02] = r[0x03] = kBoxExponent;
    for (int a = 0; a < 3; ++a) put<float>(r, 0x04 + 4 * a, lo);       // origin
    put<int32_t>(r, 0x10, int32_t(kOffRecord) - int32_t(kOffRoot));    // -0x100: back to the record
    put<uint32_t>(r, 0x14, 0xf001ffff);                                // root slot 15 | 0x01ffff
    put<int32_t>(r, 0x18, 0);                                          // no parent
    put<int32_t>(r, 0x1c, 1);                                          // no internal children
    const uint8_t instanceChild[8] = {0, 255, 0, 255, 0, 255, 0xff, 0x41};  // whole box, 1 instance
    std::memcpy(r + 0x20, instanceChild, 8);
    for (int s = 1; s < 12; ++s) r[0x20 + 8 * s + 4] = 0xff;           // empty slots: lo_z = 0xff

    structure.insert(structure.begin(), t, t + kTlasSize);
}

}  // namespace ttu
