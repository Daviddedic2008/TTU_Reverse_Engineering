// Constant boilerplate TLAS: one instance, identity transform, mask 0xff, instance id 0.
#pragma once
#include <cstdint>
#include <vector>

namespace ttu {

constexpr size_t kTlasSize = 0x800;

// Inserts the 0x800-byte TLAS at the front of `structure`, pointing at the BLAS root complet at
// device address `blasRoot`. Everything already in `structure` moves back by kTlasSize.
//
// The instance box is a fixed huge box (+-2^100 on every axis), so every ray enters the instance
// and the BLAS does all the culling: nothing about the mesh is needed here.
//
// tlasAddress: device address the TLAS will be copied to. The driver stores it in the header;
// leave it 0 if you don't know it yet (whether traversal reads it is not known).
void constructTLAS(std::vector<uint8_t>& structure, uint64_t blasRoot, uint64_t tlasAddress = 0);

}  // namespace ttu
