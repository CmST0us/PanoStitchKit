#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include "panostitchkit/status.hpp"

namespace panostitchkit {

// DJI 1.2.11 dInfer Core ML .eng.enc resource decoding. These bytes are
// model graphs/weights, not executable DJI libraries. The fixed 16-byte key
// matches CoremlExecutorWrapper::LoadEncryptModel in the locked version.
// Also verified against all 40 files of the eight 1.2.11 HighPrecision model
// packages (33,646,611 decoded bytes). Configuration-file decoding and model
// execution/temporal state are separate contracts.
Result<std::vector<std::uint8_t>> decodeDjiDInferModelResource(
    const std::uint8_t* encoded, std::size_t size);

}  // namespace panostitchkit
