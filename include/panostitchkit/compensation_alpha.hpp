#pragma once
#include "panostitchkit/image.hpp"
#include <array>
namespace panostitchkit {
// DJI Studio 1.2.11 Compensator::init_alpha_vector. The returned length is
// ceil(height * extent_scale); this is a source implementation using system libm.
// The ordinary constructor uses shape=0.15, exponent_start=2.7, exponent_end=1/45
// (the exact float literal below). initMask's secondary curve uses 0.8 and 1/35.
struct DjiCompensationAlphaOptions {
 std::size_t height=0;
 float extent_scale=1.0f;
 float shape=0.15f;
 float exponent_start=2.7f;
 float exponent_end=0.02222222276031971f;
};
Result<std::vector<float>> createDjiCompensationAlpha(const DjiCompensationAlphaOptions& options);
// Render-height branch of 1.2.11 Compensator::initMask. Each pair is ordered
// left/right. main contains height rows, caps the extra extent, secondary height.
struct DjiCompensationAlphaLayout {
 std::array<std::vector<float>,2> main, caps, secondary;
};
Result<DjiCompensationAlphaLayout> createDjiCompensationAlphaLayout(
    const DjiCompensationAlphaOptions& options);

}
