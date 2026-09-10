#pragma once

#include "panostitchkit/pis_flow_ai_sep.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace panostitchkit::internal {

// Source AI produces alpha caps in overlap pixels. Cylinder consumes their
// lengths in original-eye pixels. Reduced overlaps must retain the same angular
// transition; the native overlap is twice the input eye width.
inline Status scaleCompensationAlphaForCylinder(
    DjiPisFlowAiSepCpstPayload& cpst, std::size_t native_overlap_width,
    std::size_t source_height) {
    if (!native_overlap_width || !source_height)
        return Status::error(ErrorCode::invalid_argument,
                             "Invalid compensation reference geometry");
    const auto valid = cpst.validate();
    if (!valid) return valid;
    if (cpst.factor_width == native_overlap_width)
        return validateDjiPisFlowAiSepCpstAlphaHeights(
            cpst.ext_alpha_h, cpst.edge_ext_alpha_h, source_height);

    const double scale = double(native_overlap_width) / double(cpst.factor_width);
    std::array<std::int32_t, 2> heights{};
    const std::int32_t original_heights[]{cpst.ext_alpha_h, cpst.edge_ext_alpha_h};
    for (unsigned i = 0; i < 2; ++i) {
        const double height = std::ceil(double(original_heights[i]) * scale);
        if (height > double(source_height) ||
            height > double(std::numeric_limits<std::int32_t>::max()))
            return Status::error(ErrorCode::invalid_argument,
                                 "Scaled compensation alpha exceeds source height");
        heights[i] = static_cast<std::int32_t>(height);
    }
    const auto resize = [](const std::vector<float>& input, std::size_t count) {
        std::vector<float> output(count);
        for (std::size_t i = 0; i < count; ++i) {
            // Pixel-center mapping matches the normalized linear texture lookup.
            const double position = (double(i) + 0.5) * double(input.size()) /
                                        double(count) - 0.5;
            const double base = std::floor(position);
            const auto first = std::size_t(std::clamp(base, 0.0, double(input.size() - 1)));
            const auto second = std::size_t(std::clamp(base + 1.0, 0.0, double(input.size() - 1)));
            output[i] = std::fma(float(position - base), input[second] - input[first], input[first]);
        }
        return output;
    };
    // Build all arrays before changing the frame payload. Horizontal factors
    // retain the overlap width; only the vertical cap coordinate system changes.
    auto alpha00 = resize(cpst.alpha00, heights[0]);
    auto alpha01 = resize(cpst.alpha01, heights[0]);
    auto edge00 = resize(cpst.edge_alpha_00, heights[1]);
    auto edge01 = resize(cpst.edge_alpha_01, heights[1]);
    cpst.alpha00 = std::move(alpha00);
    cpst.alpha01 = std::move(alpha01);
    cpst.edge_alpha_00 = std::move(edge00);
    cpst.edge_alpha_01 = std::move(edge01);
    cpst.ext_alpha_h = heights[0];
    cpst.edge_ext_alpha_h = heights[1];
    return Status::success();
}

} // namespace panostitchkit::internal
