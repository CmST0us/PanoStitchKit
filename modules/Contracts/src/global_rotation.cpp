#include "pano/contracts/global_rotation.hpp"

#include <cmath>
#include <limits>

namespace pano {
namespace {

constexpr std::size_t kMaximumDimension =
    static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());

}  // namespace

bool finiteNonDegenerateRotation(const std::array<float, 9>& m) noexcept {
    for (const float value : m) {
        if (!std::isfinite(value)) return false;
    }
    const float determinant = m[0] * (m[4] * m[8] - m[5] * m[7]) -
                              m[1] * (m[3] * m[8] - m[5] * m[6]) +
                              m[2] * (m[3] * m[7] - m[4] * m[6]);
    return std::isfinite(determinant) && std::abs(determinant) > 1.0e-8F;
}

Status validateGlobalRotation(const GlobalRotation3& rotation,
                              std::size_t inputWidth, std::size_t inputHeight,
                              std::size_t& outputWidth,
                              std::size_t& outputHeight) {
    if (!finiteNonDegenerateRotation(rotation.values)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "全局旋转矩阵含非有限值或已经退化");
    }
    // **先补默认再查上界**：补进来的值也要受同一套上界约束。
    if (outputWidth == 0U) outputWidth = inputWidth;
    if (outputHeight == 0U) outputHeight = inputHeight;
    if (inputWidth == 0U || inputHeight == 0U ||
        inputWidth > kMaximumDimension || inputHeight > kMaximumDimension ||
        outputWidth > kMaximumDimension || outputHeight > kMaximumDimension) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "全局旋转的尺寸超出 kernel 的 uint32 表示范围");
    }
    return success();
}

}  // namespace pano
