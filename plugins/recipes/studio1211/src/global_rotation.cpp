#include "pano/recipes/studio1211/global_rotation.hpp"

#include <array>
#include <cmath>
#include <limits>

namespace pano::recipes::studio1211 {
namespace {

using Matrix3Array = std::array<float, 9>;

constexpr float kPi = 3.14159265358979323846F;
constexpr float kTwoPi = 2.0F * kPi;
constexpr float kUint16Maximum = 65535.0F;
constexpr float kUint16Normalization = 1.0F / kUint16Maximum;
// MLTEisCylinderNode 与 FisheyeToCylinderEisPipeline 在每帧后置球面旋转前
// 无条件构造的 GLKMatrix3。c 是产品 cosf(pi/2) 的精确 float 结果；矩阵按
// 数学行列解释为 Ry(-pi/2)，并位于 runtime 矩阵右侧。
constexpr float kDjiCylinderBaseCos = -4.371138828673793e-08F;
constexpr std::array<float, 9> kDjiCylinderBaseRotation{
    kDjiCylinderBaseCos, 0.0F, -1.0F,
    0.0F,                1.0F,  0.0F,
    1.0F,                0.0F,  kDjiCylinderBaseCos,
};

using Matrix3Array = std::array<float, 9>;

float element(const Matrix3Array& matrix,
              std::size_t row,
              std::size_t column) noexcept {
    return matrix[row * 3U + column];
}

Matrix3Array multiply(const Matrix3Array& left,
                      const Matrix3Array& right) noexcept {
    Matrix3Array result{};
    for (std::size_t row = 0U; row < 3U; ++row) {
        for (std::size_t column = 0U; column < 3U; ++column) {
            float value = 0.0F;
            for (std::size_t inner = 0U; inner < 3U; ++inner) {
                value += element(left, row, inner) *
                         element(right, inner, column);
            }
            result[row * 3U + column] = value;
        }
    }
    return result;
}

Matrix3Array multiplyStudioDAndE(const Matrix3Array& direction,
                                 const Matrix3Array& eis) noexcept {
    Matrix3Array result{};
    for (std::size_t row = 0U; row < 3U; ++row) {
        for (std::size_t column = 0U; column < 3U; ++column) {
            // EisWrapper 的 arm64 指令顺序是先独立计算 inner=1，
            // 再用两次 FMA 合入 inner=0/2；不能用通用的 0→1→2
            // 累加代替，否则真实 D/E 会出现数十 ULP 的低位差异。
            const float middle =
                element(direction, row, 1U) * element(eis, 1U, column);
            const float with_first = std::fma(
                element(direction, row, 0U),
                element(eis, 0U, column),
                middle);
            result[row * 3U + column] = std::fma(
                element(direction, row, 2U),
                element(eis, 2U, column),
                with_first);
        }
    }
    return result;
}

Matrix3Array transpose(const Matrix3Array& matrix) noexcept {
    Matrix3Array result{};
    for (std::size_t row = 0U; row < 3U; ++row) {
        for (std::size_t column = 0U; column < 3U; ++column) {
            result[row * 3U + column] =
                element(matrix, column, row);
        }
    }
    return result;
}

bool isFiniteNonDegenerate(const Matrix3Array& matrix) noexcept {
    for (float value : matrix) {
        if (!std::isfinite(value)) return false;
    }
    const float determinant =
        element(matrix, 0U, 0U) *
            (element(matrix, 1U, 1U) * element(matrix, 2U, 2U) -
             element(matrix, 1U, 2U) * element(matrix, 2U, 1U)) -
        element(matrix, 0U, 1U) *
            (element(matrix, 1U, 0U) * element(matrix, 2U, 2U) -
             element(matrix, 1U, 2U) * element(matrix, 2U, 0U)) +
        element(matrix, 0U, 2U) *
            (element(matrix, 1U, 0U) * element(matrix, 2U, 1U) -
             element(matrix, 1U, 1U) * element(matrix, 2U, 0U));
    return std::isfinite(determinant) && std::abs(determinant) > 1.0e-8F;
}


}  // namespace

Result<GlobalRotation3> composeGlobalRotation(
    const EisMatrix4& directionLock,
    const EisMatrix4& eisAndHorizontal,
    const GlobalRotation3& userRotation) {
    Matrix3Array direction{};
    Matrix3Array eis{};
    for (std::size_t row = 0U; row < 3U; ++row) {
        for (std::size_t column = 0U; column < 3U; ++column) {
            direction[row * 3U + column] =
                directionLock(static_cast<int>(row),
                               static_cast<int>(column));
            eis[row * 3U + column] =
                eisAndHorizontal(static_cast<int>(row),
                                   static_cast<int>(column));
        }
    }
    if (!isFiniteNonDegenerate(direction) ||
        !isFiniteNonDegenerate(eis) ||
        !isFiniteNonDegenerate(userRotation.values)) {
        return makeError(domain::platform, 
            ErrorCode::invalidArgument,
            "DJI 全局旋转矩阵包含非有限值或已经退化");
    }

    constexpr Matrix3Array coordinate_change{
        0.0F, 0.0F, 1.0F,
        0.0F, -1.0F, 0.0F,
        1.0F, 0.0F, 0.0F,
    };
    // Cylinder wrapper 的 9 个连续 float 按行看是
    // C^T*(D*E)*C，但 Matrix_GLKMatrix3Tofloat3x3 把每三项
    // 原样作为 Metal 的一列，所以 shader 中 M*d 的数学矩阵
    // 是整体的转置。C 对称且 C^-1=C^T=C。
    const Matrix3Array product = multiplyStudioDAndE(direction, eis);
    const Matrix3Array converted = transpose(multiply(
        multiply(coordinate_change, product), coordinate_change));
    GlobalRotation3 result;
    result.values = multiply(
        userRotation.values,
        multiply(converted, kDjiCylinderBaseRotation));
    return result;
}

Result<GlobalRotation3> makeOsmo360GlobalRotation(
    const EisRuntimeMatrix3& studioView, const GlobalRotation3& userRotation) {
    Matrix3Array studio{};
    for (std::size_t index = 0U; index < studio.size(); ++index) {
        const double value = studioView.rowMajor[index];
        // 收窄不了就拒绝。给一个饱和到 float 最大值的矩阵会让渲染"成功"，
        // 而画面绕着一个毫无意义的轴转。
        if (!std::isfinite(value) ||
            value > static_cast<double>(std::numeric_limits<float>::max()) ||
            value < -static_cast<double>(std::numeric_limits<float>::max())) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "EIS 全局矩阵无法收窄为有限 float");
        }
        studio[index] = static_cast<float>(value);
    }
    if (!isFiniteNonDegenerate(studio) ||
        !isFiniteNonDegenerate(userRotation.values)) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "EIS 或用户全局矩阵已经退化");
    }
    GlobalRotation3 result;
    result.values = multiply(userRotation.values,
                             multiply(studio, kDjiCylinderBaseRotation));
    return result;
}

}  // namespace pano::recipes::studio1211
