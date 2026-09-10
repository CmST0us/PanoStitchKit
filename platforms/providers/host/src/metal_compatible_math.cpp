#include "pano/platforms/host/metal_compatible_math.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

#include <zlib.h>

namespace pano::platforms::host {
namespace {

// 2 MiB 的修正表按 mantissa 索引，每项 2 bit，取值 {-1, 0, +1}。
// 仓库里存压缩形态（531 KiB），首次使用时展开一次。
const std::array<unsigned char, 1U << 21>& corrections() {
    static const auto table = [] {
        static constexpr unsigned char compressed[] = {
#include "metal_reciprocal_corrections.inc"
        };
        std::array<unsigned char, 1U << 21> output{};
        uLongf size = output.size();
        if (uncompress(output.data(), &size, compressed, sizeof(compressed)) !=
                Z_OK ||
            size != output.size()) {
            throw std::runtime_error(
                "Metal reciprocal correction table failed to decompress");
        }
        return output;
    }();
    return table;
}

// 表的指数缩放只在这个区间验证过，两端之外不外推。
constexpr int kLowestVerifiedExponent = 2;
constexpr int kHighestVerifiedExponent = 252;

}  // namespace

float metalIntegerReciprocal(std::size_t denominator) {
    static constexpr std::uint32_t bits[] = {
#include "metal_integer_reciprocals.inc"
    };
    static_assert(sizeof(bits) / sizeof(bits[0]) == 16384);
    if (denominator == 0 || denominator > 16384) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    float value = 0.0F;
    std::memcpy(&value, &bits[denominator - 1], sizeof(value));
    return value;
}

float metalFastReciprocal(float input) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &input, sizeof(bits));
    const std::uint32_t sign = bits & 0x80000000U;
    const std::uint32_t mantissa = bits & 0x7fffffU;
    const int exponent = static_cast<int>((bits >> 23) & 255U);

    std::uint32_t result = 0;
    if ((bits & 0x7fffffffU) == 0) {
        result = sign | 0x7f800000U;
    } else if (exponent < kLowestVerifiedExponent ||
               exponent > kHighestVerifiedExponent) {
        return std::numeric_limits<float>::quiet_NaN();
    } else {
        // 先在 1.0 附近的固定指数上做一次就近偶数舍入的整数倒数，
        // 再按查表的 ±1 ulp 修正，最后把指数搬回去。顺序不能调换：
        // 修正量是针对这个已舍入的尾数标定的。
        const std::uint64_t denominator = (1U << 23) + mantissa;
        std::uint64_t quotient = (UINT64_C(1) << 47) / denominator;
        const std::uint64_t remainder = (UINT64_C(1) << 47) % denominator;
        if (remainder * 2 > denominator ||
            (remainder * 2 == denominator && (quotient & 1) != 0)) {
            ++quotient;
        }
        const int correction =
            static_cast<int>((corrections()[mantissa / 4] >>
                              ((mantissa % 4) * 2)) &
                             3U) -
            1;
        result = static_cast<std::uint32_t>(
                     static_cast<std::int64_t>(0x3e800000U + quotient) +
                     correction +
                     static_cast<std::int64_t>(127 - exponent) * 0x800000) |
                 sign;
    }

    float value = 0.0F;
    std::memcpy(&value, &result, sizeof(value));
    return value;
}

}  // namespace pano::platforms::host
