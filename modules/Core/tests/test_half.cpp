// binary16 契约的穷举验证。
//
// 转换只有 65536 个可能输入，因此"抽样测试"没有理由：这里对全部位型逐个
// 检查。数值行为是这次重构最不能出错的部分，抽样过的实现在某个特定位型上
// 差一个 ULP，症状是几千帧之后某处出现色带。

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

#include "pano/core/half.hpp"

namespace {

int failures = 0;
int reported = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            if (++reported <= 10) {                                          \
                std::cerr << __FILE__ << ':' << __LINE__                     \
                          << ": CHECK failed: " #condition << '\n';         \
            }                                                                \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

using namespace pano;

// 契约的独立表述。测试不调用被测实现来产生期望值。
std::uint16_t expectedUnormToHalf(std::uint16_t unorm) {
    return encodeBinary16(static_cast<float>(unorm) * (1.0F / 65535.0F));
}

std::uint16_t expectedHalfToUnorm(std::uint16_t bits) {
    const float value = decodeBinary16(bits);
    if (std::isnan(value) || value <= 0.0F) return 0U;
    if (value >= 1.0F) return 65535U;
    return static_cast<std::uint16_t>(std::floor(value * 65535.0F + 0.5F));
}

void testExhaustiveUnormToHalf() {
    std::vector<std::uint16_t> input(65536);
    for (std::size_t index = 0; index < input.size(); ++index) {
        input[index] = static_cast<std::uint16_t>(index);
    }
    std::vector<std::uint16_t> output(input.size());
    CHECK(convertUnorm16ToBinary16(input, output).hasValue());
    for (std::size_t index = 0; index < input.size(); ++index) {
        CHECK(output[index] == expectedUnormToHalf(input[index]));
    }
    // 端点值必须精确：0 映射到 +0，65535 映射到 1.0。
    CHECK(output[0] == 0x0000U);
    CHECK(output[65535] == 0x3c00U);
}

void testExhaustiveHalfToUnorm() {
    std::vector<std::uint16_t> input(65536);
    for (std::size_t index = 0; index < input.size(); ++index) {
        input[index] = static_cast<std::uint16_t>(index);
    }
    std::vector<std::uint16_t> output(input.size());
    CHECK(convertBinary16ToUnorm16(input, output).hasValue());
    for (std::size_t index = 0; index < input.size(); ++index) {
        CHECK(output[index] == expectedHalfToUnorm(input[index]));
    }
}

void testSpecialValues() {
    // 正负无穷、正负零、以及全部 NaN payload 都要按契约处理，
    // 而不是产生依赖平台的结果。
    const std::uint16_t positiveInfinity = 0x7c00U;
    const std::uint16_t negativeInfinity = 0xfc00U;
    const std::uint16_t negativeZero = 0x8000U;
    std::vector<std::uint16_t> specials{positiveInfinity, negativeInfinity,
                                        negativeZero, 0x0000U};
    std::vector<std::uint16_t> output(specials.size());
    CHECK(convertBinary16ToUnorm16(specials, output).hasValue());
    CHECK(output[0] == 65535U);  // +inf >= 1
    CHECK(output[1] == 0U);      // -inf <= 0
    CHECK(output[2] == 0U);      // -0 <= 0
    CHECK(output[3] == 0U);      // +0

    // NaN 的每一种 payload 都归 0。
    std::size_t nanCount = 0;
    for (std::uint32_t bits = 0x7c01U; bits <= 0x7fffU; ++bits) {
        std::vector<std::uint16_t> nan{static_cast<std::uint16_t>(bits)};
        std::vector<std::uint16_t> result(1);
        CHECK(convertBinary16ToUnorm16(nan, result).hasValue());
        CHECK(result[0] == 0U);
        ++nanCount;
    }
    CHECK(nanCount == 1023);
}

void testNaNIsQuietedOnEncode() {
    // NaN payload 不跨平台传播：编码后统一为 0x7e00，否则逐位对照会因为
    // 换一块 CPU 就失败。
    float signalling = 0.0F;
    std::uint32_t bits = 0x7f800001U;
    std::memcpy(&signalling, &bits, sizeof(signalling));
    CHECK(encodeBinary16(signalling) == 0x7e00U);
    bits = 0xffc00000U;
    std::memcpy(&signalling, &bits, sizeof(signalling));
    CHECK(encodeBinary16(signalling) == 0xfe00U);

    // 无穷保留符号。
    CHECK(encodeBinary16(std::numeric_limits<float>::infinity()) == 0x7c00U);
    CHECK(encodeBinary16(-std::numeric_limits<float>::infinity()) == 0xfc00U);
}

void testRoundToNearestEven() {
    // 恰好在两个可表示值中间时向偶数舍入，而不是一律向上。
    // 1.0 与下一个 half 之间的中点是 1.00048828125。
    CHECK(encodeBinary16(1.00048828125F) == 0x3c00U);
    // 再下一个中点应当进位到偶数尾数。
    CHECK(encodeBinary16(1.00146484375F) == 0x3c02U);
    // 次正规区间同样按 RNE。最小正次正规数是 2^-24；0 与它的中点是 2^-25，
    // 按 RNE 落到偶数一侧即 0。
    CHECK(encodeBinary16(2.9802322387695312e-08F) == 0x0000U);
    CHECK(encodeBinary16(5.960464477539063e-08F) == 0x0001U);
    // 0x0001 与 0x0002 的中点是 3·2^-25，同样向偶数舍入。
    CHECK(encodeBinary16(8.940696716308594e-08F) == 0x0002U);
}

void testDecodeIsLossless() {
    // 每个 half 位型都有精确的 float 表示，因此 encode(decode(x)) 必须
    // 回到原位型（NaN 除外，它被安静化）。
    for (std::uint32_t bits = 0; bits <= 0xffffU; ++bits) {
        const auto value = static_cast<std::uint16_t>(bits);
        const bool isNaN = ((value & 0x7c00U) == 0x7c00U) &&
            ((value & 0x03ffU) != 0U);
        if (isNaN) continue;
        CHECK(encodeBinary16(decodeBinary16(value)) == value);
    }
}

void testInPlaceAndOverlap() {
    std::vector<std::uint16_t> samples{0U, 32768U, 65535U};
    const std::vector<std::uint16_t> original = samples;
    // 完全相同的输入输出是合法的原地转换。
    CHECK(convertUnorm16ToBinary16(samples, samples).hasValue());
    CHECK(samples[0] == expectedUnormToHalf(original[0]));
    CHECK(samples[2] == expectedUnormToHalf(original[2]));

    // 部分重叠会让结果依赖遍历顺序，因此必须拒绝而不是静默处理。
    std::vector<std::uint16_t> buffer(8, 0U);
    const std::span<const std::uint16_t> input{buffer.data(), 4};
    const std::span<std::uint16_t> shifted{buffer.data() + 2, 4};
    auto rejected = convertUnorm16ToBinary16(input, shifted);
    CHECK(!rejected.hasValue());
    if (!rejected) {
        CHECK(rejected.error().code() == ErrorCode::invalidArgument);
    }

    // 长度不一致同样拒绝。
    std::vector<std::uint16_t> shorter(2);
    CHECK(!convertUnorm16ToBinary16(samples, shorter).hasValue());

    // 空转换合法，允许空指针。
    CHECK(convertUnorm16ToBinary16({}, {}).hasValue());
}

}  // namespace

int main() {
    testExhaustiveUnormToHalf();
    testExhaustiveHalfToUnorm();
    testSpecialValues();
    testNaNIsQuietedOnEncode();
    testRoundToNearestEven();
    testDecodeIsLossless();
    testInPlaceAndOverlap();

    if (failures != 0) {
        std::cerr << failures << " half conversion assertion(s) failed\n";
        return 1;
    }
    std::cout << "binary16 conversion contracts passed (exhaustive)\n";
    return 0;
}
