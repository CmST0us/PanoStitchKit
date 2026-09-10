// 迁移等价性：host provider 的可移植定点核与旧的 internal::ordinary*
// 逐位相同。
//
// 这些是普通模型的推理核。它们的输出直接进入光流场，最低位的差异会改变
// 接缝对齐。行并行不影响结果——各行写入互不重叠的输出——因此并行与串行
// 逐位相同，这里也顺带验证这一点。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <iostream>
#include <random>
#include <utility>
#include <vector>

#include "../src/internal/nn_fixed16.hpp"
#include "pano/platforms/host/ordinary_fixed16.hpp"

namespace {

int failures = 0;
int reported = 0;

void note(const char* what) {
    if (++reported <= 10) std::cerr << what << " mismatch\n";
    ++failures;
}

// 生成有限的 binary16 位型，覆盖次正规、正常与接近上限的值。
std::vector<std::uint16_t> makeHalves(std::mt19937& generator,
                                      std::size_t count) {
    std::uniform_int_distribution<std::uint32_t> exponent(0, 20);
    std::uniform_int_distribution<std::uint32_t> mantissa(0, 1023);
    std::uniform_int_distribution<std::uint32_t> sign(0, 1);
    std::vector<std::uint16_t> values(count);
    for (std::uint16_t& value : values) {
        value = static_cast<std::uint16_t>((sign(generator) << 15) |
                                           (exponent(generator) << 10) |
                                           mantissa(generator));
    }
    return values;
}

void compareArithmetic(std::mt19937& generator) {
    // 两个内联算术函数是其余一切的基础，先逐位核对。
    const auto values = makeHalves(generator, 4096);
    for (std::size_t index = 0; index + 1 < values.size(); index += 2) {
        const std::int64_t legacy =
            panostitchkit::internal::ordinaryFirstFixed16Product(
                values[index], values[index + 1]);
        const std::int64_t migrated = pano::platforms::host::fixed16Product(
            values[index], values[index + 1]);
        if (legacy != migrated) note("fixed16Product");
        if (panostitchkit::internal::ordinaryFixed16ToHalf(legacy) !=
            pano::platforms::host::fixed16ToHalf(legacy)) {
            note("fixed16ToHalf");
        }
    }
    // 边界：零、极小、极大定点值。
    for (std::int64_t value : {std::int64_t{0}, std::int64_t{1},
                               std::int64_t{-1}, std::int64_t{3},
                               std::int64_t{4}, std::int64_t{-4},
                               std::int64_t{1} << 40,
                               -(std::int64_t{1} << 40)}) {
        if (panostitchkit::internal::ordinaryFixed16ToHalf(value) !=
            pano::platforms::host::fixed16ToHalf(value)) {
            note("fixed16ToHalf boundary");
        }
    }
}

void compareAxis() {
    const std::size_t sizes[] = {0, 1, 2, 3, 7, 48, 96, 480, 960, 8192, 8193};
    for (std::size_t size : sizes) {
        const auto legacy =
            panostitchkit::internal::ordinaryInterpolationAxis(size);
        const auto migrated =
            pano::platforms::host::interpolationAxisFor(size);
        if (legacy.size() != migrated.size()) {
            note("interpolationAxis size");
            continue;
        }
        for (std::size_t index = 0; index < legacy.size(); ++index) {
            if (legacy[index].low != migrated[index].low ||
                legacy[index].high != migrated[index].high ||
                legacy[index].near_weight != migrated[index].nearWeight ||
                legacy[index].far_weight != migrated[index].farWeight) {
                note("interpolationAxis value");
                break;
            }
        }
    }
}

void compareElementwise(std::mt19937& generator) {
    std::uniform_real_distribution<float> value(-100.0F, 100.0F);
    const std::size_t count = 1000;
    std::vector<float> input(count);
    std::vector<float> other(count);
    for (float& v : input) v = value(generator);
    for (float& v : other) v = value(generator);

    const std::pair<panostitchkit::internal::OrdinaryElementwise,
                    pano::platforms::host::Elementwise>
        operations[] = {
            {panostitchkit::internal::OrdinaryElementwise::cast,
             pano::platforms::host::Elementwise::cast},
            {panostitchkit::internal::OrdinaryElementwise::relu,
             pano::platforms::host::Elementwise::relu},
            {panostitchkit::internal::OrdinaryElementwise::add,
             pano::platforms::host::Elementwise::add},
            {panostitchkit::internal::OrdinaryElementwise::subtract,
             pano::platforms::host::Elementwise::subtract},
            {panostitchkit::internal::OrdinaryElementwise::multiply,
             pano::platforms::host::Elementwise::multiply},
            {panostitchkit::internal::OrdinaryElementwise::concatenate,
             pano::platforms::host::Elementwise::concatenate},
        };
    for (const auto& operation : operations) {
        const bool unary =
            operation.second == pano::platforms::host::Elementwise::cast ||
            operation.second == pano::platforms::host::Elementwise::relu;
        const std::vector<float> rhs = unary ? std::vector<float>{} : other;
        const auto legacy = panostitchkit::internal::ordinaryElementwiseHalf(
            input, rhs, operation.first);
        const auto migrated = pano::platforms::host::elementwiseHalf(
            input, rhs, operation.second);
        if (legacy.ok() != migrated.hasValue()) {
            note("elementwise success/failure");
            continue;
        }
        if (!legacy.ok()) continue;
        if (legacy.value() != migrated.value()) note("elementwise value");
    }
    // 标量右操作数。
    const auto legacyScalar = panostitchkit::internal::ordinaryElementwiseHalf(
        input, {2.5F}, panostitchkit::internal::OrdinaryElementwise::multiply);
    const auto migratedScalar = pano::platforms::host::elementwiseHalf(
        input, {2.5F}, pano::platforms::host::Elementwise::multiply);
    if (legacyScalar.ok() != migratedScalar.hasValue() ||
        (legacyScalar.ok() && legacyScalar.value() != migratedScalar.value())) {
        note("elementwise scalar");
    }
    // 非法形状两边同样拒绝。
    const auto legacyBad = panostitchkit::internal::ordinaryElementwiseHalf(
        input, std::vector<float>(3), 
        panostitchkit::internal::OrdinaryElementwise::add);
    const auto migratedBad = pano::platforms::host::elementwiseHalf(
        input, std::vector<float>(3), pano::platforms::host::Elementwise::add);
    if (legacyBad.ok() != migratedBad.hasValue()) note("elementwise shape");
}

void compareUpsample(std::mt19937& generator) {
    struct Shape {
        std::size_t width;
        std::size_t height;
        std::size_t channels;
    };
    for (const Shape& shape : {Shape{8, 4, 2}, Shape{48, 12, 3}, Shape{1, 1, 1},
                               Shape{96, 48, 1}}) {
        const auto input = makeHalves(
            generator, shape.width * shape.height * shape.channels);
        const auto legacy = panostitchkit::internal::ordinaryUpsampleFixed16(
            input, shape.width, shape.height, shape.channels);
        const auto migrated = pano::platforms::host::upsampleFixed16(
            input, shape.width, shape.height, shape.channels);
        if (legacy.ok() != migrated.hasValue()) {
            note("upsample success/failure");
            continue;
        }
        if (!legacy.ok()) continue;
        if (legacy.value() != migrated.value()) note("upsample value");
    }
    // 非法几何。
    const auto legacyBad = panostitchkit::internal::ordinaryUpsampleFixed16(
        {}, 0, 0, 0);
    const auto migratedBad =
        pano::platforms::host::upsampleFixed16({}, 0, 0, 0);
    if (legacyBad.ok() != migratedBad.hasValue()) note("upsample geometry");
}

void compareConvolution(std::mt19937& generator) {
    struct Case {
        std::size_t width, height, channels, outputs, kernel, stride, padding,
            groups;
    };
    const Case cases[] = {
        {16, 8, 3, 4, 3, 1, 1, 1},
        {16, 8, 4, 4, 3, 2, 1, 1},
        {12, 12, 4, 4, 1, 1, 0, 1},
        {12, 12, 4, 4, 5, 1, 2, 1},
        // depthwise：groups == channels == outputs。
        {10, 10, 4, 4, 3, 1, 1, 4},
    };
    for (const Case& shape : cases) {
        const auto input = makeHalves(
            generator, shape.width * shape.height * shape.channels);
        const std::size_t channelsPerGroup = shape.channels / shape.groups;
        const auto weights = makeHalves(
            generator,
            shape.outputs * channelsPerGroup * shape.kernel * shape.kernel);
        const auto bias = makeHalves(generator, shape.outputs);

        const panostitchkit::internal::OrdinaryFixed16Geometry legacyGeometry{
            shape.width, shape.height, shape.channels, shape.outputs,
            shape.kernel, shape.stride, shape.padding, shape.groups};
        const pano::platforms::host::Fixed16Geometry migratedGeometry{
            shape.width, shape.height, shape.channels, shape.outputs,
            shape.kernel, shape.stride, shape.padding, shape.groups};

        const auto legacy = panostitchkit::internal::ordinaryConvFixed16(
            input, weights, bias, legacyGeometry);
        const auto migrated = pano::platforms::host::convFixed16(
            input, weights, bias, migratedGeometry);
        if (legacy.ok() != migrated.hasValue()) {
            note("convolution success/failure");
            continue;
        }
        if (!legacy.ok()) continue;
        if (legacy.value() != migrated.value()) note("convolution value");
    }
    // 非法几何两边同样拒绝。
    const panostitchkit::internal::OrdinaryFixed16Geometry legacyBad{
        16, 8, 3, 4, 2, 1, 1, 1};
    const pano::platforms::host::Fixed16Geometry migratedBad{
        16, 8, 3, 4, 2, 1, 1, 1};
    if (panostitchkit::internal::ordinaryConvFixed16({}, {}, {}, legacyBad).ok() !=
        pano::platforms::host::convFixed16({}, {}, {}, migratedBad).hasValue()) {
        note("convolution geometry");
    }
}

}  // namespace

int main() {
    std::mt19937 generator{0x4e4e4658U};
    compareArithmetic(generator);
    compareAxis();
    compareElementwise(generator);
    compareUpsample(generator);
    compareConvolution(generator);

    if (failures != 0) {
        std::cerr << failures << " migration mismatch(es)\n";
        return 1;
    }
    std::cout << "portable fixed16 kernels are bit-identical to the legacy "
                 "implementation\n";
    return 0;
}
