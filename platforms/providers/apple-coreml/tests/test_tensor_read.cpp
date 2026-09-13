#include "tensor_read.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include "pano/core/half.hpp"

using pano::platforms::apple::detail::readTensor;
int failures = 0;
void check(bool ok, const char* message) {
    if (!ok) { ++failures; std::printf("FAIL: %s\n", message); }
}

// Independent flat-index oracle, including non-unit inner stride and padding.
std::vector<std::size_t> offsets(const std::vector<std::size_t>& shape,
                                 const std::vector<std::size_t>& strides) {
    const auto count = std::accumulate(shape.begin(), shape.end(), std::size_t{1},
                                       std::multiplies<>{});
    std::vector<std::size_t> result(count);
    for (std::size_t flat = 0; flat < count; ++flat) {
        auto remainder = flat;
        for (std::size_t axis = shape.size(); axis-- > 0;) {
            result[flat] += (remainder % shape[axis]) * strides[axis];
            remainder /= shape[axis];
        }
    }
    return result;
}

void layout(const std::vector<std::size_t>& shape,
            const std::vector<std::size_t>& strides, std::mt19937& random) {
    const auto index = offsets(shape, strides);
    const auto extent = *std::max_element(index.begin(), index.end()) + 1;
    // NaNs in padding must not be inspected as logical tensor elements.
    std::vector<float> source(extent, std::numeric_limits<float>::quiet_NaN());
    std::vector<std::uint16_t> half(extent, 0x7e00);
    for (auto offset : index) {
        std::uint32_t bits = random();
        if ((bits & 0x7f800000U) == 0x7f800000U) bits ^= 0x00800000U;
        source[offset] = std::bit_cast<float>(bits);
        half[offset] = static_cast<std::uint16_t>(random());
        if ((half[offset] & 0x7c00) == 0x7c00) half[offset] ^= 0x0400;
    }
    std::vector<float> guarded(index.size() + 2, 17.0F);
    auto output = std::span<float>{guarded}.subspan(1, index.size());
    for (bool isHalf : {false, true}) {
        check(readTensor(isHalf ? static_cast<void*>(half.data()) : source.data(),
                         isHalf, shape, strides, output), "finite strided tensor");
        for (std::size_t i = 0; i < index.size(); ++i) {
            const float expected = isHalf ? pano::decodeBinary16(half[index[i]]) : source[index[i]];
            check(std::bit_cast<std::uint32_t>(output[i]) == std::bit_cast<std::uint32_t>(expected),
                  "logical order and bit patterns match oracle");
        }
        check(guarded.front() == 17.0F && guarded.back() == 17.0F, "output bounds");
    }
    for (auto flat : {std::size_t{0}, index.size() / 2, index.size() - 1}) {
        const auto offset = index[flat];
        const float saved = source[offset];
        for (auto bad : {0x7f800000U, 0xff800000U, 0x7fc00001U, 0x7f800001U}) {
            source[offset] = std::bit_cast<float>(bad);
            check(!readTensor(source.data(), false, shape, strides, output), "reject float32 NaN/Inf");
        }
        source[offset] = saved;
        const auto savedHalf = half[offset];
        for (auto bad : {0x7c00, 0xfc00, 0x7e01, 0x7c01}) {
            half[offset] = static_cast<std::uint16_t>(bad);
            check(!readTensor(half.data(), true, shape, strides, output), "reject float16 NaN/Inf");
        }
        half[offset] = savedHalf;
    }
}

int main() {
    for (std::size_t size = 0; size < 65; ++size) {
        std::vector<float> values(size + 1, -0.0F);
        auto span = std::span<float>(values).subspan(1);
        check(pano::platforms::apple::detail::allFinite(span), "finite unaligned/tail span");
        for (std::size_t i = 0; i < size; ++i) {
            for (auto bits : {0x7f800000U, 0xff800000U, 0x7fc00001U, 0x7f800001U}) {
                span[i] = std::bit_cast<float>(bits);
                check(!pano::platforms::apple::detail::allFinite(span), "nonfinite at every lane/tail");
            }
            span[i] = std::numeric_limits<float>::denorm_min();
        }
    }

    std::mt19937 random(1211);
    layout({1, 3, 4, 5}, {1000, 20, 5, 1}, random); // singleton with arbitrary stride
    layout({2, 3, 4, 5}, {96, 32, 8, 1}, random); // padded rows
    layout({2, 3, 4}, {1, 8, 2}, random); // transposed
    layout({2, 1, 5}, {8, 999, 1}, random); // singleton within suffix
    layout({1}, {37}, random);
    for (int trial = 0; trial < 160; ++trial) {
        const std::size_t rank = 1 + random() % 5;
        std::vector<std::size_t> shape(rank), strides(rank);
        std::size_t step = 1 + random() % 3;
        for (std::size_t axis = rank; axis-- > 0;) {
            shape[axis] = 1 + random() % 5;
            strides[axis] = step;
            step = step * shape[axis] + random() % 3;
        }
        layout(shape, strides, random);
    }
    std::vector<std::uint16_t> finite;
    for (std::uint32_t bits = 0; bits < 65536; ++bits) {
        if ((bits & 0x7c00) != 0x7c00) finite.push_back(static_cast<std::uint16_t>(bits));
    }
    std::vector<float> widened(finite.size());
    const std::vector<std::size_t> shape{finite.size()}, strides{1};
    check(readTensor(finite.data(), true, shape, strides, widened), "all finite binary16 values");
    for (std::size_t i = 0; i < finite.size(); ++i) {
        check(std::bit_cast<std::uint32_t>(widened[i]) ==
              std::bit_cast<std::uint32_t>(pano::decodeBinary16(finite[i])),
              "exact half widening including signed zero and subnormals");
    }
    std::printf("tensor read failures=%d\n", failures);
    return failures ? 1 : 0;
}
