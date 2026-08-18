#include "panostitchkit/image16.hpp"
#include "panostitchkit/unorm16_half.hpp"

#include <algorithm>
#include <chrono>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

std::uint16_t forwardOracle(std::uint16_t sample) noexcept {
    constexpr float kScale = 1.0F / 65535.0F;
    return panostitchkit::encodeIeee754Binary16(
        static_cast<float>(sample) * kScale);
}

std::uint16_t reverseOracle(std::uint16_t half_bits) noexcept {
    const float value = panostitchkit::decodeIeee754Binary16(half_bits);
    if (std::isnan(value) || value <= 0.0F) return 0U;
    if (value >= 1.0F) return std::numeric_limits<std::uint16_t>::max();
    return static_cast<std::uint16_t>(
        std::floor(value * 65535.0F + 0.5F));
}

template <typename Oracle, typename Convert>
void testExhaustive(const char* direction,
                    Oracle oracle,
                    Convert convert) {
    constexpr std::size_t kValueCount = 65536U;
    std::vector<std::uint16_t> input(kValueCount);
    std::vector<std::uint16_t> output(kValueCount, 0xa55aU);
    for (std::size_t value = 0U; value < kValueCount; ++value) {
        input[value] = static_cast<std::uint16_t>(value);
    }

    const panostitchkit::Status status =
        convert(input.data(), output.data(), output.size());
    require(status.ok(), std::string(direction) + " 穷举转换失败");
    for (std::size_t value = 0U; value < kValueCount; ++value) {
        const std::uint16_t expected = oracle(input[value]);
        if (output[value] != expected) {
            throw std::runtime_error(
                std::string(direction) + " 在位型 " +
                std::to_string(value) + " 不一致: actual=" +
                std::to_string(output[value]) + " expected=" +
                std::to_string(expected));
        }
    }

    std::vector<std::uint16_t> in_place = input;
    const panostitchkit::Status in_place_status =
        convert(in_place.data(), in_place.data(), in_place.size());
    require(in_place_status.ok(),
            std::string(direction) + " 原地穷举转换失败");
    require(in_place == output,
            std::string(direction) + " 原地与非原地结果不同");
}

template <typename Oracle, typename Convert>
void testUnalignedTails(const char* direction,
                        Oracle oracle,
                        Convert convert) {
    constexpr std::uint16_t kGuard = 0x6b6bU;
    constexpr std::size_t kInputOffset = 1U;
    constexpr std::size_t kOutputOffset = 3U;
    const std::vector<std::size_t> lengths{
        0U, 1U, 2U, 3U, 7U, 8U, 9U, 15U, 16U, 17U, 23U, 31U, 33U};

    for (const std::size_t length : lengths) {
        std::vector<std::uint16_t> input(
            kInputOffset + length + 5U, kGuard);
        std::vector<std::uint16_t> output(
            kOutputOffset + length + 7U, kGuard);
        for (std::size_t index = 0U; index < length; ++index) {
            input[kInputOffset + index] = static_cast<std::uint16_t>(
                (index * 8191U + length * 257U + 13U) & 0xffffU);
        }

        const panostitchkit::Status status = convert(
            input.data() + kInputOffset,
            output.data() + kOutputOffset,
            length);
        require(status.ok(),
                std::string(direction) + " 非对齐尾部转换失败");
        for (std::size_t index = 0U; index < length; ++index) {
            require(output[kOutputOffset + index] ==
                        oracle(input[kInputOffset + index]),
                    std::string(direction) + " 非对齐尾部结果错误");
        }
        require(std::all_of(
                    output.begin(),
                    output.begin() + static_cast<std::ptrdiff_t>(kOutputOffset),
                    [](std::uint16_t value) { return value == kGuard; }),
                std::string(direction) + " 写坏前置 guard");
        require(std::all_of(
                    output.begin() + static_cast<std::ptrdiff_t>(
                        kOutputOffset + length),
                    output.end(),
                    [](std::uint16_t value) { return value == kGuard; }),
                std::string(direction) + " 写坏后置 guard");

        std::vector<std::uint16_t> in_place(
            kInputOffset + length + 5U, kGuard);
        std::copy_n(
            input.data() + kInputOffset,
            length,
            in_place.data() + kInputOffset);
        const panostitchkit::Status in_place_status = convert(
            in_place.data() + kInputOffset,
            in_place.data() + kInputOffset,
            length);
        require(in_place_status.ok(),
                std::string(direction) + " 非对齐原地转换失败");
        for (std::size_t index = 0U; index < length; ++index) {
            require(in_place[kInputOffset + index] ==
                        output[kOutputOffset + index],
                    std::string(direction) + " 非对齐原地结果错误");
        }
        require(in_place.front() == kGuard && in_place.back() == kGuard,
                std::string(direction) + " 原地转换写坏 guard");
    }
}

void testValidation() {
    require(panostitchkit::convertUnorm16ToIeee754Binary16(
                nullptr, nullptr, 0U).ok(),
            "零长度 forward 应允许空指针");
    require(panostitchkit::convertIeee754Binary16ToUnorm16(
                nullptr, nullptr, 0U).ok(),
            "零长度 reverse 应允许空指针");

    std::vector<std::uint16_t> values(16U, 0U);
    require(!panostitchkit::convertUnorm16ToIeee754Binary16(
                 nullptr, values.data(), 1U).ok(),
            "非零长度 forward 必须拒绝空输入");
    require(!panostitchkit::convertIeee754Binary16ToUnorm16(
                 values.data(), nullptr, 1U).ok(),
            "非零长度 reverse 必须拒绝空输出");
    require(!panostitchkit::convertUnorm16ToIeee754Binary16(
                 values.data(), values.data() + 1U, 8U).ok(),
            "forward 必须拒绝部分重叠");
    require(!panostitchkit::convertIeee754Binary16ToUnorm16(
                 values.data() + 1U, values.data(), 8U).ok(),
            "reverse 必须拒绝反向部分重叠");
    require(!panostitchkit::convertUnorm16ToIeee754Binary16(
                 values.data(),
                 values.data(),
                 std::numeric_limits<std::size_t>::max()).ok(),
            "forward 必须在字节数溢出前失败");
}

void testFloatingPointRoundingModes() {
#if defined(__APPLE__) && defined(__aarch64__) && \
    defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const int original_rounding = std::fegetround();
    const std::vector<int> modes{
        FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
    // 65539 同时覆盖全部 16-bit 位型和 3 个标量尾部。
    std::vector<std::uint16_t> input(65539U);
    std::vector<std::uint16_t> forward_expected(input.size());
    std::vector<std::uint16_t> reverse_expected(input.size());
    std::vector<std::uint16_t> output(input.size());
    require(std::fesetround(FE_TONEAREST) == 0,
            "无法为 oracle 设置 RNE");
    for (std::size_t index = 0U; index < input.size(); ++index) {
        input[index] = static_cast<std::uint16_t>(index);
        forward_expected[index] = forwardOracle(input[index]);
        reverse_expected[index] = reverseOracle(input[index]);
    }
    for (const int mode : modes) {
        require(std::fesetround(mode) == 0,
                "无法设置浮点舍入模式");
        const panostitchkit::Status forward_status =
            panostitchkit::convertUnorm16ToIeee754Binary16(
                input.data(), output.data(), input.size());
        require(forward_status.ok(),
                "非默认浮点舍入模式下 forward 失败");
        require(output == forward_expected,
                "forward 结果依赖调用线程的浮点舍入模式");
        require(std::fegetround() == mode,
                "forward 没有恢复调用线程的浮点舍入模式");

        const panostitchkit::Status reverse_status =
            panostitchkit::convertIeee754Binary16ToUnorm16(
                input.data(), output.data(), input.size());
        require(reverse_status.ok(),
                "非默认浮点舍入模式下 reverse 失败");
        require(output == reverse_expected,
                "reverse 结果依赖调用线程的浮点舍入模式");
        require(std::fegetround() == mode,
                "reverse 没有恢复调用线程的浮点舍入模式");
    }
    require(std::fesetround(original_rounding) == 0,
            "无法恢复浮点舍入模式");
#endif
}

void testAppleFpcrControlBits() {
#if defined(__APPLE__) && defined(__aarch64__) && \
    defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const auto readFpcr = []() noexcept {
        std::uint64_t value = 0U;
        __asm__ volatile("mrs %0, fpcr" : "=r"(value) : : "memory");
        return value;
    };
    const auto writeFpcr = [](std::uint64_t value) noexcept {
        __asm__ volatile("msr fpcr, %0" : : "r"(value) : "memory");
    };
    constexpr std::uint64_t kFiz = UINT64_C(1) << 0U;
    constexpr std::uint64_t kAh = UINT64_C(1) << 1U;
    constexpr std::uint64_t kFz16 = UINT64_C(1) << 19U;
    constexpr std::uint64_t kRoundingUp = UINT64_C(1) << 22U;
    constexpr std::uint64_t kFz = UINT64_C(1) << 24U;
    constexpr std::uint64_t kDn = UINT64_C(1) << 25U;
    constexpr std::uint64_t kAhp = UINT64_C(1) << 26U;
    constexpr std::uint64_t kControlled =
        kFiz | kAh | kFz16 | (UINT64_C(3) << 22U) |
        kFz | kDn | kAhp;
    const std::vector<std::uint64_t> requested_states{
        kFiz,
        kAh,
        kFz16,
        kFz,
        kDn,
        kAhp,
        kFiz | kAh | kFz16 | kRoundingUp | kFz | kDn | kAhp,
    };

    const std::uint64_t original = readFpcr();
    // 65537 同时覆盖全部位型和非 8-lane 尾部。
    std::vector<std::uint16_t> input(65537U);
    std::vector<std::uint16_t> forward_expected(input.size());
    std::vector<std::uint16_t> reverse_expected(input.size());
    std::vector<std::uint16_t> output(input.size());
    writeFpcr(original & ~kControlled);
    for (std::size_t index = 0U; index < input.size(); ++index) {
        input[index] = static_cast<std::uint16_t>(index);
        forward_expected[index] = forwardOracle(input[index]);
        reverse_expected[index] = reverseOracle(input[index]);
    }

    for (const std::uint64_t requested : requested_states) {
        writeFpcr(original | requested);
        const std::uint64_t installed = readFpcr();
        const panostitchkit::Status forward_status =
            panostitchkit::convertUnorm16ToIeee754Binary16(
                input.data(), output.data(), input.size());
        require(forward_status.ok(), "非默认 FPCR 下 forward 失败");
        require(output == forward_expected,
                "forward 结果依赖 FPCR control bits");
        require(readFpcr() == installed,
                "forward 没有原样恢复 FPCR control bits");

        const panostitchkit::Status reverse_status =
            panostitchkit::convertIeee754Binary16ToUnorm16(
                input.data(), output.data(), input.size());
        require(reverse_status.ok(), "非默认 FPCR 下 reverse 失败");
        require(output == reverse_expected,
                "reverse 结果依赖 FPCR control bits");
        require(readFpcr() == installed,
                "reverse 没有原样恢复 FPCR control bits");
    }
    writeFpcr(original);
#endif
}

std::uint64_t checksum(const std::vector<std::uint16_t>& values) noexcept {
    std::uint64_t hash = UINT64_C(1469598103934665603);
    for (std::size_t index = 0U; index < values.size(); index += 4093U) {
        hash ^= values[index];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

template <typename Convert>
void benchmarkDirection(const char* name,
                        std::vector<std::uint16_t>* input,
                        std::vector<std::uint16_t>* output,
                        std::size_t iterations,
                        Convert convert) {
    constexpr std::size_t kWarmup = 2U;
    for (std::size_t iteration = 0U; iteration < kWarmup; ++iteration) {
        const panostitchkit::Status status = convert(
            input->data(), output->data(), input->size());
        require(status.ok(), std::string(name) + " benchmark 预热失败");
    }

    const Clock::time_point begin = Clock::now();
    for (std::size_t iteration = 0U; iteration < iterations; ++iteration) {
        const panostitchkit::Status status = convert(
            input->data(), output->data(), input->size());
        require(status.ok(), std::string(name) + " benchmark 转换失败");
    }
    const Clock::time_point end = Clock::now();
    const double total_seconds =
        std::chrono::duration<double>(end - begin).count();
    const double iteration_seconds =
        total_seconds / static_cast<double>(iterations);
    const double samples_per_second =
        static_cast<double>(input->size()) / iteration_seconds;
    // 每个样本读取 2 字节并写出 2 字节。
    const double logical_gb_per_second = samples_per_second * 4.0 / 1.0e9;
    std::cout << std::left << std::setw(30) << name
              << std::right << std::fixed << std::setprecision(3)
              << " mean_ms=" << iteration_seconds * 1000.0
              << " MSamples/s=" << samples_per_second / 1.0e6
              << " logical_GB/s=" << logical_gb_per_second
              << " checksum=0x" << std::hex << checksum(*output)
              << std::dec << '\n';
}

template <typename Convert>
void benchmarkDirectionInPlace(const char* name,
                               const std::vector<std::uint16_t>& source,
                               std::vector<std::uint16_t>* working,
                               std::size_t iterations,
                               Convert convert) {
    constexpr std::size_t kWarmup = 2U;
    for (std::size_t iteration = 0U; iteration < kWarmup; ++iteration) {
        *working = source;
        const panostitchkit::Status status = convert(
            working->data(), working->data(), working->size());
        require(status.ok(), std::string(name) + " benchmark 预热失败");
    }

    double total_seconds = 0.0;
    for (std::size_t iteration = 0U; iteration < iterations; ++iteration) {
        // fixture 恢复不属于流式边界转换，刻意放在计时区间之外。
        *working = source;
        const Clock::time_point begin = Clock::now();
        const panostitchkit::Status status = convert(
            working->data(), working->data(), working->size());
        const Clock::time_point end = Clock::now();
        require(status.ok(), std::string(name) + " benchmark 转换失败");
        total_seconds += std::chrono::duration<double>(end - begin).count();
    }
    const double iteration_seconds =
        total_seconds / static_cast<double>(iterations);
    const double samples_per_second =
        static_cast<double>(working->size()) / iteration_seconds;
    const double logical_gb_per_second = samples_per_second * 4.0 / 1.0e9;
    std::cout << std::left << std::setw(30) << name
              << std::right << std::fixed << std::setprecision(3)
              << " mean_ms=" << iteration_seconds * 1000.0
              << " MSamples/s=" << samples_per_second / 1.0e6
              << " logical_GB/s=" << logical_gb_per_second
              << " checksum=0x" << std::hex << checksum(*working)
              << std::dec << '\n';
}

void runBenchmark(std::size_t sample_count, std::size_t iterations) {
    std::vector<std::uint16_t> input(sample_count);
    std::vector<std::uint16_t> output(sample_count);
    for (std::size_t index = 0U; index < input.size(); ++index) {
        input[index] = static_cast<std::uint16_t>(
            (index * 40503U + 97U) & 0xffffU);
    }
    benchmarkDirection(
        "unorm16_to_binary16/out",
        &input,
        &output,
        iterations,
        panostitchkit::convertUnorm16ToIeee754Binary16);
    benchmarkDirectionInPlace(
        "unorm16_to_binary16/inplace",
        input,
        &output,
        iterations,
        panostitchkit::convertUnorm16ToIeee754Binary16);
    benchmarkDirection(
        "binary16_to_unorm16/out",
        &input,
        &output,
        iterations,
        panostitchkit::convertIeee754Binary16ToUnorm16);
    benchmarkDirectionInPlace(
        "binary16_to_unorm16/inplace",
        input,
        &output,
        iterations,
        panostitchkit::convertIeee754Binary16ToUnorm16);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::size_t benchmark_samples = 0U;
        std::size_t benchmark_iterations = 0U;
        if (argc == 2 && std::string(argv[1]) == "--benchmark") {
            benchmark_samples = 16U * 1024U * 1024U;
            benchmark_iterations = 20U;
        } else if (argc == 2 &&
                   std::string(argv[1]) == "--benchmark-8k") {
            // 7680x3840 RGBA，样本数也恰好等于 3840x3840 双路 RGBA。
            benchmark_samples = 7680U * 3840U * 4U;
            benchmark_iterations = 5U;
        } else if (argc != 1) {
            std::cerr << "用法: " << argv[0]
                      << " [--benchmark|--benchmark-8k]\n";
            return 2;
        }

        testValidation();
        testFloatingPointRoundingModes();
        testAppleFpcrControlBits();
        testExhaustive(
            "UNORM16→binary16",
            forwardOracle,
            panostitchkit::convertUnorm16ToIeee754Binary16);
        testExhaustive(
            "binary16→UNORM16",
            reverseOracle,
            panostitchkit::convertIeee754Binary16ToUnorm16);
        testUnalignedTails(
            "UNORM16→binary16",
            forwardOracle,
            panostitchkit::convertUnorm16ToIeee754Binary16);
        testUnalignedTails(
            "binary16→UNORM16",
            reverseOracle,
            panostitchkit::convertIeee754Binary16ToUnorm16);

        const auto backend = panostitchkit::unorm16HalfConversionBackend();
#if defined(__APPLE__) && defined(__aarch64__) && \
    defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        require(backend == panostitchkit::Unorm16HalfConversionBackend::
                               apple_arm64_neon_fp16,
                "Apple arm64 没有启用预期的 FP16 NEON backend");
#endif
        const char* backend_name = "scalar";
        if (backend == panostitchkit::Unorm16HalfConversionBackend::
                           apple_arm64_neon_fp16) {
            backend_name = "apple_arm64_neon_fp16";
        } else if (backend == panostitchkit::Unorm16HalfConversionBackend::
                                  x86_f16c_avx2) {
            backend_name = "x86_f16c_avx2";
        }
        std::cout << "UNORM16/binary16 tests passed; backend="
                  << backend_name << '\n';
        if (benchmark_samples != 0U) {
            std::cout << "benchmark_samples=" << benchmark_samples
                      << " iterations=" << benchmark_iterations << '\n';
            runBenchmark(benchmark_samples, benchmark_iterations);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "UNORM16/binary16 test failed: " << error.what()
                  << '\n';
        return 1;
    }
}
