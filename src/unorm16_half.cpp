#include "panostitchkit/unorm16_half.hpp"

#include "panostitchkit/image16.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_NEON) && \
    defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define PANOSTITCHKIT_UNORM16_HALF_NEON_FP16 1
#include <arm_neon.h>
#else
#define PANOSTITCHKIT_UNORM16_HALF_NEON_FP16 0
#endif

namespace panostitchkit {
namespace {

constexpr float kUnorm16Scale = 1.0F / 65535.0F;
constexpr float kUnorm16Maximum = 65535.0F;

Status validateBuffers(const std::uint16_t* input,
                       std::uint16_t* output,
                       std::size_t sample_count) {
    if (sample_count == 0U) return Status::success();
    if (input == nullptr || output == nullptr) {
        return Status::error(
            ErrorCode::invalid_argument,
            "UNORM16/binary16 转换缓冲为空但样本数非零");
    }
    if (sample_count >
        std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t)) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "UNORM16/binary16 转换字节数溢出");
    }
    if (input == output) return Status::success();

    const std::size_t byte_count = sample_count * sizeof(std::uint16_t);
    const std::uintptr_t input_begin =
        reinterpret_cast<std::uintptr_t>(input);
    const std::uintptr_t output_begin =
        reinterpret_cast<std::uintptr_t>(output);
    if (input_begin >
            std::numeric_limits<std::uintptr_t>::max() - byte_count ||
        output_begin >
            std::numeric_limits<std::uintptr_t>::max() - byte_count) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "UNORM16/binary16 转换缓冲地址范围溢出");
    }
    const std::uintptr_t input_end = input_begin + byte_count;
    const std::uintptr_t output_end = output_begin + byte_count;
    if (input_begin < output_end && output_begin < input_end) {
        return Status::error(
            ErrorCode::invalid_argument,
            "UNORM16/binary16 转换只允许原地或完全不重叠的缓冲");
    }
    return Status::success();
}

std::uint16_t unorm16ToHalfScalar(std::uint16_t sample) noexcept {
    return encodeIeee754Binary16(
        static_cast<float>(sample) * kUnorm16Scale);
}

std::uint16_t halfToUnorm16Scalar(std::uint16_t half_bits) noexcept {
    const float value = decodeIeee754Binary16(half_bits);
    if (std::isnan(value) || value <= 0.0F) return 0U;
    if (value >= 1.0F) return std::numeric_limits<std::uint16_t>::max();
    return static_cast<std::uint16_t>(
        std::floor(value * kUnorm16Maximum + 0.5F));
}

void convertUnorm16Scalar(const std::uint16_t* input,
                          std::uint16_t* output,
                          std::size_t begin,
                          std::size_t end) noexcept {
    for (std::size_t index = begin; index < end; ++index) {
        output[index] = unorm16ToHalfScalar(input[index]);
    }
}

void convertHalfScalar(const std::uint16_t* input,
                       std::uint16_t* output,
                       std::size_t begin,
                       std::size_t end) noexcept {
    for (std::size_t index = begin; index < end; ++index) {
        output[index] = halfToUnorm16Scalar(input[index]);
    }
}

void convertUnorm16ScalarInPlace(std::uint16_t* samples,
                                 std::size_t begin,
                                 std::size_t end) noexcept {
    for (std::size_t index = begin; index < end; ++index) {
        samples[index] = unorm16ToHalfScalar(samples[index]);
    }
}

void convertHalfScalarInPlace(std::uint16_t* samples,
                              std::size_t begin,
                              std::size_t end) noexcept {
    for (std::size_t index = begin; index < end; ++index) {
        samples[index] = halfToUnorm16Scalar(samples[index]);
    }
}

#if PANOSTITCHKIT_UNORM16_HALF_NEON_FP16

constexpr std::size_t kNeonLaneCount = 8U;
constexpr std::uint64_t kFpcrFlushInputMask = UINT64_C(1) << 0U;
constexpr std::uint64_t kFpcrAlternativeHandlingMask = UINT64_C(1) << 1U;
constexpr std::uint64_t kFpcrRoundingModeMask = UINT64_C(3) << 22U;
constexpr std::uint64_t kFpcrFlush16Mask = UINT64_C(1) << 19U;
constexpr std::uint64_t kFpcrFlushMask = UINT64_C(1) << 24U;
constexpr std::uint64_t kFpcrDefaultNanMask = UINT64_C(1) << 25U;
constexpr std::uint64_t kFpcrAlternativeHalfMask = UINT64_C(1) << 26U;
constexpr std::uint64_t kFpcrControlledMask =
    kFpcrFlushInputMask | kFpcrAlternativeHandlingMask |
    kFpcrRoundingModeMask | kFpcrFlush16Mask | kFpcrFlushMask |
    kFpcrDefaultNanMask | kFpcrAlternativeHalfMask;

// FCVTN 与浮点乘加会读取调用线程的 FPCR。公共契约固定为 IEEE RNE，故每次
// 批处理只检查一次 FPCR；默认 RNE 时没有寄存器写入，非默认模式则在返回前
// 原样恢复。memory clobber 防止编译器把浮点指令跨越作用域重排。
class ScopedNearestFpcr {
public:
    ScopedNearestFpcr() noexcept {
        __asm__ volatile("mrs %0, fpcr" : "=r"(saved_) : : "memory");
        if ((saved_ & kFpcrControlledMask) != 0U) {
            const std::uint64_t nearest =
                saved_ & ~kFpcrControlledMask;
            __asm__ volatile("msr fpcr, %0" : : "r"(nearest) : "memory");
            changed_ = true;
        }
    }

    ScopedNearestFpcr(const ScopedNearestFpcr&) = delete;
    ScopedNearestFpcr& operator=(const ScopedNearestFpcr&) = delete;

    ~ScopedNearestFpcr() {
        if (changed_) {
            __asm__ volatile("msr fpcr, %0" : : "r"(saved_) : "memory");
        }
    }

private:
    std::uint64_t saved_ = 0U;
    bool changed_ = false;
};

std::size_t convertUnorm16Neon(const std::uint16_t* input,
                               std::uint16_t* output,
                               std::size_t sample_count) noexcept {
    const float32x4_t scale = vdupq_n_f32(kUnorm16Scale);
    std::size_t index = 0U;
    for (; index + kNeonLaneCount <= sample_count;
         index += kNeonLaneCount) {
        const uint16x8_t source = vld1q_u16(input + index);
        const uint32x4_t source_low = vmovl_u16(vget_low_u16(source));
        const uint32x4_t source_high = vmovl_high_u16(source);
        const float32x4_t normalized_low = vmulq_f32(
            vcvtq_f32_u32(source_low), scale);
        const float32x4_t normalized_high = vmulq_f32(
            vcvtq_f32_u32(source_high), scale);
        const float16x8_t converted = vcombine_f16(
            vcvt_f16_f32(normalized_low),
            vcvt_f16_f32(normalized_high));
        vst1q_u16(output + index, vreinterpretq_u16_f16(converted));
    }
    return index;
}

uint16x4_t convertHalfVector(float32x4_t values) noexcept {
    const float32x4_t scaled = vaddq_f32(
        vmulq_n_f32(values, kUnorm16Maximum),
        vdupq_n_f32(0.5F));
    uint32x4_t converted = vcvtq_u32_f32(scaled);
    // ordered `> 0` 同时排除负值、正负零和全部 NaN payload；大于 1 的
    // 有限值与正无穷由 saturating narrow 统一收敛到 65535。
    converted = vandq_u32(
        converted,
        vcgtq_f32(values, vdupq_n_f32(0.0F)));
    return vqmovn_u32(converted);
}

std::size_t convertHalfNeon(const std::uint16_t* input,
                            std::uint16_t* output,
                            std::size_t sample_count) noexcept {
    std::size_t index = 0U;
    for (; index + kNeonLaneCount <= sample_count;
         index += kNeonLaneCount) {
        const float16x8_t source =
            vreinterpretq_f16_u16(vld1q_u16(input + index));
        const uint16x8_t converted = vcombine_u16(
            convertHalfVector(vcvt_f32_f16(vget_low_f16(source))),
            convertHalfVector(vcvt_high_f32_f16(source)));
        vst1q_u16(output + index, converted);
    }
    return index;
}

#endif

}  // namespace

Unorm16HalfConversionBackend unorm16HalfConversionBackend() noexcept {
#if PANOSTITCHKIT_UNORM16_HALF_NEON_FP16
    return Unorm16HalfConversionBackend::apple_arm64_neon_fp16;
#else
    return Unorm16HalfConversionBackend::scalar;
#endif
}

Status convertUnorm16ToIeee754Binary16(
    const std::uint16_t* input,
    std::uint16_t* output,
    std::size_t sample_count) {
    const Status status = validateBuffers(input, output, sample_count);
    if (!status || sample_count == 0U) return status;
    std::size_t converted = 0U;
#if PANOSTITCHKIT_UNORM16_HALF_NEON_FP16
    const ScopedNearestFpcr fpcr;
    converted = convertUnorm16Neon(input, output, sample_count);
#endif
    if (input == output) {
        convertUnorm16ScalarInPlace(output, converted, sample_count);
    } else {
        convertUnorm16Scalar(input, output, converted, sample_count);
    }
    return Status::success();
}

Status convertIeee754Binary16ToUnorm16(
    const std::uint16_t* input,
    std::uint16_t* output,
    std::size_t sample_count) {
    const Status status = validateBuffers(input, output, sample_count);
    if (!status || sample_count == 0U) return status;
    std::size_t converted = 0U;
#if PANOSTITCHKIT_UNORM16_HALF_NEON_FP16
    const ScopedNearestFpcr fpcr;
    converted = convertHalfNeon(input, output, sample_count);
#endif
    if (input == output) {
        convertHalfScalarInPlace(output, converted, sample_count);
    } else {
        convertHalfScalar(input, output, converted, sample_count);
    }
    return Status::success();
}

}  // namespace panostitchkit
