#include "panostitchkit/p010_bt709.hpp"

#include "parallel_for_rows.hpp"

#include "panostitchkit/image16.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

// 本文件在运行时用 ScopedNearestRounding 显式切换舍入模式，需要编译器放弃
// “舍入模式恒为默认值”的假设。Clang 实现了这条标准 pragma；GCC 至今没有实现
// 它，只会为每次出现给出 -Wunknown-pragmas 警告。GCC 的等价假设本就是
// FE_TONEAREST，而 ScopedNearestRounding 正是把模式强制为 FE_TONEAREST 后再
// 还原，因此在 GCC 上省略该 pragma 不会改变本文件的语义。
#if defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif

namespace panostitchkit {
namespace {

constexpr std::size_t kChannels = 4U;
constexpr std::size_t kBytesPerRgba16FloatPixel =
    kChannels * sizeof(std::uint16_t);

constexpr P010Bt709LimitedShaderParameters kParameters{
    // [Y, Cb, Cr] -> R/G/B。第四项只用于 float4 对齐。
    {{1.0F, 0.0F, 1.5748F, 0.0F}},
    {{1.0F, -0.1873242729306488F, -0.46812427293064884F, 0.0F}},
    {{1.0F, 1.8556F, 0.0F, 0.0F}},
    // [R, G, B] -> Y/Cb/Cr。
    {{0.2126F, 0.7152F, 0.0722F, 0.0F}},
    {{-0.11457210605733996F, -0.38542789394266F, 0.5F, 0.0F}},
    {{0.5F, -0.45415290830581656F, -0.04584709169418339F, 0.0F}},
    {{64.0F, 1.0F / 876.0F, 512.0F, 1.0F / 896.0F}},
    {{64.0F, 876.0F, 512.0F, 896.0F}},
    {{64.0F, 940.0F, 64.0F, 960.0F}},
    {{6U, 0x3ffU, 0U, 0U}},
};

class ScopedNearestRounding {
public:
    ScopedNearestRounding() noexcept {
        saved_ = std::fegetround();
        if (saved_ == -1) return;
        if (saved_ != FE_TONEAREST) {
            if (std::fesetround(FE_TONEAREST) != 0) return;
            changed_ = true;
        }
        valid_ = true;
    }

    ScopedNearestRounding(const ScopedNearestRounding&) = delete;
    ScopedNearestRounding& operator=(const ScopedNearestRounding&) = delete;

    ~ScopedNearestRounding() {
        if (changed_) (void)std::fesetround(saved_);
    }

    bool valid() const noexcept { return valid_; }

private:
    int saved_ = -1;
    bool changed_ = false;
    bool valid_ = false;
};

static_assert(
    std::is_standard_layout<P010Bt709LimitedShaderParameters>::value,
    "P010 shader 参数必须保持 standard-layout");
static_assert(
    std::is_trivially_copyable<P010Bt709LimitedShaderParameters>::value,
    "P010 shader 参数必须可直接复制到 Metal buffer");
static_assert(sizeof(P010Bt709LimitedShaderParameters) % 16U == 0U,
              "P010 shader 参数大小必须按 16 字节对齐");

Status validateGeometry(std::size_t width,
                        std::size_t height,
                        const char* label) {
    if (width == 0U || height == 0U ||
        (width & 1U) != 0U || (height & 1U) != 0U) {
        return Status::error(
            ErrorCode::invalid_argument,
            std::string(label) + " 宽高必须是非零偶数");
    }
    return Status::success();
}

template <typename Pointer>
Status validatePlane(Pointer data,
                     std::size_t row_stride_bytes,
                     std::size_t size_bytes,
                     std::size_t row_bytes,
                     std::size_t row_count,
                     const char* label) {
    if (data == nullptr) {
        return Status::error(
            ErrorCode::invalid_argument,
            std::string(label) + " data 为空");
    }
    if (reinterpret_cast<std::uintptr_t>(data) %
            alignof(std::uint16_t) !=
        0U) {
        return Status::error(
            ErrorCode::invalid_argument,
            std::string(label) + " 首地址未按 uint16_t 对齐");
    }
    if (row_stride_bytes < row_bytes ||
        row_stride_bytes % alignof(std::uint16_t) != 0U) {
        return Status::error(
            ErrorCode::invalid_argument,
            std::string(label) + " stride 太小或未按 uint16_t 对齐");
    }
    if (row_count == 0U) {
        return Status::error(
            ErrorCode::invalid_argument,
            std::string(label) + " 行数为空");
    }
    if (row_count > 1U &&
        row_stride_bytes >
            (std::numeric_limits<std::size_t>::max() - row_bytes) /
                (row_count - 1U)) {
        return Status::error(
            ErrorCode::out_of_bounds,
            std::string(label) + " 最后一行地址计算溢出");
    }
    const std::size_t required =
        (row_count - 1U) * row_stride_bytes + row_bytes;
    if (size_bytes < required) {
        return Status::error(
            ErrorCode::out_of_bounds,
            std::string(label) + " size_bytes 不足以覆盖最后一行");
    }
    return Status::success();
}

template <typename Pointer>
Status validateP010Impl(std::size_t width,
                        std::size_t height,
                        Pointer y_data,
                        std::size_t y_stride,
                        std::size_t y_size,
                        Pointer cbcr_data,
                        std::size_t cbcr_stride,
                        std::size_t cbcr_size) {
    const Status geometry = validateGeometry(width, height, "P010");
    if (!geometry) return geometry;
    if (width >
        std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t)) {
        return Status::error(ErrorCode::out_of_bounds,
                             "P010 有效行字节数溢出");
    }
    const std::size_t row_bytes = width * sizeof(std::uint16_t);
    const Status y_status = validatePlane(
        y_data, y_stride, y_size, row_bytes, height, "P010 Y plane");
    if (!y_status) return y_status;
    return validatePlane(
        cbcr_data,
        cbcr_stride,
        cbcr_size,
        row_bytes,
        height / 2U,
        "P010 CbCr plane");
}

template <typename Pointer>
Status validateRgbaImpl(Pointer data,
                        std::size_t width,
                        std::size_t height,
                        std::size_t row_stride,
                        std::size_t size_bytes) {
    const Status geometry = validateGeometry(width, height, "RGBA16Float");
    if (!geometry) return geometry;
    if (width > std::numeric_limits<std::size_t>::max() /
                    kBytesPerRgba16FloatPixel) {
        return Status::error(ErrorCode::out_of_bounds,
                             "RGBA16Float 有效行字节数溢出");
    }
    return validatePlane(
        data,
        row_stride,
        size_bytes,
        width * kBytesPerRgba16FloatPixel,
        height,
        "RGBA16Float buffer");
}

struct AddressRange {
    std::uintptr_t begin = 0U;
    std::uintptr_t end = 0U;
    bool valid = false;
};

template <typename Pointer>
AddressRange addressRange(Pointer data, std::size_t size_bytes) noexcept {
    const std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(data);
    if (begin >
        std::numeric_limits<std::uintptr_t>::max() - size_bytes) {
        return {};
    }
    return {begin, begin + size_bytes, true};
}

bool overlaps(AddressRange left, AddressRange right) noexcept {
    return !left.valid || !right.valid ||
        (left.begin < right.end && right.begin < left.end);
}

Status validateNoOverlap(AddressRange first,
                         AddressRange second,
                         const char* label) {
    if (overlaps(first, second)) {
        return Status::error(
            ErrorCode::invalid_argument,
            std::string(label) + " 缓冲范围重叠或地址范围溢出");
    }
    return Status::success();
}

const std::uint16_t* constRow(const std::uint16_t* data,
                              std::size_t stride,
                              std::size_t row) noexcept {
    return reinterpret_cast<const std::uint16_t*>(
        reinterpret_cast<const std::uint8_t*>(data) + row * stride);
}

std::uint16_t* mutableRow(std::uint16_t* data,
                          std::size_t stride,
                          std::size_t row) noexcept {
    return reinterpret_cast<std::uint16_t*>(
        reinterpret_cast<std::uint8_t*>(data) + row * stride);
}

std::uint32_t extractAndClampCode(std::uint16_t word,
                                  float minimum,
                                  float maximum) noexcept {
    const std::uint32_t code =
        (static_cast<std::uint32_t>(word) >> kParameters.storage[0]) &
        kParameters.storage[1];
    return std::min(
        static_cast<std::uint32_t>(maximum),
        std::max(static_cast<std::uint32_t>(minimum), code));
}

float dot3(const std::array<float, 4>& row,
           float first,
           float second,
           float third) noexcept {
    return std::fma(
        row[2], third, std::fma(row[1], second, row[0] * first));
}

float clampUnit(float value) noexcept {
    if (std::isnan(value) || value <= 0.0F) return 0.0F;
    if (value >= 1.0F) return 1.0F;
    return value;
}

void writeDecodedPixel(std::uint32_t y_code,
                       float cb,
                       float cr,
                       std::uint16_t* destination) noexcept {
    const float y =
        (static_cast<float>(y_code) - kParameters.decode_code[0]) *
        kParameters.decode_code[1];
    const float r = clampUnit(dot3(kParameters.ycbcr_to_r, y, cb, cr));
    const float g = clampUnit(dot3(kParameters.ycbcr_to_g, y, cb, cr));
    const float b = clampUnit(dot3(kParameters.ycbcr_to_b, y, cb, cr));
    destination[0] = encodeIeee754Binary16(r);
    destination[1] = encodeIeee754Binary16(g);
    destination[2] = encodeIeee754Binary16(b);
    destination[3] = encodeIeee754Binary16(1.0F);
}

struct Rgb {
    float r = 0.0F;
    float g = 0.0F;
    float b = 0.0F;
};

Rgb readClippedRgb(const std::uint16_t* source) noexcept {
    return {
        clampUnit(decodeIeee754Binary16(source[0])),
        clampUnit(decodeIeee754Binary16(source[1])),
        clampUnit(decodeIeee754Binary16(source[2])),
    };
}

std::uint32_t quantizeCode(float value,
                           float offset,
                           float scale,
                           float minimum,
                           float maximum) noexcept {
    const float code = std::max(
        minimum, std::min(maximum, std::fma(value, scale, offset)));
    return static_cast<std::uint32_t>(std::floor(code + 0.5F));
}

std::uint16_t packP010(std::uint32_t code) noexcept {
    return static_cast<std::uint16_t>(
        (code & kParameters.storage[1]) << kParameters.storage[0]);
}

}  // namespace

const P010Bt709LimitedShaderParameters&
p010Bt709LimitedShaderParameters() noexcept {
    return kParameters;
}

Status ConstP010Bt709LimitedView::validate() const {
    return validateP010Impl(
        width,
        height,
        y.data,
        y.row_stride_bytes,
        y.size_bytes,
        cbcr.data,
        cbcr.row_stride_bytes,
        cbcr.size_bytes);
}

Status P010Bt709LimitedView::validate() const {
    return validateP010Impl(
        width,
        height,
        y.data,
        y.row_stride_bytes,
        y.size_bytes,
        cbcr.data,
        cbcr.row_stride_bytes,
        cbcr.size_bytes);
}

Status ConstRgba16FloatBufferView::validate() const {
    return validateRgbaImpl(
        data, width, height, row_stride_bytes, size_bytes);
}

Status Rgba16FloatBufferView::validate() const {
    return validateRgbaImpl(
        data, width, height, row_stride_bytes, size_bytes);
}

Status convertP010Bt709LimitedToRgba16Float(
    const ConstP010Bt709LimitedView& input,
    const Rgba16FloatBufferView& output) {
    const Status input_status = input.validate();
    if (!input_status) return input_status;
    const Status output_status = output.validate();
    if (!output_status) return output_status;
    if (input.width != output.width || input.height != output.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "P010 与 RGBA16Float 的宽高不一致");
    }

    const AddressRange y_range = addressRange(input.y.data, input.y.size_bytes);
    const AddressRange cbcr_range =
        addressRange(input.cbcr.data, input.cbcr.size_bytes);
    const AddressRange output_range =
        addressRange(output.data, output.size_bytes);
    Status overlap_status = validateNoOverlap(
        y_range, cbcr_range, "P010 Y/CbCr");
    if (!overlap_status) return overlap_status;
    overlap_status = validateNoOverlap(
        y_range, output_range, "P010 Y/RGBA16Float");
    if (!overlap_status) return overlap_status;
    overlap_status = validateNoOverlap(
        cbcr_range, output_range, "P010 CbCr/RGBA16Float");
    if (!overlap_status) return overlap_status;

    const ScopedNearestRounding rounding;
    if (!rounding.valid()) {
        return Status::error(
            ErrorCode::unsupported,
            "当前平台无法为 P010 decode 设置 FE_TONEAREST");
    }

    // 宽高已校验为非零偶数，因此每个 y 对（y, y+1）都完整存在。
    internal::parallelForRows(
        input.height / 2U, [&](std::size_t begin, std::size_t end) {
        // 浮点环境是线程局部的：worker 线程以默认（FE_TONEAREST）启动，
        // 这里再显式建立一次作用域，使每个 worker 的舍入模式与串行路径
        // 一致，不依赖"新线程必为默认模式"这一隐含前提。上面的外层检查
        // 已经确认本平台支持 fesetround，因此这里不会静默降级。
        const ScopedNearestRounding worker_rounding;
        (void)worker_rounding;
        for (std::size_t pair = begin; pair < end; ++pair) {
        const std::size_t y = pair * 2U;
        const std::uint16_t* y_row_0 =
            constRow(input.y.data, input.y.row_stride_bytes, y);
        const std::uint16_t* y_row_1 =
            constRow(input.y.data, input.y.row_stride_bytes, y + 1U);
        const std::uint16_t* cbcr_row =
            constRow(input.cbcr.data, input.cbcr.row_stride_bytes, y / 2U);
        std::uint16_t* output_row_0 =
            mutableRow(output.data, output.row_stride_bytes, y);
        std::uint16_t* output_row_1 =
            mutableRow(output.data, output.row_stride_bytes, y + 1U);
        for (std::size_t x = 0U; x < input.width; x += 2U) {
            const std::uint32_t cb_code = extractAndClampCode(
                cbcr_row[x],
                kParameters.code_limits[2],
                kParameters.code_limits[3]);
            const std::uint32_t cr_code = extractAndClampCode(
                cbcr_row[x + 1U],
                kParameters.code_limits[2],
                kParameters.code_limits[3]);
            const float cb =
                (static_cast<float>(cb_code) - kParameters.decode_code[2]) *
                kParameters.decode_code[3];
            const float cr =
                (static_cast<float>(cr_code) - kParameters.decode_code[2]) *
                kParameters.decode_code[3];

            const std::uint32_t y00 = extractAndClampCode(
                y_row_0[x],
                kParameters.code_limits[0],
                kParameters.code_limits[1]);
            const std::uint32_t y01 = extractAndClampCode(
                y_row_0[x + 1U],
                kParameters.code_limits[0],
                kParameters.code_limits[1]);
            const std::uint32_t y10 = extractAndClampCode(
                y_row_1[x],
                kParameters.code_limits[0],
                kParameters.code_limits[1]);
            const std::uint32_t y11 = extractAndClampCode(
                y_row_1[x + 1U],
                kParameters.code_limits[0],
                kParameters.code_limits[1]);
            writeDecodedPixel(y00, cb, cr, output_row_0 + x * kChannels);
            writeDecodedPixel(
                y01, cb, cr, output_row_0 + (x + 1U) * kChannels);
            writeDecodedPixel(y10, cb, cr, output_row_1 + x * kChannels);
            writeDecodedPixel(
                y11, cb, cr, output_row_1 + (x + 1U) * kChannels);
        }
        }
    });
    return Status::success();
}

Status convertRgba16FloatToP010Bt709Limited(
    const ConstRgba16FloatBufferView& input,
    const P010Bt709LimitedView& output) {
    const Status input_status = input.validate();
    if (!input_status) return input_status;
    const Status output_status = output.validate();
    if (!output_status) return output_status;
    if (input.width != output.width || input.height != output.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "RGBA16Float 与 P010 的宽高不一致");
    }

    const AddressRange input_range =
        addressRange(input.data, input.size_bytes);
    const AddressRange y_range =
        addressRange(output.y.data, output.y.size_bytes);
    const AddressRange cbcr_range =
        addressRange(output.cbcr.data, output.cbcr.size_bytes);
    Status overlap_status = validateNoOverlap(
        y_range, cbcr_range, "P010 Y/CbCr");
    if (!overlap_status) return overlap_status;
    overlap_status = validateNoOverlap(
        input_range, y_range, "RGBA16Float/P010 Y");
    if (!overlap_status) return overlap_status;
    overlap_status = validateNoOverlap(
        input_range, cbcr_range, "RGBA16Float/P010 CbCr");
    if (!overlap_status) return overlap_status;

    const ScopedNearestRounding rounding;
    if (!rounding.valid()) {
        return Status::error(
            ErrorCode::unsupported,
            "当前平台无法为 P010 encode 设置 FE_TONEAREST");
    }

    internal::parallelForRows(
        input.height / 2U, [&](std::size_t begin, std::size_t end) {
        // 浮点环境是线程局部的：worker 线程以默认（FE_TONEAREST）启动，
        // 这里再显式建立一次作用域，使每个 worker 的舍入模式与串行路径
        // 一致，不依赖"新线程必为默认模式"这一隐含前提。上面的外层检查
        // 已经确认本平台支持 fesetround，因此这里不会静默降级。
        const ScopedNearestRounding worker_rounding;
        (void)worker_rounding;
        for (std::size_t pair = begin; pair < end; ++pair) {
        const std::size_t y = pair * 2U;
        const std::uint16_t* input_row_0 =
            constRow(input.data, input.row_stride_bytes, y);
        const std::uint16_t* input_row_1 =
            constRow(input.data, input.row_stride_bytes, y + 1U);
        std::uint16_t* y_row_0 =
            mutableRow(output.y.data, output.y.row_stride_bytes, y);
        std::uint16_t* y_row_1 =
            mutableRow(output.y.data, output.y.row_stride_bytes, y + 1U);
        std::uint16_t* cbcr_row = mutableRow(
            output.cbcr.data, output.cbcr.row_stride_bytes, y / 2U);
        for (std::size_t x = 0U; x < input.width; x += 2U) {
            const std::array<Rgb, 4> pixels{{
                readClippedRgb(input_row_0 + x * kChannels),
                readClippedRgb(input_row_0 + (x + 1U) * kChannels),
                readClippedRgb(input_row_1 + x * kChannels),
                readClippedRgb(input_row_1 + (x + 1U) * kChannels),
            }};
            std::array<float, 4> cb{};
            std::array<float, 4> cr{};
            std::array<std::uint32_t, 4> y_codes{};
            for (std::size_t index = 0U; index < pixels.size(); ++index) {
                const Rgb& pixel = pixels[index];
                const float y_value = dot3(
                    kParameters.rgb_to_y, pixel.r, pixel.g, pixel.b);
                cb[index] = dot3(
                    kParameters.rgb_to_cb, pixel.r, pixel.g, pixel.b);
                cr[index] = dot3(
                    kParameters.rgb_to_cr, pixel.r, pixel.g, pixel.b);
                y_codes[index] = quantizeCode(
                    y_value,
                    kParameters.encode_code[0],
                    kParameters.encode_code[1],
                    kParameters.code_limits[0],
                    kParameters.code_limits[1]);
            }
            y_row_0[x] = packP010(y_codes[0]);
            y_row_0[x + 1U] = packP010(y_codes[1]);
            y_row_1[x] = packP010(y_codes[2]);
            y_row_1[x + 1U] = packP010(y_codes[3]);

            const float cb_average =
                ((cb[0] + cb[1]) + (cb[2] + cb[3])) * 0.25F;
            const float cr_average =
                ((cr[0] + cr[1]) + (cr[2] + cr[3])) * 0.25F;
            const std::uint32_t cb_code = quantizeCode(
                cb_average,
                kParameters.encode_code[2],
                kParameters.encode_code[3],
                kParameters.code_limits[2],
                kParameters.code_limits[3]);
            const std::uint32_t cr_code = quantizeCode(
                cr_average,
                kParameters.encode_code[2],
                kParameters.encode_code[3],
                kParameters.code_limits[2],
                kParameters.code_limits[3]);
            cbcr_row[x] = packP010(cb_code);
            cbcr_row[x + 1U] = packP010(cr_code);
        }
        }
    });
    return Status::success();
}

}  // namespace panostitchkit
