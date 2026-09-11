#pragma once

// 16 bit 图像在 host 内存里的具体视图。
//
// 与 `image.hpp` 的分工：`ImageDescriptor` 是**逻辑**描述，刻意不含地址、
// stride 与原生格式；这里是**具体**的 host 内存布局——地址、行跨度、位型
// 约定。provider 的 CPU 侧入口需要后者，而且不止一个 provider 需要，所以它
// 属于契约层而不是某一个 provider。
//
// 这些类型原先长在 `platforms/providers/host/image16.hpp` 里。那个头整份都是
// 中立的（只依赖 modules/Core），放在 provider 里的唯一后果是第二个 provider
// 想用就得横向依赖第一个。host provider 现在用别名再导出它们，既有代码不受
// 影响。binary16 的两种舍入仍留在 host provider——那是 GPU 兼容细节，不是
// 布局契约。

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "pano/core/result.hpp"

namespace pano {

// MTLPixelFormatRGBA16Float 的可移植 CPU 视图。data 中每四个 uint16 依次是
// R/G/B/A 的 IEEE 754 binary16 位型，而不是 RGBA16Uint/UNORM 码值。
struct Rgba16FloatSpan {
    const std::uint16_t* data = nullptr;
    std::size_t width = 0U;
    std::size_t height = 0U;
    std::size_t rowStride = 0U;

    Status validate() const {
        constexpr std::size_t kBytesPerPixel =
            4U * sizeof(std::uint16_t);
        if (data == nullptr || width == 0U || height == 0U) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                "RGBA16Float 图像视图没有数据或尺寸为空");
        }
        if (reinterpret_cast<std::uintptr_t>(data) %
                alignof(std::uint16_t) !=
            0U) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                "RGBA16Float 图像首地址未按 16 位对齐");
        }
        if (width >
            std::numeric_limits<std::size_t>::max() / kBytesPerPixel) {
            return makeError(domain::platform, ErrorCode::outOfBounds,
                "RGBA16Float 图像紧密行宽计算溢出");
        }
        const std::size_t tight_row = width * kBytesPerPixel;
        if (rowStride < tight_row ||
            rowStride % alignof(std::uint16_t) != 0U) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                "RGBA16Float 图像行跨度不足或未按 16 位对齐");
        }
        if (height > 1U &&
            rowStride >
                (std::numeric_limits<std::size_t>::max() - tight_row) /
                    (height - 1U)) {
            return makeError(domain::platform, ErrorCode::outOfBounds,
                "RGBA16Float 图像末行地址计算溢出");
        }
        return success();
    }
};

struct Rgba16FloatBuffer {
    std::size_t width = 0U;
    std::size_t height = 0U;
    std::size_t rowStride = 0U;
    // 名称刻意使用 half_bits，防止调用方把位型当作 uint16 颜色码值运算。
    std::vector<std::uint16_t> half_bits;

    Rgba16FloatSpan view() const noexcept {
        return {half_bits.data(), width, height, rowStride};
    }

    static Result<Rgba16FloatBuffer> allocate(std::size_t width,
                                              std::size_t height) {
        constexpr std::size_t kChannels = 4U;
        constexpr std::size_t kBytesPerPixel =
            kChannels * sizeof(std::uint16_t);
        if (width == 0U || height == 0U ||
            width >
                std::numeric_limits<std::size_t>::max() / kBytesPerPixel) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                "RGBA16Float 输出图像尺寸无效或行宽溢出");
        }
        const std::size_t stride = width * kBytesPerPixel;
        if (height > std::numeric_limits<std::size_t>::max() / stride) {
            return makeError(domain::platform, ErrorCode::outOfBounds,
                "RGBA16Float 输出图像分配大小溢出");
        }
        const std::size_t byte_count = stride * height;
        Rgba16FloatBuffer output;
        output.width = width;
        output.height = height;
        output.rowStride = stride;
        output.half_bits.resize(byte_count / sizeof(std::uint16_t));
        return output;
    }
};

// 通用 RGBA16 整数图像。每像素依次保存 R/G/B/A 四个原生 uint16，行跨度以
// 字节计。颜色通道既可承载完整 16 位 UNORM，也可承载解码器输出的 10/12 位
// 码值；本类型和对应重映射/融合 API 不会先量化到 8 位。alpha 按 0..65535
// UNORM 解释，以便带掩码融合具有明确语义。
struct Rgba16Span {
    const std::uint16_t* data = nullptr;
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t rowStride = 0;

    Status validate() const {
        constexpr std::size_t kBytesPerPixel = 4U * sizeof(std::uint16_t);
        if (data == nullptr || width == 0 || height == 0) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                "RGBA16 图像视图没有数据或尺寸为空");
        }
        if (reinterpret_cast<std::uintptr_t>(data) %
                alignof(std::uint16_t) !=
            0U) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                "RGBA16 图像首地址未按 16 位对齐");
        }
        if (width >
            std::numeric_limits<std::size_t>::max() / kBytesPerPixel) {
            return makeError(domain::platform, ErrorCode::outOfBounds,
                "RGBA16 图像紧密行宽计算溢出");
        }
        const std::size_t tight_row = width * kBytesPerPixel;
        if (rowStride < tight_row ||
            rowStride % alignof(std::uint16_t) != 0U) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                "RGBA16 图像行跨度不足或未按 16 位对齐");
        }
        if (height > 1U &&
            rowStride >
                (std::numeric_limits<std::size_t>::max() - tight_row) /
                    (height - 1U)) {
            return makeError(domain::platform, ErrorCode::outOfBounds,
                "RGBA16 图像末行地址计算溢出");
        }
        return success();
    }
};

struct Rgba16Buffer {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t rowStride = 0;
    std::vector<std::uint16_t> pixels;

    Rgba16Span view() const noexcept {
        return {pixels.data(), width, height, rowStride};
    }

    static Result<Rgba16Buffer> allocate(std::size_t width,
                                        std::size_t height) {
        constexpr std::size_t kChannels = 4U;
        constexpr std::size_t kBytesPerPixel =
            kChannels * sizeof(std::uint16_t);
        if (width == 0U || height == 0U ||
            width >
                std::numeric_limits<std::size_t>::max() / kBytesPerPixel) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                "RGBA16 输出图像尺寸无效或行宽溢出");
        }
        const std::size_t stride = width * kBytesPerPixel;
        if (height > std::numeric_limits<std::size_t>::max() / stride) {
            return makeError(domain::platform, ErrorCode::outOfBounds,
                "RGBA16 输出图像分配大小溢出");
        }
        const std::size_t byte_count = stride * height;
        Rgba16Buffer output;
        output.width = width;
        output.height = height;
        output.rowStride = stride;
        output.pixels.resize(byte_count / sizeof(std::uint16_t));
        return output;
    }
};

// 两张同几何的 RGBA16 图像；remap 和 flow warp 都用该结构返回尚未融合的
// upper/imageL 与 lower/imageR，避免任何中间 8 位 Image。
struct Rgba16WarpedPair {
    Rgba16Buffer upper;
    Rgba16Buffer lower;
};

}  // namespace pano
