#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "panostitchkit/status.hpp"

namespace panostitchkit {

enum class PixelFormat {
    gray8,
    rgb8,
    rgba8,
    // 与 MTLPixelFormatBGRA8Unorm / kCVPixelFormatType_32BGRA 的物理字节
    // 顺序一致。Metal 着色器读取它时仍得到逻辑 RGBA，因此 CPU 实现必须通过
    // logicalChannelIndex 显式换算颜色通道，不能把 B 当作 R。
    bgra8,
};

constexpr std::size_t channelCount(PixelFormat format) noexcept {
    switch (format) {
        case PixelFormat::gray8:
            return 1;
        case PixelFormat::rgb8:
            return 3;
        case PixelFormat::rgba8:
        case PixelFormat::bgra8:
            return 4;
    }
    return 0;
}

constexpr bool hasAlpha(PixelFormat format) noexcept {
    return format == PixelFormat::rgba8 || format == PixelFormat::bgra8;
}

// 把逻辑 R/G/B/A 通道号换算为内存中的物理通道号。gray8 的前三个逻辑颜色
// 通道都映射到唯一灰度字节；无 alpha 的格式请求 A 时返回 channelCount(format)，
// 调用方可据此使用不透明默认值。
constexpr std::size_t logicalChannelIndex(PixelFormat format,
                                          std::size_t logical_channel) noexcept {
    if (format == PixelFormat::gray8) {
        return logical_channel < 3 ? 0 : 1;
    }
    if (logical_channel == 3) {
        return hasAlpha(format) ? 3 : channelCount(format);
    }
    if (logical_channel > 3) {
        return channelCount(format);
    }
    if (format == PixelFormat::bgra8) {
        return logical_channel == 0 ? 2 : (logical_channel == 2 ? 0 : 1);
    }
    return logical_channel;
}

struct ConstImageView {
    const std::uint8_t* data = nullptr;
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;
    PixelFormat format = PixelFormat::rgb8;

    Status validate() const {
        const std::size_t channels = channelCount(format);
        if (data == nullptr || width == 0 || height == 0 || channels == 0) {
            return Status::error(ErrorCode::invalid_argument,
                                 "图像视图没有数据，或尺寸/格式为空或未知");
        }
        if (width > std::numeric_limits<std::size_t>::max() / channels) {
            return Status::error(ErrorCode::out_of_bounds,
                                 "图像紧密行宽计算溢出");
        }
        const std::size_t tight_row = width * channels;
        if (row_stride < tight_row) {
            return Status::error(ErrorCode::invalid_argument,
                                 "图像行跨度小于紧密排列像素所需字节数");
        }
        // 所有采样路径都会计算 data + y * row_stride；在真正解引用前先保证
        // 最后一行的完整有效区间可由 size_t 表示。
        if (height > 1 &&
            row_stride >
                (std::numeric_limits<std::size_t>::max() - tight_row) /
                    (height - 1)) {
            return Status::error(ErrorCode::out_of_bounds,
                                 "图像末行地址计算溢出");
        }
        return Status::success();
    }
};

struct Image {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;
    PixelFormat format = PixelFormat::rgb8;
    std::vector<std::uint8_t> pixels;

    ConstImageView view() const noexcept {
        return {pixels.data(), width, height, row_stride, format};
    }

    static Result<Image> allocate(std::size_t width,
                                  std::size_t height,
                                  PixelFormat format) {
        const std::size_t channels = channelCount(format);
        if (width == 0 || height == 0 || channels == 0 ||
            width > std::numeric_limits<std::size_t>::max() / channels) {
            return Status::error(ErrorCode::invalid_argument,
                                 "输出图像尺寸或像素格式无效");
        }
        const std::size_t stride = width * channels;
        if (height > std::numeric_limits<std::size_t>::max() / stride) {
            return Status::error(ErrorCode::out_of_bounds,
                                 "输出图像分配大小溢出");
        }
        Image output;
        output.width = width;
        output.height = height;
        output.row_stride = stride;
        output.format = format;
        output.pixels.resize(stride * height);
        return output;
    }
};

}  // namespace panostitchkit
