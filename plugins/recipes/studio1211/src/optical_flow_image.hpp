#pragma once

// 光流管线内部使用的图像与光流表示。
//
// 与 provider 的 ImageSpan / FlowSpan 分开：这条管线里十几个内部核靠这两个
// 表示串联，换掉它们等于把每一处采样、每一次通道换算重新推导一遍。
// 边界上转换一次即可。

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/platforms/host/flow_field.hpp"
#include "pano/platforms/host/image_view.hpp"

namespace pano::recipes::studio1211 {

using PixelFormat = ChannelOrder;

constexpr std::size_t channelCount(PixelFormat format) noexcept {
    switch (format) {
        case ChannelOrder::r: return 1;
        case ChannelOrder::rgb: return 3;
        case ChannelOrder::rgba:
        case ChannelOrder::bgra: return 4;
        default: return 0;
    }
}

constexpr bool hasAlpha(PixelFormat format) noexcept {
    return format == ChannelOrder::rgba || format == ChannelOrder::bgra;
}

constexpr std::size_t logicalChannelIndex(PixelFormat format,
                                          std::size_t logical) noexcept {
    return platforms::host::channelIndex(format, logical);
}

struct View {
    const std::uint8_t* data = nullptr;
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;
    PixelFormat format = ChannelOrder::rgba;

    Status validate() const {
        const std::size_t channels = channelCount(format);
        constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
        if (data == nullptr || width == 0 || height == 0 || channels == 0) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "光流输入图像为空或格式不受支持");
        }
        if (width > kMax / channels) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "光流输入的行宽计算溢出");
        }
        const std::size_t tight = width * channels;
        if (row_stride < tight) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "行跨度小于一行紧密排列像素所需字节数");
        }
        if (height > 1 && row_stride > (kMax - tight) / (height - 1)) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "光流输入的末行地址计算溢出");
        }
        return success();
    }
};

// 内部光流场：行跨度以分量计。
struct FlowView {
    const float* data = nullptr;
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;

    Status validate() const {
        if (data == nullptr || width == 0 || height == 0 ||
            width > std::numeric_limits<std::size_t>::max() / 2 ||
            row_stride < width * 2) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "光流场为空或布局不自洽");
        }
        return success();
    }
};

struct Flow {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;
    std::vector<float> values;

    FlowView view() const noexcept {
        return FlowView{values.data(), width, height, row_stride};
    }
    Status validate() const;
};

// 内部拥有像素的图像。
struct Image {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;
    PixelFormat format = ChannelOrder::rgba;
    std::vector<std::uint8_t> pixels;

    View view() const noexcept {
        return View{pixels.data(), width, height, row_stride, format};
    }

    static Result<Image> allocate(std::size_t width, std::size_t height,
                                  PixelFormat format) {
        const std::size_t channels = channelCount(format);
        constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
        if (width == 0 || height == 0 || channels == 0 ||
            width > kMax / channels) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "光流输出图像尺寸或像素格式无效");
        }
        const std::size_t stride = width * channels;
        if (height > kMax / stride) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "光流输出图像分配大小溢出");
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

}  // namespace pano::recipes::studio1211
