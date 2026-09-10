#pragma once

// 太阳眩光通道内部使用的 RGBA 图像表示。
//
// 它刻意与 provider 的 ImageSpan / ImageBuffer 分开：眩光通道是一整条
// **逐位复刻的 GPU 管线**，内部十几个 kernel 之间靠这个表示串联。把内部
// 表示换成通用视图会让每一处采样、每一次通道换算都要重新推导一遍，而这条
// 管线的每一步都带着硬件采样器的量化行为——重新推导等于重新引入风险。
//
// 边界上做一次转换即可：入口从 ImageSpan 拷进来，出口写回 ImageBuffer。

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/platforms/host/image_view.hpp"

namespace pano::platforms::host::sunglare {

// 通道顺序。只支持交错的 8 bit 四通道，与这条管线的输入一致。
using Format = ChannelOrder;

constexpr std::size_t channelCount(Format format) noexcept {
    return format == Format::rgba || format == Format::bgra ? 4 : 0;
}

// 逻辑 R/G/B/A → 内存中的分量号。
constexpr std::size_t logicalChannelIndex(Format format,
                                          std::size_t logical) noexcept {
    return channelIndex(format, logical);
}

struct View {
    const std::uint8_t* data = nullptr;
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;
    Format format = Format::rgba;

    Status validate() const {
        const std::size_t channels = channelCount(format);
        constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
        if (data == nullptr || width == 0 || height == 0 || channels == 0) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "眩光通道的输入图像为空或格式不受支持");
        }
        if (width > kMax / channels) {
            return makeError(domain::platform, ErrorCode::outOfBounds,
                             "眩光通道的行宽计算溢出");
        }
        const std::size_t tight = width * channels;
        if (row_stride < tight) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "行跨度小于一行紧密排列像素所需字节数");
        }
        if (height > 1 && row_stride > (kMax - tight) / (height - 1)) {
            return makeError(domain::platform, ErrorCode::outOfBounds,
                             "眩光通道的末行地址计算溢出");
        }
        return success();
    }
};

struct Buffer {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;
    Format format = Format::rgba;
    std::vector<std::uint8_t> pixels;

    View view() const noexcept {
        return View{pixels.data(), width, height, row_stride, format};
    }

    static Result<Buffer> allocate(std::size_t width, std::size_t height,
                                   Format format) {
        const std::size_t channels = channelCount(format);
        constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
        if (width == 0 || height == 0 || channels == 0 ||
            width > kMax / channels) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "眩光通道的图像尺寸或像素格式无效");
        }
        const std::size_t stride = width * channels;
        if (height > kMax / stride) {
            return makeError(domain::platform, ErrorCode::outOfBounds,
                             "眩光通道的图像分配大小溢出");
        }
        Buffer output;
        output.width = width;
        output.height = height;
        output.row_stride = stride;
        output.format = format;
        output.pixels.resize(stride * height);
        return output;
    }
};

}  // namespace pano::platforms::host::sunglare
