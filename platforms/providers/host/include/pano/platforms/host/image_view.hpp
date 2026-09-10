#pragma once

// CPU 可寻址的图像视图。
//
// 它和 contracts 里的 ImageSurface 是两回事：ImageSurface 是一个租约，
// 像素不一定在 CPU 能读的地方；这里的视图**已经**是一段可寻址内存，
// 由调用方通过 host 映射或自有分配取得。把两者分开，"拿到句柄"就不会
// 被误当成"可以直接解引用"。
//
// 语义描述沿用 ImageDescriptor，存储属性（首地址、行跨度）单列。
// 通道顺序留在描述符里而不是在这里折叠成"RGBA"，因为 bgra 的物理字节
// 顺序与逻辑颜色不同：把 B 当作 R 读出来的图像通道会整体错位。

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "pano/contracts/image.hpp"
#include "pano/core/result.hpp"

namespace pano::platforms::host {

// 每像素字节数。只对交错排列的格式有意义。
constexpr std::size_t bytesPerPixel(SampleType sample,
                                    ChannelOrder order) noexcept {
    std::size_t channels = 0;
    switch (order) {
        case ChannelOrder::r: channels = 1; break;
        case ChannelOrder::rg: channels = 2; break;
        case ChannelOrder::rgb: channels = 3; break;
        case ChannelOrder::rgba:
        case ChannelOrder::bgra: channels = 4; break;
        // 平面格式没有单一的"每像素字节数"。
        case ChannelOrder::yuv420SemiPlanar: return 0;
    }
    switch (sample) {
        case SampleType::unorm8: return channels;
        case SampleType::unorm16:
        case SampleType::float16: return channels * 2;
        case SampleType::float32: return channels * 4;
    }
    return 0;
}

// 逻辑 R/G/B/A 通道号换算成内存中的分量号。
//
// 越界或该格式没有的通道返回分量总数，调用方据此使用默认值
// （通常是不透明 alpha），而不是读到相邻像素的字节。
constexpr std::size_t channelIndex(ChannelOrder order,
                                   std::size_t logical) noexcept {
    switch (order) {
        case ChannelOrder::r: return logical < 3 ? 0 : 1;
        case ChannelOrder::rg: return logical < 2 ? logical : 2;
        case ChannelOrder::rgb: return logical < 3 ? logical : 3;
        case ChannelOrder::rgba: return logical < 4 ? logical : 4;
        case ChannelOrder::bgra:
            if (logical == 0) return 2;
            if (logical == 1) return 1;
            if (logical == 2) return 0;
            return logical == 3 ? 3 : 4;
        case ChannelOrder::yuv420SemiPlanar: return 4;
    }
    return 4;
}

// 只读视图。不持有像素。
struct ImageSpan {
    const std::uint8_t* data = nullptr;
    std::size_t rowStride = 0;
    ImageDescriptor descriptor;

    const std::uint8_t* row(std::size_t y) const noexcept {
        return data + y * rowStride;
    }
    // 越界检查交给 validate()：逐像素路径上不能再付一次分支代价。
    const std::uint8_t* pixel(std::size_t x, std::size_t y) const noexcept {
        return row(y) + x * bytesPerPixel(descriptor.sample,
                                          descriptor.channels);
    }

    Status validate() const;
};

// 拥有像素的紧密排列缓冲。行跨度等于一行的字节数，没有对齐填充——
// 需要对齐时用平台 provider 的分配器，那属于存储策略，不属于这里。
struct ImageBuffer {
    std::vector<std::uint8_t> pixels;
    std::size_t rowStride = 0;
    ImageDescriptor descriptor;

    std::uint8_t* row(std::size_t y) noexcept {
        return pixels.data() + y * rowStride;
    }
    ImageSpan span() const noexcept {
        return ImageSpan{pixels.data(), rowStride, descriptor};
    }

    static Result<ImageBuffer> allocate(ImageDescriptor descriptor);
};

}  // namespace pano::platforms::host
