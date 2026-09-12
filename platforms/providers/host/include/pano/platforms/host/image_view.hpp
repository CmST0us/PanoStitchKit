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
#include "pano/contracts/interop.hpp"
#include "pano/core/result.hpp"

namespace pano::platforms::host {

// 每像素字节数在 `pano/contracts/image.hpp`：三个域的分配器都要它，见那里的抬头。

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

// RGBA8 与 BGRA8 之间的字节置换。**不改数值**，只换 R 与 B 的位置。
//
// 它存在的理由很具体：投影那一步的 MRT 是 BGRA8（产品的 shader 就是那个格式），
// 而迁入的接缝链（AI 与传统两条）都要求 `rgba`——那不是随手定的，曝光补偿那一路
// 按**逻辑**通道算 YCbCr。置换是无损的，所以它不是另一条数值链；但它是一次真实
// 的拷贝，所以要显式调用，而不是藏在某个 getter 里。
//
// 两条接缝链各写一份的话，同一个置换会有两个副本；放在这里是因为它是**主机图像
// 的操作**，与哪条配方无关。
Result<ImageBuffer> reorderRedBlue(const ImageSpan& source,
                                   ChannelOrder target);

// 把一张已映射的面当成只读 `ImageSpan` 看，**不拷贝**。
//
// 映射对象活着的期间这个 span 有效。之所以要它：这条链上每一次"先拷成自有缓冲再
// 用"都是一整幅的内存流量，而读侧根本不需要所有权。8K 的一条 seam 是十几 MB，
// 一帧里白走两遍。
Result<ImageSpan> viewAsSpan(const MappedImageView& view,
                             const ImageDescriptor& descriptor);

// 把一张源图按需要交换 R/B **直接写进输出面**，只走一遍。
//
// 之前两条接缝链都是两遍：先 `reorderRedBlue` 出一块自有缓冲，再逐行拷进输出面。
// 置换是无损的字节重排，所以合成一遍与分两遍**逐位相同**——省下的是一整幅的内存
// 流量。
//
// 只做 8 位四通道，与 `reorderRedBlue` 同一条限制。
Result<ResourceLease> publishReordered(ResourceAccess& access,
                                       WritableLease lease,
                                       const ImageDescriptor& descriptor,
                                       const ImageSpan& source,
                                       bool swapRedBlue);

}  // namespace pano::platforms::host
