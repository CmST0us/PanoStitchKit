#pragma once

// **收养**一块外来的 DMA-BUF：解码器给的帧不是我们分配的。
//
// 资源池能回答"这个描述符背后是哪块 DMA-BUF"，因为那块是它自己分配的。可解码器
// 给的帧不是——MPP 自己持有那块缓冲，我们只拿到 fd 加一个让它活着的 `lease`。
// 于是这条链上缺一个环：没有它，`DecodedPicture` 就没法落在 DMA-BUF 域上，
// `MppVideoDecoding` 也只能像现在这样"只接 hostP010"。
//
// ## 它不是一个池
//
// 池的职责是**分配与复用**；这里一样都不做。它做的是**登记**：给外来的缓冲一个
// `AllocationID` 与 generation，让 `WritableLease` / `ResourceLease` 的那套所有权
// 规则能管住它，并在租约释放时松手。那块内存什么时候真的被释放由 `Image::lease`
// 决定，不由这里决定——收养不等于占有。
//
// ## 为什么要 `ImageSource`
//
// 消费侧（GLES 的导入、RGA 的转换）需要的只是"把描述符换成原生 `Image`"。它不该
// 知道那块缓冲是分配来的还是收养来的：写成 `DmaBufResourcePool&` 的那一刻，
// 解码器的帧就进不去了——**这正是消费侧此前只收自己池里那些面的原因**。

#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "pano/contracts/image.hpp"
#include "pano/contracts/resource.hpp"
#include "pano/core/result.hpp"
#include "pano/interop/dmabuf/image.hpp"

namespace pano::interop::dmabuf {

// 能把资源描述符换回原生 `Image` 的东西。
class ImageSource {
public:
    virtual ~ImageSource() = default;

    // 域或代次不符时拒绝。**不要**在这里做"差不多"的匹配：交出一张装着别人
    // 内容的缓冲不会报错。
    virtual Result<Image> imageFor(const ResourceDescriptor& resource) const = 0;
};

// 把原生 `Image` 描述成逻辑图像。
//
// 尺寸取**可见**矩形（`width` / `height`）：那是这张图逻辑上有多大。AFBC 的存储
// 尺寸与裁剪原点留在 `Image` 里，只有导入方需要它们——`ImageDescriptor` 里没有
// 表达它们的字段，硬塞进 `validRegion` 会让"有效区域"这个词同时表示两件事。
Result<ImageDescriptor> describeImage(const Image& image);

// 这块缓冲的原生布局。
//
// 线性格式返回默认（linear）的 token；AFBC 返回一个带 DRM modifier 的 token。
// **协商方一直在读它**（目标域的 `canImport` 会看布局），此前只是没有生产者：
// 于是"这块是压缩的"这件事在跨域判断里根本不存在，而按线性解读一块 AFBC 会得到
// 一张错位的图，不报错。
NativeLayoutToken layoutTokenFor(const Image& image);

// 这块缓冲能不能被主机按 stride 解释。
//
// AFBC **不能**：按线性解读那块内存得到的是一张错位的图。所以收养 AFBC 时不声明
// `hostMappable`——那一位不是"方便与否"，是"读出来对不对"。
bool hostMappable(const Image& image) noexcept;

class AdoptedDmaBufTable
    : public ResourceOwner,
      public ImageSource,
      public std::enable_shared_from_this<AdoptedDmaBufTable> {
public:
    static std::shared_ptr<AdoptedDmaBufTable> create();

    // 收养一块外来缓冲，得到一个写租约。
    //
    // 描述符与权限由 `describeImage` / `hostMappable` 推出来，布局由
    // `layoutTokenFor` 推出来——**不让调用方自己填**：那三件事完全由 `Image`
    // 决定，让调用方重复一遍就是给同一个事实留两份可以分叉的说法。
    Result<WritableLease> adopt(Image image);

    Result<Image> imageFor(const ResourceDescriptor& resource) const override;

    void onLeaseReleased(const ResourceDescriptor& descriptor) noexcept override;
    bool alive() const noexcept override;
    void markLost() noexcept;

    // 当前还被租约持有的收养数，以及累计收养次数。
    std::size_t liveCount() const noexcept;
    std::uint64_t adoptionCount() const noexcept;

private:
    AdoptedDmaBufTable() = default;

    struct Entry {
        Image image;
        Generation generation = 0;
        bool inUse = false;
    };

    mutable std::mutex mutex_;
    std::unordered_map<std::uint64_t, Entry> entries_;
    std::uint64_t nextAllocation_ = 1;
    std::uint64_t adoptions_ = 0;
    bool alive_ = true;
};

}  // namespace pano::interop::dmabuf
