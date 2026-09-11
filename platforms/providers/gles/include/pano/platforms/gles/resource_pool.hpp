#pragma once

// GLES 资源域：按租约管理的纹理与缓冲。
//
// 与 `GlesResourceCache` 是**两件事**。那个按**槽位名**缓存渲染中间量，同一个
// 名字每帧复用同一张；这里按 `AllocationID` 发租约，回答的是"谁持有、什么时候
// 能读、复用后旧持有者是否失效"。渲染中间量用前者，跨 stage 传递的面用后者。
//
// ## 这个域里**什么都不可映射**
//
// GL 对象是句柄，不是地址。纹理只能 `glReadPixels` / `glTexSubImage2D`，缓冲在
// 这个 provider 的入口表里只有 `glBufferData`——**没有** `glMapBufferRange`。
// 所以图像与缓冲都不声明 `hostMappable`，读写一律走显式传输。
//
// 三个资源域到这里凑齐了三种答案：
//
//   | | host | Metal | GLES |
//   | 纹理可映射 | 是 | 否 | 否 |
//   | 缓冲可映射 | 是 | 是 | 否 |
//
// `interop.hpp` 把图像与缓冲的可映射性**分开声明**，理由就是这张表——合并成
// 一个 bool 的话中间那一列就没法表达。
//
// ## 所有操作都要求上下文 current
//
// GL 上下文是线程绑定的。这个池不自己 make-current，也不加锁：调用方必须在
// 持有上下文的那个线程上用它。把 make-current 藏进每个方法里会让"现在是哪个
// 上下文"变得不可知，而那是 GL 里最难查的一类错。

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>

#include "pano/contracts/buffer.hpp"
#include "pano/contracts/image.hpp"
#include "pano/contracts/resource.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/gles/gl_api.hpp"
#include "pano/platforms/gles/gl_types.hpp"

namespace pano::platforms::gles {

// GLES 的资源域标识。与 `domains::host`、Metal 域都是不同的域：
// 三者之间的每一次搬运都要经过 `ResourceInterop` 协商并计入预算。
inline constexpr ResourceDomainID kGlesDomain{"gles"};

class GlesResourcePool : public ResourceOwner,
                         public std::enable_shared_from_this<GlesResourcePool> {
public:
    // api 必须已经解析过，且其上下文在池的整个生命期内有效且 current。
    static Result<std::shared_ptr<GlesResourcePool>> create(const GlApi& api);

    ~GlesResourcePool() override;

    Result<WritableLease> acquireImage(const ImageDescriptor& descriptor);
    Result<WritableLease> acquireBuffer(const BufferDescriptor& descriptor);

    // 取原生句柄。仅供同域的 adapter 使用；域或代次不符时拒绝。
    Result<GlUint> textureFor(const ResourceDescriptor& resource) const;
    Result<GlUint> bufferFor(const ResourceDescriptor& resource) const;
    // 纹理的内部格式。回读时要据此决定 glReadPixels 的 format/type。
    Result<GlEnum> internalFormatFor(const ResourceDescriptor& resource) const;

    // 供同域 adapter 做显式传输用。
    const GlApi& api() const noexcept { return *api_; }
    // 回读用的 framebuffer。池自己持有一个并复用——每次回读都 gen/delete
    // 一个 FBO 是纯粹的浪费，而它的生存期与池一致。
    Result<GlUint> readbackFramebuffer();

    void onLeaseReleased(const ResourceDescriptor& descriptor) noexcept override;
    bool alive() const noexcept override;
    void markLost() noexcept;

    std::size_t liveAllocationCount() const noexcept;
    std::size_t freeBlockCount() const noexcept;
    std::uint64_t reuseCount() const noexcept;
    std::uint64_t liveBytes() const noexcept;

private:
    explicit GlesResourcePool(const GlApi& api) noexcept : api_(&api) {}

    struct Block {
        GlUint object = 0;
        bool isTexture = false;
        GlEnum internalFormat = 0;
        std::size_t width = 0;
        std::size_t height = 0;
        std::uint64_t byteSize = 0;
        Generation generation = 0;
        bool inUse = false;
    };

    const Block* find(const ResourceDescriptor& resource) const;

    const GlApi* api_ = nullptr;
    GlUint readbackFramebuffer_ = 0;
    std::unordered_map<std::uint64_t, Block> blocks_;
    std::uint64_t nextAllocation_ = 1;
    std::uint64_t reuseCount_ = 0;
    bool alive_ = true;
};

}  // namespace pano::platforms::gles
