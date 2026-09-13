#pragma once

// Metal 资源域：按租约管理的纹理与缓冲。
//
// 与 `MetalResourceCache` 是**两件事**，不要混。那个是按**槽位名**缓存的渲染
// 中间纹理——同一个名字每帧复用同一张。这里是按 `AllocationID` 发租约的资源池：
// 谁持有、什么时候能读、复用后旧持有者是否失效，全部由租约机制回答。渲染中间量
// 用前者，跨 stage 传递的面用后者。
//
// ## 纹理**不**声明 hostMappable
//
// `MTLTexture` 没有 `contents`——即使 storageMode 是 shared，读它也只能
// `getBytes:`，而那是一次拷贝。`interop.hpp` 明确禁止把回读伪装成映射：
// 「设备私有纹理允许不可映射，此时 mapRead 必须返回 unsupported，而不是内部悄悄
// 做一次 readback」。所以这里的纹理一律不声明可映射，读它必须走显式的
// `copyToHost`——那条路会计数、会进预算、会出现在诊断里。
//
// `MTLBuffer` 不同：shared 存储的缓冲有 `contents`，那是真映射。
//
// ## 半平面（P010）是**两张纹理**，不是一张
//
// `MTLTextureType2D` 只有一个像素格式，而 P010 的 Y 是 R16Unorm 全分辨率、CbCr 是
// RG16Unorm 半分辨率——没有哪个单一格式能同时表达两者。Apple 自己那条路
// （`CVMetalTextureCacheCreateTextureFromImage`）也是按 `planeIndex` 各建一张。
// 所以一个 `AllocationID` 下挂**至多两个**原生对象，`textureFor` 因此多一个平面号。
//
// 合成一张的诱惑是把 CbCr 也按 R16Unorm 建、宽度记两倍——那能编过，但采样时
// `read(gid)` 会把 Cb 当成一个独立纹素，色度整体右移半个块而不报错。

#include <array>
#include <functional>
#include <string>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

#include "pano/contracts/buffer.hpp"
#include "pano/contracts/image.hpp"
#include "pano/contracts/resource.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/resource_cache.hpp"

namespace pano::platforms::metal {

// Metal 的资源域标识。它与 `domains::host` 是两个域，两者之间的每一次搬运
// 都要经过 `ResourceInterop` 协商并计入预算。
inline constexpr ResourceDomainID kMetalDomain{"metal"};

class MetalResourcePool : public ResourceOwner,
                          public std::enable_shared_from_this<MetalResourcePool> {
public:
    // context 必须已经 initialize() 过，并且在池的整个生命期内有效。
    static Result<std::shared_ptr<MetalResourcePool>> create(
        MetalContext& context);

    ~MetalResourcePool() override;

    struct ExternalTextures {
        std::array<void*, 2> textures{};
        std::shared_ptr<void> owner;
        std::string type;
        std::uint64_t backingBytes = 0;
    };
    // External owners keep all plane textures and their backing alive. These
    // allocations are removed on final lease release, never recycled as scratch.
    Result<WritableLease> adoptImage(const ImageDescriptor&, ExternalTextures);
    Result<std::shared_ptr<void>> externalOwnerFor(const ResourceDescriptor&,
                                                   const std::string& type) const;
    using P010Allocator = std::function<Result<ExternalTextures>(const ImageDescriptor&)>;
    // Configure before sessions start; the factory must not capture this pool.
    void setP010Allocator(P010Allocator allocator) { p010Allocator_ = std::move(allocator); }

    // 申请一张纹理的写租约。
    //
    // usage 固定为 shaderRead | shaderWrite | renderTarget：Metal 的纹理**可以**
    // 作为渲染目标，这与主机域不同——那边连 renderTarget 位都不该点。
    Result<WritableLease> acquireImage(const ImageDescriptor& descriptor);
    // 申请一块 shared 存储的缓冲。它可映射。
    Result<WritableLease> acquireBuffer(const BufferDescriptor& descriptor);

    // 取原生对象。仅供同域的 adapter 使用；代次不符时拒绝。
    //
    // `plane` 是平面号：交错格式只有 0，半平面的 1 是 CbCr。越界如实拒绝——
    // 悄悄回落到平面 0 会让色度那一步读到亮度。
    Result<void*> textureFor(const ResourceDescriptor& resource,
                            std::size_t plane = 0) const;
    // 这个分配挂了几个平面。
    Result<std::size_t> planeCountFor(const ResourceDescriptor& resource) const;
    // 某个平面那张纹理的描述。
    //
    // **不是调试用的方便入口。** 平面的格式与尺寸是这个池与 MSL 之间的契约：
    // 着色器按 `.r` / `.rg` 取分量、并用 `cbcr_plane.get_width()` 做越界判断，
    // 所以"色度是 (W/2)×(H/2) 的 RG16Unorm"这句话必须有东西钉着。分配得比契约
    // 大不会报错——多出来的列既没人写也没人读，直到某天派发尺寸变了。
    Result<TextureDescriptor> planeDescriptorFor(const ResourceDescriptor& resource,
                                                std::size_t plane) const;
    Result<void*> bufferFor(const ResourceDescriptor& resource) const;
    // shared 缓冲的可写首地址。纹理没有对应物——见抬头。
    Result<std::uint8_t*> bufferContents(const ResourceDescriptor& resource) const;

    // 供同域 adapter 做显式传输用。**不是**公共入口：拿到 runtime 就能对
    // 任意对象发消息，那会绕过这里的代次与在用检查。
    const ObjcRuntime& runtimeForTransfer() const noexcept { return *runtime_; }

    void onLeaseReleased(const ResourceDescriptor& descriptor) noexcept override;
    bool alive() const noexcept override;
    void markLost() noexcept;

    std::size_t liveAllocationCount() const noexcept;
    std::size_t freeBlockCount() const noexcept;
    std::uint64_t reuseCount() const noexcept;
    std::uint64_t liveBytes() const noexcept;

private:
    MetalResourcePool(const ObjcRuntime& runtime, void* device) noexcept
        : runtime_(&runtime), device_(device) {}

    struct Block {
        // 至多两个平面。缓冲用 objects[0]，planeCount 为 0。
        std::array<void*, 2> objects{{nullptr, nullptr}};
        std::array<TextureDescriptor, 2> textures{};
        std::size_t planeCount = 0;
        bool isTexture = false;
        std::shared_ptr<void> externalOwner;
        std::string externalType;
        std::uint64_t byteSize = 0;
        Generation generation = 0;
        bool inUse = false;
    };

    Result<ResourceDescriptor> acquireTexture(
        std::span<const TextureDescriptor> planes, std::uint64_t byteSize,
        Access access);
    Result<ResourceDescriptor> acquireBufferBlock(std::uint64_t byteSize,
                                                  Access access);
    const Block* find(const ResourceDescriptor& resource) const;

    const ObjcRuntime* runtime_ = nullptr;
    void* device_ = nullptr;
    mutable std::mutex mutex_;
    std::unordered_map<std::uint64_t, Block> blocks_;
    std::uint64_t nextAllocation_ = 1;
    std::uint64_t reuseCount_ = 0;
    bool alive_ = true;
    P010Allocator p010Allocator_;
};

}  // namespace pano::platforms::metal
