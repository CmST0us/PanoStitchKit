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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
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

    // 申请一张纹理的写租约。
    //
    // usage 固定为 shaderRead | shaderWrite | renderTarget：Metal 的纹理**可以**
    // 作为渲染目标，这与主机域不同——那边连 renderTarget 位都不该点。
    Result<WritableLease> acquireImage(const ImageDescriptor& descriptor);
    // 申请一块 shared 存储的缓冲。它可映射。
    Result<WritableLease> acquireBuffer(const BufferDescriptor& descriptor);

    // 取原生对象。仅供同域的 adapter 使用；代次不符时拒绝。
    Result<void*> textureFor(const ResourceDescriptor& resource) const;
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
        void* object = nullptr;
        bool isTexture = false;
        TextureDescriptor texture;
        std::uint64_t byteSize = 0;
        Generation generation = 0;
        bool inUse = false;
    };

    Result<ResourceDescriptor> acquireTexture(const TextureDescriptor& texture,
                                              std::uint64_t byteSize,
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
};

}  // namespace pano::platforms::metal
