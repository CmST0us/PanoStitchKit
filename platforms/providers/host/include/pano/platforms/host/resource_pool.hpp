#pragma once

// 主机资源域：分配、租约、回收。
//
// 这是**第一个**真实的资源域实现。此前 `ResourceLease` / `ResourceOwner` /
// `ResourceAccess` 只有契约没有实现，于是没有任何 provider 能真的拿到一块面——
// 计划编译得出来，却无处执行。
//
// 主机域是唯一保证可映射的域（见 `resource_domain.hpp`），所以它也是其余域的
// 功能基线：任何一条 GPU 路径都必须能在这里跑出正确结果。
//
// ## 池复用必须推进 generation
//
// 同一个 `AllocationID` 被复用时 generation 加一。旧租约的 `matches()` 因此
// 变成 false——**这是这套机制的全部意义**：没有它，一个被回收并重新分配的
// allocation 会让旧持有者读到别人的内容，而且不报错。
//
// ## 分配不做"差不多大小"的复用
//
// 只复用**字节数完全相同**的空闲块。按"够大就行"复用会让 stride 与实际分配
// 大小脱节，而纹理的 stride 不能从字节数推导（`ResourceDescriptor` 的注释就
// 写着这一点）。

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <unordered_map>
#include <vector>

#include "pano/contracts/buffer.hpp"
#include "pano/contracts/image.hpp"
#include "pano/contracts/resource.hpp"
#include "pano/core/result.hpp"

namespace pano::platforms::host {

// Large image allocations occupy whole, aligned pages so a device adapter may
// borrow them without copying. Logical sizes, row strides and lease ownership
// remain unchanged. Small allocations retain ordinary allocator behavior.
template<class T> struct ImageStorageAllocator {
    using value_type = T;
    ImageStorageAllocator() = default;
    template<class U> ImageStorageAllocator(const ImageStorageAllocator<U>&) {}
    T* allocate(std::size_t count) {
        if (count > std::size_t(-1) / sizeof(T)) throw std::bad_array_new_length{};
        const auto bytes = count * sizeof(T);
        return static_cast<T*>(bytes >= 65536
            ? ::operator new(bytes, std::align_val_t{65536}) : ::operator new(bytes));
    }
    void deallocate(T* p, std::size_t count) noexcept {
        if (count * sizeof(T) >= 65536) ::operator delete(p, std::align_val_t{65536});
        else ::operator delete(p);
    }
    template<class U> bool operator==(const ImageStorageAllocator<U>&) const noexcept { return true; }
};

class HostResourcePool : public ResourceOwner,
                         public std::enable_shared_from_this<HostResourcePool> {
public:
    // 一块分配里第二个平面的布局。交错格式的 height 为 0。
    struct PlaneLayout {
        std::size_t offset = 0;
        std::size_t rowStride = 0;
        std::uint32_t height = 0;
    };

    static std::shared_ptr<HostResourcePool> create();

    // 一张主机图像要占多少字节。
    //
    // **这一份是唯一的算式。** `acquireImage` 与带预算的 `HostAllocator` 都用它：
    // 预算那一侧原先自己用 `bytesPerPixel` 算，于是 4:2:0 半平面（`bytesPerPixel`
    // 返回 0）在池里分得出来、在分配器里被拒——两边各有一份算式，而其中一份不认识
    // 平面格式。
    static Result<std::uint64_t> imageByteSize(const ImageDescriptor& descriptor);

    // 申请一张主机图像的**写租约**。行跨度是紧密排列——需要对齐时由调用方
    // 声明更大的宽度，而不是让池偷偷加 padding：加了 padding 的 stride 无法
    // 从描述推导出来。
    //
    // ## 平面格式
    //
    // `yuv420SemiPlanar` 分配两段连续存储：亮度 W×H，色度 W×(H/2)（两个分量
    // 交错）。**不是**"一块内存加两个偏移"的 hack——`MappedImageView` 的
    // `plane(index)` 从一开始就是为这件事准备的，只是此前没有实现者用过。
    //
    // 高度必须是偶数：4:2:0 的色度平面是半高，奇数高度没有唯一的取整方式，
    // 而各处取整不一致的后果是最后一行错位。
    //
    // 返回写租约而不是 `ImageSurface`，是因为刚分配的一块内存里还没有内容：
    // 交出一个可读句柄等于说"这里的像素有意义"。调用方写完后 `publish()`，
    // 那一步才把它变成只读并给出"何时可读"。
    //
    // 这里曾经直接返回 `ImageSurface`，租约里带着 `deviceWrite`。那条路绕开了
    // `WritableLease` 的全部意义：`ResourceLease` 可复制，于是同一块内存能有
    // 任意多个写者，而"写权限不能同时属于两个人"没有任何东西在执行。
    Result<WritableLease> acquireImage(const ImageDescriptor& descriptor);
    Result<WritableLease> acquireBuffer(const BufferDescriptor& descriptor);

    // 取字节。仅供同域的 `ResourceAccess` 使用——**不要**把它当成公共读写口，
    // 那会绕过租约的就绪性与代次检查。
    Result<std::span<std::uint8_t>> bytesFor(const ResourceDescriptor& resource);
    Result<std::span<const std::uint8_t>> bytesFor(
        const ResourceDescriptor& resource) const;
    // 图像的行跨度。池自己记着它，因为字节数推不出来。
    Result<std::size_t> rowStrideFor(const ResourceDescriptor& resource) const;
    // 第二个平面的布局。单平面的分配返回 height == 0 的布局。
    Result<PlaneLayout> secondPlaneFor(const ResourceDescriptor& resource) const;

    void onLeaseReleased(const ResourceDescriptor& descriptor) noexcept override;
    bool alive() const noexcept override;

    // 设备丢失的模拟入口：之后所有分配失败，已发出的租约不再回池。
    void markLost() noexcept;

    std::size_t liveAllocationCount() const noexcept;
    // 当前**在用**的字节合计。预算按它算：回了池的块不该继续占预算。
    std::uint64_t liveBytes() const noexcept;
    std::size_t freeBlockCount() const noexcept;
    std::uint64_t reuseCount() const noexcept;


private:
    HostResourcePool() = default;

    struct Block {
        std::vector<std::uint8_t, ImageStorageAllocator<std::uint8_t>> bytes;
        std::size_t rowStride = 0;
        // 第二个平面在块内的字节偏移与行跨度。0 表示单平面。
        std::size_t secondPlaneOffset = 0;
        std::size_t secondPlaneRowStride = 0;
        std::uint32_t secondPlaneHeight = 0;
        Generation generation = 0;
        bool inUse = false;
    };

    Result<ResourceDescriptor> acquire(std::uint64_t byteSize,
                                       std::size_t rowStride, Access access);
    Result<ResourceDescriptor> acquirePlanar(std::uint64_t byteSize,
                                             std::size_t rowStride,
                                             const PlaneLayout& second,
                                             Access access);
    // 描述符必须属于本域。AllocationID 只在域内唯一——两个池都从 1 发号。
    static Status requireOwnDomain(const ResourceDescriptor& resource);

    mutable std::mutex mutex_;
    std::unordered_map<std::uint64_t, Block> blocks_;
    std::uint64_t nextAllocation_ = 1;
    std::uint64_t reuseCount_ = 0;
    bool alive_ = true;
};

}  // namespace pano::platforms::host
