#pragma once

// 设备侧的资源与执行服务。
//
// 每个算法实例拿到的是**一组已绑定的最小句柄**：它需要的 allocator、
// executor 和取消信号，仅此而已。它不持有整个宿主 Context，执行时也不再
// 按字符串去某个注册表里找服务——依赖在 prepare 阶段就解析完了。
//
// 队列是有界的。满了就返回 wouldBlock，让调用方等 credit，而不是在自己
// 这边无界缓存——那只会把内存压力挪个地方，并且让死锁更难定位。

#include <cstddef>
#include <functional>
#include <memory>

#include "pano/contracts/completion.hpp"
#include "pano/contracts/image.hpp"
#include "pano/contracts/resource.hpp"

namespace pano {

// 设备内存分配。预算由 Runtime 决定，这里只负责在给定预算内取用。
class ResourceAllocator {
public:
    virtual ~ResourceAllocator() = default;

    // 取一块可写资源。超出预算时返回 insufficientMemory 并说明缺口，
    // 而不是先分配再期待别处失败。
    virtual Result<WritableLease> allocate(std::uint64_t sizeInBytes,
                                           Access access,
                                           NativeLayoutToken layout = {}) = 0;
    // 取一块可写的**图像**资源。
    //
    // 与按字节分配是两回事，不能由它替代：`ResourceDescriptor` 的注释已经写明
    // 「对纹理而言是分配大小，不足以推导 stride」。按字节分配出来的块没有行
    // 跨度，之后任何按行寻址的映射都无从下手。
    //
    // 这条是补出来的——在有真实的资源域实现之前，没有人用这个接口分配过一张
    // 真正的图像，于是"字节数够了就行"一直看起来成立。
    virtual Result<WritableLease> allocateImage(
        const ImageDescriptor& descriptor, Access access) = 0;

    // 当前占用与上限。诊断与预算核对用。
    virtual std::uint64_t reservedBytes() const noexcept = 0;
    virtual std::uint64_t budgetBytes() const noexcept = 0;
};

// 设备任务的提交口。
class Executor {
public:
    virtual ~Executor() = default;

    // 提交一个任务。队列满时返回 wouldBlock —— 这是背压信号，不是错误。
    virtual Result<Completion> trySubmit(std::function<Status()> work) = 0;
    // 停止接收新任务并等待在途任务结束。返回后队列必然为空。
    virtual Status drain() = 0;
    // 请求取消。它唤醒所有等待者，但不保证设备已经停止——调用方仍需
    // drain 才能安全归还资源。
    virtual void cancel() noexcept = 0;
    virtual bool cancelled() const noexcept = 0;
    virtual std::size_t inFlight() const noexcept = 0;
    virtual std::size_t capacity() const noexcept = 0;
};

// 一个设备上的资源与执行服务集合。
class DeviceResourceServices {
public:
    virtual ~DeviceResourceServices() = default;

    virtual ResourceAllocator& allocator() noexcept = 0;
    virtual Executor& executor() noexcept = 0;
    // 设备丢失后资源被标记失效并隔离，不重入资源池。
    virtual bool deviceLost() const noexcept = 0;
};

}  // namespace pano
