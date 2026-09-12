#pragma once

// Metal 域的 `DeviceResourceServices`。
//
// 在它之前，唯一有 `ResourceAllocator` 实现的域是主机域——于是 `StageExecutor`
// 只会从主机内存里分配输出面，一个 Metal 的 stage 拿到的是别的域的租约，只能
// 拒绝。**新链上不存在能跑的 GPU 路径，原因就在这里**，而它一直看不出来：
// 没有一条测试路径同时有两个域的分配器。
//
// ## 执行器是同步的，因为 provider 已经 commitAndWait 了
//
// `Studio1211MetalCompute::submit` 在返回之前 commit 命令缓冲并等它完成（见
// `metal_compute.cpp` 里"渲染已经 commitAndWait 过"那几处）。所以这里的
// `trySubmit` 立即执行、`drain()` 是空操作——**如实这么说**，假装异步意味着
// 返回一个永远 pending 的 Completion，那会让调用方死等。
//
// GLES 那边不一样：它发布的是真 fence，所以 `GlesDeviceServices::drain()` 要
// 真的 glFinish。两个域在这件事上的差别是真实的，不该被一层"统一的执行器"抹平。

#include <cstdint>
#include <memory>

#include "pano/contracts/device_services.hpp"
#include "pano/platforms/metal/resource_pool.hpp"

namespace pano::platforms::metal {

class MetalAllocator : public ResourceAllocator {
public:
    MetalAllocator(std::shared_ptr<MetalResourcePool> pool,
                   std::uint64_t budgetBytes)
        : pool_(std::move(pool)), budget_(budgetBytes) {}

    Result<WritableLease> allocate(std::uint64_t sizeInBytes, Access access,
                                   NativeLayoutToken layout = {}) override;
    Result<WritableLease> allocateImage(const ImageDescriptor& descriptor,
                                        Access access) override;

    std::uint64_t reservedBytes() const noexcept override {
        return pool_->liveBytes();
    }
    std::uint64_t budgetBytes() const noexcept override { return budget_; }

private:
    Status checkBudget(std::uint64_t bytes) const;

    std::shared_ptr<MetalResourcePool> pool_;
    std::uint64_t budget_ = 0;
};

// 同步执行器。见抬头：它不假装异步。
class MetalExecutor : public Executor {
public:
    Result<Completion> trySubmit(std::function<Status()> work) override;
    Status drain() override { return success(); }
    void cancel() noexcept override { cancelled_ = true; }
    bool cancelled() const noexcept override { return cancelled_; }
    std::size_t inFlight() const noexcept override { return 0U; }
    std::size_t capacity() const noexcept override { return 1U; }

private:
    bool cancelled_ = false;
};

class MetalDeviceServices : public DeviceResourceServices {
public:
    MetalDeviceServices(std::shared_ptr<MetalResourcePool> pool,
                        std::uint64_t budgetBytes)
        : pool_(pool), allocator_(std::move(pool), budgetBytes) {}

    ResourceAllocator& allocator() noexcept override { return allocator_; }
    Executor& executor() noexcept override { return executor_; }
    bool deviceLost() const noexcept override { return !pool_->alive(); }

private:
    std::shared_ptr<MetalResourcePool> pool_;
    MetalAllocator allocator_;
    MetalExecutor executor_;
};

}  // namespace pano::platforms::metal
