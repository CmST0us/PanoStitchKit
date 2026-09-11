#pragma once

// 主机域的 `DeviceResourceServices`：分配器 + 执行器。
//
// 有了它，一条编译好的计划才真的能跑起来——`StageExecutor` 需要从预算里取输出
// 面，而在此之前唯一的 `ResourceAllocator` 实现是测试替身（它没有真实存储，
// 分配出来的块映射不了）。
//
// ## 执行器是同步的，而且如实这么说
//
// 主机路径上没有设备队列，任务提交即执行。`trySubmit` 返回一个已完成的
// `Completion`，`inFlight()` 恒为 0。**不**假装成异步：假装异步意味着要么真的
// 起线程（那会把确定性交出去），要么返回一个永远 pending 的 Completion（那会
// 让调用方死等）。

#include <cstdint>
#include <memory>

#include "pano/contracts/device_services.hpp"
#include "pano/platforms/host/resource_pool.hpp"

namespace pano::platforms::host {

// 带预算的主机分配器。
class HostAllocator : public ResourceAllocator {
public:
    HostAllocator(std::shared_ptr<HostResourcePool> pool,
                  std::uint64_t budgetBytes)
        : pool_(std::move(pool)), budget_(budgetBytes) {}

    Result<WritableLease> allocate(std::uint64_t sizeInBytes, Access access,
                                   NativeLayoutToken layout = {}) override;
    Result<WritableLease> allocateImage(const ImageDescriptor& descriptor,
                                        Access access) override;

    // **当前在用**的字节，不是累计申请过的字节。
    //
    // 一度是后者：`reserved_` 只增不减，于是每一帧的输出面即使早已回池，
    // 仍然永久占着预算——跑几帧之后预算就"用完"了，而内存是空的。
    // 长跑的会话里这不是边缘情况，是必然。
    std::uint64_t reservedBytes() const noexcept override {
        return pool_->liveBytes();
    }
    std::uint64_t budgetBytes() const noexcept override { return budget_; }

private:
    Status checkBudget(std::uint64_t bytes) const;

    std::shared_ptr<HostResourcePool> pool_;
    std::uint64_t budget_ = 0;
};

// 同步执行器。见抬头：它不假装异步。
class HostExecutor : public Executor {
public:
    Result<Completion> trySubmit(std::function<Status()> work) override;
    Status drain() override;
    void cancel() noexcept override { cancelled_ = true; }
    bool cancelled() const noexcept override { return cancelled_; }
    // 同步执行，所以在途永远是 0；容量是 1（同一时刻只有一个任务在跑）。
    std::size_t inFlight() const noexcept override { return 0U; }
    std::size_t capacity() const noexcept override { return 1U; }

private:
    bool cancelled_ = false;
};

class HostDeviceServices : public DeviceResourceServices {
public:
    HostDeviceServices(std::shared_ptr<HostResourcePool> pool,
                       std::uint64_t budgetBytes)
        : pool_(pool), allocator_(std::move(pool), budgetBytes) {}

    ResourceAllocator& allocator() noexcept override { return allocator_; }
    Executor& executor() noexcept override { return executor_; }
    bool deviceLost() const noexcept override { return !pool_->alive(); }

private:
    std::shared_ptr<HostResourcePool> pool_;
    HostAllocator allocator_;
    HostExecutor executor_;
};

}  // namespace pano::platforms::host
