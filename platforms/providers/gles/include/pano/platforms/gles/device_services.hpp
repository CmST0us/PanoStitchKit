#pragma once

// GLES 域的 `DeviceResourceServices`。
//
// 与 Metal 那一份同理（见它的抬头）：没有它，一个 GLES 的 stage 会从主机内存
// 里拿到输出面，于是板子上的 GPU 路径在新链里根本不存在。
//
// ## 这里的执行器**不是**空操作
//
// GLES provider 发布的是真 fence（`platforms/gles/fence.hpp`），也就是说 submit
// 返回时 GPU 可能还在跑。所以 `drain()` 要真的 `glFinish`——Metal 那边可以是
// 空操作，因为它的 provider 在返回前 commitAndWait 了。两个域在这件事上的差别
// 是真实的，不该被一层"统一的执行器"抹平。

#include <cstdint>
#include <memory>

#include "pano/contracts/device_services.hpp"
#include "pano/platforms/gles/resource_pool.hpp"

namespace pano::platforms::gles {

class GlesAllocator : public ResourceAllocator {
public:
    GlesAllocator(std::shared_ptr<GlesResourcePool> pool,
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

    std::shared_ptr<GlesResourcePool> pool_;
    std::uint64_t budget_ = 0;
};

// 提交即执行；`drain()` 真的等 GPU。见抬头。
class GlesExecutor : public Executor {
public:
    explicit GlesExecutor(const GlApi& api) : api_(&api) {}

    Result<Completion> trySubmit(std::function<Status()> work) override;
    Status drain() override;
    void cancel() noexcept override { cancelled_ = true; }
    bool cancelled() const noexcept override { return cancelled_; }
    std::size_t inFlight() const noexcept override { return 0U; }
    std::size_t capacity() const noexcept override { return 1U; }

private:
    const GlApi* api_;
    bool cancelled_ = false;
};

class GlesDeviceServices : public DeviceResourceServices {
public:
    GlesDeviceServices(const GlApi& api, std::shared_ptr<GlesResourcePool> pool,
                       std::uint64_t budgetBytes)
        : pool_(pool),
          allocator_(std::move(pool), budgetBytes),
          executor_(api) {}

    ResourceAllocator& allocator() noexcept override { return allocator_; }
    Executor& executor() noexcept override { return executor_; }
    bool deviceLost() const noexcept override { return !pool_->alive(); }

private:
    std::shared_ptr<GlesResourcePool> pool_;
    GlesAllocator allocator_;
    GlesExecutor executor_;
};

}  // namespace pano::platforms::gles
