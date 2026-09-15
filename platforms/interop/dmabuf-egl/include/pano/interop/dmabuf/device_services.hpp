#pragma once

#include "pano/contracts/device_services.hpp"
#include "pano/interop/dmabuf/resource_pool.hpp"

namespace pano::interop::dmabuf {

// Fixed-function providers using this service complete device work before return.
class DmaBufDeviceServices final : public DeviceResourceServices,
                                   private ResourceAllocator, private Executor {
public:
    explicit DmaBufDeviceServices(std::shared_ptr<DmaBufResourcePool> pool)
        : pool_(std::move(pool)) {}
    ResourceAllocator& allocator() noexcept override { return *this; }
    Executor& executor() noexcept override { return *this; }
    bool deviceLost() const noexcept override { return !pool_->alive(); }
private:
    Result<WritableLease> allocate(std::uint64_t, Access, NativeLayoutToken) override {
        return makeError(domain::platform, ErrorCode::unsupported, "DMA-BUF requires an image descriptor");
    }
    Result<WritableLease> allocateImage(const ImageDescriptor& image, Access access) override {
        auto result = pool_->acquireImage(image);
        if (!result) return result;
        if (!contains(result.value().descriptor().access, access))
            return makeError(domain::platform, ErrorCode::unsupported, "Unsupported DMA-BUF access");
        return result;
    }
    std::uint64_t reservedBytes() const noexcept override { return pool_->liveBytes(); }
    std::uint64_t budgetBytes() const noexcept override { return 0; }
    Result<pano::Completion> trySubmit(std::function<Status()> work) override {
        if (cancelled_) return makeError(domain::platform, ErrorCode::cancelled, "DMA-BUF executor cancelled");
        if (!work) return makeError(domain::platform, ErrorCode::invalidArgument, "Empty work");
        if (auto ok = work(); !ok) return ok.error();
        return immediateCompletion();
    }
    Status drain() override { return success(); }
    void cancel() noexcept override { cancelled_ = true; }
    bool cancelled() const noexcept override { return cancelled_; }
    std::size_t inFlight() const noexcept override { return 0; }
    std::size_t capacity() const noexcept override { return 1; }
    std::shared_ptr<DmaBufResourcePool> pool_;
    bool cancelled_ = false;
};
} // namespace pano::interop::dmabuf
