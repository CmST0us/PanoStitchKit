#include "pano/platforms/host/device_services.hpp"

#include <utility>

#include "pano/platforms/host/image_view.hpp"

namespace pano::platforms::host {

Status HostAllocator::reserve(std::uint64_t bytes) {
    if (bytes == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "不能分配零字节");
    }
    // 预算是硬上限。超了就如实说缺多少，**不要**先分配再指望别处失败——
    // 那会让"预算"这个词失去意义。
    if (budget_ != 0 && reserved_ + bytes > budget_) {
        return makeError(domain::platform, ErrorCode::insufficientMemory,
                         "超出设备内存预算")
            .with("requested", std::to_string(bytes))
            .with("reserved", std::to_string(reserved_))
            .with("budget", std::to_string(budget_));
    }
    reserved_ += bytes;
    return success();
}

Result<WritableLease> HostAllocator::allocate(std::uint64_t sizeInBytes,
                                              Access access,
                                              NativeLayoutToken layout) {
    (void)access;
    (void)layout;
    if (Status ok = reserve(sizeInBytes); !ok) return std::move(ok).error();
    BufferDescriptor descriptor;
    descriptor.byteSize = sizeInBytes;
    auto lease = pool_->acquireBuffer(descriptor);
    if (!lease) {
        reserved_ -= sizeInBytes;
        return std::move(lease).error();
    }
    return lease;
}

Result<WritableLease> HostAllocator::allocateImage(
    const ImageDescriptor& descriptor, Access access) {
    (void)access;
    if (!descriptor.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "图像描述非法，不能分配");
    }
    const std::size_t perPixel =
        bytesPerPixel(descriptor.sample, descriptor.channels);
    if (perPixel == 0) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "主机分配器只分配交错排列的格式");
    }
    const std::uint64_t bytes = static_cast<std::uint64_t>(descriptor.width) *
        descriptor.height * perPixel;
    if (Status ok = reserve(bytes); !ok) return std::move(ok).error();
    auto lease = pool_->acquireImage(descriptor);
    if (!lease) {
        reserved_ -= bytes;
        return std::move(lease).error();
    }
    return lease;
}

Result<Completion> HostExecutor::trySubmit(std::function<Status()> work) {
    if (cancelled_) {
        return makeError(domain::platform, ErrorCode::cancelled,
                         "执行器已取消，不再接收任务");
    }
    if (!work) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "任务不能为空");
    }
    // 同步执行：失败要作为**错误**返回，而不是塞进一个 failed 的 Completion
    // 然后让返回值看起来成功。调用方分不清这两者。
    if (Status ok = work(); !ok) return std::move(ok).error();
    return immediateCompletion();
}

Status HostExecutor::drain() {
    // 同步执行器里没有在途任务，drain 一定立即成功。它不是空实现——
    // 契约要求"返回后队列必然为空"，这里那个条件恒真。
    return success();
}

}  // namespace pano::platforms::host
