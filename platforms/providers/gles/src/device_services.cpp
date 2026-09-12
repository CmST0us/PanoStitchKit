#include "pano/platforms/gles/device_services.hpp"

namespace pano::platforms::gles {

Status GlesAllocator::checkBudget(std::uint64_t bytes) const {
    const std::uint64_t live = pool_->liveBytes();
    if (budget_ != 0 && live + bytes > budget_) {
        return makeError(domain::platform, ErrorCode::insufficientMemory,
                         "超出 GLES 设备内存预算")
            .with("requested", std::to_string(bytes))
            .with("live", std::to_string(live))
            .with("budget", std::to_string(budget_));
    }
    return success();
}

Result<WritableLease> GlesAllocator::allocate(std::uint64_t sizeInBytes,
                                              Access access,
                                              NativeLayoutToken layout) {
    (void)layout;
    if (Status ok = checkBudget(sizeInBytes); !ok) return std::move(ok).error();
    BufferDescriptor descriptor;
    descriptor.byteSize = sizeInBytes;
    auto lease = pool_->acquireBuffer(descriptor);
    if (!lease) return lease;
    if (!contains(lease.value().descriptor().access, access)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "GLES 缓冲给不了请求的权限")
            .with("requested", describe(access))
            .with("granted", describe(lease.value().descriptor().access));
    }
    return lease;
}

Result<WritableLease> GlesAllocator::allocateImage(
    const ImageDescriptor& descriptor, Access access) {
    if (!descriptor.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "图像描述非法，不能分配");
    }
    const std::size_t perPixel =
        bytesPerPixel(descriptor.sample, descriptor.channels);
    if (perPixel == 0) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "GLES 分配器只分配交错排列的格式");
    }
    const std::uint64_t bytes = static_cast<std::uint64_t>(descriptor.width) *
        descriptor.height * perPixel;
    if (Status ok = checkBudget(bytes); !ok) return std::move(ok).error();
    auto lease = pool_->acquireImage(descriptor);
    if (!lease) return lease;
    // 授予的权限必须覆盖请求。GL 纹理给不了 hostMappable——读回要走
    // `glReadPixels`，那是一次真实的传输，不是一次映射。
    if (!contains(lease.value().descriptor().access, access)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "GLES 纹理给不了请求的权限")
            .with("requested", describe(access))
            .with("granted", describe(lease.value().descriptor().access));
    }
    return lease;
}

Result<Completion> GlesExecutor::trySubmit(std::function<Status()> work) {
    if (cancelled_) {
        return makeError(domain::platform, ErrorCode::cancelled,
                         "执行器已取消，不再接收任务");
    }
    if (!work) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "任务不能为空");
    }
    if (Status ok = work(); !ok) return std::move(ok).error();
    // 命令**已发出**，但 GPU 可能还在跑。这里给的立即就绪指的是"提交完成"，
    // 而等 GPU 是 `drain()` 的事——GLES provider 自己发布的是真 fence。
    return immediateCompletion();
}

Status GlesExecutor::drain() {
    if (api_->glFinish == nullptr) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "GL 入口表里没有 glFinish，无法确认 GPU 已排空");
    }
    api_->glFinish();
    return success();
}

}  // namespace pano::platforms::gles
