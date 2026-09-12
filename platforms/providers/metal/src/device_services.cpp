#include "pano/platforms/metal/device_services.hpp"

namespace pano::platforms::metal {

Status MetalAllocator::checkBudget(std::uint64_t bytes) const {
    // 与主机分配器逐字相同的语义：预算是硬上限，比的是**当前在用**的字节。
    const std::uint64_t live = pool_->liveBytes();
    if (budget_ != 0 && live + bytes > budget_) {
        return makeError(domain::platform, ErrorCode::insufficientMemory,
                         "超出 Metal 设备内存预算")
            .with("requested", std::to_string(bytes))
            .with("live", std::to_string(live))
            .with("budget", std::to_string(budget_));
    }
    return success();
}

Result<WritableLease> MetalAllocator::allocate(std::uint64_t sizeInBytes,
                                              Access access,
                                              NativeLayoutToken layout) {
    (void)layout;
    // 缓冲**可以**映射（shared 存储有 contents），纹理不行。所以按字节分配时
    // 才可能满足 hostMappable；下面的 allocateImage 要求这一位时必须拒绝。
    if (Status ok = checkBudget(sizeInBytes); !ok) return std::move(ok).error();
    BufferDescriptor descriptor;
    descriptor.byteSize = sizeInBytes;
    auto lease = pool_->acquireBuffer(descriptor);
    if (!lease) return lease;
    if (!contains(lease.value().descriptor().access, access)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "Metal 缓冲给不了请求的权限")
            .with("requested", describe(access))
            .with("granted", describe(lease.value().descriptor().access));
    }
    return lease;
}

Result<WritableLease> MetalAllocator::allocateImage(
    const ImageDescriptor& descriptor, Access access) {
    if (!descriptor.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "图像描述非法，不能分配");
    }
    // **字节数只有一处算法**（`pano::imageByteSize`）。这里曾经用
    // `bytesPerPixel`，而它对平面格式返回 0——于是半平面被这个分配器拒掉，
    // 而池明明装得下。那条拒绝的措辞（"只分配交错排列的格式"）还把人引向池。
    const std::uint64_t bytes = imageByteSize(descriptor);
    if (bytes == 0) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "Metal 分配器算不出这个描述符的字节数")
            .with("descriptor", descriptor.describe());
    }
    if (Status ok = checkBudget(bytes); !ok) return std::move(ok).error();
    auto lease = pool_->acquireImage(descriptor);
    if (!lease) return lease;
    // **检查授予的权限覆盖了请求。** 纹理给不了 hostMappable（见资源池里的
    // `kTextureAccess`），而调用方要是按"能映射"往下走，拿到的会是一个无法
    // 映射的对象——那在 Metal 那边不一定报错，可能只是读到别的东西。
    if (!contains(lease.value().descriptor().access, access)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "Metal 纹理给不了请求的权限")
            .with("requested", describe(access))
            .with("granted", describe(lease.value().descriptor().access));
    }
    return lease;
}

Result<Completion> MetalExecutor::trySubmit(std::function<Status()> work) {
    if (cancelled_) {
        return makeError(domain::platform, ErrorCode::cancelled,
                         "执行器已取消，不再接收任务");
    }
    if (!work) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "任务不能为空");
    }
    // 同步执行：失败作为**错误**返回，而不是塞进一个 failed 的 Completion
    // 然后让返回值看起来成功。
    if (Status ok = work(); !ok) return std::move(ok).error();
    return immediateCompletion();
}

}  // namespace pano::platforms::metal
