#include "pano/platform/upload.hpp"

#include <cstring>
#include <string>

namespace pano {
namespace {

// 主机中转面要能映射（写进去）、能当复制源（交给目标域）。**不要多请求**：
// 多请求一位就可能被某个域如实拒绝，而那一位根本用不上。
constexpr Access kStageAccess = Access::hostMappable | Access::deviceCopySource;
// 目标面要设备可读写、能当复制目标。**不请求 `hostMappable`**：Metal 的纹理与
// GLES 的缓冲都给不了它，而上传并不需要它——机制由目标域自己选。
constexpr Access kTargetAccess =
    Access::deviceRead | Access::deviceWrite | Access::deviceCopyTarget;

Error sizeError(std::string what) {
    return makeError(domain::platform, ErrorCode::invalidArgument,
                     std::move(what));
}

}  // namespace

Result<DomainUploader> DomainUploader::create(const DeviceServicesSet& services,
                                             BackendDeviceID hostDevice,
                                             BackendDeviceID targetDevice) {
    auto hostServices = services.forDevice(hostDevice);
    if (!hostServices) return std::move(hostServices).error();
    auto hostAccess = services.accessFor(hostDevice);
    if (!hostAccess) return std::move(hostAccess).error();
    auto targetServices = services.forDevice(targetDevice);
    if (!targetServices) return std::move(targetServices).error();
    auto targetAccess = services.accessFor(targetDevice);
    if (!targetAccess) return std::move(targetAccess).error();
    return DomainUploader{*hostServices.value(), *hostAccess.value(),
                          *targetServices.value(), *targetAccess.value(),
                          targetDevice};
}

Result<ImageSurface> DomainUploader::stageImage(
    const ImageDescriptor& descriptor, std::span<const std::byte> bytes,
    std::size_t sourceRowStride) const {
    const std::size_t perPixel =
        bytesPerPixel(descriptor.sample, descriptor.channels);
    if (perPixel == 0U) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "只能上传交错排列的格式");
    }
    const std::size_t rowBytes =
        static_cast<std::size_t>(descriptor.width) * perPixel;
    const std::size_t stride = sourceRowStride == 0U ? rowBytes : sourceRowStride;
    if (stride < rowBytes) {
        return sizeError("源的行跨度小于一行像素")
            .with("stride", std::to_string(stride))
            .with("rowBytes", std::to_string(rowBytes));
    }
    // **最后一行不要求带 padding。** 要求 stride × height 会把一块刚好装得下
    // 像素的紧密缓冲判成太小，而那正是最常见的情形。
    const std::size_t needed =
        descriptor.height == 0U
            ? 0U
            : stride * (static_cast<std::size_t>(descriptor.height) - 1U) +
                  rowBytes;
    if (bytes.size() < needed) {
        return sizeError("上传的源字节不够一整张图")
            .with("expected", std::to_string(needed))
            .with("actual", std::to_string(bytes.size()));
    }

    auto lease = hostServices_->allocator().allocateImage(descriptor,
                                                          kStageAccess);
    if (!lease) return std::move(lease).error();
    {
        auto view = hostAccess_->mapOutput(lease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        // 逐行：两端的行跨度都可能带 padding，一次整块拷会把 padding 当像素搬。
        for (std::uint32_t row = 0; row < descriptor.height; ++row) {
            std::memcpy(plane.value().data + row * plane.value().rowStride,
                        bytes.data() + static_cast<std::size_t>(row) * stride,
                        rowBytes);
        }
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor, std::move(published).value()};
}

Result<ImageSurface> DomainUploader::image(const ImageDescriptor& descriptor,
                                           std::span<const std::byte> bytes,
                                           std::size_t sourceRowStride) const {
    auto staged = stageImage(descriptor, bytes, sourceRowStride);
    if (!staged) return std::move(staged).error();
    auto lease = targetServices_->allocator().allocateImage(descriptor,
                                                            kTargetAccess);
    if (!lease) return std::move(lease).error();
    if (Status ok = targetAccess_->uploadFromHost(staged.value(), lease.value(),
                                                  descriptor);
        !ok) {
        return std::move(ok).error();
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor, std::move(published).value()};
}

Result<BufferSurface> DomainUploader::stageBuffer(
    const BufferDescriptor& descriptor, std::span<const std::byte> bytes) const {
    if (bytes.size() != descriptor.byteSize) {
        return sizeError("上传的缓冲字节数与描述不符")
            .with("expected", std::to_string(descriptor.byteSize))
            .with("actual", std::to_string(bytes.size()));
    }
    auto lease =
        hostServices_->allocator().allocate(descriptor.byteSize, kStageAccess);
    if (!lease) return std::move(lease).error();
    {
        auto view = hostAccess_->mapOutputBuffer(lease.value(), descriptor);
        if (!view) return std::move(view).error();
        std::memcpy(view.value()->data(), bytes.data(), bytes.size());
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return BufferSurface{descriptor, std::move(published).value()};
}

Result<BufferSurface> DomainUploader::buffer(
    const BufferDescriptor& descriptor, std::span<const std::byte> bytes) const {
    auto staged = stageBuffer(descriptor, bytes);
    if (!staged) return std::move(staged).error();
    auto lease = targetServices_->allocator().allocate(descriptor.byteSize,
                                                       kTargetAccess);
    if (!lease) return std::move(lease).error();
    if (Status ok = targetAccess_->uploadBufferFromHost(
            staged.value(), lease.value(), descriptor);
        !ok) {
        return std::move(ok).error();
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return BufferSurface{descriptor, std::move(published).value()};
}

}  // namespace pano
