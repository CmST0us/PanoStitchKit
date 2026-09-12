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

// —— DomainTransfer ——

Result<DomainTransfer> DomainTransfer::create(const DeviceServicesSet& services,
                                             BackendDeviceID hostDevice) {
    // 主机那一侧现在就核对：它是每条跨域路径的中转站，缺了它之后每一次搬运都会
    // 在同一个地方失败，而那时诊断指向的是某一个 stage。
    auto hostServices = services.forDevice(hostDevice);
    if (!hostServices) return std::move(hostServices).error();
    auto hostAccess = services.accessFor(hostDevice);
    if (!hostAccess) return std::move(hostAccess).error();
    return DomainTransfer{services, hostDevice};
}

Status DomainTransfer::mapDomain(ResourceDomainID domain,
                                BackendDeviceID device) {
    if (!domain.valid() || !device.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "登记域与设备的对应关系时两者都必须有效");
    }
    for (auto& entry : domains_) {
        if (entry.first != domain) continue;
        if (entry.second == device) return success();
        // 同一个域对上两台设备说明计划本身矛盾，或者这里被填了两次不同的值。
        // 如实拒绝：取其中一个会让回读落到另一台设备上。
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "同一个域登记了两台不同的设备")
            .with("domain", std::string{domain.name()})
            .with("first", std::to_string(entry.second.value()))
            .with("second", std::to_string(device.value()));
    }
    domains_.emplace_back(domain, device);
    return success();
}

Result<ResourceAccess*> DomainTransfer::accessForDomain(
    ResourceDomainID domain) const {
    if (domain == domains::host) return services_->accessFor(hostDevice_);
    for (const auto& entry : domains_) {
        if (entry.first == domain) return services_->accessFor(entry.second);
    }
    return makeError(domain::platform, ErrorCode::unsupported,
                     "没有登记这个域由哪台设备服务")
        .with("domain", std::string{domain.name()});
}

Result<ImageSurface> DomainTransfer::toHost(const ImageSurface& source) {
    auto hostServices = services_->forDevice(hostDevice_);
    if (!hostServices) return std::move(hostServices).error();
    auto access = accessForDomain(source.domain());
    if (!access) return std::move(access).error();
    const ImageDescriptor& descriptor = source.descriptor();
    auto lease =
        hostServices.value()->allocator().allocateImage(descriptor, kStageAccess);
    if (!lease) return std::move(lease).error();
    auto copied = access.value()->copyToHost(source, descriptor,
                                             std::move(lease).value());
    if (!copied) return std::move(copied).error();
    movedBytes_ += static_cast<std::uint64_t>(descriptor.height) *
        bytesPerPixel(descriptor.sample, descriptor.channels) * descriptor.width;
    return ImageSurface{descriptor, std::move(copied).value()};
}

Result<ImageSurface> DomainTransfer::image(const ImageSurface& source,
                                          BackendDeviceID targetDevice,
                                          ResourceDomainID targetDomain) {
    if (!source.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "要搬的面无效");
    }
    // 同域原样返回。**这一条要在最前面**：否则每一步都会付一次全尺寸的拷贝，
    // 而单域的计划本来一次都不需要。
    if (source.domain() == targetDomain) return source;

    // 目标是主机域：一次回读。
    if (targetDomain == domains::host) return toHost(source);

    // 源不在主机域：先回读，再上传。设备到设备走两步，见抬头。
    ImageSurface staged = source;
    if (source.domain() != domains::host) {
        auto downloaded = toHost(source);
        if (!downloaded) return std::move(downloaded).error();
        staged = std::move(downloaded).value();
    }
    auto targetServices = services_->forDevice(targetDevice);
    if (!targetServices) return std::move(targetServices).error();
    auto targetAccess = services_->accessFor(targetDevice);
    if (!targetAccess) return std::move(targetAccess).error();
    // (设备, 域) 这一对来自计划，不在这里第二次判断——分配器不报告自己的域，
    // 而"这台设备服务哪个域"是装配与计划的事实。搬完之后面自己带的域就是证据：
    // 不符时下一步的适配会如实拒绝。
    const ImageDescriptor& descriptor = staged.descriptor();
    auto lease = targetServices.value()->allocator().allocateImage(descriptor,
                                                                  kTargetAccess);
    if (!lease) return std::move(lease).error();
    if (Status ok = targetAccess.value()->uploadFromHost(staged, lease.value(),
                                                         descriptor);
        !ok) {
        return std::move(ok).error();
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    // **后置条件**：搬完之后面自己带的域必须就是要的那个。不符说明 (设备, 域) 这
    // 一对填错了，而那一步的代价是下一步的适配拒绝，诊断指向那一步而不是这里。
    if (published.value().domain() != targetDomain) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "搬过去的面不在要求的域上：设备与域的对应关系填错了")
            .with("device", std::to_string(targetDevice.value()))
            .with("wanted", std::string{targetDomain.name()})
            .with("actual", std::string{published.value().domain().name()});
    }
    movedBytes_ += static_cast<std::uint64_t>(descriptor.height) *
        bytesPerPixel(descriptor.sample, descriptor.channels) * descriptor.width;
    return ImageSurface{descriptor, std::move(published).value()};
}

Result<BufferSurface> DomainTransfer::buffer(const BufferSurface& source,
                                            BackendDeviceID targetDevice,
                                            ResourceDomainID targetDomain) {
    if (!source.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "要搬的缓冲无效");
    }
    if (source.domain() == targetDomain) return source;

    // 设备 → 主机：映射源缓冲再拷进一块主机缓冲。
    //
    // **这条路不是每个域都有。** Metal 的缓冲可主机映射，GLES 的不行
    // （`interop.hpp` 的抬头把这件事写成了"可映射性对纹理与缓冲是两件事"）。
    // 映射失败时如实报出来，而不是悄悄给一块零。
    if (targetDomain == domains::host) {
        auto access = accessForDomain(source.domain());
        if (!access) return std::move(access).error();
        auto hostServices = services_->forDevice(hostDevice_);
        if (!hostServices) return std::move(hostServices).error();
        auto hostAccess = services_->accessFor(hostDevice_);
        if (!hostAccess) return std::move(hostAccess).error();
        auto view = access.value()->mapReadBuffer(source);
        if (!view) {
            return std::move(view).error().with(
                "from", std::string{source.domain().name()});
        }
        const BufferDescriptor& descriptor = source.descriptor();
        auto lease = hostServices.value()->allocator().allocate(
            descriptor.byteSize, kStageAccess);
        if (!lease) return std::move(lease).error();
        {
            auto target =
                hostAccess.value()->mapOutputBuffer(lease.value(), descriptor);
            if (!target) return std::move(target).error();
            std::memcpy(target.value()->data(), view.value()->data(),
                        static_cast<std::size_t>(descriptor.byteSize));
        }
        auto published = std::move(lease).value().publish(Completion{});
        if (!published) return std::move(published).error();
        movedBytes_ += descriptor.byteSize;
        return BufferSurface{descriptor, std::move(published).value()};
    }

    // 设备 → 设备：没有实现。两个设备域之间的缓冲直连需要各自的互操作，而这条链
    // 上没有这种边（网格从主机来、被一到两个设备域消费）。如实拒绝，不要用一条
    // 看似通用的实现掩盖"没人验过"。
    if (source.domain() != domains::host) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "缓冲在两个设备域之间没有直连搬运")
            .with("from", std::string{source.domain().name()})
            .with("to", std::string{targetDomain.name()});
    }
    auto targetServices = services_->forDevice(targetDevice);
    if (!targetServices) return std::move(targetServices).error();
    auto targetAccess = services_->accessFor(targetDevice);
    if (!targetAccess) return std::move(targetAccess).error();
    const BufferDescriptor& descriptor = source.descriptor();
    auto lease = targetServices.value()->allocator().allocate(descriptor.byteSize,
                                                             kTargetAccess);
    if (!lease) return std::move(lease).error();
    if (Status ok = targetAccess.value()->uploadBufferFromHost(
            source, lease.value(), descriptor);
        !ok) {
        return std::move(ok).error();
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    movedBytes_ += descriptor.byteSize;
    return BufferSurface{descriptor, std::move(published).value()};
}

}  // namespace pano
