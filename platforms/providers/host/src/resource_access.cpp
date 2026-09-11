#include "pano/platforms/host/resource_access.hpp"

#include <algorithm>
#include <cstring>

#include "pano/platforms/host/image_view.hpp"

namespace pano::platforms::host {
namespace {

class PoolImageView : public MappedImageView {
public:
    PoolImageView(ImageDescriptor descriptor, std::uint8_t* data,
                  std::size_t rowStride)
        : descriptor_(descriptor), data_(data), rowStride_(rowStride) {}

    std::size_t planeCount() const noexcept override { return 1U; }
    Result<Plane> plane(std::size_t index) const override {
        if (index != 0U) {
            return makeError(domain::platform, ErrorCode::outOfBounds,
                             "交错格式只有一个平面");
        }
        return Plane{data_, rowStride_, descriptor_.width, descriptor_.height};
    }
    const ImageDescriptor& descriptor() const noexcept override {
        return descriptor_;
    }

private:
    ImageDescriptor descriptor_;
    std::uint8_t* data_ = nullptr;
    std::size_t rowStride_ = 0;
};

class PoolBufferView : public MappedBufferView {
public:
    PoolBufferView(BufferDescriptor descriptor, std::uint8_t* data)
        : descriptor_(descriptor), data_(data) {}

    std::uint8_t* data() const noexcept override { return data_; }
    std::uint64_t byteSize() const noexcept override {
        return descriptor_.byteSize;
    }
    const BufferDescriptor& descriptor() const noexcept override {
        return descriptor_;
    }

private:
    BufferDescriptor descriptor_;
    std::uint8_t* data_ = nullptr;
};

Status requireMappable(const ResourceLease& lease) {
    if (!lease.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "租约无效");
    }
    // **先看声明，再看域。** 一个域即使是主机域，资源也可能没有声明可映射；
    // 按域推导可映射性正是 access.hpp 反对的那种合并。
    if (!contains(lease.access(), Access::hostMappable)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "该资源没有声明 hostMappable");
    }
    // 持有句柄不等于可以读：就绪性要单独确认。
    if (!lease.ready().ready()) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "资源尚未就绪，现在映射读到的内容未定义");
    }
    return success();
}

}  // namespace

Result<std::unique_ptr<MappedImageView>> HostResourceAccess::mapRead(
    const ImageSurface& surface) {
    if (Status ok = requireMappable(surface.lease()); !ok) {
        return std::move(ok).error();
    }
    auto bytes = pool_->bytesFor(surface.lease().descriptor());
    if (!bytes) return std::move(bytes).error();
    auto stride = pool_->rowStrideFor(surface.lease().descriptor());
    if (!stride) return std::move(stride).error();
    return std::unique_ptr<MappedImageView>{new PoolImageView{
        surface.descriptor(), bytes.value().data(), stride.value()}};
}

Result<std::unique_ptr<MappedImageView>> HostResourceAccess::mapWrite(
    const ImageSurface& surface) {
    if (!contains(surface.lease().access(), Access::deviceWrite)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "该资源没有声明可写");
    }
    return mapRead(surface);
}

Result<std::unique_ptr<MappedBufferView>> HostResourceAccess::mapReadBuffer(
    const BufferSurface& surface) {
    if (Status ok = requireMappable(surface.lease()); !ok) {
        return std::move(ok).error();
    }
    auto bytes = pool_->bytesFor(surface.lease().descriptor());
    if (!bytes) return std::move(bytes).error();
    return std::unique_ptr<MappedBufferView>{
        new PoolBufferView{surface.descriptor(), bytes.value().data()}};
}

Result<std::unique_ptr<MappedBufferView>> HostResourceAccess::mapWriteBuffer(
    const BufferSurface& surface) {
    if (!contains(surface.lease().access(), Access::deviceWrite)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "该缓冲没有声明可写");
    }
    return mapReadBuffer(surface);
}

Result<Completion> HostResourceAccess::copyToHost(
    const ImageSurface& source, const ImageSurface& destination) {
    if (source.descriptor().width != destination.descriptor().width ||
        source.descriptor().height != destination.descriptor().height ||
        source.descriptor().sample != destination.descriptor().sample ||
        source.descriptor().channels != destination.descriptor().channels) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "显式传输要求两端的图像描述一致");
    }
    auto readable = mapRead(source);
    if (!readable) return std::move(readable).error();
    auto writable = mapWrite(destination);
    if (!writable) return std::move(writable).error();
    auto from = readable.value()->plane(0U);
    if (!from) return std::move(from).error();
    auto to = writable.value()->plane(0U);
    if (!to) return std::move(to).error();

    const std::size_t rowBytes =
        static_cast<std::size_t>(source.descriptor().width) *
        bytesPerPixel(source.descriptor().sample, source.descriptor().channels);
    for (std::uint32_t row = 0; row < source.descriptor().height; ++row) {
        std::memcpy(to.value().data + row * to.value().rowStride,
                    from.value().data + row * from.value().rowStride, rowBytes);
    }
    // 同域拷贝也是拷贝：照样计数，否则传输预算会失真。
    ++transfers_;
    bytes_ += static_cast<std::uint64_t>(rowBytes) * source.descriptor().height;
    return Completion{};
}

}  // namespace pano::platforms::host
