#include "pano/platforms/host/resource_access.hpp"

#include <algorithm>
#include <cstring>
#include <string>

#include "pano/platforms/host/image_view.hpp"

namespace pano::platforms::host {
namespace {

class PoolImageView : public MappedImageView {
public:
    PoolImageView(ImageDescriptor descriptor, std::uint8_t* data,
                  std::size_t rowStride,
                  HostResourcePool::PlaneLayout second = {})
        : descriptor_(descriptor),
          data_(data),
          rowStride_(rowStride),
          second_(second) {}

    std::size_t planeCount() const noexcept override {
        return second_.height == 0U ? 1U : 2U;
    }
    Result<Plane> plane(std::size_t index) const override {
        if (index == 0U) {
            return Plane{data_, rowStride_, descriptor_.width,
                         descriptor_.height};
        }
        // 半平面的第二个平面：色度，半高，与亮度同宽的字节数。
        //
        // **宽度报的是亮度宽**，因为一行色度是 W/2 个样本对——按"色度宽 W/2"
        // 报会让按 `width * bytesPerPixel` 算行长的调用方少算一半。
        if (index == 1U && second_.height != 0U) {
            return Plane{data_ + second_.offset, second_.rowStride,
                         descriptor_.width, second_.height};
        }
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "这个格式没有第 " + std::to_string(index) + " 个平面");
    }
    const ImageDescriptor& descriptor() const noexcept override {
        return descriptor_;
    }

private:
    ImageDescriptor descriptor_;
    std::uint8_t* data_ = nullptr;
    std::size_t rowStride_ = 0;
    HostResourcePool::PlaneLayout second_;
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

// 写租约的公共校验。与 requireMappable 的区别只有一处而它很关键：
// **不看 ready()**。就绪性说的是"内容何时可读"，而这块内存的内容正要由调用方
// 产生；在这里等就绪等于等自己。
Status requireWritable(const WritableLease& lease) {
    if (!lease.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "写租约无效");
    }
    if (!contains(lease.descriptor().access, Access::deviceWrite)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "该输出资源没有声明可写");
    }
    if (!contains(lease.descriptor().access, Access::hostMappable)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "该输出资源没有声明 hostMappable");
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
    auto second = pool_->secondPlaneFor(surface.lease().descriptor());
    if (!second) return std::move(second).error();
    return std::unique_ptr<MappedImageView>{
        new PoolImageView{surface.descriptor(), bytes.value().data(),
                          stride.value(), second.value()}};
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

Result<std::unique_ptr<MappedImageView>> HostResourceAccess::mapOutput(
    const WritableLease& lease, const ImageDescriptor& descriptor) {
    if (Status ok = requireWritable(lease); !ok) {
        return std::move(ok).error();
    }
    const ResourceDescriptor& resource = lease.descriptor();
    auto stride = pool_->rowStrideFor(resource);
    if (!stride) return std::move(stride).error();
    // 描述与分配必须对得上。写租约只知道字节数，图像描述来自调用方——两者
    // 分属不同来源，所以这里要真的比一次；相信调用方等于把越界写当成正常路径。
    // 半平面的字节数不是 stride × height：还有半高的色度平面。按交错格式的
    // 公式去校验会**低估**，于是一个更大的描述也能通过。
    const std::size_t perPixel =
        bytesPerPixel(descriptor.sample, descriptor.channels);
    std::uint64_t required = 0;
    if (descriptor.channels == ChannelOrder::yuv420SemiPlanar) {
        const std::size_t sampleBytes =
            descriptor.sample == SampleType::unorm16 ? 2U : 1U;
        const std::size_t lumaRow =
            static_cast<std::size_t>(descriptor.width) * sampleBytes;
        if (lumaRow > stride.value()) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "图像描述的亮度行宽超出该分配的行跨度");
        }
        required = static_cast<std::uint64_t>(stride.value()) *
                descriptor.height +
            static_cast<std::uint64_t>(lumaRow) * (descriptor.height / 2U);
    } else {
        const std::size_t rowBytes =
            static_cast<std::size_t>(descriptor.width) * perPixel;
        if (rowBytes > stride.value()) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "图像描述的行宽超出该分配的行跨度");
        }
        required =
            static_cast<std::uint64_t>(stride.value()) * descriptor.height;
    }
    if (required > resource.sizeInBytes) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "图像描述超出该分配的字节数");
    }
    auto bytes = pool_->bytesFor(resource);
    if (!bytes) return std::move(bytes).error();
    auto second = pool_->secondPlaneFor(resource);
    if (!second) return std::move(second).error();
    return std::unique_ptr<MappedImageView>{
        new PoolImageView{descriptor, bytes.value().data(), stride.value(),
                          second.value()}};
}

Result<std::unique_ptr<MappedBufferView>> HostResourceAccess::mapOutputBuffer(
    const WritableLease& lease, const BufferDescriptor& descriptor) {
    if (Status ok = requireWritable(lease); !ok) {
        return std::move(ok).error();
    }
    if (!descriptor.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "缓冲描述非法");
    }
    if (descriptor.byteSize > lease.descriptor().sizeInBytes) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "缓冲描述超出该分配的字节数");
    }
    auto bytes = pool_->bytesFor(lease.descriptor());
    if (!bytes) return std::move(bytes).error();
    return std::unique_ptr<MappedBufferView>{
        new PoolBufferView{descriptor, bytes.value().data()}};
}

Result<ResourceLease> HostResourceAccess::copyToHost(
    const ImageSurface& source, const ImageDescriptor& descriptor,
    WritableLease destination) {
    if (source.descriptor().width != descriptor.width ||
        source.descriptor().height != descriptor.height ||
        source.descriptor().sample != descriptor.sample ||
        source.descriptor().channels != descriptor.channels) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "显式传输要求两端的图像描述一致");
    }
    auto readable = mapRead(source);
    if (!readable) return std::move(readable).error();
    auto writable = mapOutput(destination, descriptor);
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
    writable.value().reset();
    return std::move(destination).publish(Completion{});
}

Status HostResourceAccess::uploadFromHost(const ImageSurface& source,
                                         const WritableLease& destination,
                                         const ImageDescriptor& descriptor) {
    if (source.descriptor().width != descriptor.width ||
        source.descriptor().height != descriptor.height ||
        source.descriptor().sample != descriptor.sample ||
        source.descriptor().channels != descriptor.channels) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "上传要求两端的图像描述一致");
    }
    auto readable = mapRead(source);
    if (!readable) return std::move(readable).error();
    auto writable = mapOutput(destination, descriptor);
    if (!writable) return std::move(writable).error();
    auto from = readable.value()->plane(0U);
    if (!from) return std::move(from).error();
    auto to = writable.value()->plane(0U);
    if (!to) return std::move(to).error();

    const std::size_t rowBytes = static_cast<std::size_t>(descriptor.width) *
        bytesPerPixel(descriptor.sample, descriptor.channels);
    for (std::uint32_t row = 0; row < descriptor.height; ++row) {
        std::memcpy(to.value().data + row * to.value().rowStride,
                    from.value().data + row * from.value().rowStride, rowBytes);
    }
    // 同域拷贝也是拷贝。见 `copyToHost` 里同一句。
    ++transfers_;
    bytes_ += static_cast<std::uint64_t>(rowBytes) * descriptor.height;
    return success();
}

Status HostResourceAccess::uploadBufferFromHost(
    const BufferSurface& source, const WritableLease& destination,
    const BufferDescriptor& descriptor) {
    if (source.descriptor().byteSize != descriptor.byteSize ||
        source.descriptor().elementStride != descriptor.elementStride) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "上传要求两端的缓冲描述一致");
    }
    auto readable = mapReadBuffer(source);
    if (!readable) return std::move(readable).error();
    auto writable = mapOutputBuffer(destination, descriptor);
    if (!writable) return std::move(writable).error();
    std::memcpy(writable.value()->data(), readable.value()->data(),
                descriptor.byteSize);
    ++transfers_;
    bytes_ += descriptor.byteSize;
    return success();
}

}  // namespace pano::platforms::host
