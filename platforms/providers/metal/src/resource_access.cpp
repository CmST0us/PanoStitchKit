#include "pano/platforms/metal/resource_access.hpp"

#include <cstring>
#include <utility>

#include "pano/platforms/metal/objc_runtime.hpp"

namespace pano::platforms::metal {
namespace {

class LinearImageView final : public MappedImageView {
    ImageDescriptor descriptor_; MetalResourcePool::LinearImage backing_;
    ResourceLease owner_;
public:
    LinearImageView(ImageDescriptor d,MetalResourcePool::LinearImage b,ResourceLease owner={})
        :descriptor_(d),backing_(b),owner_(std::move(owner)){}
    std::size_t planeCount() const noexcept override {return 1;}
    Result<Plane> plane(std::size_t i) const override {
        if(i)return makeError(domain::platform,ErrorCode::outOfBounds,"Linear image has one plane");
        return Plane{backing_.data,backing_.rowStride,descriptor_.width,descriptor_.height};
    }
    const ImageDescriptor& descriptor() const noexcept override {return descriptor_;}
};

class BufferView : public MappedBufferView {
public:
    BufferView(BufferDescriptor descriptor, std::uint8_t* data)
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

// 纹理不可映射的统一答复。写成一个函数是为了让这条理由只有一处措辞：
// 它会被问到四次（读、写、以及两个方向的误用），四处说法不一致会让人以为
// 是四种不同的情况。
Error textureIsNotMappable() {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 纹理不可 host 映射：MTLTexture 没有 contents，"
                     "读它只能 getBytes，那是一次拷贝。请用显式的 copyToHost");
}

std::size_t bytesPerPixelOf(const ImageDescriptor& descriptor) {
    const std::size_t channels =
        descriptor.channels == ChannelOrder::r          ? 1U
        : descriptor.channels == ChannelOrder::rg       ? 2U
        : descriptor.channels == ChannelOrder::rgb      ? 3U
                                                        : 4U;
    const std::size_t bits =
        descriptor.bitsPerSample == 0 ? 8U : descriptor.bitsPerSample;
    return channels * (bits / 8U);
}

// 一张面在 Metal 域上占几个平面。半平面两个，其余一个。
std::size_t planeCountOf(const ImageDescriptor& descriptor) noexcept {
    return descriptor.channels == ChannelOrder::yuv420SemiPlanar ? 2U : 1U;
}

// 某个平面那张**纹理**的尺寸与行字节数。
//
// 注意与 `MappedImageView::Plane` 的宽度不是一回事：那边色度平面报的是**亮度宽**
// （一行是 W/2 个样本对，报 W/2 会让按 `width × bytesPerPixel` 算行长的调用方少算
// 一半）。这里要的是纹理的真实宽度，因为 `getBytes:fromRegion:` 按纹素算。
struct PlaneGeometry {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::size_t rowBytes = 0;
};

PlaneGeometry planeGeometryOf(const ImageDescriptor& descriptor,
                              std::size_t plane) noexcept {
    if (descriptor.channels != ChannelOrder::yuv420SemiPlanar) {
        return {descriptor.width, descriptor.height,
                static_cast<std::size_t>(descriptor.width) *
                    bytesPerPixelOf(descriptor)};
    }
    const std::size_t sampleBytes =
        descriptor.sample == SampleType::unorm16 ? 2U : 1U;
    if (plane == 0U) {
        return {descriptor.width, descriptor.height,
                static_cast<std::size_t>(descriptor.width) * sampleBytes};
    }
    // 色度：半宽半高，两个分量——一行的字节数与亮度相同。
    return {descriptor.width / 2U, descriptor.height / 2U,
            static_cast<std::size_t>(descriptor.width) * sampleBytes};
}

}  // namespace

Result<std::unique_ptr<MappedImageView>> MetalResourceAccess::mapRead(
    const ImageSurface& surface) {
    if(!surface.valid()||!contains(surface.lease().access(),Access::hostMappable))return textureIsNotMappable();
    if(auto st=surface.ready().wait();!st)return std::move(st).error();
    auto backing=pool_->linearImage(surface.lease().descriptor(),surface.descriptor());
    if(!backing)return std::move(backing).error();
    return std::unique_ptr<MappedImageView>(new LinearImageView(surface.descriptor(),backing.value(),surface.lease()));
}

Result<std::unique_ptr<MappedImageView>> MetalResourceAccess::mapOutput(
    const WritableLease& lease, const ImageDescriptor& descriptor) {
    if(!lease.valid()||!contains(lease.descriptor().access,Access::hostMappable))return textureIsNotMappable();
    auto backing=pool_->linearImage(lease.descriptor(),descriptor);if(!backing)return std::move(backing).error();
    return std::unique_ptr<MappedImageView>(new LinearImageView(descriptor,backing.value()));
}

Result<std::unique_ptr<MappedBufferView>> MetalResourceAccess::mapReadBuffer(
    const BufferSurface& surface) {
    if (!surface.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "缓冲面无效");
    }
    if (!contains(surface.lease().access(), Access::hostMappable)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "该缓冲没有声明 hostMappable");
    }
    // 持有句柄不等于可以读：就绪性要单独确认。
    if (!surface.ready().ready()) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "缓冲尚未就绪，现在映射读到的内容未定义");
    }
    auto contents = pool_->bufferContents(surface.lease().descriptor());
    if (!contents) return std::move(contents).error();
    return std::unique_ptr<MappedBufferView>{
        new BufferView{surface.descriptor(), contents.value()}};
}

Result<std::unique_ptr<MappedBufferView>> MetalResourceAccess::mapOutputBuffer(
    const WritableLease& lease, const BufferDescriptor& descriptor) {
    if (!lease.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "写租约无效");
    }
    if (!contains(lease.descriptor().access, Access::deviceWrite) ||
        !contains(lease.descriptor().access, Access::hostMappable)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "该缓冲没有声明可写或不可映射");
    }
    if (!descriptor.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "缓冲描述非法");
    }
    if (descriptor.byteSize > lease.descriptor().sizeInBytes) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "缓冲描述超出该分配的字节数");
    }
    auto contents = pool_->bufferContents(lease.descriptor());
    if (!contents) return std::move(contents).error();
    return std::unique_ptr<MappedBufferView>{
        new BufferView{descriptor, contents.value()}};
}

Result<ResourceLease> MetalResourceAccess::copyToHost(
    const ImageSurface& source, const ImageDescriptor& descriptor,
    WritableLease destination) {
    if (source.descriptor().width != descriptor.width ||
        source.descriptor().height != descriptor.height ||
        source.descriptor().sample != descriptor.sample ||
        source.descriptor().channels != descriptor.channels) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "显式传输要求两端的图像描述一致");
    }
    if (source.domain() != kMetalDomain) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "源不在 Metal 域上");
    }
    // 目标域的校验**必须在等待就绪之前**。
    //
    // 主机池在查表时也会拒绝别的域的描述符，所以从"能不能读到错内容"看这条
    // 是重复的。但它拦在 `wait()` 前面：参数本来就错的调用不该先去 GPU 栅栏
    // 上阻塞，然后才发现目标压根不对。
    if (destination.descriptor().domain != domains::host) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "copyToHost 的目标必须位于 host 域");
    }
    if (!contains(source.lease().access(), Access::deviceCopySource)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "源资源不能作为复制源");
    }
    // 读之前先等就绪。GPU 还在写的时候 getBytes 读到的是半成品——
    // 而那不会报错，只会给出一帧坏画面。
    if (Status ready = source.ready().wait(); !ready) {
        return std::move(ready).error();
    }

    // 目标在主机域，本对象解析不了它——交给主机侧的 access。
    auto target = hostAccess_->mapOutput(destination, descriptor);
    if (!target) return std::move(target).error();

    // **逐平面读回。** 半平面（P010）在这个域上是两张纹理，见
    // `resource_pool.hpp` 的抬头；只读平面 0 会让色度整段是未初始化内存，
    // 而那不报错——成片上是一片洋红。
    const std::size_t planes = planeCountOf(descriptor);
    if (target.value()->planeCount() < planes) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "主机侧的目标平面数少于源")
            .with("source", std::to_string(planes))
            .with("destination", std::to_string(target.value()->planeCount()));
    }
    for (std::size_t index = 0; index < planes; ++index) {
        auto texture = pool_->textureFor(source.lease().descriptor(), index);
        if (!texture) return std::move(texture).error();
        auto plane = target.value()->plane(index);
        if (!plane) return std::move(plane).error();
        const PlaneGeometry geometry = planeGeometryOf(descriptor, index);
        if (geometry.rowBytes > plane.value().rowStride) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "主机侧的行跨度装不下这个平面的一行");
        }
        const MtlRegion region{{0U, 0U, 0U},
                               {geometry.width, geometry.height, 1U}};
        pool_->runtimeForTransfer().send<void>(
            texture.value(), "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
            plane.value().data, plane.value().rowStride, region,
            static_cast<std::size_t>(0));
        ++transfers_;
        bytes_ += static_cast<std::uint64_t>(geometry.rowBytes) * geometry.height;
    }

    target.value().reset();
    return std::move(destination).publish(Completion{});
}

Status MetalResourceAccess::uploadBufferFromHost(
    const BufferSurface& source, const WritableLease& destination,
    const BufferDescriptor& descriptor) {
    if (source.domain() != domains::host) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "上传的源必须在 host 域");
    }
    if (destination.descriptor().domain != kMetalDomain) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "上传的目标必须在 Metal 域");
    }
    if (source.descriptor().byteSize != descriptor.byteSize ||
        source.descriptor().elementStride != descriptor.elementStride) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "上传要求两端的缓冲描述一致");
    }
    // **Metal 的缓冲可主机映射**（纹理不可），所以这一条不需要 blit：直接映射
    // 目标再拷。把两者合成一个"能不能映射"的布尔会在其中一侧上错。
    auto readable = hostAccess_->mapReadBuffer(source);
    if (!readable) return std::move(readable).error();
    auto writable = mapOutputBuffer(destination, descriptor);
    if (!writable) return std::move(writable).error();
    std::memcpy(writable.value()->data(), readable.value()->data(),
                descriptor.byteSize);
    ++transfers_;
    bytes_ += descriptor.byteSize;
    return success();
}

Status MetalResourceAccess::uploadFromHost(const ImageSurface& source,
                                           const WritableLease& destination,
                                           const ImageDescriptor& descriptor) {
    if (source.domain() != domains::host) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "上传的源必须在 host 域");
    }
    if (destination.descriptor().domain != kMetalDomain) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "上传的目标必须在 Metal 域");
    }
    if (source.descriptor().width != descriptor.width ||
        source.descriptor().height != descriptor.height ||
        source.descriptor().sample != descriptor.sample ||
        source.descriptor().channels != descriptor.channels) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "上传要求两端的图像描述一致");
    }
    auto view = hostAccess_->mapRead(source);
    if (!view) return std::move(view).error();

    // 与 `copyToHost` 对称：半平面要逐平面上传。
    const std::size_t planes = planeCountOf(descriptor);
    if (view.value()->planeCount() < planes) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "主机侧的源平面数少于目标")
            .with("destination", std::to_string(planes))
            .with("source", std::to_string(view.value()->planeCount()));
    }
    for (std::size_t index = 0; index < planes; ++index) {
        auto plane = view.value()->plane(index);
        if (!plane) return std::move(plane).error();
        auto texture = pool_->textureFor(destination.descriptor(), index);
        if (!texture) return std::move(texture).error();
        const PlaneGeometry geometry = planeGeometryOf(descriptor, index);
        if (geometry.rowBytes > plane.value().rowStride) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "主机侧的行跨度装不下这个平面的一行");
        }
        const MtlRegion region{{0U, 0U, 0U},
                               {geometry.width, geometry.height, 1U}};
        pool_->runtimeForTransfer().send<void>(
            texture.value(), "replaceRegion:mipmapLevel:withBytes:bytesPerRow:",
            region, static_cast<std::size_t>(0), plane.value().data,
            plane.value().rowStride);
        ++transfers_;
        bytes_ += static_cast<std::uint64_t>(geometry.rowBytes) * geometry.height;
    }
    return success();
}

}  // namespace pano::platforms::metal
