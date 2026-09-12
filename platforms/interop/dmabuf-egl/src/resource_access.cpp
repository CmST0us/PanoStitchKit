#include "pano/interop/dmabuf/resource_access.hpp"

#include <cstring>
#include <utility>

namespace pano::interop::dmabuf {
namespace {

// 一次映射的生存期。**析构时先 endCpuAccess 再 munmap**——顺序反了的话
// SYNC 发给一个已经解除映射的缓冲。
class HeapImageView : public MappedImageView {
public:
    HeapImageView(ImageDescriptor descriptor, HeapMapping mapping,
                  std::size_t rowStride, std::size_t* syncs)
        : descriptor_(descriptor),
          mapping_(std::move(mapping)),
          rowStride_(rowStride),
          syncs_(syncs) {}

    ~HeapImageView() override {
        if (Status ok = mapping_.endCpuAccess(); ok && syncs_ != nullptr) {
            ++(*syncs_);
        }
    }

    std::size_t planeCount() const noexcept override { return 1U; }
    Result<Plane> plane(std::size_t index) const override {
        if (index != 0U) {
            return makeError(domain::platform, ErrorCode::outOfBounds,
                             "这个视图只有一个平面");
        }
        return Plane{const_cast<std::uint8_t*>(mapping_.data()), rowStride_,
                     descriptor_.width, descriptor_.height};
    }
    const ImageDescriptor& descriptor() const noexcept override {
        return descriptor_;
    }

private:
    ImageDescriptor descriptor_;
    HeapMapping mapping_;
    std::size_t rowStride_ = 0;
    std::size_t* syncs_ = nullptr;
};

Result<std::unique_ptr<MappedImageView>> mapImage(
    DmaBufResourcePool& pool, const ResourceDescriptor& resource,
    const ImageDescriptor& descriptor, std::size_t* syncs) {
    auto image = pool.imageFor(resource);
    if (!image) return std::move(image).error();
    // 描述与分配必须对得上。行跨度来自堆布局，所以这里比的是
    // "逻辑行宽 ≤ 堆的行跨度"，不是相等——堆几乎总是带 padding。
    const std::size_t perPixel =
        descriptor.channels == ChannelOrder::yuv420SemiPlanar
            ? (descriptor.sample == SampleType::unorm16 ? 2U : 1U)
            : 4U;
    const std::size_t rowBytes =
        static_cast<std::size_t>(descriptor.width) * perPixel;
    if (descriptor.width > image.value().width ||
        descriptor.height > image.value().height ||
        rowBytes > image.value().strideBytes) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "图像描述超出这块 DMA-BUF 的尺寸");
    }
    auto mapping = HeapMapping::map(image.value());
    if (!mapping) return std::move(mapping).error();
    // **SYNC 在映射之后、读写之前。** 没有它 CPU 读到的可能是旧缓存行，
    // 而那不会报错，只会偶尔给出一帧花屏。
    if (Status ok = mapping.value().beginCpuAccess(); !ok) {
        return std::move(ok).error();
    }
    if (syncs != nullptr) ++(*syncs);
    return std::unique_ptr<MappedImageView>{
        new HeapImageView{descriptor, std::move(mapping).value(),
                          image.value().strideBytes, syncs}};
}

}  // namespace

Result<std::unique_ptr<MappedImageView>> DmaBufResourceAccess::mapRead(
    const ImageSurface& surface) {
    if (!surface.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "面无效");
    }
    if (!contains(surface.lease().access(), Access::hostMappable)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "该资源没有声明 hostMappable");
    }
    // 持有句柄不等于可以读：就绪性要单独确认。
    if (!surface.ready().ready()) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "资源尚未就绪，现在映射读到的内容未定义");
    }
    return mapImage(*pool_, surface.lease().descriptor(), surface.descriptor(),
                    &syncs_);
}

Result<std::unique_ptr<MappedImageView>> DmaBufResourceAccess::mapOutput(
    const WritableLease& lease, const ImageDescriptor& descriptor) {
    if (!lease.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "写租约无效");
    }
    if (!contains(lease.descriptor().access, Access::deviceWrite) ||
        !contains(lease.descriptor().access, Access::hostMappable)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "该资源没有声明可写或不可映射");
    }
    return mapImage(*pool_, lease.descriptor(), descriptor, &syncs_);
}

Result<std::unique_ptr<MappedBufferView>> DmaBufResourceAccess::mapReadBuffer(
    const BufferSurface&) {
    // 这个池只分配图像。缓冲要的是另一套布局（没有行跨度与存储高度），
    // 混用会让"够大就行"的复用把一张图的内存交给一段缓冲。
    return makeError(domain::platform, ErrorCode::unsupported,
                     "DMA-BUF 域目前只分配图像，不分配缓冲");
}

Result<std::unique_ptr<MappedBufferView>> DmaBufResourceAccess::mapOutputBuffer(
    const WritableLease&, const BufferDescriptor&) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "DMA-BUF 域目前只分配图像，不分配缓冲");
}

Result<ResourceLease> DmaBufResourceAccess::copyToHost(
    const ImageSurface& source, const ImageDescriptor& descriptor,
    WritableLease destination) {
    if (source.descriptor().width != descriptor.width ||
        source.descriptor().height != descriptor.height ||
        source.descriptor().sample != descriptor.sample ||
        source.descriptor().channels != descriptor.channels) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "显式传输要求两端的图像描述一致");
    }
    if (source.domain() != kDmaBufDomain) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "源不在 DMA-BUF 域上");
    }
    // 参数校验在等待就绪之前：参数本来就错的调用不该先去等设备。
    if (destination.descriptor().domain != domains::host) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "copyToHost 的目标必须位于 host 域");
    }
    if (Status ready = source.ready().wait(); !ready) {
        return std::move(ready).error();
    }

    auto view = mapRead(source);
    if (!view) return std::move(view).error();
    auto from = view.value()->plane(0U);
    if (!from) return std::move(from).error();
    auto target = hostAccess_->mapOutput(destination, descriptor);
    if (!target) return std::move(target).error();
    auto to = target.value()->plane(0U);
    if (!to) return std::move(to).error();

    const std::size_t perPixel =
        descriptor.channels == ChannelOrder::yuv420SemiPlanar
            ? (descriptor.sample == SampleType::unorm16 ? 2U : 1U)
            : 4U;
    const std::size_t rowBytes =
        static_cast<std::size_t>(descriptor.width) * perPixel;
    // **逐行。** 两端的行跨度几乎必然不同：堆对齐到 64 字节，主机池是紧密
    // 排列的。一次整块 memcpy 会把 padding 当成像素搬过去。
    for (std::uint32_t row = 0; row < descriptor.height; ++row) {
        std::memcpy(to.value().data + row * to.value().rowStride,
                    from.value().data + row * from.value().rowStride, rowBytes);
    }

    ++transfers_;
    bytes_ += static_cast<std::uint64_t>(rowBytes) * descriptor.height;
    view.value().reset();
    target.value().reset();
    // **显式限定。** 这个命名空间里有自己的 `Completion`（DMA-BUF 的异步
    // 完成对象），与契约里的 `pano::Completion` 同名而不同义。不限定的话
    // 名字查找会先撞上本地那个——那是编译错误，但换一个上下文就可能是
    // 一个静默的错误重载。
    return std::move(destination).publish(pano::Completion{});
}

Status DmaBufResourceAccess::uploadFromHost(const ImageSurface& source,
                                            const WritableLease& destination,
                                            const ImageDescriptor& descriptor) {
    if (source.descriptor().width != descriptor.width ||
        source.descriptor().height != descriptor.height ||
        source.descriptor().sample != descriptor.sample ||
        source.descriptor().channels != descriptor.channels) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "上传要求两端的图像描述一致");
    }
    if (source.domain() != domains::host) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "上传的源必须在 host 域");
    }
    if (destination.descriptor().domain != kDmaBufDomain) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "上传的目标必须在 DMA-BUF 域");
    }
    // 这个域可映射，所以上行不需要第二条传输机制。**AFBC 那种不可映射**，
    // `mapOutput` 会如实拒绝——在这里预判一遍等于把那条判断抄成两份。
    auto view = hostAccess_->mapRead(source);
    if (!view) return std::move(view).error();
    auto from = view.value()->plane(0U);
    if (!from) return std::move(from).error();
    auto target = mapOutput(destination, descriptor);
    if (!target) return std::move(target).error();
    auto to = target.value()->plane(0U);
    if (!to) return std::move(to).error();

    const std::size_t perPixel =
        descriptor.channels == ChannelOrder::yuv420SemiPlanar
            ? (descriptor.sample == SampleType::unorm16 ? 2U : 1U)
            : 4U;
    const std::size_t rowBytes =
        static_cast<std::size_t>(descriptor.width) * perPixel;
    // 逐行，理由同 `copyToHost`：堆对齐到 64 字节，主机池紧密排列。
    for (std::uint32_t row = 0; row < descriptor.height; ++row) {
        std::memcpy(to.value().data + row * to.value().rowStride,
                    from.value().data + row * from.value().rowStride, rowBytes);
    }

    ++transfers_;
    bytes_ += static_cast<std::uint64_t>(rowBytes) * descriptor.height;
    view.value().reset();
    // 目标的映射要在这里收掉：SYNC 的另一半在析构里发，留着它等于让设备在
    // CPU 还占着这块的时候去读。
    target.value().reset();
    return success();
}

Status DmaBufResourceAccess::uploadBufferFromHost(const BufferSurface&,
                                                  const WritableLease&,
                                                  const BufferDescriptor&) {
    // 这个域只有图像面。缓冲的上行没有目标可写——**如实拒绝**，而不是悄悄成功。
    return makeError(domain::platform, ErrorCode::unsupported,
                     "DMA-BUF 域没有缓冲资源");
}

}  // namespace pano::interop::dmabuf
