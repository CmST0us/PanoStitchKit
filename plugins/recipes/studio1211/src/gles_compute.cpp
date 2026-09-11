#include "pano/recipes/studio1211/gles_compute.hpp"

#include <cstring>
#include <utility>

#include "pano/platforms/gles/fence.hpp"
#include "pano/platforms/gles/kernels/pano_rect.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"

namespace pano::recipes::studio1211 {
namespace {

using platforms::gles::kGlesDomain;

bool isBgra8(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::unorm8 &&
        descriptor.channels == ChannelOrder::bgra &&
        descriptor.bitsPerSample == 8 && descriptor.hasAlpha;
}

bool isRgba16Float(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::float16 &&
        descriptor.channels == ChannelOrder::rgba &&
        descriptor.bitsPerSample == 16;
}

// 与 host / Metal **逐条相同**的遮罩判据。三边不一致就等于同一个契约有三种解释。
bool isMask(const ImageDescriptor& descriptor) {
    if (descriptor.sample != SampleType::unorm8 ||
        descriptor.bitsPerSample != 8) {
        return false;
    }
    if (descriptor.channels != ChannelOrder::rgba &&
        descriptor.channels != ChannelOrder::bgra) {
        return false;
    }
    return descriptor.color.transfer == ColorSpec::Transfer::sRgb ||
        descriptor.color.transfer == ColorSpec::Transfer::linear;
}

}  // namespace

bool Studio1211GlesCompute::supports(const ComputeRequest& request) const {
    if (!request.output.valid()) return false;
    if (request.kernel != kPanoRectKernel) return false;
    return request.imageInputCount == 4U && request.bufferInputCount == 2U &&
        request.outputCount == 2U &&
        request.parameterBytes == sizeof(PanoRectKernelParameters) &&
        isBgra8(request.output);
}

Result<std::vector<ResourceLease>> Studio1211GlesCompute::submit(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    if (!supports(request)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "GLES 配方 kernel 不支持这次请求：" + request.kernel);
    }
    if (images.size() != request.imageInputCount ||
        buffers.size() != request.bufferInputCount ||
        parameters.size() != request.parameterBytes ||
        outputs.size() != request.outputCount) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "提交的输入或输出数量与请求声明不一致");
    }
    for (const ImageSurface& image : images) {
        if (!image.valid() || image.domain() != kGlesDomain) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输入图像无效或不在 GLES 资源域上");
        }
    }
    for (const BufferSurface& buffer : buffers) {
        if (!buffer.valid() || buffer.domain() != kGlesDomain) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输入缓冲无效或不在 GLES 资源域上");
        }
    }
    for (const WritableLease& output : outputs) {
        if (!output.valid() || output.descriptor().domain != kGlesDomain) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输出写租约无效或不在 GLES 资源域上");
        }
    }
    if (!isRgba16Float(images[0].descriptor()) ||
        !isRgba16Float(images[1].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "PanoRect 的两眼输入必须是 RGBA16Float");
    }
    if (!isMask(images[2].descriptor()) || !isMask(images[3].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "PanoRect 的两张遮罩必须是 4 通道 8 位，"
                         "且显式标明 sRGB 或线性编码");
    }

    PanoRectKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (params.outputWidth != request.output.width ||
        params.outputHeight != request.output.height) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的输出尺寸与请求的输出描述不一致");
    }
    if (params.meshWidth == 0U || params.meshHeight == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的网格尺寸不能为零");
    }
    const std::size_t meshPoints =
        static_cast<std::size_t>(params.meshWidth) * params.meshHeight;
    for (const BufferSurface& buffer : buffers) {
        if (buffer.descriptor().elementStride != sizeof(PanoMeshTexCoord)) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "网格缓冲的元素跨度与 PanoMeshTexCoord 不符");
        }
        if (buffer.descriptor().elementCount() != meshPoints) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "网格缓冲的元素数与网格尺寸不符");
        }
    }

    if (Status current = context_->makeCurrent(); !current) {
        return std::move(current).error();
    }

    // 拓扑只由网格尺寸决定，尺寸没变就不重新生成。每帧重建一次 8K 网格的顶点
    // 与索引是白付的 CPU 与带宽。
    if (params.meshWidth != topologyWidth_ ||
        params.meshHeight != topologyHeight_ || positions_.empty()) {
        auto grid = buildPanoRectCpuGrid(params.meshWidth, params.meshHeight);
        if (!grid) return std::move(grid).error();
        positions_ = std::move(grid).value().vertices;
        indices_ = grid.value().indices;
        topologyWidth_ = params.meshWidth;
        topologyHeight_ = params.meshHeight;
        ++topologyBuilds_;
    }

    platforms::gles::GlesMeshSlot::MeshTopology topology;
    topology.width = params.meshWidth;
    topology.height = params.meshHeight;
    topology.positions = {reinterpret_cast<const float*>(positions_.data()),
                          positions_.size() * 4U};
    topology.indices = indices_;

    auto masterUv = pool_->bufferFor(buffers[0].lease().descriptor());
    if (!masterUv) return std::move(masterUv).error();
    auto slaveUv = pool_->bufferFor(buffers[1].lease().descriptor());
    if (!slaveUv) return std::move(slaveUv).error();
    if (Status ok = meshSlot_.bindDeviceUv(topology, /*withModelUv=*/false,
                                           masterUv.value(), slaveUv.value());
        !ok) {
        return std::move(ok).error();
    }

    platforms::gles::kernels::PanoRectBindings bindings;
    const auto texture = [&](const ImageSurface& surface) {
        return pool_->textureFor(surface.lease().descriptor());
    };
    auto master = texture(images[0]);
    if (!master) return std::move(master).error();
    auto slave = texture(images[1]);
    if (!slave) return std::move(slave).error();
    auto masterMask = texture(images[2]);
    if (!masterMask) return std::move(masterMask).error();
    auto slaveMask = texture(images[3]);
    if (!slaveMask) return std::move(slaveMask).error();
    bindings.masterTexture = master.value();
    bindings.slaveTexture = slave.value();
    bindings.masterMask = masterMask.value();
    bindings.slaveMask = slaveMask.value();

    // **顺序按 camera 序号**：outputs[0] = lower = master = camera 0。
    // `PanoRectBindings` 的字段名是 upper/lower，两处顺序不同是有意的，
    // 所以这一步必须显式写出来。
    auto lower = pool_->textureFor(outputs[0].descriptor());
    if (!lower) return std::move(lower).error();
    auto upper = pool_->textureFor(outputs[1].descriptor());
    if (!upper) return std::move(upper).error();
    bindings.lower = lower.value();
    bindings.upper = upper.value();

    auto framebuffer = cache_.framebuffer("studio1211.pano_rect.render");
    if (!framebuffer) return std::move(framebuffer).error();
    bindings.framebuffer = framebuffer.value();

    platforms::gles::kernels::PanoRectGeometry geometry;
    geometry.outputWidth = params.outputWidth;
    geometry.outputHeight = params.outputHeight;
    geometry.firstRow = 0;
    geometry.rowCount = params.outputHeight;

    if (Status ok = platforms::gles::kernels::encodePanoRectInto(
            *context_, meshSlot_, bindings, geometry);
        !ok) {
        return std::move(ok).error();
    }

    // **发布真的完成信号，不是"立即就绪"。**
    //
    // `encodePanoRectInto` 末尾的 `glMemoryBarrier` 只对"同一个 GL 上下文里接着
    // 读"的消费者够用。CPU 映射一块 DMA-BUF 背后的纹理、RGA 读同一块 fd、NPU
    // 绑同一个 fd——这三个都不在那个上下文里，屏障对它们什么也不保证。此前这里
    // 发布的是立即就绪，那对它们是**一句谎话**，而谎话的后果是某几帧的某一块
    // 出现上一帧的内容，且不报错。
    //
    // 拿不到原生 fence 时 `publishFence` 退到 glFinish 再给立即就绪——那是真的，
    // 只是把等待搬到了 CPU 上。
    auto completion =
        platforms::gles::publishFence(context_->api(), context_->display());
    if (!completion) return std::move(completion).error();

    std::vector<ResourceLease> published;
    published.reserve(outputs.size());
    for (WritableLease& output : outputs) {
        // 同一个 fence 交给两张 MRT：它们是同一次绘制的两个附件，就绪时刻相同。
        auto lease = std::move(output).publish(completion.value());
        if (!lease) return std::move(lease).error();
        published.push_back(std::move(lease).value());
    }
    ++dispatches_;
    return published;
}

}  // namespace pano::recipes::studio1211
