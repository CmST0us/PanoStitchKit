#include "pano/recipes/studio1211/ai_compute.hpp"

#include "pano/core/profile.hpp"

#include <cstring>
#include <utility>
#include <vector>

#include "pano/platforms/host/image_view.hpp"

namespace pano::recipes::studio1211 {
namespace {

using platforms::host::ImageBuffer;
using platforms::host::ImageSpan;

bool isSeam(const ImageDescriptor& descriptor) {
    // seam 是 PanoRect 的 MRT：4 通道 8 位、带 alpha。alpha 是**有效性掩码**，
    // 不是透明度——没有它的话降采样与逐列阈值都无从判断哪些像素在重叠带里。
    if (descriptor.sample != SampleType::unorm8 ||
        descriptor.bitsPerSample != 8 || !descriptor.hasAlpha) {
        return false;
    }
    return descriptor.channels == ChannelOrder::bgra ||
        descriptor.channels == ChannelOrder::rgba;
}

bool isModelInput(const ImageDescriptor& descriptor) {
    return descriptor.width == kAiFlowInputWidth &&
        descriptor.height == kAiFlowInputHeight &&
        descriptor.sample == SampleType::unorm8 &&
        descriptor.bitsPerSample == 8 &&
        descriptor.channels == ChannelOrder::rgba;
}

bool isFlow(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::float32 &&
        descriptor.channels == ChannelOrder::rg &&
        descriptor.bitsPerSample == 32 &&
        descriptor.width == kAiFlowOutputWidth &&
        descriptor.height == kAiFlowOutputHeight;
}

bool isRgba8(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::unorm8 &&
        descriptor.bitsPerSample == 8 &&
        descriptor.channels == ChannelOrder::rgba;
}

// 布尔字段只接受 0 或 1。
//
// "非零即真"会让一个写错的字段悄悄开启一个产品默认关着的行为，而那不会报错。
bool isBoolean(std::uint32_t value) { return value == 0U || value == 1U; }

// 把一张映射出来的面拷成自带存储的图。
//
// **逐行拷**：映射视图的行跨度未必等于宽度，而 `ImageBuffer` 是紧密排列的。
Result<ImageBuffer> copyFrom(const MappedImageView& view,
                             const ImageDescriptor& descriptor) {
    auto plane = view.plane(0U);
    if (!plane) return std::move(plane).error();
    auto allocated = ImageBuffer::allocate(descriptor);
    if (!allocated) return std::move(allocated).error();
    ImageBuffer image = std::move(allocated).value();
    const std::size_t rowBytes = static_cast<std::size_t>(descriptor.width) *
        pano::bytesPerPixel(descriptor.sample, descriptor.channels);
    for (std::uint32_t row = 0; row < descriptor.height; ++row) {
        std::memcpy(image.pixels.data() + row * image.rowStride,
                    plane.value().data + row * plane.value().rowStride,
                    rowBytes);
    }
    return image;
}

// 把 rg/float32 的面读成流场。行跨度的单位在这两侧不一样：`FlowSpan::rowStride`
// 以 float 计，`Plane::rowStride` 以字节计。混淆会让整个流场错位半行。
Result<platforms::host::FlowBuffer> readFlow(const MappedImageView& view,
                                             const ImageDescriptor& descriptor) {
    auto plane = view.plane(0U);
    if (!plane) return std::move(plane).error();
    platforms::host::FlowBuffer flow;
    flow.width = descriptor.width;
    flow.height = descriptor.height;
    flow.rowStride = static_cast<std::size_t>(descriptor.width) * 2U;
    flow.values.resize(flow.rowStride * flow.height);
    for (std::uint32_t row = 0; row < descriptor.height; ++row) {
        std::memcpy(flow.values.data() + static_cast<std::size_t>(row) *
                        flow.rowStride,
                    plane.value().data + row * plane.value().rowStride,
                    flow.rowStride * sizeof(float));
    }
    return flow;
}

// 把一张自带存储的图写进写租约并发布。
Result<ResourceLease> publishImage(ResourceAccess& access, WritableLease lease,
                                   const ImageDescriptor& descriptor,
                                   const ImageSpan& source) {
    auto view = access.mapOutput(lease, descriptor);
    if (!view) return std::move(view).error();
    auto plane = view.value()->plane(0U);
    if (!plane) return std::move(plane).error();
    const std::size_t rowBytes = static_cast<std::size_t>(descriptor.width) *
        pano::bytesPerPixel(descriptor.sample, descriptor.channels);
    for (std::uint32_t row = 0; row < descriptor.height; ++row) {
        std::memcpy(plane.value().data + row * plane.value().rowStride,
                    source.data + row * source.rowStride, rowBytes);
    }
    view.value().reset();
    return std::move(lease).publish(immediateCompletion());
}


}  // namespace

bool Studio1211AiCompute::supports(const ComputeRequest& request) const {
    if (!request.output.valid()) return false;
    if (request.kernel == kAiPrepareKernel) {
        // 两张 seam 进、两张模型输入出。
        return request.imageInputCount == 2U && request.bufferInputCount == 0U &&
            request.outputCount == 2U &&
            request.parameterBytes == sizeof(AiPrepareKernelParameters) &&
            isModelInput(request.output);
    }
    if (request.kernel == kAiMotionKernel) {
        // 两张模型输入进、两张 motion 图出。**没有参数字节**：目标尺寸就在
        // 输出描述里，再传一遍就是给同一件事留了两份可以分叉的事实。
        return request.imageInputCount == 2U && request.bufferInputCount == 0U &&
            request.outputCount == 2U && request.parameterBytes == 0U &&
            isRgba8(request.output) && request.output.width > 0U &&
            request.output.height > 0U;
    }
    if (request.kernel == kAiComposeKernel) {
        // 两张 seam + 两张 motion + 两张流场 → 一张拼好的 seam。
        return request.imageInputCount == 6U && request.bufferInputCount == 0U &&
            request.outputCount == 1U &&
            request.parameterBytes == sizeof(AiComposeKernelParameters) &&
            isSeam(request.output);
    }
    return false;
}

void Studio1211AiCompute::reset() {
    temporal_.reset();
    seamFinder_.resetTemporalState();
    // 补偿那两条历史与时序滤波是同一件事的两半：seek 之后只清其中一半会让这一帧
    // 的接缝用新的流场、旧的增益。
    compensation_.reset();
    // 还没被取走的那一份属于上一段。留着它会让 seek 之后的第一帧拿到旧的表——
    // 帧号守卫大概能拦住（新旧帧号不同），但"大概"不是守卫。
    tables_->clear();
}

Result<std::vector<ResourceLease>> Studio1211AiCompute::submit(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    if (!supports(request)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "AI 配方 kernel 不支持这次请求：" + request.kernel);
    }
    if (images.size() != request.imageInputCount ||
        buffers.size() != request.bufferInputCount ||
        parameters.size() != request.parameterBytes ||
        outputs.size() != request.outputCount) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "提交的输入或输出数量与请求声明不一致");
    }
    for (const ImageSurface& image : images) {
        if (!image.valid() || image.domain() != domain_) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输入图像无效或不在本 provider 的资源域上");
        }
    }
    for (const WritableLease& output : outputs) {
        if (!output.valid() || output.descriptor().domain != domain_) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输出写租约无效或不在本 provider 的资源域上");
        }
    }

    if (request.kernel == kAiPrepareKernel) {
        return submitPrepare(request, images, parameters, outputs);
    }
    if (request.kernel == kAiMotionKernel) {
        return submitMotion(request, images, outputs);
    }
    return submitCompose(request, images, parameters, outputs);
}

Result<std::vector<ResourceLease>> Studio1211AiCompute::submitPrepare(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    ProfileScope profile{"ordinary.prepare"};
    AiPrepareKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (!isBoolean(params.filterVerticalAlphaEdges)) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "filterVerticalAlphaEdges 只能是 0 或 1");
    }
    if (!isSeam(images[0].descriptor()) || !isSeam(images[1].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "AI 降采样的两张输入必须是带 alpha 的 8 位 seam");
    }

    auto upperView = access_->mapRead(images[0]);
    if (!upperView) return std::move(upperView).error();
    auto lowerView = access_->mapRead(images[1]);
    if (!lowerView) return std::move(lowerView).error();
    auto upper = platforms::host::viewAsSpan(*upperView.value(), images[0].descriptor());
    if (!upper) return std::move(upper).error();
    auto lower = platforms::host::viewAsSpan(*lowerView.value(), images[1].descriptor());
    if (!lower) return std::move(lower).error();
    auto prepared = images_
        ? images_->prepare(upper.value(), lower.value(), params.filterVerticalAlphaEdges != 0U)
        : prepareAiFlowModelInputs(upper.value(), lower.value(), params.filterVerticalAlphaEdges != 0U);
    if (!prepared) return std::move(prepared).error();

    const ImageBuffer* ordered[2] = {&prepared.value().firstModel,
                                     &prepared.value().secondModel};
    std::vector<ResourceLease> published;
    published.reserve(outputs.size());
    for (std::size_t index = 0; index < outputs.size(); ++index) {
        auto lease = publishImage(*access_, std::move(outputs[index]),
                                  request.output, ordered[index]->span());
        if (!lease) return std::move(lease).error();
        published.push_back(std::move(lease).value());
    }
    ++dispatches_;
    return published;
}

Result<std::vector<ResourceLease>> Studio1211AiCompute::submitMotion(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<WritableLease> outputs) {
    ProfileScope profile{"ordinary.motion"};
    if (!isModelInput(images[0].descriptor()) ||
        !isModelInput(images[1].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "motion 这一步收的是模型输入，不是 seam");
    }
    std::vector<ResourceLease> published;
    published.reserve(outputs.size());
    for (std::size_t index = 0; index < outputs.size(); ++index) {
        auto view = access_->mapRead(images[index]);
        if (!view) return std::move(view).error();
        auto source = platforms::host::viewAsSpan(*view.value(), images[index].descriptor());
        if (!source) return std::move(source).error();
        auto motion = images_
            ? images_->motion(source.value(), request.output.width, request.output.height)
            : resampleAiFlowMotion(source.value(), request.output.width, request.output.height);
        if (!motion) return std::move(motion).error();
        auto lease = publishImage(*access_, std::move(outputs[index]),
                                  request.output, motion.value().span());
        if (!lease) return std::move(lease).error();
        published.push_back(std::move(lease).value());
    }
    ++dispatches_;
    return published;
}

Result<std::vector<ResourceLease>> Studio1211AiCompute::submitCompose(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    ProfileScope profile{"ordinary.compose"};
    AiComposeKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (!isBoolean(params.applyProductFilter) ||
        !isBoolean(params.applyWrapEdgeProcess) ||
        !isBoolean(params.filterVerticalAlphaEdges) ||
        !isBoolean(params.useTemporal) ||
        !isBoolean(params.columnCompensation)) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的开关只能是 0 或 1");
    }
    if (!isSeam(images[0].descriptor()) || !isSeam(images[1].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "AI 合成的两张 seam 输入必须是带 alpha 的 8 位面");
    }
    if (!(images[0].descriptor() == images[1].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "两张 seam 输入的描述必须完全一致");
    }
    if (!(images[0].descriptor() == request.output)) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "拼好的 seam 与输入 seam 的描述必须一致");
    }
    if (!isRgba8(images[2].descriptor()) || !isRgba8(images[3].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "两张 motion 图必须是 RGBA8");
    }
    if (images[2].descriptor().width != params.motionWidth ||
        images[2].descriptor().height != params.motionHeight ||
        !(images[2].descriptor() == images[3].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "两张 motion 图必须同尺寸，且与参数块里的产品网格一致");
    }
    if (!isFlow(images[4].descriptor()) || !isFlow(images[5].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "两张流场必须是模型网格上的 rg/float32");
    }
    // 参数块里的产品网格必须与 seam 的宽高比推出来的一致。两份事实分叉时
    // 时序滤波会作用在另一个网格上，而那不会报错。
    auto expected = aiFlowComputationSize(request.output.width,
                                          request.output.height);
    if (!expected) return std::move(expected).error();
    if (expected.value().first != params.motionWidth ||
        expected.value().second != params.motionHeight) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的产品网格与 seam 的宽高比推出来的不一致");
    }

    auto upperView = access_->mapRead(images[0]);
    if (!upperView) return std::move(upperView).error();
    auto lowerView = access_->mapRead(images[1]);
    if (!lowerView) return std::move(lowerView).error();
    // **不拷成自有缓冲**：`composeAiFlow` 只读它们，而映射在这之后一直活着。
    // 拷一份是一整幅的内存流量——8K 的 seam 是十几 MB，一帧白走两遍。
    auto upper = platforms::host::viewAsSpan(*upperView.value(), images[0].descriptor());
    if (!upper) return std::move(upper).error();
    auto lower = platforms::host::viewAsSpan(*lowerView.value(), images[1].descriptor());
    if (!lower) return std::move(lower).error();

    ImageBuffer firstMotion;
    ImageBuffer secondMotion;
    if (params.useTemporal != 0U) {
        auto firstView = access_->mapRead(images[2]);
        if (!firstView) return std::move(firstView).error();
        auto secondView = access_->mapRead(images[3]);
        if (!secondView) return std::move(secondView).error();
        auto first = copyFrom(*firstView.value(), images[2].descriptor());
        if (!first) return std::move(first).error();
        auto second = copyFrom(*secondView.value(), images[3].descriptor());
        if (!second) return std::move(second).error();
        firstMotion = std::move(first).value();
        secondMotion = std::move(second).value();
    }

    auto firstFlowView = access_->mapRead(images[4]);
    if (!firstFlowView) return std::move(firstFlowView).error();
    auto secondFlowView = access_->mapRead(images[5]);
    if (!secondFlowView) return std::move(secondFlowView).error();
    auto firstFlow = readFlow(*firstFlowView.value(), images[4].descriptor());
    if (!firstFlow) return std::move(firstFlow).error();
    auto secondFlow = readFlow(*secondFlowView.value(), images[5].descriptor());
    if (!secondFlow) return std::move(secondFlow).error();

    AiModelOutput model;
    model.firstToSecond = std::move(firstFlow).value();
    model.secondToFirst = std::move(secondFlow).value();

    AiFlowOptions flowOptions;
    flowOptions.materializeDiagnosticFlows = false;
    flowOptions.applyProductFilter = params.applyProductFilter != 0U;
    flowOptions.applyWrapEdgeProcess = params.applyWrapEdgeProcess != 0U;
    flowOptions.filterVerticalAlphaEdges =
        params.filterVerticalAlphaEdges != 0U;

    ProfileScope flowProfile{"ordinary.flow_post"};
    auto flow = composeAiFlow(
        upper.value(), lower.value(),
        params.useTemporal != 0U ? firstMotion.span() : ImageSpan{},
        params.useTemporal != 0U ? secondMotion.span() : ImageSpan{},
        model, flowOptions, params.useTemporal != 0U ? &temporal_ : nullptr);
    if (!flow) return std::move(flow).error();
    flowProfile.finish();

    // ## 这里换一次通道顺序
    //
    // 下游的 AI 拼接链要求 `rgba`（`stitchAiFlowSeamsWithFlow` 明确拒绝别的
    // 顺序，因为曝光补偿那一路按逻辑通道算），而 PanoRect 的 MRT 是 BGRA8。
    // 置换是**无损的字节重排**，不是另一条数值链——但它是一次真实的拷贝，
    // 所以写在这里而不是藏在某个 getter 里。
    const bool needsSwap =
        images[0].descriptor().channels == ChannelOrder::bgra;
    auto upperRgba =
        platforms::host::reorderRedBlue(upper.value(), ChannelOrder::rgba);
    if (!upperRgba) return std::move(upperRgba).error();
    auto lowerRgba =
        platforms::host::reorderRedBlue(lower.value(), ChannelOrder::rgba);
    if (!lowerRgba) return std::move(lowerRgba).error();

    AiFlowStitchOptions stitchOptions;
    stitchOptions.images = images_;
    stitchOptions.flow = flowOptions;
    stitchOptions.seamInnerRatio = params.seamInnerRatio;
    stitchOptions.temporalState =
        params.useTemporal != 0U ? &temporal_ : nullptr;
    stitchOptions.seamFinder = &seamFinder_;
    if (params.columnCompensation != 0U) {
        // 产品那条路：融合在补偿之后、用同一次分析的参数。见
        // `ai_compensation.hpp` 的抬头。
        stitchOptions.columnCompensation = &compensation_;
    }
    auto stitched = stitchAiFlowSeamsWithFlow(
        upperRgba.value().span(), lowerRgba.value().span(),
        std::move(flow).value(), stitchOptions);
    if (!stitched) return std::move(stitched).error();
    if (params.columnCompensation != 0U) {
        if (!stitched.value().compensation) {
            // 走到这里说明编排那一侧的分支条件与这里不一致。它不是可预期的运行
            // 状况，所以是 internalError 而不是 invalidArgument。
            return makeError(domain::platform, ErrorCode::internalError,
                             "要求逐列补偿，但编排没有交出本帧的分析结果");
        }
        // 七张表交给柱面那一步。三步守卫都在 `CompensationTableExchange` 里，
        // 理由写在它的抬头。绑定没有声明本帧时它如实拒绝。
        if (Status ok = tables_->publish(
                std::move(stitched.value().compensation->tables));
            !ok) {
            return std::move(ok).error();
        }
    }

    // 置换与写出**合成一遍**：之前是先换出一块自有缓冲、再拷进输出面。
    auto lease = platforms::host::publishReordered(*access_, std::move(outputs[0]),
                                  request.output, stitched.value().seam.span(),
                                  needsSwap);
    if (!lease) return std::move(lease).error();
    ++dispatches_;
    std::vector<ResourceLease> published;
    published.push_back(std::move(lease).value());
    return published;
}

}  // namespace pano::recipes::studio1211
