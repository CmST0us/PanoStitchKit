#include "pano/recipes/traditional/compute.hpp"

#include <cstring>
#include <utility>
#include <vector>

#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"

namespace pano::recipes::traditional {
namespace {

using platforms::host::ImageBuffer;
using platforms::host::ImageSpan;

bool isSeam(const ImageDescriptor& descriptor) {
    // seam 是投影那一步的 MRT：4 通道 8 位、带 alpha。alpha 是**有效性掩码**，
    // 不是透明度——覆盖扫描与融合边界都从它来。
    if (descriptor.sample != SampleType::unorm8 ||
        descriptor.bitsPerSample != 8 || !descriptor.hasAlpha) {
        return false;
    }
    return descriptor.channels == ChannelOrder::bgra ||
        descriptor.channels == ChannelOrder::rgba;
}

bool isBoolean(std::uint32_t value) noexcept {
    return value == 0U || value == 1U;
}

// 参数块里的融合模式是否是这个 kernel 接的那几个。
//
// `blendWarpedByMode` 会拒绝 multiband / AI-color，但那次拒绝发生在整条链的
// 中间——**在这里拦住**，理由与 `supports()` 存在的理由相同：一个接不了的请求
// 不该先跑完去眩光和估流再失败。
bool isAcceptedBlendMode(std::uint32_t value) noexcept {
    if (value > static_cast<std::uint32_t>(BlendMode::novelLinearShrink)) {
        return false;
    }
    return studio1211::isLinearBlendMode(static_cast<BlendMode>(value));
}

Result<ImageBuffer> copyFrom(const MappedImageView& view,
                             const ImageDescriptor& descriptor) {
    auto plane = view.plane(0U);
    if (!plane) return std::move(plane).error();
    auto allocated = ImageBuffer::allocate(descriptor);
    if (!allocated) return std::move(allocated).error();
    ImageBuffer image = std::move(allocated).value();
    const std::size_t rowBytes = static_cast<std::size_t>(descriptor.width) *
        platforms::host::bytesPerPixel(descriptor.sample, descriptor.channels);
    // **逐行拷**：映射视图的行跨度未必等于宽度，而 `ImageBuffer` 是紧密排列的。
    for (std::uint32_t row = 0; row < descriptor.height; ++row) {
        std::memcpy(image.pixels.data() + row * image.rowStride,
                    plane.value().data + row * plane.value().rowStride,
                    rowBytes);
    }
    return image;
}

Result<ResourceLease> publishImage(ResourceAccess& access, WritableLease lease,
                                   const ImageDescriptor& descriptor,
                                   const ImageSpan& source) {
    auto view = access.mapOutput(lease, descriptor);
    if (!view) return std::move(view).error();
    auto plane = view.value()->plane(0U);
    if (!plane) return std::move(plane).error();
    const std::size_t rowBytes = static_cast<std::size_t>(descriptor.width) *
        platforms::host::bytesPerPixel(descriptor.sample, descriptor.channels);
    for (std::uint32_t row = 0; row < descriptor.height; ++row) {
        std::memcpy(plane.value().data + row * plane.value().rowStride,
                    source.data + row * source.rowStride, rowBytes);
    }
    view.value().reset();
    return std::move(lease).publish(immediateCompletion());
}

ImageDescriptor makeBgra8(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::bgra;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, width, height};
    descriptor.color.primaries = ColorSpec::Primaries::bt709;
    descriptor.color.transfer = ColorSpec::Transfer::bt709;
    descriptor.color.matrix = ColorSpec::Matrix::identity;
    descriptor.color.range = ColorSpec::Range::full;
    return descriptor;
}

ImageDescriptor makeRgba16Float(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::float16;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 16;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, width, height};
    descriptor.color.primaries = ColorSpec::Primaries::bt709;
    // 中间与输出面都在**线性光**里，这一项必须显式标出来。
    descriptor.color.transfer = ColorSpec::Transfer::linear;
    descriptor.color.matrix = ColorSpec::Matrix::identity;
    descriptor.color.range = ColorSpec::Range::full;
    return descriptor;
}

}  // namespace

bool TraditionalHostCompute::supports(const ComputeRequest& request) const {
    if (request.kernel != kFlowSeamKernel) return false;
    if (!request.output.valid()) return false;
    // 两张 seam 进、一张 seam 出。没有缓冲输入：这一步不用网格。
    return request.imageInputCount == 2U && request.bufferInputCount == 0U &&
        request.outputCount == 1U &&
        request.parameterBytes == sizeof(FlowSeamKernelParameters) &&
        isSeam(request.output);
}

void TraditionalHostCompute::reset() noexcept { temporal_.reset(); }

Result<std::vector<ResourceLease>> TraditionalHostCompute::submit(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    if (!supports(request)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "传统配方 kernel 不支持这次请求：" + request.kernel);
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
    if (!outputs[0].valid() || outputs[0].descriptor().domain != domain_) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "输出写租约无效或不在本 provider 的资源域上");
    }

    FlowSeamKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (!isAcceptedBlendMode(params.blendMode)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "这个 kernel 只做线性融合模式；multiband / AI-color "
                         "在这条路上没有等价实现");
    }
    if (!isBoolean(params.enableSunGlare) ||
        !isBoolean(params.updateDynamicBoundaries) ||
        !isBoolean(params.compensate)) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的开关只能是 0 或 1");
    }
    // 静态边界要每列一个整数，参数块里放不下。**如实拒绝**，不要悄悄改用
    // 动态边界——那会让"这一帧固定用上一次的几何"这个意图失效，而画面看起来
    // 仍然合理。
    if (params.updateDynamicBoundaries == 0U) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "静态融合边界要逐列给出，参数块表达不了；"
                         "这个 kernel 只做动态边界");
    }
    if (params.multibandStep <= 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "multibandStep 必须为正");
    }

    if (!isSeam(images[0].descriptor()) || !isSeam(images[1].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "传统接缝的两张输入必须是带 alpha 的 8 位 seam");
    }
    if (!(images[0].descriptor() == images[1].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "两张 seam 输入的描述必须完全一致");
    }
    if (!(images[0].descriptor() == request.output)) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "拼好的 seam 与输入 seam 的描述必须一致");
    }

    auto upperView = access_->mapRead(images[0]);
    if (!upperView) return std::move(upperView).error();
    auto lowerView = access_->mapRead(images[1]);
    if (!lowerView) return std::move(lowerView).error();
    auto upper = copyFrom(*upperView.value(), images[0].descriptor());
    if (!upper) return std::move(upper).error();
    auto lower = copyFrom(*lowerView.value(), images[1].descriptor());
    if (!lower) return std::move(lower).error();

    // ## 这里换一次通道顺序
    //
    // 下游的接缝链要求 `rgba`（曝光补偿那一路按逻辑通道算 YCbCr），而投影那一步
    // 的 MRT 是 BGRA8。置换是无损的字节重排，不是另一条数值链——但它是一次真实
    // 的拷贝，所以写在这里而不是藏起来。
    const bool needsSwap =
        images[0].descriptor().channels == ChannelOrder::bgra;
    auto upperRgba = platforms::host::reorderRedBlue(upper.value().span(),
                                                      ChannelOrder::rgba);
    if (!upperRgba) return std::move(upperRgba).error();
    auto lowerRgba = platforms::host::reorderRedBlue(lower.value().span(),
                                                      ChannelOrder::rgba);
    if (!lowerRgba) return std::move(lowerRgba).error();

    studio1211::FlowStitchOptions options;
    options.blend.mode = static_cast<BlendMode>(params.blendMode);
    options.blend.multibandStep = params.multibandStep;
    options.enableSunGlare = params.enableSunGlare != 0U;
    options.updateDynamicBoundaries = true;
    options.compensate = params.compensate != 0U;
    // 时序状态是这个实例的，**不是每帧的**。参数块里没有它，正是因为它不是
    // 一组标量——它是这条流的历史。
    options.temporalState = &temporal_;

    auto stitched = studio1211::stitchFlowSeams(upperRgba.value().span(),
                                                lowerRgba.value().span(),
                                                options);
    if (!stitched) return std::move(stitched).error();

    auto result = platforms::host::reorderRedBlue(
        stitched.value().seam.span(),
        needsSwap ? ChannelOrder::bgra : ChannelOrder::rgba);
    if (!result) return std::move(result).error();

    auto lease = publishImage(*access_, std::move(outputs[0]), request.output,
                              result.value().span());
    if (!lease) return std::move(lease).error();
    ++dispatches_;
    std::vector<ResourceLease> published;
    published.push_back(std::move(lease).value());
    return published;
}

Result<StageGraph> buildTraditionalStageGraph(std::uint32_t seamWidth,
                                              std::uint32_t seamHeight,
                                              std::uint32_t outputWidth,
                                              std::uint32_t outputHeight,
                                              bool requireAcceleration) {
    if (seamWidth == 0U || seamHeight == 0U || outputWidth == 0U ||
        outputHeight == 0U) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "stage 图的尺寸不能为零");
    }

    StageGraph graph;

    StageRequirement panoRect;
    panoRect.stage = kPanoRectStage;
    panoRect.name = "Traditional PanoRect";
    panoRect.capability = capabilities::computeProviding;
    panoRect.output = makeBgra8(seamWidth, seamHeight);
    // 两张 MRT：upper=slave、lower=master。与 AI 那条链**同一个投影**。
    panoRect.outputCount = 2;
    ComputeRequest panoRectProbe;
    panoRectProbe.kernel = studio1211::kPanoRectKernel;
    panoRectProbe.imageInputCount = 4;
    panoRectProbe.bufferInputCount = 2;
    panoRectProbe.parameterBytes =
        sizeof(studio1211::PanoRectKernelParameters);
    panoRect.computeProbe = panoRectProbe;
    panoRect.requiresAcceleration = requireAcceleration;
    graph.stages.push_back(std::move(panoRect));

    StageRequirement seam;
    seam.stage = kFlowSeamStage;
    seam.name = "Traditional 光流接缝";
    // **不是 `inferenceProviding`。** 传统链没有模型：PISFlowAB 是金字塔上的
    // 迭代，纯计算。声明成推理会让只有 NPU 的设备被错误地选中。
    seam.capability = capabilities::computeProviding;
    seam.output = makeBgra8(seamWidth, seamHeight);
    ComputeRequest seamProbe;
    seamProbe.kernel = kFlowSeamKernel;
    seamProbe.imageInputCount = 2;
    seamProbe.bufferInputCount = 0;
    seamProbe.parameterBytes = sizeof(FlowSeamKernelParameters);
    seam.computeProbe = seamProbe;
    seam.requiresAcceleration = requireAcceleration;
    graph.stages.push_back(std::move(seam));

    StageRequirement cylinder;
    cylinder.stage = kCylinderStage;
    cylinder.name = "Traditional Cylinder";
    cylinder.capability = capabilities::computeProviding;
    cylinder.output = makeRgba16Float(outputWidth, outputHeight);
    ComputeRequest cylinderProbe;
    cylinderProbe.kernel = studio1211::kCylinderKernel;
    cylinderProbe.imageInputCount = 3;
    cylinderProbe.bufferInputCount = 2;
    cylinderProbe.parameterBytes =
        sizeof(studio1211::CylinderKernelParameters);
    cylinder.computeProbe = cylinderProbe;
    cylinder.requiresAcceleration = requireAcceleration;
    graph.stages.push_back(std::move(cylinder));

    return graph;
}

}  // namespace pano::recipes::traditional
