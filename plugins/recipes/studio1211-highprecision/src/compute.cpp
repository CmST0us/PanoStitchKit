#include "pano/recipes/highprecision/compute.hpp"

#include <cstring>

#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/highprecision/prepare.hpp"

namespace pano::recipes::highprecision {
namespace {

bool isFourChannel8(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::unorm8 &&
        descriptor.bitsPerSample == 8 &&
        (descriptor.channels == ChannelOrder::bgra ||
         descriptor.channels == ChannelOrder::rgba);
}

}  // namespace

bool HighPrecisionHostCompute::supports(const ComputeRequest& request) const {
    if (!request.output.valid()) return false;
    if (request.kernel != kPrepareKernel) return false;
    return request.imageInputCount == 1U && request.bufferInputCount == 0U &&
        request.outputCount == 1U &&
        request.parameterBytes == sizeof(PrepareKernelParameters) &&
        isFourChannel8(request.output);
}

Result<std::vector<ResourceLease>> HighPrecisionHostCompute::submit(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    if (!supports(request)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "HighPrecision 的 host kernel 不支持这次请求：" +
                             request.kernel);
    }
    if (images.size() != request.imageInputCount ||
        buffers.size() != request.bufferInputCount ||
        parameters.size() != request.parameterBytes ||
        outputs.size() != request.outputCount) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "提交的输入或输出数量与请求声明不一致");
    }
    if (!images[0].valid() || images[0].domain() != domain_) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "输入图像无效或不在本 provider 的资源域上");
    }
    if (!outputs[0].valid() || outputs[0].descriptor().domain != domain_) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "输出不在本 provider 的资源域上");
    }
    if (!isFourChannel8(images[0].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "HighPrecision 的输入必须是 BGRA8 或 RGBA8");
    }
    // 输入与输出的通道顺序必须一致：预处理不改通道序，混了会让红蓝互换
    // 而不报错。
    if (images[0].descriptor().channels != request.output.channels) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "输入与输出的通道顺序必须一致");
    }

    PrepareKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (params.outputWidth != request.output.width ||
        params.outputHeight != request.output.height) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的输出尺寸与请求的输出描述不一致");
    }

    auto view = access_->mapRead(images[0]);
    if (!view) return std::move(view).error();
    auto plane = view.value()->plane(0U);
    if (!plane) return std::move(plane).error();
    const platforms::host::ImageSpan span{plane.value().data,
                                          plane.value().rowStride,
                                          images[0].descriptor()};

    auto pyramid = downsamplePyramid(span);
    if (!pyramid) return std::move(pyramid).error();
    auto small = resizeArea(pyramid.value().span(), params.outputWidth,
                            params.outputHeight);
    if (!small) return std::move(small).error();

    auto target = access_->mapOutput(outputs[0], request.output);
    if (!target) return std::move(target).error();
    auto targetPlane = target.value()->plane(0U);
    if (!targetPlane) return std::move(targetPlane).error();
    const std::size_t rowBytes =
        static_cast<std::size_t>(params.outputWidth) * 4U;
    for (std::uint32_t row = 0; row < params.outputHeight; ++row) {
        std::memcpy(targetPlane.value().data + row * targetPlane.value().rowStride,
                    small.value().row(row), rowBytes);
    }
    target.value().reset();

    auto lease = std::move(outputs[0]).publish(immediateCompletion());
    if (!lease) return std::move(lease).error();
    std::vector<ResourceLease> published;
    published.push_back(std::move(lease).value());
    ++dispatches_;
    return published;
}

Result<StageGraph> buildStageGraph(std::uint32_t outputWidth,
                                   std::uint32_t outputHeight,
                                   bool requireAcceleration) {
    if (outputWidth == 0U || outputHeight == 0U) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "HighPrecision 的输出尺寸不能为零");
    }
    StageGraph graph;
    StageRequirement prepare;
    prepare.stage = kPrepareStage;
    prepare.name = "HighPrecision 预处理";
    // 配方的 kernel 走 computeProviding，**不是** imageProcessing——
    // 那个协议描述的是固定功能 2D，它自己的注释就写着要如实拒绝这一类。
    prepare.capability = capabilities::computeProviding;
    ImageDescriptor output;
    output.width = outputWidth;
    output.height = outputHeight;
    output.sample = SampleType::unorm8;
    output.channels = ChannelOrder::bgra;
    output.bitsPerSample = 8;
    output.hasAlpha = true;
    output.validRegion = Rect{0, 0, outputWidth, outputHeight};
    prepare.output = output;
    prepare.outputCount = 1;
    ComputeRequest probe;
    probe.kernel = kPrepareKernel;
    probe.imageInputCount = 1;
    probe.bufferInputCount = 0;
    probe.parameterBytes = sizeof(PrepareKernelParameters);
    prepare.computeProbe = probe;
    prepare.requiresAcceleration = requireAcceleration;
    graph.stages.push_back(std::move(prepare));
    return graph;
}

}  // namespace pano::recipes::highprecision
