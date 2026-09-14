#include "pano/recipes/studio1211/compensate_pair.hpp"

#include <cstring>
#include <utility>

#include "pano/platforms/host/compensation_correct.hpp"
#include "pano/platforms/host/image_view.hpp"

namespace pano::recipes::studio1211 {
namespace {

using platforms::host::ImageSpan;

// 与 `ai_compose` 那一步同一条判据：带 alpha 的 8 位图。
bool isSeam(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::unorm8 && descriptor.hasAlpha &&
           descriptor.bitsPerSample == 8 &&
           (descriptor.channels == ChannelOrder::bgra ||
            descriptor.channels == ChannelOrder::rgba);
}

Result<ImageSpan> mappedSpan(const MappedImageView& view,
                             const ImageDescriptor& descriptor) {
    auto plane = view.plane(0U);
    if (!plane) return std::move(plane).error();
    return ImageSpan{reinterpret_cast<const std::uint8_t*>(plane.value().data),
                     plane.value().rowStride, descriptor};
}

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
    // 映射视图必须在 publish 之前销毁：发布之后这块内存就是只读的了。
    view.value().reset();
    return std::move(lease).publish(immediateCompletion());
}

}  // namespace

Studio1211PairCompensation::Studio1211PairCompensation(
    std::shared_ptr<ResourceAccess> access, ResourceDomainID domain,
    bool useLsc, std::shared_ptr<AiCompensationStatistics> statistics,
    PairCorrection correction, PairCorrectionInto correctionInto)
    : access_(std::move(access)),
      domain_(domain),
      compensation_(useLsc, 0, std::move(statistics)), correction_(std::move(correction)), correctionInto_(std::move(correctionInto)) {}

bool Studio1211PairCompensation::supports(const ComputeRequest& request) const {
    if (request.kernel != kCompensatePairKernel) return false;
    // 两进两出。少一张不会"只补偿一路"——那一对是同一次分析的两侧。
    if (request.imageInputCount != 2U || request.outputCount != 2U) return false;
    if (request.bufferInputCount != 0U) return false;
    if (request.parameterBytes != 0U) return false;
    return isSeam(request.output);
}

std::size_t Studio1211PairCompensation::compensationFrameCount() const noexcept {
    return compensation_.frameCount();
}

void Studio1211PairCompensation::reset() { compensation_.reset(); }

Result<platforms::host::AiCompensation> Studio1211PairCompensation::analyzePair(
    ImageSpan first, ImageSpan second) {
    if (auto status = first.validate(); !status) return status.error();
    if (auto status = second.validate(); !status) return status.error();
    if (!isSeam(first.descriptor) || first.descriptor != second.descriptor)
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "Invalid compensation analysis pair");
    auto analyzed = compensation_.analyze(first,
                                         second);
    if (!analyzed) return std::move(analyzed).error();
    // 七张表先交出去：柱面在这一帧的后面取。交接失败说明没人声明过本帧，
    // 那是绑定与 provider 的顺序问题，必须当场说出来。
    if (Status ok = tables_->publish(std::move(analyzed.value().tables)); !ok) {
        return std::move(ok).error();
    }
    return std::move(analyzed.value().parameters);
}

Result<std::vector<ResourceLease>> Studio1211PairCompensation::submit(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    if (!supports(request)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "这个 provider 不做这个 kernel");
    }
    // 数量自己核对，不相信调用方。
    if (images.size() != 2U || outputs.size() != 2U || !buffers.empty() ||
        !parameters.empty()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "补偿这一步要两张输入、两张输出、没有缓冲与参数");
    }
    if (!isSeam(images[0].descriptor()) || !isSeam(images[1].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "补偿的两张输入必须是带 alpha 的 8 位图");
    }

    if (!(images[0].descriptor() == request.output) || !(images[1].descriptor() == request.output) ||
        !outputs[0].valid() || !outputs[1].valid() ||
        outputs[0].descriptor().allocation == outputs[1].descriptor().allocation)
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "补偿要求同规格输入与不同的输出分配");

    auto firstView = access_->mapRead(images[0]);
    if (!firstView) return std::move(firstView).error();
    auto secondView = access_->mapRead(images[1]);
    if (!secondView) return std::move(secondView).error();
    auto first = mappedSpan(*firstView.value(), images[0].descriptor());
    if (!first) return std::move(first).error();
    auto second = mappedSpan(*secondView.value(), images[1].descriptor());
    if (!second) return std::move(second).error();

    auto analyzed = analyzePair(first.value(), second.value());
    if (!analyzed) return analyzed.error();
    // **采样策略是参考实现写死的 2**（`keepTranslucent`）：旧实现那一行是
    // `correctDjiAiSeamImages(..., 2)`。见头文件抬头。
    if (correctionInto_) {
        std::unique_ptr<MappedImageView> mapped[2];
        std::array<std::span<std::uint8_t>, 2> destinations;
        std::array<std::size_t, 2> strides;
        for (unsigned i = 0; i < 2; ++i) {
            auto view = access_->mapOutput(outputs[i], request.output);
            if (!view) return std::move(view).error();
            mapped[i] = std::move(view).value();
            auto plane = mapped[i]->plane(0);
            if (!plane) return std::move(plane).error();
            strides[i] = plane.value().rowStride;
            destinations[i] = {plane.value().data, strides[i] * request.output.height};
        }
        if (auto status = correctionInto_(first.value(), second.value(), analyzed.value(),
                                          destinations, strides); !status)
            return std::move(status).error();
        mapped[0].reset(); mapped[1].reset();
        std::vector<ResourceLease> published;
        for (auto& output : outputs) {
            auto lease = std::move(output).publish(immediateCompletion());
            if (!lease) return std::move(lease).error();
            published.push_back(std::move(lease).value());
        }
        return published;
    }
    auto corrected = correction_
        ? correction_(first.value(), second.value(), analyzed.value())
        : platforms::host::correctCompensation(
        first.value(), second.value(),
        analyzed.value(),
        platforms::host::CompensationDevice::keepTranslucent);
    if (!corrected) return std::move(corrected).error();

    std::vector<ResourceLease> published;
    published.reserve(outputs.size());
    for (std::size_t index = 0; index < outputs.size(); ++index) {
        auto lease = publishImage(*access_, std::move(outputs[index]),
                                  request.output,
                                  corrected.value()[index].span());
        if (!lease) return std::move(lease).error();
        published.push_back(std::move(lease).value());
    }
    return published;
}

}  // namespace pano::recipes::studio1211
