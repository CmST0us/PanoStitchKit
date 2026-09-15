#include "pano/recipes/studio1211/gles_compensation_statistics.hpp"

#include "pano/core/profile.hpp"
#include "pano/core/half.hpp"
#include <cstring>
#include <algorithm>
#include <cmath>
#include "pano/platforms/host/metal_compatible_math.hpp"
#include <string>
#include <utility>
#include <vector>

#include "pano/platforms/gles/kernels/ai_resample.hpp"
#include "pano/platforms/gles/transfer.hpp"

namespace pano::recipes::studio1211 {
namespace {

using platforms::gles::GlesContext;
using platforms::gles::GlesResourceCache;
using platforms::gles::GlUint;

#include "gles_statistics_reduction.inc"

class GlesStatistics final : public AiCompensationStatistics {
  public:
    explicit GlesStatistics(GlesContext &context) : context_(&context), cache_(context.api()) {}

    Result<platforms::host::CompensationPreparedImages>
    prepare(const platforms::host::ImageSpan &first, const platforms::host::ImageSpan &second,
            std::uint32_t top, std::uint32_t roi, std::uint32_t width,
            std::uint32_t height) override {
        return prepareImpl(first, second, top, roi, width, height, true);
    }

    Result<AiCompensationPreparedViews> prepareViews(platforms::host::ImageSpan first,
                                                     platforms::host::ImageSpan second,
                                                     std::uint32_t top, std::uint32_t roi,
                                                     std::uint32_t width,
                                                     std::uint32_t height) override {
        // Analysis consumes only blurred statistics. The unblurred crop remains
        // a GPU intermediate; materialize it only for the diagnostic prepare API.
        auto prepared = prepareImpl(first, second, top, roi, width, height, false);
        if (!prepared)
            return prepared.error();
        auto owner = std::make_shared<platforms::host::CompensationPreparedImages>(
            std::move(prepared).value());
        return AiCompensationPreparedViews{
            {owner->statistics[0].span(), owner->statistics[1].span()}, owner};
    }

    Result<AiCompensationAnalysisInputs> prepareAnalysis(host::ImageSpan a, host::ImageSpan b,
                                                         std::uint32_t top, std::uint32_t roi,
                                                         std::uint32_t w, std::uint32_t h,
                                                         float masked, float valid,
                                                         float threshold) override {
        if (!b.descriptor.hasAlpha || w < 32 || w > 1920 || h > 16384 || !std::isfinite(masked) ||
            masked < 0 || masked > 1 || !std::isfinite(valid) || valid < 0 || valid > 1 ||
            !std::isfinite(threshold) || threshold < 0 || threshold > 1)
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "Invalid GPU statistics geometry or thresholds");
        if (!frame_ || frame_.use_count() != 1)
            frame_ = std::make_shared<GpuStatisticsFrame>(*context_);
        auto prepared = prepareImpl(a, b, top, roi, w, h, false, &frame_->cache, &frame_->textures);
        if (!prepared)
            return prepared.error();
        auto descriptor = a.descriptor;
        descriptor.width = w;
        descriptor.height = h;
        descriptor.validRegion = Rect{};
        if (auto ok = frame_->initialize(descriptor); !ok)
            return ok.error();
        auto collected = frame_->collect(masked, valid, threshold);
        if (!collected)
            return collected.error();
        AiCompensationAnalysisInputs result;
        // Only geometry is consumed by CPU solving. Pixel access is explicitly
        // supplied by collectColor; these are not host-mappable image views.
        for (auto &view : result.prepared.statistics)
            view.descriptor = descriptor;
        result.prepared.owner = frame_;
        result.collected = std::move(collected).value();
        result.collected.collectColor = [frame =
                                             frame_](const host::ColorColumnGeometry &geometry) {
            return frame->color(geometry);
        };
        return result;
    }

    // Reuse the host provider's guarded ARM conversion, preserving per-row half
    // accumulation. Its worker-local FPCR check falls back to portable rounding
    // for incompatible environments; non-ARM builds also remain portable.
    Result<platforms::host::HistogramStatistics> histogram(platforms::host::ImageSpan a,
                                                           platforms::host::ImageSpan b,
                                                           float masked, float valid) override {
        ProfileScope profile{"compensation.cpu.histogram"};
        return platforms::host::collectHistogramStatistics(
            a, b, masked, valid, platforms::host::HalfRounding::nativeFp16);
    }
    Result<platforms::host::ColorStatistics>
    color(platforms::host::ImageSpan a, platforms::host::ImageSpan b,
          platforms::host::ImageSpan mask,
          const platforms::host::ColorColumnGeometry &geometry) override {
        ProfileScope profile{"compensation.cpu.color"};
        return platforms::host::collectColorStatistics(a, b, mask, geometry,
                                                       platforms::host::HalfRounding::nativeFp16);
    }
    Result<platforms::host::EdgeFrameInput>
    edge(platforms::host::ImageSpan a, platforms::host::ImageSpan b, float threshold) override {
        ProfileScope profile{"compensation.cpu.edge"};
        return platforms::host::collectEdgeFrameInput(a, b, threshold,
                                                      platforms::host::HalfRounding::nativeFp16);
    }

  private:
    Result<platforms::host::CompensationPreparedImages>
    prepareImpl(const platforms::host::ImageSpan &first, const platforms::host::ImageSpan &second,
                std::uint32_t top, std::uint32_t roiHeight, std::uint32_t width,
                std::uint32_t height, bool materializeCrops,
                GlesResourceCache *residentCache = nullptr,
                std::array<GlUint, 2> *residentTextures = nullptr) {
        if (Status ok = first.validate(); !ok)
            return std::move(ok).error();
        if (Status ok = second.validate(); !ok)
            return std::move(ok).error();
        const ImageDescriptor &a = first.descriptor;
        const ImageDescriptor &b = second.descriptor;
        if (a.width != b.width || a.height != b.height || a.sample != b.sample ||
            a.channels != b.channels) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "补偿前置的两路尺寸或像素格式不一致");
        }
        if (a.sample != SampleType::unorm8 || !a.hasAlpha ||
            (a.channels != ChannelOrder::rgba && a.channels != ChannelOrder::bgra)) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "补偿前置只实现了 8 bit 四通道带 alpha 的输入");
        }
        if (width == 0U || height == 0U || roiHeight == 0U || top >= a.height ||
            roiHeight > a.height - top) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "补偿前置的裁剪窗口或 DSP 网格不合法");
        }
        if (Status ok = context_->makeCurrent(); !ok)
            return std::move(ok).error();

        auto &workingCache = residentCache ? *residentCache : cache_;
        ProfileScope prepareProfile{"compensation.gles.prepare"};
        platforms::host::CompensationPreparedImages result;
        ImageDescriptor target = a;
        target.width = width;
        target.height = height;
        target.validRegion = Rect{};
        const platforms::host::ImageSpan inputs[] = {first, second};
        std::array<GlUint, 2> crops{}, blurs{};
        for (unsigned eye = 0; eye < 2U; ++eye) {
            const std::string prefix = "studio1211.compensation." + std::to_string(eye);
            // **倒着上传**：旧实现那条的源是倒置的 warp 纹理，裁剪按
            // `sourceFlipped=true` 采。见头文件——这里翻与不翻不是逐位等价的。
            ProfileScope uploadProfile{"compensation.gles.upload"};
            auto source = uploadFlipped(prefix + ".input", inputs[eye], workingCache);
            if (!source)
                return std::move(source).error();

            uploadProfile.finish();
            ProfileScope dispatchProfile{"compensation.gles.dispatch"};
            platforms::gles::kernels::ResampleOptions crop;
            crop.filter = platforms::gles::kernels::ResampleFilter::linearHalf;
            crop.sampling = platforms::gles::kernels::ResampleSampling::native;
            crop.sourceFlipped = true;
            crop.cropOffset = static_cast<float>(top) / static_cast<float>(a.height);
            crop.cropScale = static_cast<float>(roiHeight) / static_cast<float>(a.height);
            auto cropped = platforms::gles::kernels::encodeAiResample(
                *context_, workingCache, source.value(), width, height, crop, prefix + ".crop");
            if (!cropped)
                return std::move(cropped).error();

            platforms::gles::kernels::ResampleOptions blur;
            blur.filter = platforms::gles::kernels::ResampleFilter::gaussianSigma15;
            blur.sampling = platforms::gles::kernels::ResampleSampling::native;
            blur.sourceFlipped = true;
            auto blurred = platforms::gles::kernels::encodeAiResample(
                *context_, workingCache, cropped.value(), width, height, blur, prefix + ".blur");
            if (!blurred)
                return std::move(blurred).error();

            dispatchProfile.finish();
            crops[eye] = cropped.value();
            blurs[eye] = blurred.value();
        }
        if (residentTextures) {
            *residentTextures = blurs;
            return result;
        }
        // Submit both eyes before the first blocking readback, so the CPU does
        // not drain the GPU queue between the two independent preparations.
        for (unsigned eye = 0; eye < 2U; ++eye) {
            const std::string prefix = "studio1211.compensation." + std::to_string(eye);
            if (materializeCrops) {
                ProfileScope cropReadProfile{"compensation.gles.read_crop"};
                auto cropped = readBack(prefix + ".crop.readback", crops[eye], target);
                if (!cropped)
                    return cropped.error();
                result.cropped[eye] = std::move(cropped).value();
            }
            ProfileScope blurReadProfile{"compensation.gles.read_blur"};
            auto blurred = readBack(prefix + ".blur.readback", blurs[eye], target);
            if (!blurred)
                return blurred.error();
            result.statistics[eye] = std::move(blurred).value();
        }
        return result;
    }

  private:
    Result<GlUint> uploadFlipped(const std::string &slot, const platforms::host::ImageSpan &image,
                                 GlesResourceCache &cache) {
        const std::uint32_t width = image.descriptor.width;
        const std::uint32_t height = image.descriptor.height;
        const std::size_t rowBytes = static_cast<std::size_t>(width) * 4U;
        std::vector<std::uint8_t> flipped(rowBytes * height);
        for (std::uint32_t row = 0; row < height; ++row) {
            std::memcpy(flipped.data() + static_cast<std::size_t>(row) * rowBytes,
                        image.row(height - 1U - row), rowBytes);
        }
        // `uploadBgra8` 会换 R/B——旧实现的 `uploadBgra8` 也换，所以纹理里两边
        // 都是真 RGB。读回那一侧同样换回来，于是字节序一路一致。
        return platforms::gles::uploadBgra8(context_->api(), cache, slot, flipped, width, height,
                                            rowBytes);
    }

    Result<platforms::host::ImageBuffer> readBack(const std::string &slot, GlUint texture,
                                                  const ImageDescriptor &target) {
        auto allocated = platforms::host::ImageBuffer::allocate(target);
        if (!allocated)
            return std::move(allocated).error();
        platforms::host::ImageBuffer image = std::move(allocated).value();
        auto framebuffer = cache_.framebuffer(slot);
        if (!framebuffer)
            return std::move(framebuffer).error();
        // **翻两次。** 着色器按 `size.y-1-y` 写，读回时 GL 的 framebuffer 首行又
        // 在底部；两次合起来才回到自上而下。与 `kernels::aiResample` 的便利入口
        // 同一条理由。
        if (Status ok = platforms::gles::readBackBgra8(
                context_->api(), framebuffer.value(), texture, target.width, target.height, true,
                std::span<std::uint8_t>{image.pixels}, image.rowStride);
            !ok) {
            return std::move(ok).error();
        }
        return image;
    }

    std::shared_ptr<GpuStatisticsFrame> frame_;
    GlesContext *context_;
    GlesResourceCache cache_;
};

} // namespace

std::shared_ptr<AiCompensationStatistics>
makeGlesCompensationStatistics(platforms::gles::GlesContext &context) {
    return std::make_shared<GlesStatistics>(context);
}

} // namespace pano::recipes::studio1211
