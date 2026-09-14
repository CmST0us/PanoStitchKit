#include "pano/recipes/studio1211/metal_ai_compute.hpp"
#include "pano/core/profile.hpp"
#include "pano/recipes/studio1211/seam.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
namespace pano::recipes::studio1211 {
namespace h = platforms::host;
Result<std::vector<ResourceLease>> Studio1211MetalAiCompute::submit(
    const ComputeRequest &request, std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
  if (!supports(request) || images.size() != request.imageInputCount ||
      !buffers.empty() || parameters.size() != request.parameterBytes ||
      outputs.size() != request.outputCount)
    return makeError(domain::platform, ErrorCode::invalidArgument,
                     "Invalid native ordinary request");
  std::vector<void *> textures;
  for (const auto &image : images) {
    if (!image.valid() || image.domain() != domain_)
      return makeError(domain::platform, ErrorCode::incompatibleSurface,
                       "Native ordinary needs Metal inputs");
    if (auto st = image.lease().ready().wait(); !st)
      return std::move(st).error();
    auto descriptor = pool_->planeDescriptorFor(image.lease().descriptor(), 0);
    if (!descriptor) return std::move(descriptor).error();
    if (descriptor.value().width != image.descriptor().width ||
        descriptor.value().height != image.descriptor().height)
      return makeError(domain::platform, ErrorCode::invalidArgument,
                       "Native input descriptor does not match its texture");
    auto tex = pool_->textureFor(image.lease().descriptor());
    if (!tex)
      return std::move(tex).error();
    textures.push_back(tex.value());
  }
  std::vector<void *> destinations;
  for (const auto &output : outputs) {
    auto desc = pool_->planeDescriptorFor(output.descriptor(), 0);
    if (!desc)
      return std::move(desc).error();
    if (desc.value().width != request.output.width ||
        desc.value().height != request.output.height)
      return makeError(domain::platform, ErrorCode::invalidArgument,
                       "Native output geometry mismatch");
    auto tex = pool_->textureFor(output.descriptor());
    if (!tex)
      return std::move(tex).error();
    destinations.push_back(tex.value());
  }
  if (request.kernel == kAiPrepareKernel) {
    AiPrepareKernelParameters p{};
    std::memcpy(&p, parameters.data(), sizeof(p));
    if (p.filterVerticalAlphaEdges > 1 ||
        !(images[0].descriptor() == images[1].descriptor()))
      return makeError(domain::platform, ErrorCode::invalidArgument,
                       "Invalid native prepare geometry");
    auto source = native_->importTextures(textures[0], textures[1],
                                          images[0].descriptor());
    if (!source)
      return std::move(source).error();
    auto result = native_->prepare(source.value().upper, source.value().lower,
                                   p.filterVerticalAlphaEdges != 0);
    if (!result)
      return std::move(result).error();
    if (auto st = native_->writeTexture(result.value().firstModel.span(),
                                        destinations[0]);
        !st)
      return std::move(st).error();
    if (auto st = native_->writeTexture(result.value().secondModel.span(),
                                        destinations[1]);
        !st)
      return std::move(st).error();
  } else if (request.kernel == kAiMotionKernel) {
    for (unsigned eye = 0; eye < 2; ++eye) {
      auto input =
          native_->readSmallTexture(textures[eye], images[eye].descriptor());
      if (!input)
        return std::move(input).error();
      auto result = native_->motion(input.value().span(), request.output.width,
                                    request.output.height);
      if (!result)
        return std::move(result).error();
      if (auto st =
              native_->writeTexture(result.value().span(), destinations[eye]);
          !st)
        return std::move(st).error();
    }
  } else {
    ProfileScope profile{"ordinary.native.compose"};
    AiComposeKernelParameters p{};
    std::memcpy(&p, parameters.data(), sizeof(p));
    if (p.filterVerticalAlphaEdges || p.columnCompensation != 1 ||
        p.useTemporal > 1 || p.applyProductFilter > 1 ||
        p.applyWrapEdgeProcess > 1 ||
        !(images[0].descriptor() == images[1].descriptor()) ||
        !(images[0].descriptor() == request.output))
      return makeError(
          domain::platform, ErrorCode::unsupportedCombination,
          "Native ordinary requires unfiltered CPST seams of equal size");
    auto size =
        aiFlowComputationSize(request.output.width, request.output.height);
    if (!size)
      return std::move(size).error();
    if (size.value().first != p.motionWidth ||
        size.value().second != p.motionHeight)
      return makeError(domain::platform, ErrorCode::invalidArgument,
                       "Native motion geometry mismatch");
    for (unsigned eye = 0; eye < 2; ++eye) {
      const auto &d = images[2 + eye].descriptor();
      if (d.width != p.motionWidth || d.height != p.motionHeight ||
          d.channels != ChannelOrder::rgba || d.sample != SampleType::unorm8 ||
          d.bitsPerSample != 8)
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Native motion input mismatch");
    }
    auto source =
        native_->importTextures(textures[0], textures[1], request.output);
    if (!source)
      return std::move(source).error();
    auto upper = source.value().upper, lower = source.value().lower;
    h::ImageBuffer motion[2];
    AiModelOutput model;
    for (unsigned eye = 0; eye < 2; ++eye) {
      if (p.useTemporal) {
        auto v = native_->readSmallTexture(textures[2 + eye],
                                           images[2 + eye].descriptor());
        if (!v)
          return std::move(v).error();
        motion[eye] = std::move(v).value();
      }
      if (images[4 + eye].descriptor().width != kAiFlowOutputWidth ||
          images[4 + eye].descriptor().height != kAiFlowOutputHeight ||
          images[4 + eye].descriptor().channels != ChannelOrder::rg ||
          images[4 + eye].descriptor().sample != SampleType::float32 ||
          images[4 + eye].descriptor().bitsPerSample != 32)
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Native flow geometry mismatch");
      auto f = native_->readSmallTexture(textures[4 + eye],
                                         images[4 + eye].descriptor());
      if (!f)
        return std::move(f).error();
      auto &out = eye ? model.secondToFirst : model.firstToSecond;
      out.width = kAiFlowOutputWidth;
      out.height = kAiFlowOutputHeight;
      out.rowStride = out.width * 2;
      out.values.resize(out.rowStride * out.height);
      std::memcpy(out.values.data(), f.value().pixels.data(),
                  out.values.size() * sizeof(float));
    }
    auto initial = native_->bounds(upper, lower, 0.5f);
    if (!initial)
      return std::move(initial).error();
    std::vector<float> thresholds(request.output.width);
    float height = float(request.output.height), epsilon = 1e-6f;
    for (size_t x = 0; x < thresholds.size(); ++x) {
      int bottom = initial.value().firstImageLastValidRow[x],
          top = initial.value().secondImageFirstValidRow[x];
      if (bottom - top < int(kAiFlowMinimumOverlap))
        continue;
      float half = (float(bottom - top) - float(kAiFlowMinimumOverlap)) * 0.5f,
            he = height + epsilon;
      thresholds[x] = std::min(
          std::min(half / (1.0f - (float(bottom) - half) / he) + epsilon,
                   he * half / (float(top) + half) + epsilon),
          height);
    }
    AiFlowOptions options;
    options.materializeDiagnosticFlows = false;
    options.applyProductFilter = p.applyProductFilter;
    options.applyWrapEdgeProcess = p.applyWrapEdgeProcess;
    auto flow = composeAiFlowWithThresholds(
        request.output.width, request.output.height, motion[0].span(),
        motion[1].span(), model, std::move(thresholds), options,
        p.useTemporal ? &temporal_ : nullptr);
    if (!flow)
      return std::move(flow).error();
    auto a = native_->mask(upper, p.motionWidth, p.motionHeight),
         b = native_->mask(lower, p.motionWidth, p.motionHeight);
    if (!a)
      return std::move(a).error();
    if (!b)
      return std::move(b).error();
    auto seam = seamFinder_.compute(flow.value().firstToSecondGrid.span(),
                                    flow.value().secondToFirstGrid.span(),
                                    MaskSpan{a.value().data(), p.motionWidth,
                                             p.motionHeight, p.motionWidth},
                                    MaskSpan{b.value().data(), p.motionWidth,
                                             p.motionHeight, p.motionWidth});
    if (!seam)
      return std::move(seam).error();
    auto rows = upscaleSeamPrecise(seam.value().seamY,
                                   seam.value().seamY.size(), p.motionHeight,
                                   request.output.width, request.output.height);
    if (!rows)
      return std::move(rows).error();
    auto warped = native_->warpViews(upper, lower, flow.value());
    if (!warped)
      return std::move(warped).error();
    auto bounds =
        native_->bounds(warped.value().upper, warped.value().lower, 0.99f);
    if (!bounds)
      return std::move(bounds).error();
    auto gains =
        compensation_.analyze(warped.value().upper, warped.value().lower);
    if (!gains)
      return std::move(gains).error();
    if (auto st = native_->blendTexture(
            warped.value().upper, warped.value().lower, bounds.value(),
            rows.value(), gains.value().parameters,
            h::CompensationDevice::keepTranslucent, destinations[0]);
        !st)
      return std::move(st).error();
    if (auto st = tables_->publish(std::move(gains.value().tables)); !st)
      return std::move(st).error();
  }
  std::vector<ResourceLease> result;
  for (auto &output : outputs) {
    auto lease = std::move(output).publish(immediateCompletion());
    if (!lease)
      return std::move(lease).error();
    result.push_back(std::move(lease).value());
  }
  ++dispatches_;
  return result;
}
} // namespace pano::recipes::studio1211
