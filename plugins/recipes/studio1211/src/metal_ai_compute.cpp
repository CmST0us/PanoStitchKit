#include "pano/recipes/studio1211/metal_ai_compute.hpp"
#include "pano/core/profile.hpp"
#include "pano/recipes/studio1211/seam.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
namespace pano::recipes::studio1211 {
namespace h = platforms::host;
std::unique_ptr<ComputePreparation> Studio1211MetalAiCompute::takeFramePreparation() {
  if (!preparedSource_) return {};
  auto packet=std::make_unique<PreparedPacket>();
  packet->source=std::move(*preparedSource_); preparedSource_.reset();
  packet->images=native_;
  packet->reservation=std::make_shared<int>(0);
  reservations_[preparationSlot_]=packet->reservation;
  return packet;
}
Result<std::vector<ResourceLease>> Studio1211MetalAiCompute::submitPrepared(
    const ComputeRequest& request,std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,std::span<const std::byte> parameters,
    std::span<WritableLease> outputs,std::unique_ptr<ComputePreparation> preparation) {
  if (!preparation) return submit(request,images,buffers,parameters,outputs);
  auto* packet=dynamic_cast<PreparedPacket*>(preparation.get());
  if (!packet || request.kernel!=kAiComposeKernel || !packet->source.matches(images))
    return makeError(domain::platform,ErrorCode::invalidArgument,"Mismatched native frame preparation");
  // Consume on the originating backend to retain actual Metal buffer identity.
  // Its reservation prevents the producer from reusing scratch until completion.
  auto previous=native_;
  native_=packet->images;
  preparedSource_=std::move(packet->source);
  auto result=submit(request,images,buffers,parameters,outputs);
  if (pendingPostprocess_) pendingPostprocess_->holdOwner(packet->reservation);
  preparedSource_.reset(); native_=std::move(previous);
  return result;
}
Result<std::vector<ResourceLease>> Studio1211MetalAiCompute::submit(
    const ComputeRequest &request, std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
  if (!supports(request) || images.size() != request.imageInputCount ||
      !buffers.empty() || parameters.size() != request.parameterBytes ||
      outputs.size() != request.outputCount)
    return makeError(domain::platform, ErrorCode::invalidArgument,
                     "Invalid native ordinary request");
  if(pendingPostprocess_) {
    auto status=pendingPostprocess_->finish();pendingPostprocess_.reset();
    if(!status)return std::move(status).error();
  }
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
    preparedSource_.reset();
    if (!preparationImages_[0]) preparationImages_[0]=native_;
    std::size_t slot=0;
    while (slot<reservations_.size() && !reservations_[slot].expired()) ++slot;
    if (slot==reservations_.size())
      return makeError(domain::platform,ErrorCode::notReady,"Both native preparation slots are in use");
    if (!preparationImages_[slot]) {
      auto backend=makeResidentMetalAiImages();
      if (!backend) return std::move(backend).error();
      preparationImages_[slot]=std::move(backend).value();
    }
    preparationSlot_=slot; native_=preparationImages_[slot];
    auto size=aiFlowComputationSize(images[0].descriptor().width,images[0].descriptor().height);
    if(!size)return std::move(size).error();
    auto prepared=native_->prepareNative(textures[0],textures[1],images[0].descriptor(),
        p.filterVerticalAlphaEdges!=0,{destinations[0],destinations[1]},
        size.value().first,size.value().second);
    if(!prepared)return std::move(prepared).error();
    preparedSource_.emplace(PreparedSource{{images[0],images[1]},
        std::move(prepared.value().views),std::move(prepared.value().inspection)});
  } else if (request.kernel == kAiMotionKernel) {
    std::array<h::ImageSpan,2> spans;
    std::array<void*,2> inputBuffers;
    for (unsigned eye = 0; eye < 2; ++eye) {
      auto input=pool_->linearImage(images[eye].lease().descriptor(),images[eye].descriptor());
      if(!input)return std::move(input).error();
      spans[eye]={input.value().data,input.value().rowStride,images[eye].descriptor()};
      inputBuffers[eye]=input.value().buffer;
    }
    if(auto st=native_->motionTextures(spans,request.output.width,request.output.height,
        {destinations[0],destinations[1]},inputBuffers);!st)return std::move(st).error();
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
    std::optional<NativeSeamInspection> preparedInspection;
    auto source = [&]() -> Result<AiWarpedViews> {
      if(preparedSource_ && preparedSource_->matches(images)) {
        preparedInspection=std::move(preparedSource_->inspection);
        auto result=std::move(preparedSource_->views);
        preparedSource_.reset();return result;
      }
      preparedSource_.reset();
      return native_->importTextures(textures[0],textures[1],request.output);
    }();
    if (!source)
      return std::move(source).error();
    auto upper = source.value().upper, lower = source.value().lower;
    h::ImageSpan motion[2];
    AiModelOutput model;
    for (unsigned eye = 0; eye < 2; ++eye) {
      if (p.useTemporal) {
        auto v=pool_->linearImage(images[2+eye].lease().descriptor(),images[2+eye].descriptor());
        if(!v)return std::move(v).error();
        motion[eye]={v.value().data,v.value().rowStride,images[2+eye].descriptor()};
      }
      if (images[4 + eye].descriptor().width != kAiFlowOutputWidth ||
          images[4 + eye].descriptor().height != kAiFlowOutputHeight ||
          images[4 + eye].descriptor().channels != ChannelOrder::rg ||
          images[4 + eye].descriptor().sample != SampleType::float32 ||
          images[4 + eye].descriptor().bitsPerSample != 32)
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Native flow geometry mismatch");
      auto f=pool_->linearImage(images[4+eye].lease().descriptor(),images[4+eye].descriptor());
      if(!f)return std::move(f).error();
      auto &out = eye ? model.secondToFirst : model.firstToSecond;
      out.width = kAiFlowOutputWidth;
      out.height = kAiFlowOutputHeight;
      out.rowStride = out.width * 2;
      out.values.resize(out.rowStride * out.height);
      for(size_t y=0;y<out.height;++y)
        std::memcpy(out.values.data()+y*out.rowStride,f.value().data+y*f.value().rowStride,out.rowStride*sizeof(float));
    }
    auto initial = preparedInspection
        ? Result<NativeSeamInspection>{std::move(*preparedInspection)}
        : native_->inspect(upper, lower, p.motionWidth, p.motionHeight);
    if (!initial)
      return std::move(initial).error();
    std::vector<float> thresholds(request.output.width);
    float height = float(request.output.height), epsilon = 1e-6f;
    for (size_t x = 0; x < thresholds.size(); ++x) {
      int bottom = initial.value().bounds.firstImageLastValidRow[x],
          top = initial.value().bounds.secondImageFirstValidRow[x];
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
    ProfileScope flowProfile{"ordinary.native.flow"};
    auto flow = composeAiFlowWithThresholds(
        request.output.width, request.output.height, motion[0],
        motion[1], model, std::move(thresholds), options,
        p.useTemporal ? &temporal_ : nullptr);
    flowProfile.finish();
    if (!flow)
      return std::move(flow).error();
    ProfileScope seamProfile{"ordinary.native.seam"};
    auto seam = seamFinder_.compute(flow.value().firstToSecondGrid.span(),
                                    flow.value().secondToFirstGrid.span(),
                                    MaskSpan{initial.value().masks[0].data(), p.motionWidth,
                                             p.motionHeight, p.motionWidth},
                                    MaskSpan{initial.value().masks[1].data(), p.motionWidth,
                                             p.motionHeight, p.motionWidth});
    if (!seam)
      return std::move(seam).error();
    auto rows = upscaleSeamPrecise(seam.value().seamY,
                                   seam.value().seamY.size(), p.motionHeight,
                                   request.output.width, request.output.height);
    if (!rows)
      return std::move(rows).error();
    seamProfile.finish();
    std::optional<AiCompensationFrame> batchedGains;
    auto warped = [&]() -> Result<NativeWarp> {
      if(!metalStatistics_ || !metalStatistics_->canBatchAnalysis())
        return native_->warpBounds(upper,lower,flow.value());
      return native_->warpBoundsAndConsume(upper,lower,flow.value(),
          [&](const std::shared_ptr<platforms::metal::MetalCommandBatch>& batch,
              h::ImageSpan a,h::ImageSpan b,const std::array<void*,2>& buffers)->Status {
            auto analyzed=compensation_.analyzeWithPreparation(a,b,
                [&](uint32_t top,uint32_t roi,uint32_t w,uint32_t height,float masked,float valid,float edge) {
                  return metalStatistics_->prepareAnalysisInBatch(a,b,top,roi,w,height,masked,valid,edge,batch,buffers);
                });
            if(!analyzed)return std::move(analyzed).error();
            batchedGains=std::move(analyzed).value();return success();
          });
    }();
    if (!warped)return std::move(warped).error();
    auto gains=batchedGains?Result<AiCompensationFrame>{std::move(*batchedGains)}:
        compensation_.analyze(warped.value().views.upper,warped.value().views.lower);
    if (!gains)
      return std::move(gains).error();
    auto batch=native_->blendTextureBatch(
        warped.value().views.upper,warped.value().views.lower,warped.value().bounds,
        rows.value(),gains.value().parameters,h::CompensationDevice::keepTranslucent,destinations[0]);
    if(!batch)return std::move(batch).error();
    pendingPostprocess_=std::move(batch).value();
    pendingPostprocess_->holdOwner(warped.value().views.owner);
    for(const auto& image:images)pendingPostprocess_->hold(image.lease());
    if (auto st = tables_->publish(std::move(gains.value().tables)); !st) {
      (void)pendingPostprocess_->finish();pendingPostprocess_.reset();
      return std::move(st).error();
    }
  }
  std::vector<ResourceLease> result;
  for (auto &output : outputs) {
    auto lease = std::move(output).publish(pendingPostprocess_?pendingPostprocess_->completion():immediateCompletion());
    if (!lease) {
      if(pendingPostprocess_) { (void)pendingPostprocess_->finish();pendingPostprocess_.reset(); }
      return std::move(lease).error();
    }
    if(pendingPostprocess_) {
      pendingPostprocess_->hold(lease.value());
      if(auto st=pool_->attachBatch(lease.value().descriptor(),pendingPostprocess_);!st)return std::move(st).error();
    }
    result.push_back(std::move(lease).value());
  }
  ++dispatches_;
  return result;
}
} // namespace pano::recipes::studio1211
