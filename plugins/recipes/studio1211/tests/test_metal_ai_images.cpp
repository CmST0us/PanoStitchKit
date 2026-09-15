#include "pano/recipes/studio1211/metal_ai_images.hpp"
#include "pano/recipes/studio1211/metal_ai_compute.hpp"
#include "pano/recipes/studio1211/optical_flow.hpp"
#include "pano/recipes/studio1211/dynamic_seam.hpp"
#include "pano/platforms/host/compensation_prepare.hpp"
#include "pano/platforms/metal/resource_pool.hpp"
#include <cstdio>
#include <limits>
#include <random>
#include <thread>
#include <cstring>
using namespace pano;
using namespace pano::recipes::studio1211;
namespace h = pano::platforms::host;
int main() {
  auto gpu = makeResidentMetalAiImages();
  if (!gpu) {
    std::puts(gpu.error().describe().c_str());
#ifdef __APPLE__
    return 1;
#else
    return 77;
#endif
  }
  platforms::metal::MetalContext context;
  if(!context.initialize("#include <metal_stdlib>\nusing namespace metal; kernel void unused(){}",false))return 1;
  auto pool=platforms::metal::MetalResourcePool::create(context);if(!pool)return 1;
  pool.value()->setLinearImageLimit(960,96);
  ImageDescriptor tiny;tiny.width=64;tiny.height=64;tiny.sample=SampleType::unorm8;
  tiny.bitsPerSample=8;tiny.channels=ChannelOrder::rgba;tiny.hasAlpha=true;
  auto target=pool.value()->acquireImage(tiny);if(!target)return 1;
  auto texture=pool.value()->textureFor(target.value().descriptor());if(!texture)return 1;
  auto pixels=h::ImageBuffer::allocate(tiny).value();
  for(size_t i=0;i<pixels.pixels.size();++i)pixels.pixels[i]=uint8_t(i*31+7);
  if(!gpu.value()->writeTexture(pixels.span(),texture.value()))return 1;
  auto read=gpu.value()->readSmallTexture(texture.value(),tiny);
  if(!read||read.value().pixels!=pixels.pixels){std::puts("native texture roundtrip differs");return 1;}
  auto imported=gpu.value()->importTextures(texture.value(),texture.value(),tiny);if(!imported)return 1;
  if(std::memcmp(imported.value().upper.data,pixels.pixels.data(),pixels.pixels.size()))return 1;
  if(gpu.value()->importTextures(texture.value(),texture.value(),tiny)){std::puts("live native inputs overwritten");return 1;}
  std::thread releaseImport([owner=std::move(imported.value().owner)]() mutable {owner.reset();});releaseImport.join();
  {auto again=gpu.value()->importTextures(texture.value(),texture.value(),tiny);if(!again)return 1;}
  auto big=tiny;big.width=7680;big.height=1536;
  if(gpu.value()->readSmallTexture(texture.value(),big)){std::puts("large texture CPU readback allowed");return 1;}
  {
    auto published=std::move(target).value().publish(immediateCompletion());if(!published)return 1;
    ImageSurface input{tiny,published.value()};std::array<ImageSurface,2> inputs{input,input};
    auto output0=pool.value()->acquireImage(tiny),output1=pool.value()->acquireImage(tiny);
    if(!output0||!output1)return 1;
    std::array<WritableLease,2> outputs{std::move(output0).value(),std::move(output1).value()};
    ComputeRequest request;request.kernel=kAiPrepareKernel;request.imageInputCount=2;request.outputCount=2;
    request.parameterBytes=sizeof(AiPrepareKernelParameters);request.output=tiny;request.output.width=960;request.output.height=96;
    Studio1211MetalAiCompute provider(pool.value(),gpu.value(),nullptr);
    AiPrepareKernelParameters params;
    auto result=provider.submit(request,inputs,{},std::as_bytes(std::span{&params,1}),outputs);
    if(result){std::puts("native provider accepted wrong output dimensions");return 1;}
    if(!outputs[0].valid()||!outputs[1].valid()){std::puts("failed native output was published");return 1;}
  }
  int errors = 0;
  std::mt19937 rng(9891);
  auto same = [&](const h::ImageBuffer &a, const h::ImageBuffer &b,
                  const char *label) {
    size_t diff = 0;
    for (size_t i = 0; i < a.pixels.size(); i++)
      if (a.pixels[i] != b.pixels[i]) {
        if (diff++ < 3)
          std::printf("%s %zu: %u/%u\n", label, i, a.pixels[i], b.pixels[i]);
      }
    if (diff) {
      std::printf("%s total %zu\n", label, diff);
      errors++;
    }
  };
  for (unsigned iter = 0; iter < 4; iter++) {
    ImageDescriptor d;
    d.width = iter == 3 ? 7680 : 961;
    d.height = iter == 3 ? 1536 : 193;
    d.sample = SampleType::unorm8;
    d.bitsPerSample = 8;
    d.channels = iter % 2 ? ChannelOrder::bgra : ChannelOrder::rgba;
    d.hasAlpha = true;
    auto a = h::ImageBuffer::allocate(d).value(),
         b = h::ImageBuffer::allocate(d).value();
    for (auto *im : {&a, &b})
      for (auto &v : im->pixels)
        v = uint8_t(rng());
    for(float threshold:{0.0f,0.5f,0.99f,1.0f}) {
      auto cpu=updateWarpedMaskBoundaries(a.span(),b.span(),threshold);
      auto native=gpu.value()->bounds(a.span(),b.span(),threshold);
      if(!cpu||!native||cpu.value().firstImageLastValidRow!=native.value().firstImageLastValidRow||
         cpu.value().secondImageFirstValidRow!=native.value().secondImageFirstValidRow){std::puts("native bounds differ");return 1;}
    }
    std::vector<uint8_t> alpha(size_t(d.width)*d.height);
    for(size_t y=0;y<d.height;++y)for(size_t x=0;x<d.width;++x)alpha[y*d.width+x]=a.row(y)[x*4+3];
    auto mask=resizeMcvLinearMask(MaskSpan{alpha.data(),d.width,d.height,d.width},480,48);
    auto nativeMask=gpu.value()->mask(a.span(),480,48);
    if(!mask||!nativeMask||mask.value()!=nativeMask.value()){std::puts("native mask differs");return 1;}
    auto inspected=gpu.value()->inspect(a.span(),b.span(),480,48);
    auto oldBounds=updateWarpedMaskBoundaries(a.span(),b.span(),0.5f);
    auto maskB=gpu.value()->mask(b.span(),480,48);
    if(!inspected||!oldBounds||!maskB||inspected.value().masks[0]!=nativeMask.value()||
       inspected.value().masks[1]!=maskB.value()||
       inspected.value().bounds.firstImageLastValidRow!=oldBounds.value().firstImageLastValidRow||
       inspected.value().bounds.secondImageFirstValidRow!=oldBounds.value().secondImageFirstValidRow)return 1;
    auto c = prepareAiFlowModelInputs(a.span(), b.span(), iter == 1),
         g = gpu.value()->prepare(a.span(), b.span(), iter == 1);
    if (!c || !g) {
      std::puts((!c ? c.error() : g.error()).describe().c_str());
      return 1;
    }
    same(c.value().firstModel, g.value().firstModel, "prepare first");
    same(c.value().secondModel, g.value().secondModel, "prepare second");
    // Exercise the batched native path with distinct eyes and successive frames.
    // Compare every model/motion byte and inspection result against the CPU path.
    if (d.channels == ChannelOrder::rgba) {
      std::array<WritableLease,2> sources, models, motions;
      std::array<void*,2> sourceTextures, modelTextures, motionTextures, modelBuffers;
      std::array<h::ImageSpan,2> modelSpans;
      auto md=d;md.width=960;md.height=96;
      auto motionDesc=d;motionDesc.width=240;motionDesc.height=48;
      for(unsigned eye=0;eye<2;++eye) {
        auto src=pool.value()->acquireImage(d),model=pool.value()->acquireImage(md),mot=pool.value()->acquireImage(motionDesc);
        if(!src||!model||!mot)return 1;
        sources[eye]=std::move(src).value();models[eye]=std::move(model).value();motions[eye]=std::move(mot).value();
        sourceTextures[eye]=pool.value()->textureFor(sources[eye].descriptor()).value();
        modelTextures[eye]=pool.value()->textureFor(models[eye].descriptor()).value();
        motionTextures[eye]=pool.value()->textureFor(motions[eye].descriptor()).value();
        if(!gpu.value()->writeTexture(eye?b.span():a.span(),sourceTextures[eye]))return 1;
      }
      // Fail after importing, then retry: failed batches must release resident ownership.
      if(gpu.value()->prepareNative(sourceTextures[0],sourceTextures[1],d,false,modelTextures,0,48))return 1;
      auto batch=gpu.value()->prepareNative(sourceTextures[0],sourceTextures[1],d,iter==2,modelTextures,240,48);
      if(!batch){std::puts(batch.error().describe().c_str());return 1;}
      if(gpu.value()->prepareNative(sourceTextures[0],sourceTextures[1],d,false,modelTextures,240,48))return 1;
      auto expected=prepareAiFlowModelInputs(a.span(),b.span(),iter==2);if(!expected)return 1;
      auto expectedBounds=updateWarpedMaskBoundaries(a.span(),b.span(),0.5f);if(!expectedBounds)return 1;
      if(batch.value().inspection.bounds.firstImageLastValidRow!=expectedBounds.value().firstImageLastValidRow ||
         batch.value().inspection.bounds.secondImageFirstValidRow!=expectedBounds.value().secondImageFirstValidRow)return 1;
      for(unsigned eye=0;eye<2;++eye) {
        auto model=gpu.value()->readSmallTexture(modelTextures[eye],md);if(!model)return 1;
        same(model.value(),eye?expected.value().secondModel:expected.value().firstModel,"batch model");
        auto expectedMask=gpu.value()->mask(eye?b.span():a.span(),240,48);
        if(!expectedMask||batch.value().inspection.masks[eye]!=expectedMask.value())return 1;
        auto linear=pool.value()->linearImage(models[eye].descriptor(),md);if(!linear)return 1;
        modelSpans[eye]={linear.value().data,linear.value().rowStride,md};modelBuffers[eye]=linear.value().buffer;
      }
      if(!gpu.value()->motionTextures(modelSpans,240,48,motionTextures,modelBuffers))return 1;
      for(unsigned eye=0;eye<2;++eye) {
        auto expectedMotion=resampleAiFlowMotion(eye?expected.value().secondModel.span():expected.value().firstModel.span(),240,48);
        auto actual=gpu.value()->readSmallTexture(motionTextures[eye],motionDesc);
        if(!expectedMotion||!actual)return 1;
        same(actual.value(),expectedMotion.value(),"batch motion");
      }
    }
    auto cm = resampleAiFlowMotion(c.value().firstModel.span(), 240, 48),
         gm = gpu.value()->motion(c.value().firstModel.span(), 240, 48);
    if (!cm || !gm)
      return 1;
    same(cm.value(), gm.value(), "motion");
    AiFlowResult flow;
    flow.computationWidth = 240;
    flow.computationHeight = 48;
    flow.flowScaleW = float(d.width) / 240;
    flow.flowScaleH = float(d.height) / 48;
    flow.alignmentGrid.width = 240;
    flow.alignmentGrid.height = 48;
    flow.alignmentGrid.rowStride = 480;
    flow.alignmentGrid.values.resize(240 * 48 * 2);
    for (auto &v : flow.alignmentGrid.values)
      v = float(int(rng() % 1000) - 500) * 0.003f;
    flow.flowThresholds.resize(d.width);
    for (auto &v : flow.flowThresholds)
      v = float(rng() % 20);
    auto cw = warpAiFlowAlignedPair(a.span(), b.span(), flow),
         gw = gpu.value()->warp(a.span(), b.span(), flow);
    if (!cw || !gw) {
      std::puts((!cw ? cw.error() : gw.error()).describe().c_str());
      return 1;
    }
    same(cw.value().upper, gw.value().upper, "warp upper");
    same(cw.value().lower, gw.value().lower, "warp lower");
    {
      auto combined=gpu.value()->warpBounds(a.span(),b.span(),flow);
      auto expected=updateWarpedMaskBoundaries(cw.value().upper.span(),cw.value().lower.span(),0.99f);
      if(!combined||!expected||combined.value().bounds.firstImageLastValidRow!=expected.value().firstImageLastValidRow||
         combined.value().bounds.secondImageFirstValidRow!=expected.value().secondImageFirstValidRow)return 1;
      for(unsigned y=0;y<d.height;++y)
        if(std::memcmp(combined.value().views.upper.row(y),cw.value().upper.row(y),d.width*4)||
           std::memcmp(combined.value().views.lower.row(y),cw.value().lower.row(y),d.width*4))return 1;
    }
    if(iter==0 || iter==3) {
      auto statistics=MetalCompensation::create(true,true);if(!statistics)return 1;
      auto expected=h::prepareCompensationImages(cw.value().upper.span(),cw.value().lower.span(),0,d.height,192,32);
      if(!expected)return 1;
      auto failed=gpu.value()->warpBoundsAndConsume(a.span(),b.span(),flow,
          [](const auto&,h::ImageSpan,h::ImageSpan,const auto&)->Status {
            return makeError(domain::platform,ErrorCode::invalidArgument,"injected statistics failure");
          });
      if(failed){std::puts("warp accepted failed consumer");return 1;}
      std::optional<AiCompensationAnalysisInputs> collected;
      auto combined=gpu.value()->warpBoundsAndConsume(a.span(),b.span(),flow,
          [&](const auto& batch,h::ImageSpan left,h::ImageSpan right,const auto& buffers)->Status {
            auto prepared=statistics.value()->prepareAnalysisInBatch(left,right,0,d.height,192,32,.18f,.22f,.08f,batch,buffers);
            if(!prepared)return std::move(prepared).error();
            if(!batch->completion().ready())return makeError(domain::platform,ErrorCode::internalError,"batch not completed before statistics read");
            collected=std::move(prepared).value();return success();
          });
      if(!combined||!collected){std::puts("combined warp statistics failed");return 1;}
      auto bounds=updateWarpedMaskBoundaries(cw.value().upper.span(),cw.value().lower.span(),.99f);
      if(!bounds||combined.value().bounds.firstImageLastValidRow!=bounds.value().firstImageLastValidRow||
          combined.value().bounds.secondImageFirstValidRow!=bounds.value().secondImageFirstValidRow)return 1;
      for(unsigned eye=0;eye<2;++eye)
        for(unsigned row=0;row<32;++row)
          if(std::memcmp(collected->prepared.statistics[eye].row(row),expected.value().statistics[eye].row(row),192*4)) {
            std::puts("combined warp statistics pixels differ");return 1;
          }
      auto histogram=h::collectHistogramStatistics(expected.value().statistics[0].span(),expected.value().statistics[1].span(),.18f,.22f);
      if(!histogram || collected->collected.histogram.gray!=histogram.value().gray ||
         collected->collected.histogram.histogram!=histogram.value().histogram ||
         collected->collected.histogram.matches!=histogram.value().matches ||
         collected->collected.histogram.validLeft!=histogram.value().validLeft ||
         collected->collected.histogram.validRight!=histogram.value().validRight) {
          std::puts("combined warp histogram differs");return 1;
      }
    }
    if(iter==0) {
      auto held=gpu.value()->warpViews(a.span(),b.span(),flow);
      if(!held)return 1;
      if(gpu.value()->warpViews(a.span(),b.span(),flow)){std::puts("live warp scratch overwritten");return 1;}
      for(unsigned row=0;row<d.height;row++)
        if(std::memcmp(cw.value().upper.row(row),held.value().upper.row(row),d.width*4)){std::puts("held view differs");return 1;}
      std::thread release([owner=std::move(held.value().owner)]() mutable {owner.reset();});release.join();
      auto again=gpu.value()->warpViews(a.span(),b.span(),flow);if(!again)return 1;
    }
    flow.alignmentGrid.values[0] = std::numeric_limits<float>::quiet_NaN();
    if (gpu.value()->warp(a.span(), b.span(), flow)) {
      errors++;
      std::puts("NaN accepted");
    }
  }
  return errors ? 1 : 0;
}
