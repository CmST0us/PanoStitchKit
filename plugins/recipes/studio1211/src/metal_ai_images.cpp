#include "pano/recipes/studio1211/metal_ai_images.hpp"
#include "pano/platforms/metal/compute_pass.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/render_pass.hpp"
#include "pano/platforms/metal/resource_cache.hpp"
#include "pano/recipes/studio1211/metal_compensation.hpp"
#include <cmath>
#include <atomic>
#include <cstring>
#include <mutex>
namespace pano::recipes::studio1211 {
namespace {
namespace h = platforms::host;
namespace m = platforms::metal;
const char *source = R"MSL(
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
struct P { uint w,h,sw,sh,red,eye,edges,fw,fh; float sx,sy; };
float4 pixel(device const uchar4* src, uint w, uint h, float x, float y) {
 float bx=floor(x), by=floor(y); int ix=int(bx), iy=int(by);
 uint x0=uint(clamp(ix,0,int(w)-1)), x1=uint(clamp(ix+1,0,int(w)-1));
 uint y0=uint(clamp(iy,0,int(h)-1)), y1=uint(clamp(iy+1,0,int(h)-1));
 float4 a=float4(src[y0*w+x0]), b=float4(src[y0*w+x1]);
 float4 c=float4(src[y1*w+x0]), d=float4(src[y1*w+x1]);
 float4 top=fma(b-a,x-bx,a), bottom=fma(d-c,x-bx,c);
 return fma(bottom-top,y-by,top);
}
uchar4 q(float4 x) { return uchar4(round(clamp(x,0.0f,255.0f))); }
kernel void convert(constant P& p [[buffer(0)]],device const uchar4* src [[buffer(1)]],
 device uchar4* dst [[buffer(2)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y>=p.h)return;
 uchar4 v=src[g.y*p.w+g.x]; if(p.red==2)v=v.bgra;
 if(p.edges && ((p.eye==0 && p.h>=20 && g.y>p.h-20)||(p.eye==1 && g.y<20)))v.a=0;
 dst[g.y*p.w+g.x]=v;
}
kernel void halfsize(constant P& p [[buffer(0)]],device const uchar4* src [[buffer(1)]],
 device uchar4* dst [[buffer(2)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y>=p.h)return;
 float x=fma(float(g.x)+0.5f,p.sx,-0.5f), y=fma(float(g.y)+0.5f,p.sy,-0.5f);
 dst[g.y*p.w+g.x]=q(float4(half4(pixel(src,p.sw,p.sh,x,y)*(1.0f/255.0f)))*255.0f);
}
constant float gaussian[25]={
 .0144195556640625f,.0280914306640625f,.035064697265625f,.0280914306640625f,.0144195556640625f,
 .0280914306640625f,.0546875f,.06829833984375f,.0546875f,.0280914306640625f,
 .035064697265625f,.06829833984375f,.0853271484375f,.06829833984375f,.035064697265625f,
 .0280914306640625f,.0546875f,.06829833984375f,.0546875f,.0280914306640625f,
 .0144195556640625f,.0280914306640625f,.035064697265625f,.0280914306640625f,.0144195556640625f};
kernel void gauss(constant P& p [[buffer(0)]],device const uchar4* src [[buffer(1)]],
 device uchar4* dst [[buffer(2)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y>=p.h)return;
 float x=fma(float(g.x)+0.5f,p.sx,-0.5f), y=fma(float(g.y)+0.5f,p.sy,-0.5f); float3 rgb=0;
 for(int ky=-2;ky<=2;ky++)for(int kx=-2;kx<=2;kx++)
  rgb=fma(pixel(src,p.sw,p.sh,x+float(kx),y+float(ky)).rgb*(1.0f/255.0f),gaussian[(ky+2)*5+kx+2],rgb);
 float a=pixel(src,p.sw,p.sh,x,y).a*(1.0f/255.0f);
 dst[g.y*p.w+g.x]=q(clamp(float4(rgb,a),0.0f,1.0f)*255.0f);
}
kernel void warp(constant P& p [[buffer(0)]], device const uchar4* src [[buffer(1)]],
 device uchar4* dst [[buffer(2)]],device const float2* flow [[buffer(3)]],
 device const float* thresholds [[buffer(4)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y>=p.h)return;
 float u=precise::divide(float(g.x)+0.5f,float(p.w)), t=precise::divide(float(g.y)+0.5f,float(p.h));
 float x=clamp(fma(u,float(p.fw),-0.5f),0.0f,float(p.fw-1));
 float y=clamp(fma(t,float(p.fh),-0.5f),0.0f,float(p.fh-1));
 uint x0=uint(floor(x)),y0=uint(floor(y)),x1=min(x0+1,p.fw-1),y1=min(y0+1,p.fh-1);
 float2 a=flow[y0*p.fw+x0],b=flow[y0*p.fw+x1],c=flow[y1*p.fw+x0],d=flow[y1*p.fw+x1];
 float2 top=fma(b-a,x-float(x0),a),bottom=fma(d-c,x-float(x0),c);
 float2 f=fma(bottom-top,y-float(y0),top)*float2(p.sx,p.sy);
 float cy=p.eye==0?(float(p.h)+min(-f.y,thresholds[g.x]))*t:
    fma(float(p.h),t,max(f.y,-thresholds[g.x])*(1.0f-t));
 float cx=p.eye==0?fma(float(p.w),u,(-f.x)*t):fma(float(p.w),u,f.x*(1.0f-t));
 if(cx>float(p.w))cx+=1.0f-float(p.w);
 dst[g.y*p.w+g.x]=cy>=0.0f&&cy<=float(p.h)?q(pixel(src,p.w,p.h,cx-0.5f,cy-0.5f)):uchar4(0);
}
)MSL";
struct Params {
  uint32_t w = 0, h = 0, sw = 0, sh = 0, red = 0, eye = 0, edges = 0, fw = 0,
           fh = 0;
  float sx = 1, sy = 1;
};
Status valid(h::ImageSpan a) {
  if (auto s = a.validate(); !s)
    return s;
  if (a.descriptor.sample != SampleType::unorm8 ||
      a.descriptor.bitsPerSample != 8 || !a.descriptor.hasAlpha ||
      (a.descriptor.channels != ChannelOrder::rgba &&
       a.descriptor.channels != ChannelOrder::bgra) ||
      a.descriptor.width > 16384 || a.descriptor.height > 16384)
    return makeError(domain::platform, ErrorCode::invalidArgument,
                     "Invalid ordinary Metal image");
  return success();
}
class Images final : public AiImageProcessing, public std::enable_shared_from_this<Images> {
  m::MetalContext ctx;
  std::shared_ptr<MetalCompensation> compensation;
  std::unique_ptr<m::MetalResourceCache> cache;
  std::mutex mutex;
  std::atomic<bool> warpedViewsLive{false};
  using Buffer = m::MetalResourceCache::MappedBuffer;
  Result<Buffer> upload(const std::string &name, h::ImageSpan a) {
    if (a.rowStride == size_t(a.descriptor.width) * 4)
      if (auto borrowed =
              m::borrowSharedBuffer(ctx.runtime(), ctx.device(), a.data,
                                    a.rowStride * a.descriptor.height))
        return Buffer{borrowed, const_cast<uint8_t *>(a.data)};

    auto b = cache->buffer(name, size_t(a.descriptor.width) *
                                     a.descriptor.height * 4);
    if (!b)
      return std::move(b).error();
    for (size_t y = 0; y < a.descriptor.height; y++)
      std::memcpy(static_cast<char *>(b.value().contents) +
                      y * a.descriptor.width * 4,
                  a.row(y), a.descriptor.width * 4);
    return b;
  }
  Status dispatch(void *command, const char *name, Params p,
                  std::span<void *const> buffers) {
    auto pipeline = ctx.computePipeline(name);
    if (!pipeline)
      return std::move(pipeline).error();
    m::ComputeDispatch d;
    d.pipeline = pipeline.value();
    d.constants = &p;
    d.constantsSize = sizeof(p);
    d.width = p.w;
    d.height = p.h;
    d.buffers = buffers;
    return m::encodeCompute(ctx.runtime(), command, d);
  }
  Result<h::ImageBuffer> read(Buffer b, ImageDescriptor d) {
    auto result = h::ImageBuffer::allocate(d);
    if (!result)
      return std::move(result).error();
    std::memcpy(result.value().pixels.data(), b.contents,
                size_t(d.width) * d.height * 4);
    return result;
  }
  Result<Buffer> resample(void *command, const char *kernel,
                          const std::string &slot, Buffer input, uint32_t sw,
                          uint32_t sh, uint32_t w, uint32_t height) {
    auto out = cache->buffer(slot, size_t(w) * height * 4);
    if (!out)
      return std::move(out).error();
    Params p;
    p.w = w;
    p.h = height;
    p.sw = sw;
    p.sh = sh;
    p.sx = float(sw) / float(w);
    p.sy = float(sh) / float(height);
    void *buffers[] = {input.buffer, out.value().buffer};
    if (auto s = dispatch(command, kernel, p, buffers); !s)
      return std::move(s).error();
    return out;
  }

public:
  Status initialize() {
    if (auto s = ctx.initialize(source, false); !s)
      return s;
    cache =
        std::make_unique<m::MetalResourceCache>(ctx.runtime(), ctx.device());
    auto c = MetalCompensation::create();
    if (!c)
      return std::move(c).error();
    compensation = std::move(c).value();
    return success();
  }
  Result<h::ImageBuffer> blend(h::ImageSpan a, h::ImageSpan b,
                               const h::WarpedMaskBoundaries &bounds,
                               const std::vector<std::int32_t> &seam,
                               const h::AiCompensation &gains,
                               h::CompensationDevice device) override {
    return compensation->blend(a, b, bounds, seam, gains, device);
  }
  Result<AiPreparedModelInputs> prepare(h::ImageSpan a, h::ImageSpan b,
                                        bool edges) override {
    if (auto s = valid(a); !s)
      return std::move(s).error();
    if (auto s = valid(b); !s)
      return std::move(s).error();
    if (a.descriptor.width != b.descriptor.width ||
        a.descriptor.height != b.descriptor.height ||
        a.descriptor.channels != b.descriptor.channels)
      return makeError(domain::platform, ErrorCode::invalidArgument,
                       "Mismatched ordinary images");
    std::lock_guard lock(mutex);
    m::AutoreleasePool pool(ctx.runtime());
    void *command =
        ctx.runtime().send<void *>(ctx.commandQueue(), "commandBuffer");
    Buffer results[2];
    h::ImageSpan inputs[] = {a, b};
    for (uint32_t eye = 0; eye < 2; eye++) {
      auto prefix = std::to_string(eye);
      uint32_t w = a.descriptor.width, height = a.descriptor.height;
      auto in = upload(prefix + ".input", inputs[eye]);
      if (!in)
        return std::move(in).error();
      auto converted = cache->buffer(prefix + ".rgba", size_t(w) * height * 4);
      if (!converted)
        return std::move(converted).error();
      Params p;
      p.w = w;
      p.h = height;
      p.red = a.descriptor.channels == ChannelOrder::bgra ? 2 : 0;
      p.eye = eye;
      p.edges = edges;
      void *buffers[] = {in.value().buffer, converted.value().buffer};
      if (auto s = dispatch(command, "convert", p, buffers); !s)
        return std::move(s).error();
      Buffer level = converted.value();
      if (double(height) / 96.0 > 4.0) {
        unsigned index = 0;
        do {
          if (w < 2 || height < 2)
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "Empty ordinary pyramid");
          auto next = resample(command, "halfsize",
                               prefix + ".half" + std::to_string(index++),
                               level, w, height, w / 2, height / 2);
          if (!next)
            return std::move(next).error();
          level = next.value();
          w /= 2;
          height /= 2;
        } while (double(height) / 96.0 >= 4.0);
      }
      auto model = resample(command, "gauss", prefix + ".model", level, w,
                            height, 960, 96);
      if (!model)
        return std::move(model).error();
      results[eye] = model.value();
    }
    if (auto s =
            m::commitAndWait(ctx.runtime(), command, "ordinary Metal prepare");
        !s)
      return std::move(s).error();
    auto d = a.descriptor;
    d.width = 960;
    d.height = 96;
    d.validRegion = {};
    d.channels = ChannelOrder::rgba;
    auto x = read(results[0], d), y = read(results[1], d);
    if (!x)
      return std::move(x).error();
    if (!y)
      return std::move(y).error();
    return AiPreparedModelInputs{std::move(x).value(), std::move(y).value()};
  }
  Result<h::ImageBuffer> motion(h::ImageSpan a, size_t w,
                                size_t height) override {
    if (auto s = valid(a); !s)
      return std::move(s).error();
    if (!w || !height || w > 16384 || height > 16384 ||
        a.descriptor.channels != ChannelOrder::rgba)
      return makeError(domain::platform, ErrorCode::invalidArgument,
                       "Invalid motion grid");
    std::lock_guard lock(mutex);
    m::AutoreleasePool pool(ctx.runtime());
    void *command =
        ctx.runtime().send<void *>(ctx.commandQueue(), "commandBuffer");
    auto in = upload("motion.input", a);
    if (!in)
      return std::move(in).error();
    auto out = resample(command, "gauss", "motion.output", in.value(),
                        a.descriptor.width, a.descriptor.height, w, height);
    if (!out)
      return std::move(out).error();
    if (auto s =
            m::commitAndWait(ctx.runtime(), command, "ordinary Metal motion");
        !s)
      return std::move(s).error();
    auto d = a.descriptor;
    d.width = w;
    d.height = height;
    d.validRegion = {};
    return read(out.value(), d);
  }
  Result<FlowWarpedPair> warp(h::ImageSpan a,h::ImageSpan b,const AiFlowResult& f) override {
    auto v=warpViews(a,b,f);if(!v)return std::move(v).error();
    auto x=h::ImageBuffer::allocate(a.descriptor),y=h::ImageBuffer::allocate(b.descriptor);
    if(!x)return std::move(x).error();if(!y)return std::move(y).error();
    for(size_t row=0;row<a.descriptor.height;row++) {
      std::memcpy(x.value().row(row),v.value().upper.row(row),a.descriptor.width*4);
      std::memcpy(y.value().row(row),v.value().lower.row(row),b.descriptor.width*4);
    }
    return FlowWarpedPair{std::move(x).value(),std::move(y).value()};
  }
  Result<AiWarpedViews> warpViews(h::ImageSpan a, h::ImageSpan b,
                              const AiFlowResult &f) override {
    if (auto s = valid(a); !s)
      return std::move(s).error();
    if (auto s = valid(b); !s)
      return std::move(s).error();
    // Rare explicit alpha-filter and legacy full-grid cases keep their
    // reference path.
    if (f.filteredVerticalAlphaEdges || f.alignmentGrid.values.empty())
      return ownedAiWarpedViews(warpAiFlowAlignedPair(a, b, f));
    auto grid = f.alignmentGrid.span();
    if (auto s = grid.validate(); !s)
      return std::move(s).error();
    if (a.descriptor.width != b.descriptor.width ||
        a.descriptor.height != b.descriptor.height ||
        a.descriptor.channels != b.descriptor.channels ||
        grid.width != f.computationWidth ||
        grid.height != f.computationHeight || grid.width > 16384 ||
        grid.height > 16384 || f.flowThresholds.size() < a.descriptor.width ||
        !std::isfinite(f.flowScaleW) || !std::isfinite(f.flowScaleH) ||
        f.flowScaleW <= 0 || f.flowScaleH <= 0)
      return makeError(domain::platform, ErrorCode::invalidArgument,
                       "Invalid ordinary warp geometry");
    for (float v : f.flowThresholds)
      if (!std::isfinite(v) || v < 0)
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Invalid flow threshold");
    for (size_t y = 0; y < grid.height; y++)
      for (size_t x = 0; x < grid.width * 2; x++)
        if (!std::isfinite(grid.values[y * grid.rowStride + x]))
          return makeError(domain::platform, ErrorCode::invalidArgument,
                           "Invalid flow value");
    std::lock_guard lock(mutex);
    if(warpedViewsLive.load(std::memory_order_acquire))
      return makeError(domain::platform,ErrorCode::notReady,"Previous ordinary warp views are still in use");
    m::AutoreleasePool pool(ctx.runtime());
    auto flow = cache->buffer("warp.flow", grid.width * grid.height * 8);
    if (!flow)
      return std::move(flow).error();
    for (size_t y = 0; y < grid.height; y++)
      std::memcpy(static_cast<char *>(flow.value().contents) +
                      y * grid.width * 8,
                  grid.values + y * grid.rowStride, grid.width * 8);
    auto thresholds = cache->buffer("warp.thresholds", a.descriptor.width * 4);
    if (!thresholds)
      return std::move(thresholds).error();
    std::memcpy(thresholds.value().contents, f.flowThresholds.data(),
                a.descriptor.width * 4);
    void *command =
        ctx.runtime().send<void *>(ctx.commandQueue(), "commandBuffer");
    Buffer results[2];
    h::ImageSpan inputs[] = {a, b};
    for (uint32_t eye = 0; eye < 2; eye++) {
      auto prefix = std::to_string(eye);
      auto input = upload(prefix + ".warpinput", inputs[eye]);
      if (!input)
        return std::move(input).error();
      auto out =
          cache->buffer(prefix + ".warpoutput",
                        size_t(a.descriptor.width) * a.descriptor.height * 4);
      if (!out)
        return std::move(out).error();
      results[eye] = out.value();
      Params p;
      p.w = a.descriptor.width;
      p.h = a.descriptor.height;
      p.fw = grid.width;
      p.fh = grid.height;
      p.eye = eye;
      p.sx = f.flowScaleW;
      p.sy = f.flowScaleH;
      void *buffers[] = {input.value().buffer, out.value().buffer,
                         flow.value().buffer, thresholds.value().buffer};
      if (auto s = dispatch(command, "warp", p, buffers); !s)
        return std::move(s).error();
    }
    if (auto s =
            m::commitAndWait(ctx.runtime(), command, "ordinary Metal warp");
        !s)
      return std::move(s).error();
    struct Owner {
      std::shared_ptr<Images> images;
      ~Owner(){images->warpedViewsLive.store(false,std::memory_order_release);}
    };
    auto owner=std::make_shared<Owner>();
    owner->images=shared_from_this();
    warpedViewsLive.store(true,std::memory_order_release);
    return AiWarpedViews{
      h::ImageSpan{static_cast<const uint8_t*>(results[0].contents),size_t(a.descriptor.width)*4,a.descriptor},
      h::ImageSpan{static_cast<const uint8_t*>(results[1].contents),size_t(b.descriptor.width)*4,b.descriptor},owner};

  }
};
} // namespace
Result<std::shared_ptr<AiImageProcessing>> makeMetalAiImages() {
  auto x = std::make_shared<Images>();
  if (auto s = x->initialize(); !s)
    return std::move(s).error();
  return std::shared_ptr<AiImageProcessing>(std::move(x));
}
} // namespace pano::recipes::studio1211
