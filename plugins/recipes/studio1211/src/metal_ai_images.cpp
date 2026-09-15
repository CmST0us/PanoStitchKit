#include "pano/recipes/studio1211/metal_ai_images.hpp"
#include "pano/platforms/metal/compute_pass.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/render_pass.hpp"
#include "pano/platforms/metal/resource_cache.hpp"
#include "pano/recipes/studio1211/metal_compensation.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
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
// The warp mapping is separable before flow interpolation. Compute the exact
// per-axis divisions and clamped grid indices once instead of per pixel.
kernel void warpAxes(constant P& p [[buffer(0)]], device float4* axes [[buffer(1)]],
 uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y)return;
 if(g.x<p.sw) {
  float u=precise::divide(float(g.x)+0.5f,float(p.sw));
  float x=clamp(fma(u,float(p.fw),-0.5f),0.0f,float(p.fw-1));
  uint x0=uint(floor(x)),x1=min(x0+1,p.fw-1);
  axes[g.x]=float4(u,x,float(x0),float(x1));
 }
 if(g.x<p.sh) {
  float t=precise::divide(float(g.x)+0.5f,float(p.sh));
  float y=clamp(fma(t,float(p.fh),-0.5f),0.0f,float(p.fh-1));
  uint y0=uint(floor(y)),y1=min(y0+1,p.fh-1);
  axes[p.sw+g.x]=float4(t,y,float(y0),float(y1));
 }
}
kernel void warpPair(constant P& p [[buffer(0)]], device const uchar4* srcA [[buffer(1)]],
 device uchar4* dstA [[buffer(2)]], device const uchar4* srcB [[buffer(3)]],
 device uchar4* dstB [[buffer(4)]], device const float2* flow [[buffer(5)]],
 device const float* thresholds [[buffer(6)]], device const float4* axes [[buffer(7)]],
 uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y>=p.h)return;
 float4 ax=axes[g.x],ay=axes[p.w+g.y];
 float u=ax.x,t=ay.x,x=ax.y,y=ay.y;
 uint x0=uint(ax.z),x1=uint(ax.w),y0=uint(ay.z),y1=uint(ay.w);
 float2 a=flow[y0*p.fw+x0],b=flow[y0*p.fw+x1],c=flow[y1*p.fw+x0],d=flow[y1*p.fw+x1];
 float2 top=fma(b-a,x-float(x0),a),bottom=fma(d-c,x-float(x0),c);
 float2 f=fma(bottom-top,y-float(y0),top)*float2(p.sx,p.sy);
 // Both eyes use exactly the same interpolated flow. Keep their sampling
 // expressions separate to preserve the original arithmetic and quantization.
 float cyA=(float(p.h)+min(-f.y,thresholds[g.x]))*t;
 float cyB=fma(float(p.h),t,max(f.y,-thresholds[g.x])*(1.0f-t));
 float cxA=fma(float(p.w),u,(-f.x)*t);
 float cxB=fma(float(p.w),u,f.x*(1.0f-t));
 if(cxA>float(p.w))cxA+=1.0f-float(p.w);
 if(cxB>float(p.w))cxB+=1.0f-float(p.w);
 dstA[g.y*p.w+g.x]=cyA>=0.0f&&cyA<=float(p.h)?q(pixel(srcA,p.w,p.h,cxA-0.5f,cyA-0.5f)):uchar4(0);
 dstB[g.y*p.w+g.x]=cyB>=0.0f&&cyB<=float(p.h)?q(pixel(srcB,p.w,p.h,cxB-0.5f,cyB-0.5f)):uchar4(0);
}

kernel void importTexture(constant P& p [[buffer(0)]], texture2d<float,access::read> tex [[texture(0)]],
 device uchar4* out [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
 if(g.x<p.w&&g.y<p.h)out[g.y*p.w+g.x]=q(tex.read(g)*255.0f);
}
kernel void exportTexture(constant P& p [[buffer(0)]], device const uchar4* in [[buffer(1)]],
 texture2d<float,access::write> tex [[texture(0)]], uint2 g [[thread_position_in_grid]]) {
 if(g.x<p.w&&g.y<p.h)tex.write(float4(in[g.y*p.w+g.x])*(1.0f/255.0f),g);
}
kernel void readFlowTexture(constant P& p [[buffer(0)]], texture2d<float,access::read> tex [[texture(0)]],
 device float2* out [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
 if(g.x<p.w&&g.y<p.h)out[g.y*p.w+g.x]=tex.read(g).rg;
}
kernel void columnBounds(constant P& p [[buffer(0)]],device const uchar4* a [[buffer(1)]],
 device const uchar4* b [[buffer(2)]],device int2* out [[buffer(3)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y)return;int top=0,bottom=int(p.sh)-1;
 for(int y=int(p.sh)-1;y>=0;--y)if(b[y*p.w+g.x].a<p.edges){top=y+1;break;}
 for(uint y=0;y<p.sh;++y)if(a[y*p.w+g.x].a<p.edges){bottom=y?int(y)-1:0;break;}
 out[g.x]=int2(bottom,top);
}
kernel void validityMask(constant P& p [[buffer(0)]],device const uchar4* a [[buffer(1)]],
 device uchar* out [[buffer(2)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y>=p.h)return;
 float py=fma(float(g.y)+0.5f,p.sy,-0.5f);int y0=int(floor(py)),wy=int((float(y0+1)-py)*128.0f);
 int top=clamp(y0,0,int(p.sh)-1),bottom=clamp(y0+1,0,int(p.sh)-1);
 float px=fma(float(g.x),p.sx,fma(p.sx,0.5f,-0.5f));int x1=int(ceil(px)),wx=int((float(x1)-px)*128.0f);
 int left=clamp(x1-1,0,int(p.sw)-1),right=clamp(x1,0,int(p.sw)-1);
 int l=(int(a[top*p.sw+left].a)*wy+int(a[bottom*p.sw+left].a)*(128-wy)+64)>>7;
 int r=(int(a[top*p.sw+right].a)*wy+int(a[bottom*p.sw+right].a)*(128-wy)+64)>>7;
 out[g.y*p.w+g.x]=uchar((l*wx+r*(128-wx)+64)>>7);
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
class Images final : public MetalAiImages,
                     public std::enable_shared_from_this<Images> {
  m::MetalContext ctx;
  std::shared_ptr<MetalCompensation> compensation;
  std::unique_ptr<m::MetalResourceCache> cache;
  std::mutex mutex;
  std::array<const void *, 4> residentAddresses{};
  bool requireSharedInputs = false;
  std::atomic<bool> warpedViewsLive{false}, importedViewsLive{false};
  using Buffer = m::MetalResourceCache::MappedBuffer;
  std::array<Buffer,2> importedBuffers{};
  Result<Buffer> upload(const std::string &name, h::ImageSpan a) {
    // Reuse the actual resource, not a new no-copy alias: Metal must track the
    // import write and subsequent reads within the same command buffer.
    if (importedViewsLive.load(std::memory_order_acquire) &&
        a.rowStride == size_t(a.descriptor.width) * 4)
      for (const auto& buffer : importedBuffers)
        if (a.data == buffer.contents) return buffer;
    if (a.rowStride == size_t(a.descriptor.width) * 4)
      if (auto borrowed =
              m::borrowSharedBuffer(ctx.runtime(), ctx.device(), a.data,
                                    a.rowStride * a.descriptor.height))
        return Buffer{borrowed, const_cast<uint8_t *>(a.data)};

    if (requireSharedInputs &&
        std::find(residentAddresses.begin(), residentAddresses.end(), a.data) !=
            residentAddresses.end())
      return makeError(
          domain::platform, ErrorCode::unsupported,
          "Resident ordinary buffers cannot fall back to CPU copies");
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
                  std::span<void *const> buffers,
                  std::span<void *const> textures = {}) {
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
    d.textures = textures;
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

private:
  // Caller holds mutex and owns the uncommitted command; no CPU pixel reads here.
  Result<AiWarpedViews> importTexturesLocked(void *first, void *second,
                                       ImageDescriptor d, void *command) {
    if (!first || !second || d.width == 0 || d.height == 0 || d.width > 16384 ||
        d.height > 16384 || d.sample != SampleType::unorm8 ||
        d.bitsPerSample != 8 || !d.hasAlpha ||
        (d.channels != ChannelOrder::rgba && d.channels != ChannelOrder::bgra))
      return makeError(domain::platform, ErrorCode::invalidArgument,
                       "Invalid native ordinary textures");
    if (importedViewsLive.load(std::memory_order_acquire))
      return makeError(domain::platform, ErrorCode::notReady,
                       "Native ordinary inputs still in use");
    void *textures[] = {first, second};
    Buffer out[2];
    Params p;
    p.w = d.width;
    p.h = d.height;
    for (unsigned eye = 0; eye < 2; ++eye) {
      auto b = cache->buffer("native.input" + std::to_string(eye),
                             size_t(d.width) * d.height * 4);
      if (!b)
        return std::move(b).error();
      out[eye] = b.value();
      importedBuffers[eye] = b.value();
      residentAddresses[eye] = out[eye].contents;
      void *buffers[] = {out[eye].buffer};
      void *tex[] = {textures[eye]};
      if (auto st = dispatch(command, "importTexture", p, buffers, tex); !st)
        return std::move(st).error();
    }
    struct Owner {
      std::shared_ptr<Images> images;
      ~Owner() {
        images->importedViewsLive.store(false, std::memory_order_release);
      }
    };
    auto owner = std::make_shared<Owner>();
    owner->images = shared_from_this();
    importedViewsLive.store(true, std::memory_order_release);
    d.channels = ChannelOrder::rgba;
    return AiWarpedViews{
        {static_cast<const uint8_t *>(out[0].contents), size_t(d.width) * 4, d},
        {static_cast<const uint8_t *>(out[1].contents), size_t(d.width) * 4, d},
        owner};
  }
  struct InspectionBuffers { Buffer bounds; std::array<Buffer,2> masks; };
  Result<InspectionBuffers> encodeInspection(h::ImageSpan a,h::ImageSpan b,size_t w,size_t height,void* cmd) {
    if(auto st=valid(a);!st)return std::move(st).error();if(auto st=valid(b);!st)return std::move(st).error();
    if(a.descriptor.width!=b.descriptor.width||a.descriptor.height!=b.descriptor.height||a.descriptor.width<8||
       w<8||height<8||w>16384||height>16384||(a.descriptor.width==w*2&&a.descriptor.height==height*2))
      return makeError(domain::platform,ErrorCode::invalidArgument,"Unsupported inspection geometry");
    auto x=upload("inspect.a",a),y=upload("inspect.b",b);if(!x)return std::move(x).error();if(!y)return std::move(y).error();
    auto bounds=cache->buffer("inspect.bounds",size_t(a.descriptor.width)*8);if(!bounds)return std::move(bounds).error();
    Params p;p.w=a.descriptor.width;p.h=1;p.sh=a.descriptor.height;p.edges=128;
    void* bs[]={x.value().buffer,y.value().buffer,bounds.value().buffer};
    if(auto st=dispatch(cmd,"columnBounds",p,bs);!st)return std::move(st).error();
    Buffer masks[2];Buffer sources[]={x.value(),y.value()};
    p.w=w;p.h=height;p.sw=a.descriptor.width;p.sx=float(double(p.sw)/w);p.sy=float(double(p.sh)/height);
    for(unsigned eye=0;eye<2;++eye){auto out=cache->buffer("inspect.mask"+std::to_string(eye),w*height);if(!out)return std::move(out).error();masks[eye]=out.value();
      void* bs[]={sources[eye].buffer,out.value().buffer};if(auto st=dispatch(cmd,"validityMask",p,bs);!st)return std::move(st).error();}
    return InspectionBuffers{bounds.value(), {masks[0], masks[1]}};
  }
  NativeSeamInspection readInspection(const InspectionBuffers& buffers, size_t width,
                                      size_t w, size_t height) {
    NativeSeamInspection result;auto* rows=static_cast<const int32_t*>(buffers.bounds.contents);
    for(size_t x=0;x<width;++x){result.bounds.firstImageLastValidRow.push_back(rows[2*x]);result.bounds.secondImageFirstValidRow.push_back(rows[2*x+1]);}
    for(unsigned eye=0;eye<2;++eye){auto* data=static_cast<const uint8_t*>(buffers.masks[eye].contents);result.masks[eye].assign(data,data+w*height);}
    return result;
  }
public:
  Result<AiWarpedViews> importTextures(void* first, void* second, ImageDescriptor d) override {
    std::lock_guard lock(mutex);
    m::AutoreleasePool pool(ctx.runtime());
    void* cmd=ctx.runtime().send<void*>(ctx.commandQueue(), "commandBuffer");
    auto views=importTexturesLocked(first,second,d,cmd);
    if(!views)return std::move(views).error();
    if(auto st=m::commitAndWait(ctx.runtime(),cmd,"ordinary native import");!st)return std::move(st).error();
    return std::move(views).value();
  }
  Result<NativeSeamInspection> inspect(h::ImageSpan a,h::ImageSpan b,size_t w,size_t height) override {
    std::lock_guard lock(mutex);
    m::AutoreleasePool pool(ctx.runtime());
    void* cmd=ctx.runtime().send<void*>(ctx.commandQueue(), "commandBuffer");
    auto buffers=encodeInspection(a,b,w,height,cmd);
    if(!buffers)return std::move(buffers).error();
    if(auto st=m::commitAndWait(ctx.runtime(),cmd,"ordinary inspection batch");!st)return std::move(st).error();
    return readInspection(buffers.value(),a.descriptor.width,w,height);
  }
  Result<NativePreparation> prepareNative(void* first,void* second,ImageDescriptor d,
      bool edges,const std::array<void*,2>& targets,size_t w,size_t height) override {
    if(!targets[0]||!targets[1])return makeError(domain::platform,ErrorCode::invalidArgument,"Missing model targets");
    std::lock_guard lock(mutex);
    m::AutoreleasePool pool(ctx.runtime());
    void* cmd=ctx.runtime().send<void*>(ctx.commandQueue(), "commandBuffer");
    auto views=importTexturesLocked(first,second,d,cmd);
    if(!views)return std::move(views).error();
    auto prepared=prepareImpl(views.value().upper,views.value().lower,edges,&targets,cmd);
    if(!prepared)return std::move(prepared).error();
    auto buffers=encodeInspection(views.value().upper,views.value().lower,w,height,cmd);
    if(!buffers)return std::move(buffers).error();
    if(auto st=m::commitAndWait(ctx.runtime(),cmd,"ordinary preprocessing batch");!st)return std::move(st).error();
    auto inspection=readInspection(buffers.value(),d.width,w,height);
    return NativePreparation{std::move(views).value(),std::move(inspection)};
  }
  Status motionTextures(const std::array<h::ImageSpan,2>& inputs,size_t w,size_t height,
      const std::array<void*,2>& targets,const std::array<void*,2>& inputBuffers) override {
    for(unsigned eye=0;eye<2;++eye)
      if(!targets[eye]||!inputBuffers[eye])return makeError(domain::platform,ErrorCode::invalidArgument,"Missing native motion buffers");
    std::lock_guard lock(mutex);
    m::AutoreleasePool pool(ctx.runtime());
    void* cmd=ctx.runtime().send<void*>(ctx.commandQueue(), "commandBuffer");
    for(unsigned eye=0;eye<2;++eye) {
      auto r=motionImpl(inputs[eye],w,height,targets[eye],inputBuffers[eye],cmd);
      if(!r)return std::move(r).error();
    }
    return m::commitAndWait(ctx.runtime(),cmd,"ordinary motion pair batch");
  }

  Result<h::WarpedMaskBoundaries> bounds(h::ImageSpan a, h::ImageSpan b,
                                         float threshold) override {
    if (auto st = valid(a); !st)
      return std::move(st).error();
    if (auto st = valid(b); !st)
      return std::move(st).error();
    if (a.descriptor.width != b.descriptor.width ||
        a.descriptor.height != b.descriptor.height ||
        !std::isfinite(threshold) || threshold < 0 || threshold > 1)
      return makeError(domain::platform, ErrorCode::invalidArgument,
                       "Invalid native bounds");
    std::lock_guard lock(mutex);
    m::AutoreleasePool pool(ctx.runtime());
    auto x = upload("bounds.a", a), y = upload("bounds.b", b);
    if (!x)
      return std::move(x).error();
    if (!y)
      return std::move(y).error();
    auto out = cache->buffer("native.bounds", size_t(a.descriptor.width) * 8);
    if (!out)
      return std::move(out).error();
    Params p;
    p.w = a.descriptor.width;
    p.h = 1;
    p.sh = a.descriptor.height;
    // Integer cut-off exactly matches byte/255 < threshold on the CPU.
    while (p.edges < 256 && float(p.edges) / 255.0f < threshold)
      ++p.edges;
    void *buffers[] = {x.value().buffer, y.value().buffer, out.value().buffer};
    void *cmd = ctx.runtime().send<void *>(ctx.commandQueue(), "commandBuffer");
    if (auto st = dispatch(cmd, "columnBounds", p, buffers); !st)
      return std::move(st).error();
    if (auto st =
            m::commitAndWait(ctx.runtime(), cmd, "ordinary native bounds");
        !st)
      return std::move(st).error();
    h::WarpedMaskBoundaries result;
    auto *values = static_cast<const int32_t *>(out.value().contents);
    for (size_t i = 0; i < p.w; ++i) {
      result.firstImageLastValidRow.push_back(values[2 * i]);
      result.secondImageFirstValidRow.push_back(values[2 * i + 1]);
    }
    return result;
  }
  Result<std::vector<uint8_t>> mask(h::ImageSpan a, size_t w,
                                    size_t height) override {
    if (auto st = valid(a); !st)
      return std::move(st).error();
    if (a.descriptor.width < 8 || w < 8 || height < 8 || w > 16384 ||
        height > 16384 ||
        (a.descriptor.width == w * 2 && a.descriptor.height == height * 2))
      return makeError(domain::platform, ErrorCode::unsupported,
                       "Native mask requires Carotene geometry");
    std::lock_guard lock(mutex);
    m::AutoreleasePool pool(ctx.runtime());
    auto input = upload("mask.input", a);
    if (!input)
      return std::move(input).error();
    auto out = cache->buffer("native.mask", w * height);
    if (!out)
      return std::move(out).error();
    Params p;
    p.w = w;
    p.h = height;
    p.sw = a.descriptor.width;
    p.sh = a.descriptor.height;
    p.sx = float(double(p.sw) / w);
    p.sy = float(double(p.sh) / height);
    void *buffers[] = {input.value().buffer, out.value().buffer};
    void *cmd = ctx.runtime().send<void *>(ctx.commandQueue(), "commandBuffer");
    if (auto st = dispatch(cmd, "validityMask", p, buffers); !st)
      return std::move(st).error();
    if (auto st = m::commitAndWait(ctx.runtime(), cmd, "ordinary native mask");
        !st)
      return std::move(st).error();
    auto *bytes = static_cast<const uint8_t *>(out.value().contents);
    return std::vector<uint8_t>(bytes, bytes + w * height);
  }
  Status writeTexture(h::ImageSpan a, void *texture) override {
    if (auto st = valid(a); !st)
      return st;
    if (!texture || a.descriptor.channels != ChannelOrder::rgba)
      return makeError(domain::platform, ErrorCode::invalidArgument,
                       "Native output requires RGBA pixels and a texture");
    std::lock_guard lock(mutex);
    m::AutoreleasePool pool(ctx.runtime());
    auto in = upload("native.write", a);
    if (!in)
      return std::move(in).error();
    void *cmd = ctx.runtime().send<void *>(ctx.commandQueue(), "commandBuffer");
    Params p;
    p.w = a.descriptor.width;
    p.h = a.descriptor.height;
    void *buffers[] = {in.value().buffer};
    void *tex[] = {texture};
    if (auto st = dispatch(cmd, "exportTexture", p, buffers, tex); !st)
      return st;
    return m::commitAndWait(ctx.runtime(), cmd, "ordinary native export");
  }
  Result<h::ImageBuffer> readSmallTexture(void *texture,
                                          ImageDescriptor d) override {
    bool flow =
        d.sample == SampleType::float32 && d.channels == ChannelOrder::rg;
    if (!texture || !d.width || !d.height ||
        size_t(d.width) * d.height > 960 * 96 ||
        (!flow &&
         (d.sample != SampleType::unorm8 || d.channels != ChannelOrder::rgba)))
      return makeError(domain::platform, ErrorCode::invalidArgument,
                       "Only small model grids may be read back");
    std::lock_guard lock(mutex);
    m::AutoreleasePool pool(ctx.runtime());
    auto out = cache->buffer("native.small",
                             size_t(d.width) * d.height * (flow ? 8 : 4));
    if (!out)
      return std::move(out).error();
    Params p;
    p.w = d.width;
    p.h = d.height;
    void *buffers[] = {out.value().buffer};
    void *tex[] = {texture};
    void *cmd = ctx.runtime().send<void *>(ctx.commandQueue(), "commandBuffer");
    if (auto st = dispatch(cmd, flow ? "readFlowTexture" : "importTexture", p,
                           buffers, tex);
        !st)
      return std::move(st).error();
    if (auto st = m::commitAndWait(ctx.runtime(), cmd,
                                   "ordinary small grid readback");
        !st)
      return std::move(st).error();
    auto result = h::ImageBuffer::allocate(d);
    if (!result)
      return std::move(result).error();
    std::memcpy(result.value().pixels.data(), out.value().contents,
                result.value().pixels.size());
    return result;
  }
  Result<std::shared_ptr<m::MetalCommandBatch>> blendTextureBatch(h::ImageSpan a,h::ImageSpan b,
      const h::WarpedMaskBoundaries& bounds,const std::vector<int32_t>& seam,
      const h::AiCompensation& gains,h::CompensationDevice device,void* texture) override {
    auto batch=m::MetalCommandBatch::create(ctx);if(!batch)return std::move(batch).error();
    batch.value()->holdOwner(shared_from_this());
    auto encoded=batch.value()->append([&](void* command) {
      return blendTextureImpl(a,b,bounds,seam,gains,device,texture,command);
    });
    if(!encoded)return std::move(encoded).error();
    return std::move(batch).value();
  }
  Status blendTexture(h::ImageSpan a, h::ImageSpan b,
                      const h::WarpedMaskBoundaries &bounds,
                      const std::vector<int32_t> &seam,
                      const h::AiCompensation &gains,
                      h::CompensationDevice device, void *texture) override {
    return blendTextureImpl(a,b,bounds,seam,gains,device,texture,nullptr);
  }
  Status blendTextureImpl(h::ImageSpan a,h::ImageSpan b,
      const h::WarpedMaskBoundaries& bounds,const std::vector<int32_t>& seam,
      const h::AiCompensation& gains,h::CompensationDevice device,void* texture,void* commandBuffer) {
    if (!texture || a.descriptor.channels != ChannelOrder::rgba ||
        b.descriptor.channels != ChannelOrder::rgba)
      return makeError(domain::platform, ErrorCode::invalidArgument,
                       "Native blend requires RGBA inputs and a texture");
    std::lock_guard lock(mutex);
    return compensation->blendAndConsume(
        a, b, bounds, seam, gains, device,
        [&](m::MetalContext &, void *cmd, void *buffer) {
          Params p;
          p.w = a.descriptor.width;
          p.h = a.descriptor.height;
          void *buffers[] = {buffer};
          void *textures[] = {texture};
          return dispatch(cmd, "exportTexture", p, buffers, textures);
        }, commandBuffer);
  }
  Status initialize(bool strict = false) {
    requireSharedInputs = strict;
    if (auto s = ctx.initialize(source, false); !s)
      return s;
    cache =
        std::make_unique<m::MetalResourceCache>(ctx.runtime(), ctx.device());
    auto c = MetalCompensation::create(strict);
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
  Status prepareTextures(h::ImageSpan a,h::ImageSpan b,bool edges,const std::array<void*,2>& targets) override {
    if(!targets[0]||!targets[1])return makeError(domain::platform,ErrorCode::invalidArgument,"Missing model targets");
    auto r=prepareImpl(a,b,edges,&targets);if(!r)return std::move(r).error();return success();
  }
  Status motionTexture(h::ImageSpan a, size_t w, size_t height, void *target,
                       void *inputBuffer) override {
      if (!target)
          return makeError(domain::platform, ErrorCode::invalidArgument, "Missing motion target");
      auto r = motionImpl(a, w, height, target, inputBuffer);
      if (!r)
          return std::move(r).error();
      return success();
  }
  Result<AiPreparedModelInputs> prepare(h::ImageSpan a,h::ImageSpan b,bool edges) override {
    return prepareImpl(a,b,edges,nullptr);
  }
  // A batch command is uncommitted and mutex-protected by the caller; targets
  // are required in that mode and CPU reads are deferred to the outer completion.
  Result<AiPreparedModelInputs> prepareImpl(h::ImageSpan a, h::ImageSpan b,
                                        bool edges,const std::array<void*,2>* targets, void* batchCommand = nullptr) {
    if (auto s = valid(a); !s)
      return std::move(s).error();
    if (auto s = valid(b); !s)
      return std::move(s).error();
    if (a.descriptor.width != b.descriptor.width ||
        a.descriptor.height != b.descriptor.height ||
        a.descriptor.channels != b.descriptor.channels)
      return makeError(domain::platform, ErrorCode::invalidArgument,
                       "Mismatched ordinary images");
    std::unique_lock lock(mutex, std::defer_lock);
    if (!batchCommand) lock.lock();
    m::AutoreleasePool pool(ctx.runtime());
    void *command = batchCommand ? batchCommand :
        ctx.runtime().send<void *>(ctx.commandQueue(), "commandBuffer");
    Buffer results[2];
    h::ImageSpan inputs[] = {a, b};
    for (uint32_t eye = 0; eye < 2; eye++) {
      auto prefix = std::to_string(eye);
      uint32_t w = a.descriptor.width, height = a.descriptor.height;
      auto in = upload(prefix + ".input", inputs[eye]);
      if (!in)
        return std::move(in).error();
      Buffer level = in.value();
      if (edges || a.descriptor.channels == ChannelOrder::bgra) {
        auto converted =
            cache->buffer(prefix + ".rgba", size_t(w) * height * 4);
        if (!converted)
          return std::move(converted).error();
        Params p;
        p.w = w;
        p.h = height;
        p.red = a.descriptor.channels == ChannelOrder::bgra ? 2 : 0;
        p.eye = eye;
        p.edges = edges;
        void *buffers[] = {in.value().buffer, converted.value().buffer};
        if (auto st = dispatch(command, "convert", p, buffers); !st)
          return std::move(st).error();
        level = converted.value();
      }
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
      if(targets){Params p;p.w=960;p.h=96;void* bs[]={model.value().buffer};void* ts[]={(*targets)[eye]};
        if(auto st=dispatch(command,"exportTexture",p,bs,ts);!st)return std::move(st).error();}

    }
    if (batchCommand) return AiPreparedModelInputs{};
    if (auto s =
            m::commitAndWait(ctx.runtime(), command, "ordinary Metal prepare");
        !s)
      return std::move(s).error();
    if(targets)return AiPreparedModelInputs{};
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
  Result<h::ImageBuffer> motion(h::ImageSpan a,size_t w,size_t height) override {return motionImpl(a,w,height,nullptr);}
  // Batched calls require a target and an existing input buffer. In particular,
  // never CPU-upload both eyes into the same scratch before GPU execution.
  Result<h::ImageBuffer> motionImpl(h::ImageSpan a, size_t w, size_t height, void *target,
                                    void *inputBuffer = nullptr, void* batchCommand = nullptr) {
      if (auto s = valid(a); !s)
          return std::move(s).error();
      if (!w || !height || w > 16384 || height > 16384 ||
          a.descriptor.channels != ChannelOrder::rgba)
          return makeError(domain::platform, ErrorCode::invalidArgument, "Invalid motion grid");
      std::unique_lock lock(mutex, std::defer_lock);
      if (!batchCommand) lock.lock();
      m::AutoreleasePool pool(ctx.runtime());
      void *command = batchCommand ? batchCommand : ctx.runtime().send<void *>(ctx.commandQueue(), "commandBuffer");
      if (inputBuffer && a.rowStride != size_t(a.descriptor.width) * 4)
          return makeError(domain::platform, ErrorCode::invalidArgument,
                           "Motion model buffer must have packed rows");
      auto in = inputBuffer ? Result<Buffer>{Buffer{inputBuffer, const_cast<uint8_t *>(a.data)}}
                            : upload("motion.input", a);
      if (!in)
          return std::move(in).error();
      auto out = resample(command, "gauss", "motion.output", in.value(), a.descriptor.width,
                          a.descriptor.height, w, height);
      if (!out)
          return std::move(out).error();
      if (target) {
          Params p;
          p.w = w;
          p.h = height;
          void *bs[] = {out.value().buffer};
          void *ts[] = {target};
          if (auto st = dispatch(command, "exportTexture", p, bs, ts); !st)
              return std::move(st).error();
      }
      if (batchCommand) return h::ImageBuffer{};
      if (auto s = m::commitAndWait(ctx.runtime(), command, "ordinary Metal motion"); !s)
          return std::move(s).error();
      if (target)
          return h::ImageBuffer{};
      auto d = a.descriptor;
      d.width = w;
      d.height = height;
      d.validRegion = {};
      return read(out.value(), d);
  }
  Result<FlowWarpedPair> warp(h::ImageSpan a, h::ImageSpan b,
                              const AiFlowResult &f) override {
    auto v = warpViews(a, b, f);
    if (!v)
      return std::move(v).error();
    auto x = h::ImageBuffer::allocate(a.descriptor),
         y = h::ImageBuffer::allocate(b.descriptor);
    if (!x)
      return std::move(x).error();
    if (!y)
      return std::move(y).error();
    for (size_t row = 0; row < a.descriptor.height; row++) {
      std::memcpy(x.value().row(row), v.value().upper.row(row),
                  a.descriptor.width * 4);
      std::memcpy(y.value().row(row), v.value().lower.row(row),
                  b.descriptor.width * 4);
    }
    return FlowWarpedPair{std::move(x).value(), std::move(y).value()};
  }
  Result<NativeWarp> warpBoundsAndConsume(h::ImageSpan a,h::ImageSpan b,const AiFlowResult& f,
      const WarpedConsumer& consume) override {
    if(!consume)return makeError(domain::platform,ErrorCode::invalidArgument,"Missing warped consumer");
    NativeWarp result;auto views=warpImpl(a,b,f,&result.bounds,consume);
    if(!views)return std::move(views).error();result.views=std::move(views).value();return result;
  }
  Result<NativeWarp> warpBounds(h::ImageSpan a,h::ImageSpan b,const AiFlowResult& f) override {
    NativeWarp result;auto views=warpImpl(a,b,f,&result.bounds);if(!views)return std::move(views).error();result.views=std::move(views).value();return result;
  }
  Result<AiWarpedViews> warpViews(h::ImageSpan a,h::ImageSpan b,const AiFlowResult& f) override {return warpImpl(a,b,f,nullptr);}
  Result<AiWarpedViews> warpImpl(h::ImageSpan a, h::ImageSpan b, const AiFlowResult &f, h::WarpedMaskBoundaries* outputBounds,const WarpedConsumer& consume = {}) {
    if (auto s = valid(a); !s)
      return std::move(s).error();
    if (auto s = valid(b); !s)
      return std::move(s).error();
    // Rare explicit alpha-filter and legacy full-grid cases keep their
    // reference path.
    if (f.filteredVerticalAlphaEdges || f.alignmentGrid.values.empty()) {
      if (requireSharedInputs || consume)
        return makeError(domain::platform, ErrorCode::unsupported,
                         "Resident warp cannot use the CPU reference fallback");
      return ownedAiWarpedViews(warpAiFlowAlignedPair(a, b, f));
    }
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
    if (warpedViewsLive.load(std::memory_order_acquire))
      return makeError(domain::platform, ErrorCode::notReady,
                       "Previous ordinary warp views are still in use");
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
    auto axes = cache->buffer("warp.axes", (size_t(a.descriptor.width) + a.descriptor.height) * 16);
    if (!axes) return std::move(axes).error();
    Buffer results[2], boundaryBuffer{};
    auto encode=[&](void* command)->Status {
    h::ImageSpan inputs[] = {a, b};
    Buffer sources[2];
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
      residentAddresses[2 + eye] = out.value().contents;
      sources[eye] = input.value();
    }
    Params p;
    p.w = a.descriptor.width;
    p.h = a.descriptor.height;
    p.fw = grid.width;
    p.fh = grid.height;
    p.sx = f.flowScaleW;
    p.sy = f.flowScaleH;
    Params axisParams = p;
    axisParams.sw = p.w;
    axisParams.sh = p.h;
    axisParams.w = std::max(p.w, p.h);
    axisParams.h = 1;
    void* axisBuffers[] = {axes.value().buffer};
    if (auto s = dispatch(command, "warpAxes", axisParams, axisBuffers); !s)
      return std::move(s).error();
    void *buffers[] = {sources[0].buffer, results[0].buffer,
                       sources[1].buffer, results[1].buffer,
                       flow.value().buffer, thresholds.value().buffer, axes.value().buffer};
    if (auto s = dispatch(command, "warpPair", p, buffers); !s)
      return std::move(s).error();
    if(outputBounds){auto out=cache->buffer("warp.bounds",size_t(a.descriptor.width)*8);if(!out)return std::move(out).error();boundaryBuffer=out.value();
      Params p;p.w=a.descriptor.width;p.h=1;p.sh=a.descriptor.height;p.edges=253;
      void* bs[]={results[0].buffer,results[1].buffer,out.value().buffer};
      if(auto st=dispatch(command,"columnBounds",p,bs);!st)return std::move(st).error();}
    return success();
    };
    if(consume) {
      auto batch=m::MetalCommandBatch::create(ctx,"ordinary warp + compensation statistics");
      if(!batch)return std::move(batch).error();
      auto encoded=batch.value()->append(encode);if(!encoded)return std::move(encoded).error();
      h::ImageSpan first{static_cast<const uint8_t*>(results[0].contents),size_t(a.descriptor.width)*4,a.descriptor};
      h::ImageSpan second{static_cast<const uint8_t*>(results[1].contents),size_t(b.descriptor.width)*4,b.descriptor};
      auto status=consume(batch.value(),first,second,{results[0].buffer,results[1].buffer});
      auto done=batch.value()->finish();
      if(!status)return std::move(status).error();
      if(!done)return std::move(done).error();
    } else {
      void* command=ctx.runtime().send<void*>(ctx.commandQueue(),"commandBuffer");
      if(auto st=encode(command);!st)return std::move(st).error();
      if(auto st=m::commitAndWait(ctx.runtime(),command,"ordinary Metal warp");!st)return std::move(st).error();
    }
    if(outputBounds){auto* rows=static_cast<const int32_t*>(boundaryBuffer.contents);
      for(size_t x=0;x<a.descriptor.width;++x){outputBounds->firstImageLastValidRow.push_back(rows[2*x]);outputBounds->secondImageFirstValidRow.push_back(rows[2*x+1]);}}
    struct Owner {
      std::shared_ptr<Images> images;
      ~Owner() {
        images->warpedViewsLive.store(false, std::memory_order_release);
      }
    };
    auto owner = std::make_shared<Owner>();
    owner->images = shared_from_this();
    warpedViewsLive.store(true, std::memory_order_release);
    return AiWarpedViews{
        h::ImageSpan{static_cast<const uint8_t *>(results[0].contents),
                     size_t(a.descriptor.width) * 4, a.descriptor},
        h::ImageSpan{static_cast<const uint8_t *>(results[1].contents),
                     size_t(b.descriptor.width) * 4, b.descriptor},
        owner};
  }
};
} // namespace
Result<std::shared_ptr<MetalAiImages>> makeResidentMetalAiImages() {
  auto x = std::make_shared<Images>();
  if (auto st = x->initialize(true); !st)
    return std::move(st).error();
  return std::shared_ptr<MetalAiImages>(std::move(x));
}
Result<std::shared_ptr<AiImageProcessing>> makeMetalAiImages() {
  auto x = std::make_shared<Images>();
  if (auto s = x->initialize(); !s)
    return std::move(s).error();
  return std::shared_ptr<AiImageProcessing>(std::move(x));
}
} // namespace pano::recipes::studio1211
