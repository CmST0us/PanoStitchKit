#include "pano/recipes/highprecision/metal_post.hpp"
#include "pano/platforms/metal/compute_pass.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/render_pass.hpp"
#include "pano/platforms/metal/resource_cache.hpp"
#include "pano/recipes/highprecision/post_process.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>

namespace pano::recipes::highprecision {
namespace {
namespace metal = platforms::metal;
using Image = platforms::host::ImageSpan;
constexpr std::size_t plane = 768 * 96;
struct Params {
  std::uint32_t w = 768, h = 96, slot = 0, axis = 0, taps = 0;
};
const char *source = R"MSL(
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
constant uint W=768,H=96,N=73728;
struct P {uint w,h,slot,axis,taps;};
uint reflectIndex(int x,uint n) {int period=2*(int(n)-1); x=(x%period+period)%period;return uint(x<int(n)?x:period-x);}
float samplePlane(device const float* a,float2 q,uint w,uint h) {
 q=clamp(q,float2(0),float2(w-1,h-1));uint2 lo=uint2(floor(q)),hi=min(lo+1,uint2(w-1,h-1));float2 d=q-float2(lo);
 float top=a[lo.y*w+lo.x]*(1-d.x)+a[lo.y*w+hi.x]*d.x;
 float bottom=a[hi.y*w+lo.x]*(1-d.x)+a[hi.y*w+hi.x]*d.x;
 return top*(1-d.y)+bottom*d.y;
}
float2 grid(float2 f,uint2 g) {float2 q=f*0.5f+float2(g);return (q*float2(1.0f/767,1.0f/95))*2-1;}
kernel void initialize(constant P& p [[buffer(0)]],device const float* flow [[buffer(1)]],device const float* mask [[buffer(2)]],device float* faded [[buffer(3)]],device float* cleared [[buffer(4)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=W||g.y>=H)return;uint i=g.y*W+g.x;float weight=p.slot==0?min(float(g.y),47.0f)/47.0f:1.0f-float(max(int(g.y)-48,0))/47.0f;
 for(uint c=0;c<2;++c)faded[c*N+i]=flow[c*N+i]*weight;
 for(uint c=0;c<3;++c)cleared[c*N+i]=((p.slot==0&&g.y>=70)||(p.slot==1&&g.y<28))?0:mask[c*N+i];
}
kernel void sampleMask(constant P& p [[buffer(0)]],device const float* flow [[buffer(1)]],device const float* mask [[buffer(2)]],device float* out [[buffer(3)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=W||g.y>=H)return;uint i=g.y*W+g.x;float2 q=grid(float2(flow[i],flow[N+i]),g);q=((q+1)*float2(W,H)-1)*0.5f;
 for(uint c=0;c<3;++c){float v=samplePlane(mask+c*N,q,W,H);out[c*N+i]=p.axis?clamp(ceil(v),0.0f,1.0f):v;}
}
kernel void erode(constant P& p [[buffer(0)]],device const float* a [[buffer(1)]],device float* out [[buffer(2)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=W||g.y>=H)return;uint x=g.x*762/W,y=g.y*90/H;
 for(uint c=0;c<3;++c){float v=INFINITY;for(uint dy=0;dy<7;++dy)for(uint dx=0;dx<7;++dx)v=min(v,a[c*N+(y+dy)*W+x+dx]);out[c*N+g.y*W+g.x]=v;}
}
kernel void repair(constant P& p [[buffer(0)]],device const float* a [[buffer(1)]],device const float* b [[buffer(2)]],device const float* m [[buffer(3)]],device float* out [[buffer(4)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=W||g.y)return;float sa=0,sb=0,sm=0;for(uint y=0;y<H;++y){sa+=a[y*W+g.x];sb+=b[y*W+g.x];sm+=m[y*W+g.x];}
 float overflow=max((96-sb)-sa,0.0f);float num=((overflow*0.5f)*1.2f)*1.5f;float own=p.slot==0?sa:sb;
 float ratio=min(num/(clamp(sm-own,0.0f,100000.0f)+0.001f),1.0f);
 for(uint c=0;c<2;++c)for(uint y=0;y<H;++y)out[c*N+y*W+g.x]=1-ratio;
}
kernel void blur(constant P& p [[buffer(0)]],device const float* a [[buffer(1)]],device const float* taps [[buffer(2)]],device float* out [[buffer(3)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=W||g.y>=H)return;for(uint c=0;c<p.slot;++c){float v=0;for(uint k=0;k<p.taps;++k){int delta=int(k)-int(p.taps/2);uint x=p.axis?g.x:reflectIndex(int(g.x)+delta,W);uint y=p.axis?reflectIndex(int(g.y)+delta,H):g.y;v+=taps[k]*a[c*N+y*W+x];}out[c*N+g.y*W+g.x]=v;}
}
kernel void repairedFlow(constant P& p [[buffer(0)]],device const float* a [[buffer(1)]],device const float* repair [[buffer(2)]],device float* out [[buffer(3)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=W||g.y>=H)return;uint i=g.y*W+g.x;for(uint c=0;c<2;++c){float v=a[c*N+i]*repair[c*N+i];if(g.x>=761){float t=float(g.x-761)/6;uint left=c*N+g.y*W;v=t*(a[left]*repair[left])+(1-t)*v;}out[c*N+i]=v;}
}
float normalizedGrid(device const float* flow,uint c,uint x,uint y) {float coord=c?float(y):float(x);float q=flow[c*N+y*W+x]*0.5f+coord;return ((q*(c?1.0f/95:1.0f/767))*2)-1;}
float upGrid(device const float* a,uint c,float2 q) {uint2 lo=uint2(q),hi=min(lo+1,uint2(W-1,H-1));float2 d=q-float2(lo);float u=normalizedGrid(a,c,lo.x,lo.y)*(1-d.x)+normalizedGrid(a,c,hi.x,lo.y)*d.x;float b=normalizedGrid(a,c,lo.x,hi.y)*(1-d.x)+normalizedGrid(a,c,hi.x,hi.y)*d.x;return u*(1-d.y)+b*d.y;}
float mirror(float x,uint n) {float hi=float(n-1);float t=fmod(abs(x),2*hi);return min(t,2*hi-t);}
uchar quantize(float v){float value=v*127.5f+127.5f;uint i=!(value>0)?0:value>=4294967296.0f?0xffffffffu:uint(value);return uchar(i&255);}
float3 color(uchar4 v){return fma(float3(v.xyz),float3(2.0f/255.0f),float3(-1));}
kernel void warpImage(constant P& p [[buffer(0)]],device const float* flow [[buffer(1)]],device const uchar4* in [[buffer(2)]],device uchar4* out [[buffer(3)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y>=p.h)return;float2 q=float2(g)*float2(767.0f/float(p.w-1),95.0f/float(p.h-1));float2 norm=float2(upGrid(flow,0,q),upGrid(flow,1,q));float2 pos=(norm+1)*0.5f*float2(p.w-1,p.h-1);pos=float2(mirror(pos.x,p.w),mirror(pos.y,p.h));uint2 lo=uint2(pos),hi=min(lo+1,uint2(p.w-1,p.h-1));float2 d=pos-float2(lo);
 float3 top=color(in[lo.y*p.w+lo.x])*(1-d.x)+color(in[lo.y*p.w+hi.x])*d.x;float3 bot=color(in[hi.y*p.w+lo.x])*(1-d.x)+color(in[hi.y*p.w+hi.x])*d.x;float3 v=top*(1-d.y)+bot*d.y;out[g.y*p.w+g.x]=uchar4(quantize(v.x),quantize(v.y),quantize(v.z),255);
}
kernel void weight(constant P& p [[buffer(0)]],device const float* a [[buffer(1)]],device const float* b [[buffer(2)]],device const float* ramp [[buffer(3)]],device float* out [[buffer(4)]],uint2 g [[thread_position_in_grid]]){
 if(g.x>=W||g.y>=H)return;for(uint c=0;c<3;++c){uint i=c*N+g.y*W+g.x;float v=clamp(ramp[g.y]+(1-b[i]),0.0f,1.0f);float removed=v*(1-a[i]);out[i]=clamp(v-removed,0.0f,1.0f);}
}
kernel void blendImage(constant P& p [[buffer(0)]],device const float* weight [[buffer(1)]],device const uchar4* a [[buffer(2)]],device const uchar4* b [[buffer(3)]],device uchar4* out [[buffer(4)]],uint2 g [[thread_position_in_grid]]){
 if(g.x>=p.w||g.y>=p.h)return;uint i=g.y*p.w+g.x;float2 q=float2(g)*float2(767.0f/float(p.w-1),95.0f/float(p.h-1));float3 va=color(a[i]),vb=color(b[i]);uchar4 pixel(0,0,0,255);for(uint c=0;c<3;++c){float w=samplePlane(weight+(2-c)*N,q,W,H);pixel[c]=quantize(va[c]*w+vb[c]*(1-w));}out[i]=pixel;
}
)MSL";
} // namespace
struct MetalPost::State {
  metal::MetalContext ctx;
  std::unique_ptr<metal::MetalResourceCache> cache;
  std::mutex mutex;
  using Buffer = metal::MetalResourceCache::MappedBuffer;
  Result<Buffer> buffer(const std::string &key, std::size_t bytes) {
    return cache->buffer(key, bytes);
  }
  Status dispatch(void *command, const char *name, Params p,
                  std::initializer_list<void *> buffers) {
    auto pipeline = ctx.computePipeline(name);
    if (!pipeline)
      return pipeline.error();
    metal::ComputeDispatch d;
    d.pipeline = pipeline.value();
    d.constants = &p;
    d.constantsSize = sizeof(p);
    d.width = p.w;
    d.height = p.h;
    d.buffers = {buffers.begin(), buffers.size()};
    return metal::encodeCompute(ctx.runtime(), command, d);
  }
  Result<void *> upload(const std::string &name, const void *data,
                        std::size_t bytes) {
    auto b = buffer(name, bytes);
    if (!b)
      return b.error();
    std::memcpy(b.value().contents, data, bytes);
    return b.value().buffer;
  }
  Result<void *> image(const std::string &name, Image image) {
    const auto w = image.descriptor.width, h = image.descriptor.height;
    if (image.rowStride == w * 4U)
      if (auto b = metal::borrowSharedBuffer(
              ctx.runtime(), ctx.device(), image.data, std::size_t(w) * h * 4))
        return b;
    auto b = buffer(name, std::size_t(w) * h * 4);
    if (!b)
      return b.error();
    for (unsigned y = 0; y < h; ++y)
      std::memcpy(static_cast<char *>(b.value().contents) +
                      std::size_t(y) * w * 4,
                  image.row(y), w * 4);
    return b.value().buffer;
  }
  Status validate(const std::array<Image, 2> &images,
                  const ImageTensors &masks) {
    for (unsigned s = 0; s < 2; ++s) {
      if (auto v = images[s].validate(); !v)
        return v;
      const auto &d = images[s].descriptor;
      if (d.width < 2 || d.height < 2 || d.width > 16384 || d.height > 16384 ||
          d.channels != ChannelOrder::bgra || d.sample != SampleType::unorm8 ||
          d.bitsPerSample != 8 || masks[s].size() != plane * 3)
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Invalid Metal post input");
      for (float v : masks[s])
        if (!std::isfinite(v) || v < -0.000001F || v > 1.000001F)
          return makeError(domain::platform, ErrorCode::invalidArgument,
                           "Invalid Metal post mask range");
    }
    if (images[0].descriptor != images[1].descriptor)
      return makeError(domain::platform, ErrorCode::invalidArgument,
                       "Mismatched Metal post images");
    return success();
  }
  // Borrow only the exact packed, whole-page destination. If it aliases any
  // input, retain the scratch path so a warp cannot overwrite unsampled pixels.
  Result<Buffer> destination(const std::string &key,
                             std::span<std::uint8_t> dst, std::size_t stride,
                             const std::array<Image, 2> &images,
                             bool independent = true) {
    const auto w = images[0].descriptor.width, h = images[0].descriptor.height;
    const auto bytes = std::size_t(w) * h * 4;
    bool separate = independent;
    for (const auto &input : images) {
      const auto a = reinterpret_cast<std::uintptr_t>(dst.data());
      const auto b = reinterpret_cast<std::uintptr_t>(input.data);
      const auto inputBytes = input.rowStride * (h - 1) + std::size_t(w) * 4;
      separate &= a >= b ? a - b >= inputBytes : b - a >= bytes;
    }
    if (separate && stride == std::size_t(w) * 4)
      if (auto borrowed = metal::borrowSharedBuffer(ctx.runtime(), ctx.device(),
                                                    dst.data(), bytes))
        return Buffer{borrowed, dst.data()};
    return buffer(key, bytes);
  }
  Status copyOutput(const Buffer &b, std::span<std::uint8_t> dst,
                    std::size_t stride, unsigned w, unsigned h) {
    if (b.contents == dst.data())
      return success();
    for (unsigned y = 0; y < h; ++y)
      std::memcpy(dst.data() + y * stride,
                  static_cast<const char *>(b.contents) +
                      std::size_t(y) * w * 4,
                  w * 4);
    return success();
  }
};
MetalPost::MetalPost(std::unique_ptr<State> s) : state_(std::move(s)) {}
MetalPost::~MetalPost() = default;
Result<std::unique_ptr<MetalPost>> MetalPost::create() {
  auto s = std::make_unique<State>();
  if (auto v = s->ctx.initialize(source, false); !v)
    return v.error();
  s->cache = std::make_unique<metal::MetalResourceCache>(s->ctx.runtime(),
                                                         s->ctx.device());
  return std::unique_ptr<MetalPost>(new MetalPost(std::move(s)));
}
Result<ImageTensors>
MetalPost::warp(const std::array<Image, 2> &images, const Flows &flows,
                const ImageTensors &masks,
                const std::array<std::span<std::uint8_t>, 2> &output,
                const std::array<std::size_t, 2> &strides) {
  auto &s = *state_;
  std::lock_guard lock(s.mutex);
  if (auto v = s.validate(images, masks); !v)
    return v.error();
  const unsigned w = images[0].descriptor.width,
                 h = images[0].descriptor.height;
  for (unsigned i = 0; i < 2; ++i) {
    if (flows[i].size() != plane * 2 || strides[i] < std::size_t(w) * 4 ||
        output[i].size() / strides[i] < h)
      return makeError(domain::platform, ErrorCode::invalidArgument,
                       "Invalid Metal warp output/flow");
    for (float f : flows[i])
      if (!std::isfinite(f) || std::abs(f) > 1e6f)
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Invalid Metal warp coordinate");
  }
  metal::AutoreleasePool pool(s.ctx.runtime());
  auto cmd =
      s.ctx.runtime().send<void *>(s.ctx.commandQueue(), "commandBuffer");
  const auto a = reinterpret_cast<std::uintptr_t>(output[0].data());
  const auto b = reinterpret_cast<std::uintptr_t>(output[1].data());
  const bool independent =
      a >= b ? a - b >= strides[1] * h : b - a >= strides[0] * h;
  State::Buffer faded[2], cleared[2], binary[2], eroded[2], repair[2], mid[2],
      blurred[2], repaired[2], outMask[2], outImage[2];
  for (unsigned i = 0; i < 2; ++i) {
    unsigned index = 0;
    for (auto target :
         {&faded[i], &cleared[i], &binary[i], &eroded[i], &repair[i], &mid[i],
          &blurred[i], &repaired[i], &outMask[i]}) {
      auto b =
          s.buffer("warp." + std::to_string(i) + "." + std::to_string(index++),
                   plane * 3 * 4);
      if (!b)
        return b.error();
      *target = b.value();
    }
    auto image = s.destination("warp.image." + std::to_string(i), output[i],
                               strides[i], images, independent);
    if (!image)
      return image.error();
    outImage[i] = image.value();
    auto f = s.upload("flow." + std::to_string(i), flows[1 - i].data(),
                      plane * 2 * 4),
         m = s.upload("mask." + std::to_string(i), masks[i].data(),
                      plane * 3 * 4);
    if (!f)
      return f.error();
    if (!m)
      return m.error();
    if (auto v = s.dispatch(
            cmd, "initialize", {768, 96, i},
            {f.value(), m.value(), faded[i].buffer, cleared[i].buffer});
        !v)
      return v.error();
    if (auto v =
            s.dispatch(cmd, "sampleMask", {768, 96, i, 1},
                       {faded[i].buffer, cleared[i].buffer, binary[i].buffer});
        !v)
      return v.error();
    if (auto v =
            s.dispatch(cmd, "erode", {}, {binary[i].buffer, eroded[i].buffer});
        !v)
      return v.error();
  }
  auto taps = repairKernelTaps();
  auto t = s.upload("repair.taps", taps.data(), sizeof(taps));
  if (!t)
    return t.error();
  for (unsigned i = 0; i < 2; ++i) {
    if (auto v = s.dispatch(cmd, "repair", {768, 1, i},
                            {eroded[0].buffer, eroded[1].buffer,
                             cleared[i].buffer, repair[i].buffer});
        !v)
      return v.error();
    if (auto v = s.dispatch(cmd, "blur", {768, 96, 2, 0, 9},
                            {repair[i].buffer, t.value(), mid[i].buffer});
        !v)
      return v.error();
    if (auto v = s.dispatch(cmd, "blur", {768, 96, 2, 1, 9},
                            {mid[i].buffer, t.value(), blurred[i].buffer});
        !v)
      return v.error();
    if (auto v = s.dispatch(
            cmd, "repairedFlow", {},
            {faded[i].buffer, blurred[i].buffer, repaired[i].buffer});
        !v)
      return v.error();
    if (auto v = s.dispatch(
            cmd, "sampleMask", {},
            {repaired[i].buffer, cleared[i].buffer, outMask[i].buffer});
        !v)
      return v.error();
    auto im = s.image("warp.input." + std::to_string(i), images[i]);
    if (!im)
      return im.error();
    if (auto v =
            s.dispatch(cmd, "warpImage", {w, h},
                       {repaired[i].buffer, im.value(), outImage[i].buffer});
        !v)
      return v.error();
  }
  if (auto v = metal::commitAndWait(s.ctx.runtime(), cmd,
                                    "highprecision metal warp");
      !v)
    return v.error();
  ImageTensors result;
  for (unsigned i = 0; i < 2; ++i) {
    auto ptr = static_cast<const float *>(outMask[i].contents);
    result[i].assign(ptr, ptr + plane * 3);
    if (auto v = s.copyOutput(outImage[i], output[i], strides[i], w, h); !v)
      return v.error();
  }
  return result;
}
Status MetalPost::blendImpl(const std::array<Image, 2> &images,
                            const ImageTensors &masks,
                            std::span<std::uint8_t> output, std::size_t stride,
                            const ImageProducer &producer) {
  auto &s = *state_;
  std::lock_guard lock(s.mutex);
  if (auto v = s.validate(images, masks); !v)
    return v;
  const unsigned w = images[0].descriptor.width,
                 h = images[0].descriptor.height;
  if (stride < std::size_t(w) * 4 || output.size() / stride < h)
    return makeError(domain::platform, ErrorCode::invalidArgument,
                     "Invalid Metal blend output");
  metal::AutoreleasePool pool(s.ctx.runtime());
  auto out = s.destination("blend.output", output, stride, images);
  if (!out)
    return out.error();
  bool encoded = false;
  auto encode = [&](metal::MetalContext &context, void *cmd,
                    const std::array<void *, 2> &supplied) -> Status {
    if (encoded || !cmd || context.device() != s.ctx.device())
      return makeError(domain::platform, ErrorCode::invalidArgument,
                       "Invalid Metal blend producer command/device");
    encoded = true;
    State::Buffer e[2];
    void *imagesGpu[2];
    for (unsigned i = 0; i < 2; ++i) {
      auto b = s.buffer("blend.erode." + std::to_string(i), plane * 3 * 4);
      if (!b)
        return b.error();
      e[i] = b.value();
      auto m = s.upload("blend.mask." + std::to_string(i), masks[i].data(),
                        plane * 3 * 4);
      if (!m)
        return m.error();
      if (auto v = s.dispatch(cmd, "erode", {}, {m.value(), e[i].buffer}); !v)
        return v;
      if (producer) {
        if (!supplied[i])
          return makeError(domain::platform, ErrorCode::invalidArgument,
                           "Missing Metal blend producer buffer");
        imagesGpu[i] = supplied[i];
      } else {
        auto im = s.image("blend.input." + std::to_string(i), images[i]);
        if (!im)
          return im.error();
        imagesGpu[i] = im.value();
      }
    }
    auto weight = s.buffer("blend.weight", plane * 3 * 4),
         mid = s.buffer("blend.mid", plane * 3 * 4),
         blur = s.buffer("blend.blur", plane * 3 * 4);
    if (!weight)
      return weight.error();
    if (!mid)
      return mid.error();
    if (!blur)
      return blur.error();
    if (!out)
      return out.error();
    auto ramp = blendRowRamp();
    auto r = s.upload("blend.ramp", ramp.data(), sizeof(ramp));
    if (!r)
      return r.error();
    auto taps = blendKernelTaps();
    auto t = s.upload("blend.taps", taps.data(), sizeof(taps));
    if (!t)
      return t.error();
    if (auto v = s.dispatch(
            cmd, "weight", {},
            {e[0].buffer, e[1].buffer, r.value(), weight.value().buffer});
        !v)
      return v;
    if (auto v =
            s.dispatch(cmd, "blur", {768, 96, 3, 0, 3},
                       {weight.value().buffer, t.value(), mid.value().buffer});
        !v)
      return v;
    if (auto v =
            s.dispatch(cmd, "blur", {768, 96, 3, 1, 3},
                       {mid.value().buffer, t.value(), blur.value().buffer});
        !v)
      return v;
    if (auto v = s.dispatch(cmd, "blendImage", {w, h},
                            {blur.value().buffer, imagesGpu[0], imagesGpu[1],
                             out.value().buffer});
        !v)
      return v;
    return success();
  };
  if (producer) {
    if (auto status = producer(encode); !status)
      return status;
    if (!encoded)
      return makeError(domain::platform, ErrorCode::invalidArgument,
                       "Metal blend producer did not encode images");
  } else {
    auto cmd =
        s.ctx.runtime().send<void *>(s.ctx.commandQueue(), "commandBuffer");
    if (auto status = encode(s.ctx, cmd, {}); !status)
      return status;
    if (auto status = metal::commitAndWait(s.ctx.runtime(), cmd,
                                           "highprecision metal blend");
        !status)
      return status;
  }
  return s.copyOutput(out.value(), output, stride, w, h);
}
Status MetalPost::blend(const std::array<Image, 2> &images,
                        const ImageTensors &masks,
                        std::span<std::uint8_t> output, std::size_t stride) {
  return blendImpl(images, masks, output, stride, {});
}
Status MetalPost::blendProduced(const std::array<Image, 2> &images,
                                const ImageTensors &masks,
                                std::span<std::uint8_t> output,
                                std::size_t stride,
                                const ImageProducer &producer) {
  if (!producer)
    return makeError(domain::platform, ErrorCode::invalidArgument,
                     "Missing Metal blend producer");
  return blendImpl(images, masks, output, stride, producer);
}
} // namespace pano::recipes::highprecision
