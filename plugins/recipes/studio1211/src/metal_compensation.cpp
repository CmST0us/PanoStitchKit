#include "pano/recipes/studio1211/metal_compensation.hpp"
#include "pano/core/half.hpp"
#include "pano/platforms/host/metal_compatible_math.hpp"
#include "pano/platforms/metal/compute_pass.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/render_pass.hpp"
#include "pano/platforms/metal/resource_cache.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>

namespace pano::recipes::studio1211 {
namespace {
namespace host = platforms::host;
namespace metal = platforms::metal;
const char *source = R"MSL(
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
struct P {
    uint w, h, sw, sh, top, roi, eye, red;
    float iw, ih, ish, ie;
    float offsets[4], factors[4];
};
// Exact round-to-even of float32 * 255, without Metal double support. A float
// multiplication would first round the product and create false byte ties.
uchar quant(float x) {
    x = clamp(x, 0.0f, 1.0f);
    uint bits = as_type<uint>(x), e = (bits >> 23) & 255;
    if (e < 118)
        return 0;
    uint product = ((bits & 0x7fffff) | 0x800000) * 255;
    if (e == 118)
        return product > 0x80000000u ? 1 : 0;
    uint shift = 150 - e, n = product >> shift;
    uint fraction = product & ((1u << shift) - 1), midpoint = 1u << (shift - 1);
    return uchar(n + uint(fraction > midpoint || (fraction == midpoint && (n & 1))));
}
float halfNearest(float x) { return float(half(x)); }
float halfDown(float x) {
    ushort bits = as_type<ushort>(half(x));
    if (float(as_type<half>(bits)) > x)
        --bits;
    return float(as_type<half>(bits));
}
// Same fixed-point shared-exponent interpolation as the host's Metal sampler
// emulation; inputs are positive half values and the vertical fraction is zero.
float halfSample(float a, float b, uint fraction) {
    uint vals[2] = {as_type<uint>(a), as_type<uint>(b)};
    uint ws[2] = {(256 - fraction) * 256, fraction * 256};
    int shared = -1024;
    for (uint i = 0; i < 2; i++)
        if (vals[i] && ws[i])
            shared = max(shared, int((vals[i] >> 23) & 255) - 127 + (31 - int(clz(ws[i]))) - 15);
    if (shared == -1024)
        return 0;
    ulong acc = 0;
    for (uint i = 0; i < 2; i++)
        if (vals[i] && ws[i]) {
            ulong product = ulong((vals[i] & 0x7fffff) | 0x800000) * ulong(ws[i]);
            int shift = int((vals[i] >> 23) & 255) - 127 - shared;
            acc += shift >= 0 ? product << shift : (-shift >= 64 ? 0ul : product >> (-shift));
        }
    if (!acc)
        return 0;
    int highest = 63 - int(clz(acc)), exponent = highest + shared - 39;
    ulong significand = highest <= 23 ? acc << (23 - highest)
                                      : (acc >> (highest - 23)) + ((acc >> (highest - 24)) & 1ul);
    if (significand == 0x1000000ul) {
        significand >>= 1;
        ++exponent;
    }
    float value = as_type<float>((uint(exponent + 127) << 23) | (uint(significand) & 0x7fffff));
    ushort bits = as_type<ushort>(half(value));
    float rounded = float(as_type<half>(bits));
    if (rounded < value && value == (rounded + float(as_type<half>(ushort(bits + 1)))) * 0.5f)
        ++bits;
    return float(as_type<half>(bits));
}
kernel void crop(constant P &p [[buffer(0)]], device const uchar4 *input [[buffer(1)]],
                 device uchar4 *output [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.w || g.y >= p.h)
        return;
    float v = fma(float(p.roi) * (float(g.y) + 0.5f), p.ih, float(p.top)) * p.ish;
    float py = v * float(p.sh) - 0.5f, px = ((float(g.x) + 0.5f) * p.iw) * float(p.sw) - 0.5f;
    int x0 = int(floor(px)), y0 = int(floor(py));
    uint fx = uint(floor((px - float(x0)) * 256.0f + 0.5f));
    uint fy = uint(floor((py - float(y0)) * 256.0f + 0.5f));
    uint4 a = uint4(input[clamp(y0, 0, int(p.sh) - 1) * p.sw + clamp(x0, 0, int(p.sw) - 1)]);
    uint4 b = uint4(input[clamp(y0, 0, int(p.sh) - 1) * p.sw + clamp(x0 + 1, 0, int(p.sw) - 1)]);
    uint4 c = uint4(input[clamp(y0 + 1, 0, int(p.sh) - 1) * p.sw + clamp(x0, 0, int(p.sw) - 1)]);
    uint4 d =
        uint4(input[clamp(y0 + 1, 0, int(p.sh) - 1) * p.sw + clamp(x0 + 1, 0, int(p.sw) - 1)]);
    uint4 sum = (a * (256 - fx) + b * fx) * (256 - fy) + (c * (256 - fx) + d * fx) * fy;
    uchar4 out;
    for (uint k = 0; k < 4; k++)
        out[k] = quant(halfNearest(precise::divide(float((sum[k] + 2048) >> 12), 4080.0f)));
    output[g.y * p.w + g.x] = out;
}
float vertical(device const uchar4 *input, constant P &p, uint x, int y, uint k, float offset) {
    float at = float(y) + offset;
    int lo = int(floor(at));
    uint f = uint(floor((at - float(lo)) * 256.0f + 0.5f));
    uint a = input[clamp(lo, 0, int(p.h) - 1) * p.w + x][k];
    uint b = input[clamp(lo + 1, 0, int(p.h) - 1) * p.w + x][k];
    return precise::divide(float((a * (256 - f) + b * f + 8) >> 4), 4080.0f);
}
kernel void blurV(constant P &p [[buffer(0)]], device const uchar4 *input [[buffer(1)]],
                  device float4 *output [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.w || g.y >= p.h + 2)
        return;
    float4 out;
    for (uint k = 0; k < 4; k++) {
        float sum = vertical(input, p, g.x, int(g.y) - 1, k, 0) * p.factors[0];
        for (uint i = 1; i < 4; i++) {
            float pair = vertical(input, p, g.x, int(g.y) - 1, k, p.offsets[i]) +
                         vertical(input, p, g.x, int(g.y) - 1, k, -p.offsets[i]);
            sum = fma(pair, p.factors[i], sum);
        }
        out[k] = halfDown(sum);
    }
    output[g.y * p.w + g.x] = out;
}
float horizontal(device const float4 *input, constant P &p, uint x, uint y, uint k, float offset) {
    float at = float(x) + offset;
    int lo = int(floor(at));
    uint f = uint(floor((at - float(lo)) * 256.0f + 0.5f));
    return halfSample(input[(y + 1) * p.w + clamp(lo, 0, int(p.w) - 1)][k],
                      input[(y + 1) * p.w + clamp(lo + 1, 0, int(p.w) - 1)][k], f);
}
kernel void blurH(constant P &p [[buffer(0)]], device const float4 *input [[buffer(1)]],
                  device uchar4 *output [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.w || g.y >= p.h)
        return;
    uchar4 out;
    for (uint k = 0; k < 4; k++) {
        float sum = horizontal(input, p, g.x, g.y, k, 0) * p.factors[0];
        for (uint i = 1; i < 4; i++) {
            float pair = horizontal(input, p, g.x, g.y, k, p.offsets[i]) +
                         horizontal(input, p, g.x, g.y, k, -p.offsets[i]);
            sum = fma(pair, p.factors[i], sum);
        }
        out[k] = quant(sum);
    }
    output[g.y * p.w + g.x] = out;
}
kernel void correct(constant P &p [[buffer(0)]], device const uchar4 *input [[buffer(1)]],
                    device uchar4 *output [[buffer(2)]], device const float *alpha [[buffer(3)]],
                    device const float *factors [[buffer(4)]],
                    device const float *edges [[buffer(5)]],
                    device const float *normalized [[buffer(6)]],
                    uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.w || g.y >= p.h)
        return;
    uchar4 src = input[g.y * p.w + g.x], out = uchar4(0);
    if (src.a < 253) {
        output[g.y * p.w + g.x] = out;
        return;
    }
    float r = normalized[src[p.red]], green = normalized[src.g], b = normalized[src[2 - p.red]];
    float luma = fma(b, 0.114f, fma(green, 0.587f, r * 0.299f));
    float color[3] = {luma, fma(r - luma, 0.713f, 0.5f), fma(b - luma, 0.564f, 0.5f)};
    float weight = p.eye ? clamp(fma(-float(p.roi - p.h + g.y), p.ie, 1.0f), 0.0f, 1.0f)
                         : clamp(float(g.y) * p.ie, 0.0f, 1.0f);
    for (uint k = 0; k < 3; k++) {
        float adjusted = clamp((factors[g.x * 4 + k] * 100.0f) * color[k], 0.0f, 100.0f) * 0.01f;
        float mixed = fma(adjusted, alpha[g.y], fma(-color[k], alpha[g.y], color[k]));
        color[k] = clamp(fma(weight, edges[g.x * 3 + k], mixed), 0.0f, 1.0f);
    }
    b = fma(color[2] - 0.5f, 1.7730495929718018f, color[0]);
    r = fma(color[1] - 0.5f, 1.4025245904922485f, color[0]);
    green = fma(r, -0.299f, fma(b, -0.114f, color[0])) * 1.7035775184631348f;
    out[p.red] = quant(r);
    out.g = quant(green);
    out[2 - p.red] = quant(b);
    out.a = src.a;
    output[g.y * p.w + g.x] = out;
}

float3 blendColor(uchar4 src, uint eye, uint2 g, constant P &p,
 device const float* alpha, device const float* factors, device const float* edges,
 device const float* normalized) {
 if(p.top && normalized[src.a]<0.99f)return float3(0);
 float r=normalized[src[p.red]], green=normalized[src.g], b=normalized[src[2-p.red]];
 float luma=fma(b,0.114f,fma(green,0.587f,r*0.299f));
 float3 c=float3(luma,fma(r-luma,0.713f,0.5f),fma(b-luma,0.564f,0.5f));
 int offset=int(p.roi)-int(p.h)+int(g.y);
 float ew=eye ? (offset<0?0.0f:1.0f-clamp(float(offset)*p.ie,0.0f,1.0f)) : clamp(float(g.y)*p.ie,0.0f,1.0f);
 for(uint k=0;k<3;k++) {
  float gain=factors[g.x*4+k];
  float product=eye ? (gain*100.0f)*c[k] : gain*(100.0f*c[k]);
  float adjusted=clamp(product,0.0f,100.0f)*0.01f;
  float mixed=fma(adjusted,alpha[g.y],fma(-c[k],alpha[g.y],c[k]));
  c[k]=clamp(fma(ew,edges[g.x*3+k],mixed),0.0f,1.0f);
 }
 b=fma(c.z-0.5f,1.7730495929718018f,c.x);
 r=fma(c.y-0.5f,1.4025245904922485f,c.x);
 green=fma(r,-0.299f,fma(b,-0.114f,c.x))*1.7035775184631348f;
 float3 rgb;rgb[p.red]=r;rgb.g=green;rgb[2-p.red]=b;return rgb;
}
kernel void compensatedBlend(constant P &p [[buffer(0)]],
 device const uchar4* first [[buffer(1)]],device const uchar4* second [[buffer(2)]],
 device uchar4* output [[buffer(3)]],device const float4* ramps [[buffer(4)]],
 device const float* alpha0 [[buffer(5)]],device const float* alpha1 [[buffer(6)]],
 device const float* factors0 [[buffer(7)]],device const float* factors1 [[buffer(8)]],
 device const float* edges0 [[buffer(9)]],device const float* edges1 [[buffer(10)]],
 device const float* normalized [[buffer(11)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y>=p.h)return;
 float4 ramp=ramps[g.x];
 float weight=float(g.y)<ramp.x ? 1.0f : float(g.y)>ramp.y ? 0.0f : fma(-(float(g.y)-ramp.x),ramp.z,1.0f);
 float3 a=blendColor(first[g.y*p.w+g.x],0,g,p,alpha0,factors0,edges0,normalized);
 float3 b=blendColor(second[g.y*p.w+g.x],1,g,p,alpha1,factors1,edges1,normalized);
 float3 rgb=fma(a,weight,fma(-b,weight,b));
 output[g.y*p.w+g.x]=uchar4(quant(rgb.r),quant(rgb.g),quant(rgb.b),255);
}
)MSL"
#include "metal_compensation_statistics.inc"
    ;
struct Params {
    std::uint32_t w = 0, h = 0, sw = 0, sh = 0, top = 0, roi = 0, eye = 0, red = 0;
    float iw = 0, ih = 0, ish = 0, ie = 0;
    float offsets[4] = {}, factors[4] = {};
};
Status validate(host::ImageSpan a, host::ImageSpan b) {
    if (auto s = a.validate(); !s)
        return s;
    if (auto s = b.validate(); !s)
        return s;
    if (a.descriptor.width != b.descriptor.width || a.descriptor.height != b.descriptor.height ||
        a.descriptor.channels != b.descriptor.channels ||
        a.descriptor.sample != b.descriptor.sample || a.descriptor.sample != SampleType::unorm8 ||
        a.descriptor.bitsPerSample != 8 || !a.descriptor.hasAlpha || !b.descriptor.hasAlpha ||
        (a.descriptor.channels != ChannelOrder::bgra &&
         a.descriptor.channels != ChannelOrder::rgba) ||
        a.descriptor.width > 16384 || a.descriptor.height > 16384)
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Invalid Metal compensation image pair");
    return success();
}
} // namespace
struct MetalCompensation::State {
    bool requireSharedInputs = false;
    bool gpuStatistics = true;
    metal::MetalContext context;
    std::unique_ptr<metal::MetalResourceCache> cache;
    std::mutex mutex;
    using Buffer = metal::MetalResourceCache::MappedBuffer;
    std::atomic<bool> viewsLive{false};
    std::array<Buffer, 2> statisticsBuffers{};
    Buffer comparisonBuffer{};
    std::uint32_t statisticsWidth = 0, statisticsHeight = 0;

    Result<Buffer> upload(const std::string &slot, host::ImageSpan image,
                          bool smallStatistics = false) {
        if (smallStatistics && viewsLive.load(std::memory_order_acquire) &&
            image.descriptor.width == statisticsWidth &&
            image.descriptor.height == statisticsHeight &&
            image.rowStride == std::size_t(statisticsWidth) * 4)
        {
            for (auto &view : statisticsBuffers)
                if (view.contents == image.data)return view;
            if(comparisonBuffer.contents==image.data)return comparisonBuffer;
        }
        if (image.rowStride == std::size_t(image.descriptor.width) * 4)
            if (auto borrowed = metal::borrowSharedBuffer(context.runtime(), context.device(), image.data,
                                      image.rowStride * image.descriptor.height))
                return Buffer{borrowed, const_cast<std::uint8_t*>(image.data)};
        if (requireSharedInputs && !(smallStatistics && image.descriptor.width <= 1920 &&
                                     image.descriptor.height <= 16384))
            return makeError(domain::platform, ErrorCode::unsupported,
                             "Resident compensation requires page-aligned shared Metal buffers");
        auto buffer =
            cache->buffer(slot, std::size_t(image.descriptor.width) * image.descriptor.height * 4);
        if (!buffer)
            return std::move(buffer).error();
        for (std::size_t y = 0; y < image.descriptor.height; y++)
            std::memcpy(static_cast<char *>(buffer.value().contents) +
                            y * image.descriptor.width * 4,
                        image.row(y), image.descriptor.width * 4);
        return buffer;
    }
    Result<Buffer> normalized(bool half) {
        auto made = cache->buffer(half ? "stats.half" : "stats.float", 256 * sizeof(float));
        if (!made)
            return std::move(made).error();
        auto *values = static_cast<float *>(made.value().contents);
        for (unsigned i = 0; i < 256; ++i) {
            float v = float(i) / 255.0f;
            values[i] = half ? decodeBinary16(encodeBinary16(v)) : v;
        }
        return made;
    }
    struct HistogramWork { Buffer counts,hist,gray,mask; };
    struct EdgeWork { Buffer counts,curves,infos,bins; };
    Result<HistogramWork> encodeHistogram(void* command,Buffer first,Buffer second,Params p,
                                          float masked,float valid,const std::string& prefix) {
        const auto w=p.w,h=p.h;
    p.iw = masked;
    p.ih = valid;
    auto norm = normalized(true);
    auto counts = cache->buffer((prefix + "counts"), w * 3 * sizeof(int));
    auto hist = cache->buffer((prefix + "histogram"), w * 48 * sizeof(int));
    auto gray = cache->buffer((prefix + "gray"), w * 4 * sizeof(float));
    auto mask = cache->buffer((prefix + "mask"), size_t(w) * h * 4);
    if (!norm)
        return std::move(norm).error();
    if (!counts)
        return std::move(counts).error();
    if (!hist)
        return std::move(hist).error();
    if (!gray)
        return std::move(gray).error();
    if (!mask)
        return std::move(mask).error();
    void *buffers[] = {first.buffer,  second.buffer, norm.value().buffer,
                       counts.value().buffer, hist.value().buffer,   gray.value().buffer,
                       mask.value().buffer};
    if (auto status = dispatch(command, "statHistogram", p, buffers, 1); !status)
        return std::move(status).error();
        return HistogramWork{counts.value(),hist.value(),gray.value(),mask.value()};
    }
    Result<EdgeWork> encodeEdge(void* command,Buffer first,Buffer second,Params p,
                               float threshold,const std::string& prefix) {
        const auto w=p.w,h=p.h;
    p.iw = threshold;
    p.ih = host::metalFastReciprocal(float(h));
    auto norm = normalized(true);
    auto reciprocals = cache->buffer((prefix + "reciprocals"), (h + 1) * 4 * sizeof(float));
    auto counts = cache->buffer((prefix + "edge.counts"), w * 3 * sizeof(int));
    auto curves = cache->buffer((prefix + "edge.curves"), w * 4 * sizeof(float));
    auto infos = cache->buffer((prefix + "edge.infos"), 2 * 32 * 1920 * sizeof(float));
    auto bins = cache->buffer((prefix + "edge.bins"), 2 * w * 16 * sizeof(int));
    if (!norm)
        return std::move(norm).error();
    if (!reciprocals)
        return std::move(reciprocals).error();
    if (!counts)
        return std::move(counts).error();
    if (!curves)
        return std::move(curves).error();
    if (!infos)
        return std::move(infos).error();
    if (!bins)
        return std::move(bins).error();
    auto *r = static_cast<float *>(reciprocals.value().contents);
    for (unsigned n = 0; n <= h; ++n) {
        r[n * 4] = n > 1 ? host::metalFastReciprocal(float(n) - 1.0f) : 0;
        r[n * 4 + 1] = n ? std::max(.1f, 4.0f * host::metalFastReciprocal(float(n))) : .1f;
        r[n * 4 + 2] = host::metalFastReciprocal(std::fma(float(n), .4f, 1e-5f));
        r[n * 4 + 3] = 0;
    }
    std::memset(infos.value().contents, 0, 2 * 32 * 1920 * sizeof(float));
    void *buffers[] = {first.buffer,       second.buffer, norm.value().buffer,
                       reciprocals.value().buffer, counts.value().buffer, curves.value().buffer,
                       infos.value().buffer,       bins.value().buffer};
    if (auto status = dispatch(command, "statEdge", p, buffers, 1); !status)
        return std::move(status).error();
        return EdgeWork{counts.value(),curves.value(),infos.value(),bins.value()};
    }
    Result<host::HistogramStatistics> readHistogram(const HistogramWork& work,ImageDescriptor descriptor,bool copyMask) {
        const auto w=descriptor.width,h=descriptor.height;
    host::HistogramStatistics out;
    if(copyMask) {
    auto image = host::ImageBuffer::allocate(descriptor);
    if (!image)
        return std::move(image).error();
    out.comparison = std::move(image).value();
    std::memcpy(out.comparison.pixels.data(), work.mask.contents, size_t(w) * h * 4);
    }
    const auto *c = static_cast<int *>(work.counts.contents);
    out.validLeft.assign(c, c + w);
    out.validRight.assign(c + w, c + 2 * w);
    out.matches.assign(c + 2 * w, c + 3 * w);
    const auto *bins = static_cast<int *>(work.hist.contents);
    out.histogram.assign(bins, bins + w * 48);
    const auto *sums = static_cast<float *>(work.gray.contents);
    out.gray.assign(sums, sums + w * 4);
    return out;
    }
    host::EdgeFrameInput readEdge(const EdgeWork& work,unsigned w) {
    host::EdgeFrameInput out;
    auto *c = static_cast<int *>(work.counts.contents);
    auto *v = static_cast<float *>(work.curves.contents);
    for (unsigned i = 0; i < 3; ++i)
        out.columns[i].assign(c + i * w, c + (i + 1) * w);
    for (unsigned i = 0; i < 4; ++i)
        out.curves[i].assign(v + i * w, v + (i + 1) * w);
    v = static_cast<float *>(work.infos.contents);
    c = static_cast<int *>(work.bins.contents);
    for (unsigned eye = 0; eye < 2; ++eye) {
        out.lightInfos[eye].assign(v + eye * 32 * 1920, v + (eye + 1) * 32 * 1920);
        out.histogram[eye].assign(1024, 0);
        for (size_t x = 0; x < w; ++x) {
            size_t block = std::min(x / std::max(size_t(w) / 64, size_t(1)), size_t(63));
            for (unsigned k = 0; k < 16; ++k)
                out.histogram[eye][block * 16 + k] += c[(eye * w + x) * 16 + k];
        }
    }
    return out;
    }
    Status dispatch(void *command, const char *name, const Params &params,
                    std::span<void *const> buffers, std::size_t height) {
        auto pipeline = context.computePipeline(name);
        if (!pipeline)
            return std::move(pipeline).error();
        metal::ComputeDispatch d;
        d.pipeline = pipeline.value();
        d.constants = &params;
        d.constantsSize = sizeof(params);
        d.width = params.w;
        d.height = height;
        d.buffers = buffers;
        return metal::encodeCompute(context.runtime(), command, d);
    }
};
MetalCompensation::MetalCompensation(std::unique_ptr<State> state) : state_(std::move(state)) {}
MetalCompensation::~MetalCompensation() = default;
Result<std::shared_ptr<MetalCompensation>> MetalCompensation::create(bool requireSharedInputs,
                                                                     bool gpuStatistics) {
    auto state = std::make_unique<State>();
    state->requireSharedInputs = requireSharedInputs;
    state->gpuStatistics = gpuStatistics;
    if (auto status = state->context.initialize(source, false); !status)
        return std::move(status).error();
    state->cache = std::make_unique<metal::MetalResourceCache>(state->context.runtime(),
                                                               state->context.device());
    return std::shared_ptr<MetalCompensation>{new MetalCompensation(std::move(state))};
}
Result<host::CompensationPreparedImages>
MetalCompensation::prepare(const host::ImageSpan &first, const host::ImageSpan &second,
                           std::uint32_t top, std::uint32_t roi, std::uint32_t width,
                           std::uint32_t height) {
    return prepareImpl(first, second, top, roi, width, height, nullptr);
}
Result<AiCompensationPreparedViews>
MetalCompensation::prepareViews(host::ImageSpan first, host::ImageSpan second, uint32_t top,
                                uint32_t roi, uint32_t width, uint32_t height) {
    // Shared host/high-precision providers can serve concurrent sessions. Their
    // returned images own storage; only the per-session resident provider lends scratch.
    if (!state_->requireSharedInputs)
        return AiCompensationStatistics::prepareViews(first, second, top, roi, width, height);
    AiCompensationPreparedViews views;
    auto result = prepareImpl(first, second, top, roi, width, height, &views);
    if (!result)
        return std::move(result).error();
    return views;
}
Result<host::CompensationPreparedImages>
MetalCompensation::prepareImpl(host::ImageSpan first, host::ImageSpan second, uint32_t top,
                               uint32_t roi, uint32_t width, uint32_t height,
                               AiCompensationPreparedViews *views, const PreparedConsumer& consume,
                               const std::shared_ptr<metal::MetalCommandBatch>& batch,
                               const std::array<void*,2>* sourceBuffers) {
    if (auto s = validate(first, second); !s)
        return std::move(s).error();
    if (!width || !height || width > 16384 || height > 16384 || !roi ||
        top >= first.descriptor.height || roi > first.descriptor.height - top)
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Invalid compensation ROI/grid");
    std::lock_guard lock(state_->mutex);
    if (state_->viewsLive.load(std::memory_order_acquire))
        return makeError(domain::platform, ErrorCode::notReady,
                         "Compensation statistics views still in use");
    auto &ctx = state_->context;
    metal::AutoreleasePool pool(ctx.runtime());
    Params p;
    p.w = width;
    p.h = height;
    p.sw = first.descriptor.width;
    p.sh = first.descriptor.height;
    p.top = top;
    p.roi = roi;
    p.iw = host::metalFastReciprocal(float(width));
    p.ih = host::metalFastReciprocal(float(height));
    p.ish = host::metalFastReciprocal(float(p.sh));
    constexpr float w[] = {0x1.0b683p-2f,  0x1.afbc4ep-3f, 0x1.c631c4p-4f,
                           0x1.37462ap-5f, 0x1.1620dep-7f, 0x1.47849ep-10f};
    p.offsets[1] = 1.0F + w[2] / (w[1] + w[2]);
    p.offsets[2] = 3.0F + w[4] / (w[3] + w[4]);
    p.offsets[3] = 5;
    p.factors[0] = w[0];
    p.factors[1] = w[1] + w[2];
    p.factors[2] = w[3] + w[4];
    p.factors[3] = w[5];
    host::CompensationPreparedImages out;
    host::ImageSpan inputs[] = {first, second};
    auto descriptor = first.descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.validRegion = {};
    State::Buffer cropped[2], blurred[2];
    auto encode=[&](void* command)->Status {
    for (unsigned eye = 0; eye < 2; eye++) {
        auto prefix = std::to_string(eye);
        auto input = sourceBuffers
            ? Result<State::Buffer>{State::Buffer{(*sourceBuffers)[eye],const_cast<uint8_t*>(inputs[eye].data)}}
            : state_->upload(prefix + ".input", inputs[eye]);
        auto crop = state_->cache->buffer(prefix + ".crop", std::size_t(width) * height * 4);
        auto mid = state_->cache->buffer(prefix + ".mid", std::size_t(width) * (height + 2) * 16);
        auto blur = state_->cache->buffer(prefix + ".blur", std::size_t(width) * height * 4);
        if (!input)
            return std::move(input).error();
        if (!crop)
            return std::move(crop).error();
        if (!mid)
            return std::move(mid).error();
        if (!blur)
            return std::move(blur).error();
        cropped[eye] = crop.value();
        blurred[eye] = blur.value();
        void *a[] = {input.value().buffer, crop.value().buffer};
        void *b[] = {crop.value().buffer, mid.value().buffer};
        void *c[] = {mid.value().buffer, blur.value().buffer};
        if (auto s = state_->dispatch(command, "crop", p, a, height); !s)
            return std::move(s).error();
        if (auto s = state_->dispatch(command, "blurV", p, b, height + 2); !s)
            return std::move(s).error();
        if (auto s = state_->dispatch(command, "blurH", p, c, height); !s)
            return std::move(s).error();
    }
    if(consume){auto status=consume(ctx,command,{blurred[0].buffer,blurred[1].buffer});
        if(!status)return std::move(status).error();}
    return success();
    };
    if(batch) {
        auto appended=batch->append(encode,true);
        if(!appended)return std::move(appended).error();
        // A consumer may already have completed the upstream batch.
        if(!appended.value()) {
            void* command=ctx.runtime().send<void*>(ctx.commandQueue(),"commandBuffer");
            if(auto st=encode(command);!st)return std::move(st).error();
            if(auto st=metal::commitAndWait(ctx.runtime(),command,"compensation prepare + statistics");!st)return std::move(st).error();
        }
    } else {
        void* command=ctx.runtime().send<void*>(ctx.commandQueue(),"commandBuffer");
        if(auto st=encode(command);!st)return std::move(st).error();
        if(auto st=metal::commitAndWait(ctx.runtime(),command,consume?"compensation prepare + statistics":"compensation prepare");!st)return std::move(st).error();
    }
    if (views) {
        struct Owner {
            std::shared_ptr<MetalCompensation> compensation;
            ~Owner() { compensation->state_->viewsLive.store(false, std::memory_order_release); }
        };
        auto owner = std::make_shared<Owner>();
        owner->compensation = shared_from_this();
        for (unsigned eye = 0; eye < 2; ++eye) {
            state_->statisticsBuffers[eye] = blurred[eye];
            views->statistics[eye] = {static_cast<const uint8_t *>(blurred[eye].contents),
                                      size_t(width) * 4, descriptor};
        }
        state_->statisticsWidth = width;
        state_->statisticsHeight = height;
        state_->viewsLive.store(true, std::memory_order_release);
        views->owner = std::move(owner);
        return out;
    }
    for (unsigned eye = 0; eye < 2; eye++) {
        auto crop = host::ImageBuffer::allocate(descriptor),
             blur = host::ImageBuffer::allocate(descriptor);
        if (!crop)
            return std::move(crop).error();
        if (!blur)
            return std::move(blur).error();
        out.cropped[eye] = std::move(crop).value();
        out.statistics[eye] = std::move(blur).value();
        std::memcpy(out.cropped[eye].pixels.data(), cropped[eye].contents,
                    out.cropped[eye].pixels.size());
        std::memcpy(out.statistics[eye].pixels.data(), blurred[eye].contents,
                    out.statistics[eye].pixels.size());
    }
    return out;
}
Status MetalCompensation::correctImpl(host::ImageSpan first, host::ImageSpan second,
                           const host::AiCompensation &gains,
                           const std::array<std::span<std::uint8_t>, 2>& destinations,
                           const std::array<std::size_t, 2>& rowStrides,
                           const CorrectedConsumer& consume) {
    if (auto s = validate(first, second); !s)
        return std::move(s).error();
    const auto width = first.descriptor.width, height = first.descriptor.height;
    for (unsigned eye = 0; eye < 2; eye++) {
        if (gains.verticalAlpha[eye].size() != height ||
            gains.horizontalFactors[eye].size() != std::size_t(width) * 4 ||
            gains.edgeGains[eye].size() != std::size_t(width) * 3)
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "Invalid compensation gains shape");
        for (float a : gains.verticalAlpha[eye])
            if (!std::isfinite(a) || a < 0 || a > 1)
                return makeError(domain::platform, ErrorCode::invalidArgument,
                                 "Invalid compensation alpha");
        for (const auto *values : {&gains.horizontalFactors[eye], &gains.edgeGains[eye]})
            for (float a : *values)
                if (!std::isfinite(a))
                    return makeError(domain::platform, ErrorCode::invalidArgument,
                                     "Non-finite compensation gain");
    }
    std::lock_guard lock(state_->mutex);
    auto &ctx = state_->context;
    metal::AutoreleasePool pool(ctx.runtime());
    Params p;
    p.w = width;
    p.h = height;
    p.red = first.descriptor.channels == ChannelOrder::bgra ? 2 : 0;
    p.roi = float(width) * 0.038F < float(height)
                ? unsigned(float(height) * 0.5F + float(unsigned(float(width) * 0.019F)))
                : height;
    if (!p.roi)
        return makeError(domain::platform, ErrorCode::invalidArgument, "Empty compensation extent");
    p.ie = host::metalFastReciprocal(float(p.roi));
    float normalized[256];
    for (unsigned i = 0; i < 256; i++)
        normalized[i] = float(i) / 255.0F;
    auto norm = state_->cache->buffer("normalized", sizeof(normalized));
    if (!norm)
        return std::move(norm).error();
    std::memcpy(norm.value().contents, normalized, sizeof(normalized));
    void *command = ctx.runtime().send<void *>(ctx.commandQueue(), "commandBuffer");
    State::Buffer results[2];
    bool copied[2]{};
    host::ImageSpan inputs[] = {first, second};
    for (unsigned eye = 0; eye < 2; eye++) {
        p.eye = eye;
        auto prefix = std::to_string(eye);
        auto input = state_->upload(prefix + ".input", inputs[eye]);
        if (!input) return std::move(input).error();
        if (!consume && (rowStrides[eye] < std::size_t(width) * 4 ||
            destinations[eye].size() / rowStrides[eye] < height))
            return makeError(domain::platform, ErrorCode::invalidArgument, "Invalid correction destination");
        auto borrowed = !consume && rowStrides[eye] == std::size_t(width) * 4
            ? metal::borrowSharedBuffer(ctx.runtime(), ctx.device(), destinations[eye].data(),
                                        std::size_t(width) * height * 4) : nullptr;
        State::Buffer output{borrowed, destinations[eye].data()};
        if (!borrowed) {
            auto made = state_->cache->buffer(prefix + ".output", std::size_t(width) * height * 4);
            if (!made) return std::move(made).error();
            output = made.value(); copied[eye] = true;
        }
        void *buffers[6] = {input.value().buffer, output.buffer, nullptr, nullptr, nullptr,
                            norm.value().buffer};
        const std::vector<float> *arrays[] = {&gains.verticalAlpha[eye],
                                              &gains.horizontalFactors[eye], &gains.edgeGains[eye]};
        for (unsigned k = 0; k < 3; k++) {
            auto buffer = state_->cache->buffer(prefix + ".gain" + std::to_string(k),
                                                arrays[k]->size() * sizeof(float));
            if (!buffer)
                return std::move(buffer).error();
            std::memcpy(buffer.value().contents, arrays[k]->data(),
                        arrays[k]->size() * sizeof(float));
            buffers[k + 2] = buffer.value().buffer;
        }
        results[eye] = output;
        if (auto s = state_->dispatch(command, "correct", p, buffers, height); !s)
            return std::move(s).error();
    }
    if (consume) {
        if (auto status = consume(ctx, command, {results[0].buffer, results[1].buffer}); !status)
            return status;
    }
    if (auto s = metal::commitAndWait(ctx.runtime(), command,
             consume ? "compensation correct + consumer" : "compensation correct"); !s)
        return std::move(s).error();
    for (unsigned eye = 0; eye < 2; ++eye)
        if (!consume && copied[eye])
            for (std::size_t y = 0; y < height; ++y)
                std::memcpy(destinations[eye].data() + y * rowStrides[eye],
                            static_cast<char*>(results[eye].contents) + y * width * 4, width * 4);
    return success();
}
Status MetalCompensation::correctInto(host::ImageSpan first, host::ImageSpan second,
    const host::AiCompensation& gains,
    const std::array<std::span<std::uint8_t>, 2>& targets,
    const std::array<std::size_t, 2>& strides) {
    return correctImpl(first, second, gains, targets, strides, {});
}
Status MetalCompensation::correctAndConsume(host::ImageSpan first, host::ImageSpan second,
    const host::AiCompensation& gains, const CorrectedConsumer& consume) {
    if (!consume) return makeError(domain::platform, ErrorCode::invalidArgument,
                                   "Missing corrected-image consumer");
    return correctImpl(first, second, gains, {}, {}, consume);
}
Result<std::array<host::ImageBuffer, 2>>
MetalCompensation::correct(host::ImageSpan first, host::ImageSpan second,
                          const host::AiCompensation& gains) {
    if (auto status = validate(first, second); !status) return std::move(status).error();
    std::array<host::ImageBuffer, 2> out;
    for (unsigned i = 0; i < 2; ++i) {
        auto image = host::ImageBuffer::allocate(first.descriptor);
        if (!image) return std::move(image).error();
        out[i] = std::move(image).value();
    }
    if (auto status = correctInto(first, second, gains, {out[0].pixels, out[1].pixels},
                                  {out[0].rowStride, out[1].rowStride}); !status)
        return std::move(status).error();
    return out;
}

Result<host::ImageBuffer> MetalCompensation::blendImpl(host::ImageSpan a, host::ImageSpan b,
    const host::WarpedMaskBoundaries& bounds, const std::vector<std::int32_t>& seam,
    const host::AiCompensation& gains, host::CompensationDevice device, const BlendedConsumer& consume, void* commandBuffer) {
    if(auto status=validate(a,b);!status)return std::move(status).error();
    const auto w=a.descriptor.width,h=a.descriptor.height;
    // Unusual/invalid requests go through the reference validator without submitting GPU work.
    const auto fallback=[&]() -> Result<host::ImageBuffer> {
        if(consume)return makeError(domain::platform,ErrorCode::invalidArgument,"Invalid native compensated blend");
        return host::blendCompensatedSeam(a,b,bounds,seam,gains,device);};
    if(bounds.firstImageLastValidRow.size()!=w||bounds.secondImageFirstValidRow.size()!=w||seam.size()!=w||
       (device!=host::CompensationDevice::keepTranslucent && device!=host::CompensationDevice::suppressTranslucent))return fallback();
    for(std::size_t x=0;x<w;x++)if(bounds.firstImageLastValidRow[x]<0||bounds.firstImageLastValidRow[x]>=int(h)||
        bounds.secondImageFirstValidRow[x]<0||bounds.secondImageFirstValidRow[x]>int(h)||seam[x]<0||seam[x]>=int(h))return fallback();
    for(unsigned eye=0;eye<2;eye++) {
        if(gains.verticalAlpha[eye].size()!=h||gains.horizontalFactors[eye].size()!=w*4||gains.edgeGains[eye].size()!=w*3)return fallback();
        for(float v:gains.verticalAlpha[eye])if(!std::isfinite(v)||v<0||v>1)return fallback();
        for(const auto* values:{&gains.horizontalFactors[eye],&gains.edgeGains[eye]})
            for(float v:*values)if(!std::isfinite(v))return fallback();
    }
    unsigned effective=h;
    if(unsigned(float(h)*0.5f+float(w)*0.019f)==0)return fallback();
    if(float(w)*0.038f<float(h))effective=unsigned(std::fma(float(w),0.019f,float(h)*0.5f));
    std::vector<std::array<float,4>> ramps(w);
    for(std::size_t x=0;x<w;x++) {
        float margin=float(bounds.firstImageLastValidRow[x]-bounds.secondImageFirstValidRow[x])*0.050000011920928955f;
        float low=float(bounds.secondImageFirstValidRow[x])+margin, high=float(bounds.firstImageLastValidRow[x])-margin;
        float start=std::max(std::min(float(seam[x]+55),high)-110.0f,low);
        int top=std::clamp(int(start),0,int(h)-1),bottom=std::clamp(int(std::min(start+110.0f,high)),0,int(h)-1);
        bottom=bottom>top?bottom:top+1;
        ramps[x]={float(top),float(bottom),host::metalFastReciprocal(float(bottom-top)),0};
    }
    std::lock_guard lock(state_->mutex);auto& ctx=state_->context;metal::AutoreleasePool pool(ctx.runtime());
    Params p;p.w=w;p.h=h;p.roi=effective;p.ie=host::metalFastReciprocal(float(effective));
    p.red=a.descriptor.channels==ChannelOrder::bgra?2:0;p.top=device==host::CompensationDevice::suppressTranslucent;
    auto first=state_->upload("blend.first",a), second=state_->upload("blend.second",b);
    auto out=state_->cache->buffer("blend.output",std::size_t(w)*h*4);
    if(!first)return std::move(first).error();if(!second)return std::move(second).error();if(!out)return std::move(out).error();
    std::array<float,256> normalized{};for(unsigned i=0;i<256;i++)normalized[i]=float(i)/255.0f;
    const void* data[]={ramps.data(),gains.verticalAlpha[0].data(),gains.verticalAlpha[1].data(),
        gains.horizontalFactors[0].data(),gains.horizontalFactors[1].data(),gains.edgeGains[0].data(),gains.edgeGains[1].data(),normalized.data()};
    std::size_t sizes[]={w*16UL,h*4UL,h*4UL,w*16UL,w*16UL,w*12UL,w*12UL,1024};
    std::array<void*,11> buffers{first.value().buffer,second.value().buffer,out.value().buffer};
    for(unsigned i=0;i<8;i++) {
        auto value=state_->cache->buffer("blend.params"+std::to_string(i),sizes[i]);if(!value)return std::move(value).error();
        std::memcpy(value.value().contents,data[i],sizes[i]);buffers[i+3]=value.value().buffer;
    }
    void* command=commandBuffer?commandBuffer:ctx.runtime().send<void*>(ctx.commandQueue(),"commandBuffer");
    if(auto s=state_->dispatch(command,"compensatedBlend",p,buffers,h);!s)return std::move(s).error();
    if(consume){if(auto st=consume(ctx,command,out.value().buffer);!st)return std::move(st).error();}
    if(!commandBuffer)if(auto s=metal::commitAndWait(ctx.runtime(),command,"ordinary Metal compensated blend");!s)return std::move(s).error();
    if(consume)return host::ImageBuffer{};
    auto result=host::ImageBuffer::allocate(a.descriptor);if(!result)return std::move(result).error();
    std::memcpy(result.value().pixels.data(),out.value().contents,std::size_t(w)*h*4);return result;
}
Result<host::ImageBuffer> MetalCompensation::blend(host::ImageSpan a,host::ImageSpan b,
    const host::WarpedMaskBoundaries& bounds,const std::vector<int32_t>& seam,
    const host::AiCompensation& gains,host::CompensationDevice device) {
    return blendImpl(a,b,bounds,seam,gains,device,{});
}
Status MetalCompensation::blendAndConsume(host::ImageSpan a,host::ImageSpan b,
    const host::WarpedMaskBoundaries& bounds,const std::vector<int32_t>& seam,
    const host::AiCompensation& gains,host::CompensationDevice device,const BlendedConsumer& consume, void* commandBuffer) {
    if(!consume)return makeError(domain::platform,ErrorCode::invalidArgument,"Missing native blend consumer");
    auto result=blendImpl(a,b,bounds,seam,gains,device,consume,commandBuffer);
    if(!result)return std::move(result).error();return success();
}
Result<host::HistogramStatistics> MetalCompensation::histogram(host::ImageSpan a, host::ImageSpan b,
                                                               float masked, float valid) {
    if (!state_->gpuStatistics)
        return CompensationPixelStatistics::histogram(a, b, masked, valid);
    if (auto status = validate(a, b); !status)
        return std::move(status).error();
    if (!std::isfinite(masked) || !std::isfinite(valid) || masked < 0 || masked > 1 || valid < 0 ||
        valid > 1)
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Invalid histogram thresholds");
    std::lock_guard lock(state_->mutex);
    auto &ctx = state_->context;
    metal::AutoreleasePool pool(ctx.runtime());
    const auto w = a.descriptor.width, h = a.descriptor.height;
    Params p;
    p.w = w;
    p.h = h;
    p.red = a.descriptor.channels == ChannelOrder::bgra ? 2 : 0;
    auto first = state_->upload("stats.first", a, true),
         second = state_->upload("stats.second", b, true);
    if (!first)
        return std::move(first).error();
    if (!second)
        return std::move(second).error();
    void* command=ctx.runtime().send<void*>(ctx.commandQueue(),"commandBuffer");
    auto work=state_->encodeHistogram(command,first.value(),second.value(),p,masked,valid,"stats.");
    if(!work)return std::move(work).error();
    if(auto status=metal::commitAndWait(ctx.runtime(),command,"compensation histogram");!status)return std::move(status).error();
    return state_->readHistogram(work.value(),a.descriptor,true);
}
Result<host::ColorStatistics> MetalCompensation::color(host::ImageSpan a, host::ImageSpan b,
                                                       host::ImageSpan maskImage,
                                                       const host::ColorColumnGeometry &geometry) {
    if (!state_->gpuStatistics)
        return CompensationPixelStatistics::color(a, b, maskImage, geometry);
    if (auto status = validate(a, b); !status)
        return std::move(status).error();
    if (auto status = validate(a, maskImage); !status)
        return std::move(status).error();
    const auto width = a.descriptor.width;
    if (geometry.validLeft.size() != width || geometry.validRight.size() != width ||
        geometry.columnBlocks.size() != width)
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Invalid color geometry length");
    for (size_t x = 0; x < width; ++x)
        if (geometry.validLeft[x] < 0 || geometry.validLeft[x] > int(a.descriptor.height) ||
            geometry.validRight[x] < 0 || geometry.validRight[x] > int(a.descriptor.height) ||
            geometry.columnBlocks[x] < 0 || geometry.columnBlocks[x] >= 64)
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "Invalid color geometry values");
    std::lock_guard lock(state_->mutex);
    auto &ctx = state_->context;
    metal::AutoreleasePool pool(ctx.runtime());
    const auto w = a.descriptor.width, h = a.descriptor.height;
    Params p;
    p.w = w;
    p.h = h;
    p.red = a.descriptor.channels == ChannelOrder::bgra ? 2 : 0;
    auto first = state_->upload("stats.first", a, true),
         second = state_->upload("stats.second", b, true);
    if (!first)
        return std::move(first).error();
    if (!second)
        return std::move(second).error();
    auto norm = state_->normalized(false),
         mask = state_->upload("stats.color.mask", maskImage, true);
    auto geom = state_->cache->buffer("stats.geometry", (3 * w + 64) * sizeof(int));
    auto counts = state_->cache->buffer("stats.color.counts", w * 4 * sizeof(int));
    auto sums = state_->cache->buffer("stats.color.sums", w * 12 * sizeof(float));
    if (!norm)
        return std::move(norm).error();
    if (!mask)
        return std::move(mask).error();
    if (!geom)
        return std::move(geom).error();
    if (!counts)
        return std::move(counts).error();
    if (!sums)
        return std::move(sums).error();
    auto *g = static_cast<int *>(geom.value().contents);
    std::copy(geometry.validLeft.begin(), geometry.validLeft.end(), g);
    std::copy(geometry.validRight.begin(), geometry.validRight.end(), g + w);
    std::copy(geometry.columnBlocks.begin(), geometry.columnBlocks.end(), g + 2 * w);
    for (unsigned i = 0; i < 64; ++i)
        g[3 * w + i] = geometry.blockTrusted[i];
    void *buffers[] = {first.value().buffer, second.value().buffer, norm.value().buffer,
                       mask.value().buffer,  geom.value().buffer,   counts.value().buffer,
                       sums.value().buffer};
    void *command = ctx.runtime().send<void *>(ctx.commandQueue(), "commandBuffer");
    if (auto status = state_->dispatch(command, "statColor", p, buffers, 1); !status)
        return std::move(status).error();
    if (auto status = metal::commitAndWait(ctx.runtime(), command, "compensation color statistics");
        !status)
        return std::move(status).error();
    host::ColorStatistics out;
    auto *c = static_cast<int *>(counts.value().contents);
    out.counts.assign(c, c + 4 * w);
    auto *v = static_cast<float *>(sums.value().contents);
    out.y.assign(v, v + 4 * w);
    out.cr.assign(v + 4 * w, v + 8 * w);
    out.cb.assign(v + 8 * w, v + 12 * w);
    return out;
}
Result<host::EdgeFrameInput> MetalCompensation::edge(host::ImageSpan a, host::ImageSpan b,
                                                     float threshold) {
    if (!state_->gpuStatistics)
        return CompensationPixelStatistics::edge(a, b, threshold);
    if (auto status = validate(a, b); !status)
        return std::move(status).error();
    if (a.descriptor.width < 32 || a.descriptor.width > 1920 || !std::isfinite(threshold) ||
        threshold < 0 || threshold > 1)
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Invalid edge statistics request");
    std::lock_guard lock(state_->mutex);
    auto &ctx = state_->context;
    metal::AutoreleasePool pool(ctx.runtime());
    const auto w = a.descriptor.width, h = a.descriptor.height;
    Params p;
    p.w = w;
    p.h = h;
    p.red = a.descriptor.channels == ChannelOrder::bgra ? 2 : 0;
    auto first = state_->upload("stats.first", a, true),
         second = state_->upload("stats.second", b, true);
    if (!first)
        return std::move(first).error();
    if (!second)
        return std::move(second).error();
    void* command=ctx.runtime().send<void*>(ctx.commandQueue(),"commandBuffer");
    auto work=state_->encodeEdge(command,first.value(),second.value(),p,threshold,"stats.");
    if(!work)return std::move(work).error();
    if(auto status=metal::commitAndWait(ctx.runtime(),command,"compensation edge statistics");!status)return std::move(status).error();
    return state_->readEdge(work.value(),w);
}
Result<AiCompensationAnalysisInputs> MetalCompensation::prepareAnalysis(
    host::ImageSpan a,host::ImageSpan b,uint32_t top,uint32_t roi,uint32_t w,uint32_t h,
    float masked,float valid,float threshold) {
    return prepareAnalysisInBatch(a,b,top,roi,w,h,masked,valid,threshold,{},{});
}
bool MetalCompensation::canBatchAnalysis() const noexcept {
    return state_->requireSharedInputs && state_->gpuStatistics;
}
Result<AiCompensationAnalysisInputs> MetalCompensation::prepareAnalysisInBatch(
    host::ImageSpan a,host::ImageSpan b,uint32_t top,uint32_t roi,uint32_t w,uint32_t h,
    float masked,float valid,float threshold,const std::shared_ptr<metal::MetalCommandBatch>& batch,
    const std::array<void*,2>& buffers) {
    if(batch && (!canBatchAnalysis() || !buffers[0] || !buffers[1] ||
        a.rowStride!=size_t(a.descriptor.width)*4 || b.rowStride!=size_t(b.descriptor.width)*4))
        return makeError(domain::platform,ErrorCode::invalidArgument,"Invalid upstream compensation batch");
    if(!state_->requireSharedInputs || !state_->gpuStatistics)
        return AiCompensationStatistics::prepareAnalysis(a,b,top,roi,w,h,masked,valid,threshold);
    if(w<32||w>1920||!std::isfinite(masked)||masked<0||masked>1||
       !std::isfinite(valid)||valid<0||valid>1||!std::isfinite(threshold)||threshold<0||threshold>1)
        return makeError(domain::platform,ErrorCode::invalidArgument,"Invalid batched compensation statistics");
    State::HistogramWork hist;State::EdgeWork edge;
    AiCompensationAnalysisInputs out;
    auto prepared=prepareImpl(a,b,top,roi,w,h,&out.prepared,
        [&](metal::MetalContext&,void* command,const std::array<void*,2>& images)->Status {
            Params p;p.w=w;p.h=h;p.red=a.descriptor.channels==ChannelOrder::bgra?2:0;
            auto first=State::Buffer{images[0],nullptr},second=State::Buffer{images[1],nullptr};
            auto hw=state_->encodeHistogram(command,first,second,p,masked,valid,"frame.");
            if(!hw)return std::move(hw).error();hist=hw.value();
            auto ew=state_->encodeEdge(command,first,second,p,threshold,"frame.");
            if(!ew)return std::move(ew).error();edge=ew.value();
            state_->comparisonBuffer=hist.mask;return success();
        },batch,batch?&buffers:nullptr);
    if(!prepared)return std::move(prepared).error();
    auto descriptor=out.prepared.statistics[0].descriptor;
    auto histogram=state_->readHistogram(hist,descriptor,false);if(!histogram)return std::move(histogram).error();
    out.collected.histogram=std::move(histogram).value();out.collected.edge=state_->readEdge(edge,w);
    out.collected.comparisonView={static_cast<const uint8_t*>(hist.mask.contents),size_t(w)*4,descriptor};
    out.collected.owner=out.prepared.owner;
    return out;
}
} // namespace pano::recipes::studio1211
