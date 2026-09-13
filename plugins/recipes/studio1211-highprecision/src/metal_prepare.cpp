#include "pano/recipes/highprecision/metal_prepare.hpp"
#include "pano/core/profile.hpp"
#include "pano/platforms/metal/compute_pass.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/render_pass.hpp"
#include "pano/platforms/metal/resource_cache.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>

namespace pano::recipes::highprecision {
namespace {
namespace metal = platforms::metal;
namespace host = platforms::host;
struct AreaTerm {
    std::uint32_t source = 0;
    float weight = 0.0F;
};
using AreaTable = std::vector<std::vector<AreaTerm>>;

// INTER_AREA 的权重表。逐字复刻 OpenCV 的构造顺序——1e-3 这个阈值、
// `cell` 取 min(scale, source-begin) 这一步都会改变边缘那一列的权重。
AreaTable areaTable(std::size_t source, std::size_t target) {
    const double scale = 1.0 / (static_cast<double>(target) / static_cast<double>(source));
    AreaTable table(target);
    for (std::size_t d = 0; d < target; ++d) {
        // `volatile` 挡住编译器把乘法折进后面的加法——原生这一步是独立的。
        volatile double beginProduct = static_cast<double>(d) * scale;
        const double begin = beginProduct;
        const double end = begin + scale;
        // **这个 min 在本文件的输入域里恒等于 scale。**
        //
        // `resizeArea` 强制 target ≤ source，于是 begin 最大是
        // (T-1)·S/T = S − scale，`source − begin` 恒等于 scale。扫遍
        // 2 ≤ S < 400 的所有非整数比，零处有别。把它换成 `scale` 是一个
        // **等价变异**，没有输入能区分——不是测试漏了。
        //
        // 仍然保留，是因为它是 OpenCV 那份表的构造条件之一：哪天 target ≤
        // source 这条前提放松了（比如给放大也建表），它就开始承重。
        const double cell = std::min(scale, static_cast<double>(source) - begin);
        const auto last = std::min(static_cast<std::size_t>(std::floor(end)), source - 1U);
        const auto first = std::min(static_cast<std::size_t>(std::ceil(begin)), last);
        // **这条阈值同样区分不出来。**
        //
        // 它只在 `first − begin` 落在 (0, 1e-3] 时与 `> 0` 有别，而那种情形下
        // 差值是 ~1.8e-15（浮点乘法的末位），补出来的那一项权重约 1e-15/cell，
        // 加进去改变不了任何一个字节。扫到的边界尺寸（26→10、33→27 等）已经
        // 进了逐位对照，实测确认两种写法逐字节相同。
        //
        // 保留是因为它是 OpenCV 的判据：没有它，任何一个由浮点误差造出来的
        // 伪边界都会多出一项权重为 0 的读取。
        if (static_cast<double>(first) - begin > 1e-3) {
            table[d].push_back({static_cast<std::uint32_t>(first - 1U),
                                static_cast<float>((static_cast<double>(first) - begin) / cell)});
        }
        for (std::size_t s = first; s < last; ++s) {
            table[d].push_back({static_cast<std::uint32_t>(s), static_cast<float>(1.0 / cell)});
        }
        if (end - static_cast<double>(last) > 1e-3) {
            table[d].push_back(
                {static_cast<std::uint32_t>(last),
                 static_cast<float>(std::min(std::min(end - static_cast<double>(last), 1.0), cell) /
                                    cell)});
        }
    }
    return table;
}

struct Params {
    std::uint32_t w, h, red, sx, sy;
    float scale;
};
const char *source = R"MSL(
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
struct P { uint w, h, red, sx, sy; float scale; };
struct Term { uint source; float weight; };
uint reflect(int x, uint n) {
    int period = 2 * (int(n) - 1);
    x = (x % period + period) % period;
    return uint(x < int(n) ? x : period - x);
}
kernel void pyramid(constant P& p [[buffer(0)]], device const uchar4* input [[buffer(1)]],
                    device uchar4* output [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.w / 2 || g.y >= p.h / 2) return;
    uint4 total(0); uint taps[5] = {1,4,6,4,1};
    for (int y=-2; y<=2; ++y) {
        uint4 row(0);
        for (int x=-2; x<=2; ++x)
            row += uint4(input[reflect(int(g.y)*2+y,p.h)*p.w + reflect(int(g.x)*2+x,p.w)]) * taps[x+2];
        total += row * taps[y+2];
    }
    output[g.y*(p.w/2)+g.x] = uchar4((total+128)>>8);
}
kernel void areaPack(constant P& p [[buffer(0)]], device const uchar4* input [[buffer(1)]],
                     device uchar4* output [[buffer(2)]], device float* color [[buffer(3)]],
                     device float* mask [[buffer(4)]], device const uint* xi [[buffer(5)]],
                     device const Term* xt [[buffer(6)]], device const uint* yi [[buffer(7)]],
                     device const Term* yt [[buffer(8)]], uint2 g [[thread_position_in_grid]]) {
    if(g.x>=768 || g.y>=96) return;
    uchar4 pixel;
    if (p.sx && p.sy) {
        uint4 sum(0);
        for(uint y=0;y<p.sy;++y) for(uint x=0;x<p.sx;++x)
            sum+=uint4(input[(g.y*p.sy+y)*(p.w/2)+g.x*p.sx+x]);
        pixel = p.sx==2 && p.sy==2 ? uchar4((sum+2)>>2) : uchar4(rint(float4(sum)*p.scale));
    } else {
        float4 sum(0);
        for(uint y=yi[g.y];y<yi[g.y+1];++y) {
            float4 row(0);
            for(uint x=xi[g.x];x<xi[g.x+1];++x) {
                float4 product=float4(input[yt[y].source*(p.w/2)+xt[x].source])*xt[x].weight;
                row=row+product;
            }
            float4 product=row*yt[y].weight;
            sum=sum+product;
        }
        pixel=uchar4(clamp(rint(sum),0.0f,255.0f));
    }
    uint at=g.y*768+g.x;
    output[at]=pixel;
    for(uint c=0;c<3;++c) {
        uint component=c==1 ? 1 : (c==0 ? p.red : 2-p.red);
        color[c*73728+at]=fma(float(pixel[component]),float(2.0f/255.0f),-1.0f);
        mask[c*73728+at]=float(pixel.w)*float(1.0f/255.0f);
    }
}

struct U { uint w,h,sc,sy,sx,halfType; };
kernel void unpack(constant U& p [[buffer(0)]], device const uchar* source [[buffer(1)]],
                   device uchar4* output [[buffer(2)]], device atomic_uint* bad [[buffer(3)]],
                   uint2 g [[thread_position_in_grid]]) {
    if(g.x>=p.w || g.y>=p.h)return;
    uchar4 pixel(0,0,0,255);
    for(uint c=0;c<3;++c) {
        uint at=c*p.sc+g.y*p.sy+g.x*p.sx;
        float v;
        if(p.halfType) {
            ushort bits=((device const ushort*)source)[at];
            if((bits&0x7c00)==0x7c00) atomic_store_explicit(bad,1,memory_order_relaxed);
            v=float(as_type<half>(bits));
        } else {
            uint bits=((device const uint*)source)[at];
            if((bits&0x7f800000)==0x7f800000) atomic_store_explicit(bad,1,memory_order_relaxed);
            v=as_type<float>(bits);
        }
        float product=v*127.5f;
        float value=product+127.5f;
        uint integer=!(value>0.0f) ? 0 : value>=4294967296.0f ? 0xffffffffu : uint(value);
        pixel[2-c]=uchar(integer&255);
    }
    output[g.y*p.w+g.x]=pixel;
}

kernel void packHigh(constant P& p [[buffer(0)]], device const uchar4* input [[buffer(1)]],
                     device float* output [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    if(g.x>=p.w || g.y>=p.h)return;
    uint at=g.y*p.w+g.x;uchar4 pixel=input[at];
    for(uint c=0;c<3;++c) {
        uint component=c==1 ? 1 : c==0 ? p.red : 2-p.red;
        output[c*p.w*p.h+at]=fma(float(pixel[component]),float(2.0f/255.0f),-1.0f);
    }
}
)MSL";
} // namespace
struct MetalPrepare::State {
    metal::MetalContext context;
    std::unique_ptr<metal::MetalResourceCache> cache;
    std::mutex mutex;
    bool packing = false;
    std::uint32_t tableWidth = 0, tableHeight = 0;
    Status table(const char *prefix, std::size_t from, std::size_t to) {
        std::vector<std::uint32_t> indices;
        std::vector<AreaTerm> terms;
        for (const auto &row : areaTable(from, to)) {
            indices.push_back(static_cast<std::uint32_t>(terms.size()));
            terms.insert(terms.end(), row.begin(), row.end());
        }
        indices.push_back(static_cast<std::uint32_t>(terms.size()));
        if (auto s =
                cache->uploadBuffer(std::string(prefix) + "i", indices.data(), indices.size() * 4);
            !s)
            return s;
        return cache->uploadBuffer(std::string(prefix) + "t", terms.data(),
                                   terms.size() * sizeof(AreaTerm));
    }
};
MetalPrepare::MetalPrepare(std::unique_ptr<State> s) : state_(std::move(s)) {}
MetalPrepare::~MetalPrepare() = default;
Result<std::unique_ptr<MetalPrepare>> MetalPrepare::create() {
    auto state = std::make_unique<State>();
    if (auto s = state->context.initialize(source, false); !s)
        return std::move(s).error();
    state->cache = std::make_unique<metal::MetalResourceCache>(state->context.runtime(),
                                                               state->context.device());
    return std::unique_ptr<MetalPrepare>(new MetalPrepare(std::move(state)));
}
Result<PreparedImage> MetalPrepare::prepare(host::ImageSpan image) {
    ProfileScope profile("hp.metalPrepare");
    if (auto s = image.validate(); !s)
        return std::move(s).error();
    const auto &d = image.descriptor;
    if (d.width < 1536 || d.height < 192 || d.width > 16384 || d.height > 16384 ||
        d.sample != SampleType::unorm8 || d.bitsPerSample != 8 ||
        (d.channels != ChannelOrder::rgba && d.channels != ChannelOrder::bgra))
        return makeError(domain::platform, ErrorCode::unsupported,
                         "Invalid Metal preparation image");
    std::lock_guard lock(state_->mutex);
    if (state_->packing)
        return makeError(domain::platform, ErrorCode::notReady, "Pack ticket must finish before reusing scratch");
    auto &ctx = state_->context;
    auto &cache = *state_->cache;
    metal::AutoreleasePool pool(ctx.runtime());
    Params p{d.width, d.height, d.channels == ChannelOrder::bgra ? 2U : 0U, 0, 0, 0};
    if ((d.width / 2) % 768 == 0 && (d.height / 2) % 96 == 0) {
        p.sx = (d.width / 2) / 768;
        p.sy = (d.height / 2) / 96;
        p.scale = 1.0F / float(p.sx * p.sy);
    }
    if (state_->tableWidth != d.width || state_->tableHeight != d.height) {
        if (auto s = state_->table("x", d.width / 2, 768); !s)
            return std::move(s).error();
        if (auto s = state_->table("y", d.height / 2, 96); !s)
            return std::move(s).error();
        state_->tableWidth = d.width;
        state_->tableHeight = d.height;
    }
    using Buffer = metal::MetalResourceCache::MappedBuffer;
    Buffer buffers[9];
    const char *names[] = {"input", "pyramid", "image", "color", "mask", "xi", "xt", "yi", "yt"};
    const std::size_t sizes[] = {std::size_t(d.width) * d.height * 4,
                                 std::size_t(d.width / 2) * (d.height / 2) * 4,
                                 73728 * 4,
                                 73728 * 12,
                                 73728 * 12,
                                 1,
                                 1,
                                 1,
                                 1};
    for (unsigned i = 0; i < 9; ++i) {
        auto b = cache.buffer(names[i], sizes[i]);
        if (!b)
            return std::move(b).error();
        buffers[i] = b.value();
    }
    for (unsigned y = 0; y < d.height; ++y)
        std::memcpy(static_cast<char *>(buffers[0].contents) + std::size_t(y) * d.width * 4,
                    image.row(y), d.width * 4);
    void *command = ctx.runtime().send<void *>(ctx.commandQueue(), "commandBuffer");
    auto pyr = ctx.computePipeline("pyramid"), area = ctx.computePipeline("areaPack");
    if (!pyr)
        return std::move(pyr).error();
    if (!area)
        return std::move(area).error();
    void *first[] = {buffers[0].buffer, buffers[1].buffer};
    metal::ComputeDispatch dispatch;
    dispatch.pipeline = pyr.value();
    dispatch.constants = &p;
    dispatch.constantsSize = sizeof(p);
    dispatch.width = d.width / 2;
    dispatch.height = d.height / 2;
    dispatch.buffers = first;
    if (auto s = metal::encodeCompute(ctx.runtime(), command, dispatch); !s)
        return std::move(s).error();
    void *second[8];
    for (unsigned i = 0; i < 8; ++i)
        second[i] = buffers[i + 1].buffer;
    dispatch.pipeline = area.value();
    dispatch.width = 768;
    dispatch.height = 96;
    dispatch.buffers = second;
    if (auto s = metal::encodeCompute(ctx.runtime(), command, dispatch); !s)
        return std::move(s).error();
    if (auto s = metal::commitAndWait(ctx.runtime(), command, "highprecision prepare"); !s)
        return std::move(s).error();
    auto descriptor = d;
    descriptor.width = 768;
    descriptor.height = 96;
    descriptor.validRegion = {0, 0, 768, 96};
    auto small = host::ImageBuffer::allocate(descriptor);
    if (!small)
        return std::move(small).error();
    std::memcpy(small.value().pixels.data(), buffers[2].contents, 73728 * 4);
    PreparedImage result{std::move(small).value(), std::vector<float>(73728 * 3),
                         std::vector<float>(73728 * 3)};
    std::memcpy(result.color.data(), buffers[3].contents, 73728 * 12);
    std::memcpy(result.mask.data(), buffers[4].contents, 73728 * 12);
    return result;
}

Result<std::span<const float>> MetalPrepare::pack(host::ImageSpan image, unsigned slot) {
    std::lock_guard lock(state_->mutex);
    if (state_->packing)
        return makeError(domain::platform, ErrorCode::notReady, "Pack ticket must finish before reusing scratch");
    auto &ctx = state_->context;
    metal::AutoreleasePool pool(ctx.runtime());
    void *command = ctx.runtime().send<void *>(ctx.commandQueue(), "commandBuffer");
    auto result = packInto(image, slot, command);
    if (!result)
        return std::move(result).error();
    if (auto status = metal::commitAndWait(ctx.runtime(), command, "highprecision pack"); !status)
        return std::move(status).error();
    return result;
}
struct MetalPrepare::PendingPack::State {
    std::shared_ptr<MetalPrepare::State> owner;
    void* command = nullptr;
    std::array<std::span<const float>, 2> tensors;
    Status completion = success();
    bool done = false;
};
MetalPrepare::PendingPack::PendingPack(std::unique_ptr<State> state) : state_(std::move(state)) {}
MetalPrepare::PendingPack::~PendingPack() { (void)wait(); }
Result<std::array<std::span<const float>, 2>> MetalPrepare::PendingPack::wait() {
    if (!state_->done) {
        auto& owner = *state_->owner;
        std::lock_guard lock(owner.mutex);
        const auto& runtime = owner.context.runtime();
        metal::AutoreleasePool pool(runtime);
        ProfileScope profile("highprecision pack wait");
        runtime.send<void>(state_->command, "waitUntilCompleted");
        if (auto error = runtime.send<void*>(state_->command, "error"))
            state_->completion = makeError(domain::platform, ErrorCode::deviceLost,
                                           "Pack failed: " + metal::errorDescription(runtime, error));
        runtime.send<void>(state_->command, "release");
        state_->command = nullptr;
        owner.packing = false;
        state_->done = true;
    }
    if (!state_->completion) return state_->completion.error();
    return state_->tensors;
}
Result<std::unique_ptr<MetalPrepare::PendingPack>>
MetalPrepare::startPackPair(const std::array<host::ImageSpan, 2>& images) {
    std::lock_guard lock(state_->mutex);
    if (state_->packing)
        return makeError(domain::platform, ErrorCode::notReady, "A pack is already in flight");
    auto& ctx = state_->context;
    metal::AutoreleasePool pool(ctx.runtime());
    auto command = ctx.runtime().send<void*>(ctx.commandQueue(), "commandBuffer");
    if (!command) return makeError(domain::platform, ErrorCode::notReady, "No pack command buffer");
    auto pending = std::make_unique<PendingPack::State>();
    pending->owner = state_;
    for (unsigned slot = 0; slot < 2; ++slot) {
        auto packed = packInto(images[slot], slot, command);
        if (!packed) return std::move(packed).error();
        pending->tensors[slot] = packed.value();
    }
    pending->command = ctx.runtime().send<void*>(command, "retain");
    auto result = std::unique_ptr<PendingPack>(new PendingPack(std::move(pending)));
    state_->packing = true;
    ctx.runtime().send<void>(command, "commit");
    return result;
}
Result<std::array<std::span<const float>, 2>>
MetalPrepare::packPair(const std::array<host::ImageSpan, 2>& images) {
    auto pending = startPackPair(images);
    if (!pending) return std::move(pending).error();
    return pending.value()->wait();
}
Result<std::span<const float>> MetalPrepare::packInto(host::ImageSpan image, unsigned slot,
                                                      void *command) {
    ProfileScope profile("hp.metalPack");
    if (auto status = image.validate(); !status)
        return std::move(status).error();
    const auto &d = image.descriptor;
    if (slot > 1 || d.width > 16384 || d.height > 16384 || std::size_t(d.width) * d.height < 8 ||
        d.sample != SampleType::unorm8 || d.bitsPerSample != 8 ||
        (d.channels != ChannelOrder::rgba && d.channels != ChannelOrder::bgra))
        return makeError(domain::platform, ErrorCode::invalidArgument, "Invalid pack image/slot");
    auto &ctx = state_->context;
    auto &cache = *state_->cache;
    const std::size_t plane = std::size_t(d.width) * d.height;
    void* inputBuffer = image.rowStride == d.width * 4U
        ? metal::borrowSharedBuffer(ctx.runtime(), ctx.device(), image.data, plane * 4) : nullptr;
    if (!inputBuffer) {
        auto input = cache.buffer("pack.input." + std::to_string(slot), plane * 4);
        if (!input) return std::move(input).error();
        for (unsigned y = 0; y < d.height; ++y)
            std::memcpy(static_cast<char*>(input.value().contents) + std::size_t(y) * d.width * 4,
                        image.row(y), d.width * 4);
        inputBuffer = input.value().buffer;
    }
    auto output = cache.buffer("pack." + std::to_string(slot), plane * 12);
    if (!output) return std::move(output).error();
    Params p{d.width, d.height, d.channels == ChannelOrder::bgra ? 2U : 0U, 0, 0, 0};
    auto pipeline = ctx.computePipeline("packHigh");
    if (!pipeline)
        return std::move(pipeline).error();
    void *buffers[] = {inputBuffer, output.value().buffer};
    metal::ComputeDispatch dispatch;
    dispatch.pipeline = pipeline.value();
    dispatch.constants = &p;
    dispatch.constantsSize = sizeof(p);
    dispatch.width = p.w;
    dispatch.height = p.h;
    dispatch.buffers = buffers;
    if (auto status = metal::encodeCompute(ctx.runtime(), command, dispatch); !status)
        return std::move(status).error();
    return std::span<const float>(static_cast<const float *>(output.value().contents), plane * 3);
}
Status MetalPrepare::unpackTo(const platforms::apple::CoreMlOutputView &view,
                             std::span<std::uint8_t> destination, std::size_t rowStride) {
    ProfileScope profile("hp.metalUnpack");
    if (!view.data || !view.tensor || view.tensor->shape.size() != 4 || view.strides.size() != 4)
        return makeError(domain::platform, ErrorCode::invalidArgument, "Invalid image tensor view");
    const auto &shape = view.tensor->shape;
    if (shape[0] != 1 || shape[1] != 3 || !shape[2] || !shape[3] || shape[2] > 16384 ||
        shape[3] > 16384 || (shape[2] * shape[3]) % 8)
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Invalid image tensor shape");
    std::size_t extent = 1;
    for (unsigned i = 0; i < 4; ++i) {
        if (!view.strides[i] || view.strides[i] > 0x3fffffffU ||
            (shape[i] - 1) > (0x3fffffffU - extent) / view.strides[i])
            return makeError(domain::platform, ErrorCode::outOfBounds,
                             "Invalid image tensor extent");
        extent += (shape[i] - 1) * view.strides[i];
    }
    struct U {
        std::uint32_t w, h, sc, sy, sx, halfType;
    };
    U p{static_cast<std::uint32_t>(shape[3]),
        static_cast<std::uint32_t>(shape[2]),
        static_cast<std::uint32_t>(view.strides[1]),
        static_cast<std::uint32_t>(view.strides[2]),
        static_cast<std::uint32_t>(view.strides[3]),
        view.tensor->type == platforms::apple::CoreMlDataType::float16};
    std::lock_guard lock(state_->mutex);
    if (state_->packing)
        return makeError(domain::platform, ErrorCode::notReady, "Pack ticket must finish before reusing scratch");
    auto &ctx = state_->context;
    auto &cache = *state_->cache;
    metal::AutoreleasePool pool(ctx.runtime());
    const std::size_t rowBytes = std::size_t(p.w) * 4;
    if (rowStride < rowBytes || destination.size() / rowStride < p.h)
        return makeError(domain::platform, ErrorCode::invalidArgument, "Invalid unpack destination");
    const auto inputBytes = extent * (p.halfType ? 2 : 4);
    auto inputBuffer = metal::borrowSharedBuffer(ctx.runtime(), ctx.device(), view.data, inputBytes);
    if (!inputBuffer) {
        auto input = cache.buffer("unpack.input", inputBytes);
        if (!input) return std::move(input).error();
        std::memcpy(input.value().contents, view.data, inputBytes);
        inputBuffer = input.value().buffer;
    }
    auto outputBuffer = rowStride == rowBytes
        ? metal::borrowSharedBuffer(ctx.runtime(), ctx.device(), destination.data(), rowBytes * p.h)
        : nullptr;
    void* copiedOutput = nullptr;
    if (!outputBuffer) {
        auto output = cache.buffer("unpack.output", rowBytes * p.h);
        if (!output) return std::move(output).error();
        outputBuffer = output.value().buffer;
        copiedOutput = output.value().contents;
    }
    auto bad = cache.buffer("unpack.bad", 4);
    if (!bad) return std::move(bad).error();
    *static_cast<std::uint32_t *>(bad.value().contents) = 0;
    auto pipeline = ctx.computePipeline("unpack");
    if (!pipeline)
        return std::move(pipeline).error();
    void *command = ctx.runtime().send<void *>(ctx.commandQueue(), "commandBuffer");
    void *buffers[] = {inputBuffer, outputBuffer, bad.value().buffer};
    metal::ComputeDispatch dispatch;
    dispatch.pipeline = pipeline.value();
    dispatch.constants = &p;
    dispatch.constantsSize = sizeof(p);
    dispatch.width = p.w;
    dispatch.height = p.h;
    dispatch.buffers = buffers;
    if (auto status = metal::encodeCompute(ctx.runtime(), command, dispatch); !status)
        return std::move(status).error();
    if (auto status = metal::commitAndWait(ctx.runtime(), command, "highprecision unpack"); !status)
        return std::move(status).error();
    if (*static_cast<std::uint32_t *>(bad.value().contents))
        return makeError(domain::platform, ErrorCode::invalidFormat, "Non-finite image tensor");
    if (copiedOutput)
        for (std::size_t y = 0; y < p.h; ++y)
            std::memcpy(destination.data() + y * rowStride,
                        static_cast<const char*>(copiedOutput) + y * rowBytes, rowBytes);
    return success();
}

Result<host::ImageBuffer> MetalPrepare::unpack(const platforms::apple::CoreMlOutputView &view) {
    if (!view.tensor || view.tensor->shape.size() != 4 || !view.tensor->shape[2] ||
        !view.tensor->shape[3] || view.tensor->shape[2] > 16384 || view.tensor->shape[3] > 16384)
        return makeError(domain::platform, ErrorCode::invalidArgument, "Invalid unpack shape");
    ImageDescriptor d;
    d.width = view.tensor->shape[3]; d.height = view.tensor->shape[2];
    d.sample = SampleType::unorm8; d.channels = ChannelOrder::bgra;
    d.bitsPerSample = 8; d.hasAlpha = true; d.validRegion = {0, 0, d.width, d.height};
    auto image = host::ImageBuffer::allocate(d);
    if (!image) return std::move(image).error();
    if (auto status = unpackTo(view, image.value().pixels, image.value().rowStride); !status)
        return std::move(status).error();
    return image;
}
} // namespace pano::recipes::highprecision
