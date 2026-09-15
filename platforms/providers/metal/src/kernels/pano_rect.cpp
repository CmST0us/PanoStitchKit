#include "pano/platforms/metal/kernels/pano_rect.hpp"

#include <limits>
#include <utility>
#include <vector>

#include "pano/platforms/metal/render_pass.hpp"

namespace pano::platforms::metal::kernels {
namespace {

constexpr const char* kPipelineName = "pano_rect";

// 源码逐字取自 src/metal_gpu.cpp 的 kPanostitchKitMetalSource 前 63 行，
// 不重打：这段代码的正确性是逐 ulp 的，手抄一遍就是引入转录错误。
constexpr const char* kPanoRectShader = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct PanoRectRasterData {
    float4 position [[position]];
    float2 master_uv;
    float2 slave_uv;
};

vertex PanoRectRasterData panostitchkit_pano_rect_vertex(
    device const float4* positions [[buffer(0)]],
    device const float2* master_uv [[buffer(1)]],
    device const float2* slave_uv [[buffer(2)]],
    uint vertex_id [[vertex_id]]) {
    PanoRectRasterData output;
    output.position = positions[vertex_id];
    output.master_uv = master_uv[vertex_id];
    output.slave_uv = slave_uv[vertex_id];
    return output;
}

struct PanoRectMrtOutput {
    float4 upper [[color(0)]];
    float4 lower [[color(1)]];
};

#ifndef PANOSTITCHKIT_VALID_UV
#define PANOSTITCHKIT_VALID_UV
inline bool panostitchkit_valid_uv(float2 uv) {
    return all(isfinite(uv)) &&
           all(uv >= float2(0.0f)) && all(uv <= float2(1.0f));
}
#endif

fragment PanoRectMrtOutput panostitchkit_pano_rect_fragment(
    PanoRectRasterData input [[stage_in]],
    texture2d<half, access::sample> master [[texture(0)]],
    texture2d<half, access::sample> slave [[texture(1)]],
    texture2d<half, access::sample> master_mask [[texture(2)]],
    texture2d<half, access::sample> slave_mask [[texture(3)]],
    constant int2& effect_control [[buffer(0)]]) {
    constexpr sampler linear_clamp_sampler(
        coord::normalized, address::clamp_to_edge, filter::linear);
    // Preserve the native padding-coordinate round trip even for zero padding.
    // (uv - .5) + .5 has observable sampling rounding on real P010 frames.
    const float scale = 1.0f - float(effect_control.y) * 2.0f / float(effect_control.x);
    const float2 master_uv = (input.master_uv - .5f) / scale + .5f;
    const float2 slave_uv = (input.slave_uv - .5f) / scale + .5f;
    PanoRectMrtOutput output;
    output.upper = float4(0.0f);
    output.lower = float4(0.0f);
    if (panostitchkit_valid_uv(slave_uv)) {
        const half4 raw = slave.sample(linear_clamp_sampler, slave_uv);
        const half alpha =
            slave_mask.sample(linear_clamp_sampler, slave_uv).r;
        output.upper = float4(float3(raw.rgb), float(alpha));
    }
    if (panostitchkit_valid_uv(master_uv)) {
        const half4 raw = master.sample(linear_clamp_sampler, master_uv);
        const half alpha =
            master_mask.sample(linear_clamp_sampler, master_uv).r;
        output.lower = float4(float3(raw.rgb), float(alpha));
    }
    return output;
}
)METAL";

}  // namespace

const char* panoRectShaderSource() noexcept { return kPanoRectShader; }

Status PanoRectGeometry::validate() const {
    if (outputWidth == 0 || outputHeight == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "PanoRect 的输出尺寸为空");
    }
    if (rowCount == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "PanoRect 的行数为零");
    }
    if (firstRow > outputHeight || rowCount > outputHeight - firstRow) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "PanoRect 的行区间超出输出高度");
    }
    return success();
}

Status preparePanoRect(MetalContext& context) {
    auto pipeline = context.renderPipeline(MetalContext::RenderPipelineRequest{
        kPipelineName, kPanoRectVertex, kPanoRectFragment,
        {kPixelFormatBgra8Unorm, kPixelFormatBgra8Unorm}, {}});
    if (!pipeline) return std::move(pipeline).error();
    return success();
}

#if defined(__APPLE__)

namespace {

// 遮罩展开成 BGRA8：三色通道写同一个码值、alpha 置满。
//
// 与 GLES 侧的区别只在像素格式的选择上——Metal 有 BGRA8Unorm_sRGB，因此这条
// 路径**遵守** `srgbEncoded`。旧的 Metal 后端也遵守（`.srgb` / `.linear` 两个
// 槽），所以这里不需要 GLES 那边的 forceSrgb 兼容。
Result<void*> uploadMask(MetalResourceCache& cache, const std::string& slot,
                         const CoverageMaskView& mask) {
    if (Status valid = mask.validate(); !valid) return std::move(valid).error();
    std::vector<std::uint8_t> bgra(mask.width * mask.height * 4U);
    for (std::size_t index = 0; index < mask.samples.size(); ++index) {
        const std::uint8_t value = mask.samples[index];
        bgra[index * 4U + 0U] = value;
        bgra[index * 4U + 1U] = value;
        bgra[index * 4U + 2U] = value;
        bgra[index * 4U + 3U] = 255U;
    }
    // 槽名带上采样方式：同一份遮罩用两种格式时不能共用一张纹理。
    const std::string qualified = slot + (mask.srgbEncoded ? ".srgb" : ".linear");
    return cache.uploadTexture(
        qualified, mask.width, mask.height,
        mask.srgbEncoded ? kPixelFormatBgra8UnormSrgb : kPixelFormatBgra8Unorm,
        bgra.data(), mask.width * 4U);
}

}  // namespace

Result<PanoRectTargets> encodePanoRect(MetalContext& context,
                                       MetalResourceCache& cache,
                                       const WarpMeshView& mesh,
                                       const WarpMaskPair& masks,
                                       const PanoRectGeometry& geometry,
                                       void* masterTexture, void* slaveTexture,
                                       const std::string& slotPrefix) {
    if (masterTexture == nullptr || slaveTexture == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "PanoRect 缺少两眼输入纹理");
    }
    if (Status ok = geometry.validate(); !ok) return std::move(ok).error();
    if (Status ok = mesh.validate(); !ok) return std::move(ok).error();
    if (Status ok = masks.validate(); !ok) return std::move(ok).error();

    auto pipeline = context.renderPipeline(MetalContext::RenderPipelineRequest{
        kPipelineName, kPanoRectVertex, kPanoRectFragment,
        {kPixelFormatBgra8Unorm, kPixelFormatBgra8Unorm}, {}});
    if (!pipeline) return std::move(pipeline).error();

    const ObjcRuntime& runtime = context.runtime();
    AutoreleasePool pool(runtime);

    auto masterMask = uploadMask(cache, slotPrefix + ".master_mask", masks.master);
    if (!masterMask) return std::move(masterMask).error();
    auto slaveMask = uploadMask(cache, slotPrefix + ".slave_mask", masks.slave);
    if (!slaveMask) return std::move(slaveMask).error();

    if (Status ok = cache.uploadBuffer(slotPrefix + ".positions",
                                      mesh.positions.data(),
                                      mesh.positions.size_bytes());
        !ok) {
        return std::move(ok).error();
    }
    if (Status ok = cache.uploadBuffer(slotPrefix + ".master_uv",
                                      mesh.masterUv.data(),
                                      mesh.masterUv.size_bytes());
        !ok) {
        return std::move(ok).error();
    }
    if (Status ok = cache.uploadBuffer(slotPrefix + ".slave_uv",
                                      mesh.slaveUv.data(),
                                      mesh.slaveUv.size_bytes());
        !ok) {
        return std::move(ok).error();
    }
    if (Status ok = cache.uploadBuffer(slotPrefix + ".indices",
                                      mesh.indices.data(),
                                      mesh.indices.size_bytes());
        !ok) {
        return std::move(ok).error();
    }
    auto positions = cache.buffer(slotPrefix + ".positions",
                                  mesh.positions.size_bytes());
    if (!positions) return std::move(positions).error();
    auto masterUv = cache.buffer(slotPrefix + ".master_uv",
                                 mesh.masterUv.size_bytes());
    if (!masterUv) return std::move(masterUv).error();
    auto slaveUv = cache.buffer(slotPrefix + ".slave_uv",
                                mesh.slaveUv.size_bytes());
    if (!slaveUv) return std::move(slaveUv).error();
    auto indices = cache.buffer(slotPrefix + ".indices", mesh.indices.size_bytes());
    if (!indices) return std::move(indices).error();

    const TextureDescriptor targetDescriptor{
        geometry.outputWidth, geometry.rowCount, kPixelFormatBgra8Unorm,
        kTextureUsageRenderTarget | kTextureUsageShaderRead, kStorageModeShared};
    auto upper = cache.texture(slotPrefix + ".upper_rows", targetDescriptor);
    if (!upper) return std::move(upper).error();
    auto lower = cache.texture(slotPrefix + ".lower_rows", targetDescriptor);
    if (!lower) return std::move(lower).error();

    PanoRectResources resources;
    resources.positions = positions.value().buffer;
    resources.masterUv = masterUv.value().buffer;
    resources.slaveUv = slaveUv.value().buffer;
    resources.indices = indices.value().buffer;
    resources.indexCount = mesh.indices.size();
    resources.masterTexture = masterTexture;
    resources.slaveTexture = slaveTexture;
    resources.masterMask = masterMask.value();
    resources.slaveMask = slaveMask.value();
    resources.upper = upper.value();
    resources.lower = lower.value();
    if (Status ok = encodePanoRectInto(context, resources, geometry); !ok) {
        return std::move(ok).error();
    }
    return PanoRectTargets{upper.value(), lower.value()};
}

Status PanoRectResources::validate() const {
    // 逐个列出来，不写成一个"有没有空指针"的循环：漏了哪一样，诊断要说得出
    // 是哪一样。一句"有资源为空"会让人把十一个绑定点挨个试过去。
    const std::pair<void*, const char*> slots[] = {
        {positions, "顶点位置缓冲"}, {masterUv, "master UV 缓冲"},
        {slaveUv, "slave UV 缓冲"},  {indices, "索引缓冲"},
        {masterTexture, "master 原图"}, {slaveTexture, "slave 原图"},
        {masterMask, "master 遮罩"}, {slaveMask, "slave 遮罩"},
        {upper, "upper 渲染目标"},   {lower, "lower 渲染目标"},
    };
    for (const auto& slot : slots) {
        if (slot.first == nullptr) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             std::string{"PanoRect 缺少"} + slot.second);
        }
    }
    if (indexCount == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "PanoRect 的索引数量为零");
    }
    return success();
}

Status encodePanoRectInto(MetalContext& context,
                          const PanoRectResources& resources,
                          const PanoRectGeometry& geometry, void* commandBuffer) {
    if (Status ok = resources.validate(); !ok) return ok;
    if (Status ok = geometry.validate(); !ok) return ok;

    auto pipeline = context.renderPipeline(MetalContext::RenderPipelineRequest{
        kPipelineName, kPanoRectVertex, kPanoRectFragment,
        {kPixelFormatBgra8Unorm, kPixelFormatBgra8Unorm}, {}});
    if (!pipeline) return std::move(pipeline).error();

    const ObjcRuntime& runtime = context.runtime();
    AutoreleasePool pool(runtime);

    void* attachments[] = {resources.upper, resources.lower};
    auto pass = makeColorRenderPass(runtime, attachments);
    if (!pass) return std::move(pass).error();

    void* command = commandBuffer ? commandBuffer : runtime.send<void*>(context.commandQueue(), "commandBuffer");
    if (command == nullptr) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "无法创建 command buffer");
    }
    void* encoder = runtime.send<void*>(
        command, "renderCommandEncoderWithDescriptor:", pass.value());
    if (encoder == nullptr) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "无法创建 PanoRect render encoder");
    }
    runtime.send<void>(encoder, "setRenderPipelineState:", pipeline.value());
    // 原点 y = -firstRow 把全幅第 firstRow 行落到 attachment 的第 0 行；
    // 高度仍是完整的 outputHeight，否则网格会被压缩到请求的行数里。
    const MtlViewport viewport{0.0, -static_cast<double>(geometry.firstRow),
                               static_cast<double>(geometry.outputWidth),
                               static_cast<double>(geometry.outputHeight), 0.0, 1.0};
    runtime.send<void>(encoder, "setViewport:", viewport);
    const auto setVertexBuffer = [&](void* buffer, std::size_t index) {
        runtime.send<void>(encoder, "setVertexBuffer:offset:atIndex:", buffer,
                           std::size_t(0), index);
    };
    setVertexBuffer(resources.positions, 0U);
    setVertexBuffer(resources.masterUv, 1U);
    setVertexBuffer(resources.slaveUv, 2U);
    const auto setFragmentTexture = [&](void* texture, std::size_t index) {
        runtime.send<void>(encoder, "setFragmentTexture:atIndex:", texture, index);
    };
    setFragmentTexture(resources.masterTexture, 0U);
    setFragmentTexture(resources.slaveTexture, 1U);
    setFragmentTexture(resources.masterMask, 2U);
    setFragmentTexture(resources.slaveMask, 3U);
    // effect_control = {1, 0}：padding 坐标的往返即使在零 padding 下也要保留，
    // (uv - .5) + .5 在真实 P010 帧上有可观测的采样舍入。
    const std::array<std::int32_t, 2> effectControl{1, 0};
    runtime.send<void>(encoder, "setFragmentBytes:length:atIndex:",
                       static_cast<const void*>(effectControl.data()),
                       sizeof(effectControl), std::size_t(0));
    runtime.send<void>(
        encoder,
        "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:",
        kPrimitiveTypeTriangleStrip, resources.indexCount, kIndexTypeUInt32,
        resources.indices, std::size_t(0));
    runtime.send<void>(encoder, "endEncoding");

    return commandBuffer ? success() : commitAndWait(runtime, command, "Metal PanoRect");
}

Status panoRect(MetalContext& context, MetalResourceCache& cache,
                const WarpMeshView& mesh, const WarpMaskPair& masks,
                const PanoRectGeometry& geometry, const Rgba16FloatSpan& master,
                const Rgba16FloatSpan& slave, std::span<std::uint8_t> upper,
                std::span<std::uint8_t> lower, std::size_t rowStride) {
    if (Status ok = master.validate(); !ok) return ok;
    if (Status ok = slave.validate(); !ok) return ok;
    if (Status ok = geometry.validate(); !ok) return ok;
    const std::size_t tightRow = geometry.outputWidth * 4U;
    if (rowStride < tightRow) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "PanoRect 读回的目标行跨度小于一行字节数");
    }
    const std::size_t required = rowStride * (geometry.rowCount - 1U) + tightRow;
    if (upper.size() < required || lower.size() < required) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "PanoRect 读回的目标缓冲不足以容纳全部行");
    }

    const ObjcRuntime& runtime = context.runtime();
    AutoreleasePool pool(runtime);
    auto masterTexture = cache.uploadTexture("pano_rect.master", master.width,
                                             master.height,
                                             kPixelFormatRgba16Float, master.data,
                                             master.rowStride);
    if (!masterTexture) return std::move(masterTexture).error();
    auto slaveTexture = cache.uploadTexture("pano_rect.slave", slave.width,
                                            slave.height, kPixelFormatRgba16Float,
                                            slave.data, slave.rowStride);
    if (!slaveTexture) return std::move(slaveTexture).error();

    auto targets = encodePanoRect(context, cache, mesh, masks, geometry,
                                  masterTexture.value(), slaveTexture.value());
    if (!targets) return std::move(targets).error();

    const MtlRegion region = region2d(geometry.outputWidth, geometry.rowCount);
    runtime.send<void>(targets.value().upper,
                       "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                       static_cast<void*>(upper.data()), rowStride, region,
                       std::size_t(0));
    runtime.send<void>(targets.value().lower,
                       "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                       static_cast<void*>(lower.data()), rowStride, region,
                       std::size_t(0));
    return success();
}

#else

Status PanoRectResources::validate() const {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

Status encodePanoRectInto(MetalContext&, const PanoRectResources&,
                          const PanoRectGeometry&, void*) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

Result<PanoRectTargets> encodePanoRect(MetalContext&, MetalResourceCache&,
                                       const WarpMeshView&, const WarpMaskPair&,
                                       const PanoRectGeometry&, void*, void*,
                                       const std::string&) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

Status panoRect(MetalContext&, MetalResourceCache&, const WarpMeshView&,
                const WarpMaskPair&, const PanoRectGeometry&,
                const Rgba16FloatSpan&, const Rgba16FloatSpan&,
                std::span<std::uint8_t>, std::span<std::uint8_t>, std::size_t) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

#endif

}  // namespace pano::platforms::metal::kernels
