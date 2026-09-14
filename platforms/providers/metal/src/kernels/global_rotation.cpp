#include "pano/platforms/metal/kernels/global_rotation.hpp"

// 内建的那一份 AIR。构建期由 provider 自己的 custom command 生成，见 CMakeLists。
#if defined(PANO_METAL_EMBEDDED_GLOBAL_ROTATION_AIR)
#include "psk_global_rotation_metallib.hpp"
#endif

#include "pano/platforms/metal/compute_pass.hpp"
#include "pano/platforms/metal/kernels/p010_convert.hpp"
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "pano/platforms/metal/render_pass.hpp"

namespace pano::platforms::metal::kernels {
namespace {

constexpr const char* kPipelineName = "global_rotation";

// initCylinderRotate 在 double 里构造再收窄到 float。网格密度固定为
// 240×120，见头文件里对 getInnateMeta(240) 的说明。
constexpr unsigned kGridWidth = 240U;
constexpr unsigned kGridHeight = 120U;

struct MeshVertex {
    float x;
    float y;
    float z;
    float w;
};

struct MeshTexCoord {
    float u;
    float v;
};

// 三张静态表只依赖网格尺寸，与旋转和图像无关，所以只构造一次。
const std::vector<MeshVertex>& gridPositions() {
    static const std::vector<MeshVertex> values = [] {
        std::vector<MeshVertex> out;
        out.reserve(static_cast<std::size_t>(kGridWidth) * kGridHeight);
        for (unsigned y = 0; y < kGridHeight; ++y) {
            for (unsigned x = 0; x < kGridWidth; ++x) {
                out.push_back({
                    float((double(x) / (kGridWidth - 1) - .5) * 2),
                    float((double(y) / (kGridHeight - 1) - .5) * 2),
                    0.0F, 1.0F});
            }
        }
        return out;
    }();
    return values;
}

const std::vector<MeshTexCoord>& gridCoordinates() {
    static const std::vector<MeshTexCoord> values = [] {
        std::vector<MeshTexCoord> out;
        out.reserve(static_cast<std::size_t>(kGridWidth) * kGridHeight);
        for (unsigned y = 0; y < kGridHeight; ++y) {
            for (unsigned x = 0; x < kGridWidth; ++x) {
                out.push_back({float(double(x) / (kGridWidth - 1)),
                               float(double(y) / (kGridHeight - 1))});
            }
        }
        return out;
    }();
    return values;
}

// triangle strip：每两行之间插一对退化索引换行，避免拆成多次 draw。
const std::vector<std::uint32_t>& gridIndices() {
    static const std::vector<std::uint32_t> values = [] {
        std::vector<std::uint32_t> out;
        for (unsigned y = 0; y < kGridHeight - 1; ++y) {
            if (y != 0U) {
                out.push_back((y + 1) * kGridWidth - 1);
                out.push_back(y * kGridWidth);
            }
            for (unsigned x = 0; x < kGridWidth; ++x) {
                out.push_back(y * kGridWidth + x);
                out.push_back((y + 1) * kGridWidth + x);
            }
        }
        return out;
    }();
    return values;
}

}  // namespace

Status prepareGlobalRotation(MetalContext& context,
                             std::span<const std::byte> air) {
    if (Status added = context.addLibraryFromData(kGlobalRotationLibrary, air);
        !added) {
        return added;
    }
    MetalContext::RenderPipelineRequest request;
    request.cacheName = kPipelineName;
    request.vertexFunction = kGlobalRotationVertex;
    request.fragmentFunction = kGlobalRotationFragment;
    request.colorFormats = {kPixelFormatRgba16Float};
    request.libraryName = kGlobalRotationLibrary;
    auto pipeline = context.renderPipeline(request);
    if (!pipeline) return std::move(pipeline).error();
    return success();
}

#if defined(__APPLE__)

static Status drawRotation(MetalContext &context, MetalResourceCache &cache, void *target,
                                void *inputTexture, std::size_t inputWidth, std::size_t inputHeight,
                                const GlobalRotation3 &rotation, std::size_t outputWidth,
                                std::size_t outputHeight, void *commandBuffer, bool coordinatesOnly) {
    if (target == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "全局旋转缺少输出纹理");
    }
    if (inputTexture == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "全局旋转缺少输入纹理");
    }
    if (outputWidth == 0U || outputHeight == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "全局旋转的输出尺寸为空");
    }
    auto pipeline = context.renderPipeline(MetalContext::RenderPipelineRequest{
        coordinatesOnly ? "rotation.coordinates" : kPipelineName, kGlobalRotationVertex,
        coordinatesOnly ? "psk_global_rotation_coordinates" : kGlobalRotationFragment,
        {coordinatesOnly ? std::size_t(105) : kPixelFormatRgba16Float}, kGlobalRotationLibrary});
    if (!pipeline) return std::move(pipeline).error();

    const ObjcRuntime& runtime = context.runtime();
    AutoreleasePool pool(runtime);

    const auto& positions = gridPositions();
    const auto& coordinates = gridCoordinates();
    const auto& indices = gridIndices();
    auto vertices = cache.buffer("global_rotation.positions",
                                 positions.size() * sizeof(MeshVertex));
    if (!vertices) return std::move(vertices).error();
    auto uv = cache.buffer("global_rotation.uv",
                           coordinates.size() * sizeof(MeshTexCoord));
    if (!uv) return std::move(uv).error();
    auto elements = cache.buffer("global_rotation.indices",
                                 indices.size() * sizeof(std::uint32_t));
    if (!elements) return std::move(elements).error();
    // 网格是静态的，但缓冲可能是刚建出来的空白，所以每次都写一遍——240×120
    // 的三张表一共不到 1 MB，省这一次拷贝不值得引入"上次写过了吗"的状态。
    std::memcpy(vertices.value().contents, positions.data(),
                positions.size() * sizeof(MeshVertex));
    std::memcpy(uv.value().contents, coordinates.data(),
                coordinates.size() * sizeof(MeshTexCoord));
    std::memcpy(elements.value().contents, indices.data(),
                indices.size() * sizeof(std::uint32_t));

    void* colorTextures[] = {target};
    auto pass = makeColorRenderPass(runtime, colorTextures);
    if (!pass) return std::move(pass).error();

    void *command = commandBuffer ? commandBuffer
                                  : runtime.send<void *>(context.commandQueue(), "commandBuffer");
    if (command == nullptr) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "无法创建 command buffer");
    }
    void* encoder = runtime.send<void*>(
        command, "renderCommandEncoderWithDescriptor:", pass.value());
    if (encoder == nullptr) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "无法创建渲染 encoder");
    }
    runtime.send<void>(encoder, "setRenderPipelineState:", pipeline.value());
    const MtlViewport viewport{0, 0, double(outputWidth), double(outputHeight), 0, 1};
    runtime.send<void>(encoder, "setViewport:", viewport);
    runtime.send<void>(encoder, "setVertexBuffer:offset:atIndex:",
                       vertices.value().buffer, std::size_t(0), std::size_t(0));
    runtime.send<void>(encoder, "setVertexBuffer:offset:atIndex:",
                       uv.value().buffer, std::size_t(0), std::size_t(1));
    runtime.send<void>(encoder, "setFragmentTexture:atIndex:", inputTexture,
                       std::size_t(0));

    // 着色器收的是 float3x3，Metal 的列主序 + 每列补齐到 float4：12 个 float。
    // 源矩阵是行主序，所以这里转置。
    std::array<float, 12> matrix{};
    for (unsigned column = 0; column < 3U; ++column) {
        for (unsigned row = 0; row < 3U; ++row) {
            matrix[column * 4U + row] = rotation.values[row * 3U + column];
        }
    }
    const std::array<float, 2> destination{float(outputWidth), float(outputHeight)};
    const std::array<float, 2> source{float(inputWidth), float(inputHeight)};
    runtime.send<void>(encoder, "setFragmentBytes:length:atIndex:",
                       static_cast<const void*>(matrix.data()), sizeof(matrix),
                       std::size_t(0));
    runtime.send<void>(encoder, "setFragmentBytes:length:atIndex:",
                       static_cast<const void*>(destination.data()),
                       sizeof(destination), std::size_t(1));
    runtime.send<void>(encoder, "setFragmentBytes:length:atIndex:",
                       static_cast<const void*>(source.data()), sizeof(source),
                       std::size_t(2));
    runtime.send<void>(
        encoder,
        "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:",
        kPrimitiveTypeTriangleStrip, indices.size(), kIndexTypeUInt32,
        elements.value().buffer, std::size_t(0));
    runtime.send<void>(encoder, "endEncoding");

    if (commandBuffer)
        return success();
    if (Status done = commitAndWait(runtime, command, "Metal 全局旋转"); !done) {
        return std::move(done).error();
    }
    return success();
}

Status encodeGlobalRotationInto(MetalContext &context, MetalResourceCache &cache, void *target,
                                void *inputTexture, std::size_t inputWidth, std::size_t inputHeight,
                                const GlobalRotation3 &rotation, std::size_t outputWidth,
                                std::size_t outputHeight, void *commandBuffer) {
    return drawRotation(context, cache, target, inputTexture, inputWidth, inputHeight,
                        rotation, outputWidth, outputHeight, commandBuffer, false);
}

Status encodeRotationCoordinates(MetalContext &context, MetalResourceCache &cache, void *target,
                                 void *source, std::size_t width, std::size_t height) {
    return drawRotation(context, cache, target, source, width, height, {}, width, height, nullptr, true);
}

Status encodeRotatedP010(MetalContext &context, void *source, void *uv, void *luma, void *chroma,
                         std::size_t inputWidth, std::size_t inputHeight,
                         const GlobalRotation3 &rotation, std::size_t width, std::size_t height) {
    auto pipeline = context.computePipeline("psk_rotation_p010", kGlobalRotationLibrary);
    if (!pipeline) return std::move(pipeline).error();
    struct alignas(16) Parameters {
        Bt709LimitedParameters color;
        std::array<float, 12> rotation;
        std::array<float, 2> destination, source;
    } p{bt709LimitedParameters(), {}, {float(width), float(height)}, {float(inputWidth), float(inputHeight)}};
    for (unsigned c=0;c<3;++c) for(unsigned r=0;r<3;++r) p.rotation[c*4+r]=rotation.values[r*3+c];
    const auto &runtime=context.runtime();
    AutoreleasePool pool(runtime);
    void *command=runtime.send<void *>(context.commandQueue(), "commandBuffer");
    std::array<void *,4> textures{source,luma,chroma,uv};
    ComputeDispatch d;
    d.pipeline=pipeline.value(); d.textures=textures; d.constants=&p; d.constantsSize=sizeof(p);
    d.width=width/2; d.height=height/2;
    if(auto ok=encodeCompute(runtime,command,d);!ok)return ok;
    return commitAndWait(runtime,command,"fused rotation P010");
}

// 输出纹理从 cache 里拿的那一版。便利入口与对照用例用它；流水线里用上面那条，
// 把输出留在执行器给的那块面上。
Status prepareGlobalRotation(MetalContext& context) {
#if defined(PANO_METAL_EMBEDDED_GLOBAL_ROTATION_AIR)
    return prepareGlobalRotation(
        context,
        std::span<const std::byte>{
            reinterpret_cast<const std::byte*>(psk_global_rotation_metallib),
            sizeof(psk_global_rotation_metallib)});
#else
    (void)context;
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这份构建没有内建全局旋转的 AIR（缺 Metal 离线工具）");
#endif
}

Result<void*> encodeGlobalRotation(MetalContext& context,
                                   MetalResourceCache& cache, void* inputTexture,
                                   std::size_t inputWidth,
                                   std::size_t inputHeight,
                                   const GlobalRotation3& rotation,
                                   std::size_t outputWidth,
                                   std::size_t outputHeight) {
    if (outputWidth == 0U || outputHeight == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "全局旋转的输出尺寸为空");
    }
    auto target = cache.texture(
        "global_rotation.output",
        TextureDescriptor{outputWidth, outputHeight, kPixelFormatRgba16Float,
                          kTextureUsageShaderRead | kTextureUsageRenderTarget,
                          kStorageModeShared});
    if (!target) return std::move(target).error();
    if (Status ok = encodeGlobalRotationInto(context, cache, target.value(),
                                            inputTexture, inputWidth,
                                            inputHeight, rotation, outputWidth,
                                            outputHeight);
        !ok) {
        return std::move(ok).error();
    }
    return target.value();
}

Result<Rgba16FloatBuffer> globalRotation(MetalContext& context,
                                         MetalResourceCache& cache,
                                         const Rgba16FloatSpan& input,
                                         const GlobalRotation3& rotation,
                                         std::size_t outputWidth,
                                         std::size_t outputHeight) {
    if (Status valid = input.validate(); !valid) return std::move(valid).error();
    if (Status ok = validateGlobalRotation(rotation, input.width, input.height,
                                          outputWidth, outputHeight);
        !ok) {
        return std::move(ok).error();
    }
    const ObjcRuntime& runtime = context.runtime();
    AutoreleasePool pool(runtime);
    auto source = cache.uploadTexture("global_rotation.input", input.width,
                                      input.height, kPixelFormatRgba16Float,
                                      input.data, input.rowStride);
    if (!source) return std::move(source).error();
    auto target = encodeGlobalRotation(context, cache, source.value(), input.width,
                                       input.height, rotation, outputWidth,
                                       outputHeight);
    if (!target) return std::move(target).error();

    auto allocated = Rgba16FloatBuffer::allocate(outputWidth, outputHeight);
    if (!allocated) return std::move(allocated).error();
    Rgba16FloatBuffer image = std::move(allocated).value();
    runtime.send<void>(target.value(), "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                       static_cast<void*>(image.half_bits.data()), image.rowStride,
                       region2d(outputWidth, outputHeight), std::size_t(0));
    return image;
}

#else

Status encodeRotationCoordinates(MetalContext &, MetalResourceCache &, void *, void *, std::size_t, std::size_t) {
    return makeError(domain::platform, ErrorCode::unsupported, "Metal requires Apple");
}
Status encodeRotatedP010(MetalContext &, void *, void *, void *, void *, std::size_t, std::size_t,
                         const GlobalRotation3 &, std::size_t, std::size_t) {
    return makeError(domain::platform, ErrorCode::unsupported, "Metal requires Apple");
}

// 非 Apple 上的三条桩。**三条都要有**：`encodeGlobalRotationInto` 一度只在上面
// 那半边实现，于是配方的 Metal 适配在板子上链不起来（`pano_provider_metal` 在所有
// 平台都编译，这是有意的——目标切分而不是 #ifdef，见配方的 CMakeLists）。
Status encodeGlobalRotationInto(MetalContext &, MetalResourceCache &, void *, void *, std::size_t,
                                std::size_t, const GlobalRotation3 &, std::size_t, std::size_t,
                                void *) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

Status prepareGlobalRotation(MetalContext&) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

Result<void*> encodeGlobalRotation(MetalContext&, MetalResourceCache&, void*,
                                   std::size_t, std::size_t,
                                   const GlobalRotation3&, std::size_t,
                                   std::size_t) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

Result<Rgba16FloatBuffer> globalRotation(MetalContext&, MetalResourceCache&,
                                         const Rgba16FloatSpan&,
                                         const GlobalRotation3&, std::size_t,
                                         std::size_t) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

#endif

}  // namespace pano::platforms::metal::kernels
