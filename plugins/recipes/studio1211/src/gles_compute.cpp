#include "pano/recipes/studio1211/gles_compute.hpp"

#include <cstring>
#include <utility>

#include "pano/platforms/gles/fence.hpp"
#include "pano/platforms/gles/external_sampling.hpp"
#include "pano/platforms/gles/transfer.hpp"
#include "pano/core/profile.hpp"
#include "pano/platforms/gles/kernels/ai_resample.hpp"
#include "pano/platforms/gles/kernels/cylinder.hpp"
#include "pano/platforms/gles/kernels/global_rotation.hpp"
#include "pano/platforms/gles/kernels/pano_rect.hpp"
#include "pano/recipes/studio1211/ai_compute.hpp"
#include "pano/recipes/studio1211/ai_flow.hpp"
#include "pano/recipes/studio1211/compensation_tables.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"

namespace pano::recipes::studio1211 {
namespace {

using platforms::gles::kGlesDomain;

bool isBgra8(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::unorm8 &&
        descriptor.channels == ChannelOrder::bgra &&
        descriptor.bitsPerSample == 8 && descriptor.hasAlpha;
}

bool isRgba16Float(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::float16 &&
        descriptor.channels == ChannelOrder::rgba &&
        descriptor.bitsPerSample == 16;
}

// 与 host / Metal **逐条相同**的遮罩判据。三边不一致就等于同一个契约有三种解释。
bool isMask(const ImageDescriptor& descriptor) {
    if (descriptor.sample != SampleType::unorm8 ||
        descriptor.bitsPerSample != 8) {
        return false;
    }
    if (descriptor.channels != ChannelOrder::rgba &&
        descriptor.channels != ChannelOrder::bgra) {
        return false;
    }
    return descriptor.color.transfer == ColorSpec::Transfer::sRgb ||
        descriptor.color.transfer == ColorSpec::Transfer::linear;
}

// 与 host 那份 AI 适配**逐条相同**的判据。两边对同一个 kernel 名给出不同的
// supports()，就等于同一个契约有两种解释。
bool isSeam(const ImageDescriptor& descriptor) {
    if (descriptor.sample != SampleType::unorm8 ||
        descriptor.bitsPerSample != 8 || !descriptor.hasAlpha) {
        return false;
    }
    return descriptor.channels == ChannelOrder::bgra ||
        descriptor.channels == ChannelOrder::rgba;
}

bool isModelInput(const ImageDescriptor& descriptor) {
    return descriptor.width == kAiFlowInputWidth &&
        descriptor.height == kAiFlowInputHeight &&
        descriptor.sample == SampleType::unorm8 &&
        descriptor.bitsPerSample == 8 &&
        descriptor.channels == ChannelOrder::rgba;
}

bool isRgba8(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::unorm8 &&
        descriptor.bitsPerSample == 8 &&
        descriptor.channels == ChannelOrder::rgba;
}

}  // namespace

Result<std::array<platforms::gles::GlUint, 2>> Studio1211GlesCompute::resizeEyes(
    platforms::gles::GlUint master, platforms::gles::GlUint slave,
    const interop::dmabuf::Image* masterImage, const interop::dmabuf::Image* slaveImage,
    const std::string& slot) {
    using namespace platforms::gles;
    ProfileScope profile{"ordinary.fisheye_resize"};
    if (fisheyeSize_ < 256 || fisheyeSize_ > 8192 ||
        fisheyeSize_ > context_->deviceInfo().maxTextureSize || !master || !slave ||
        bool(masterImage) != bool(slaveImage))
        return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid fisheye resize");
    const bool external = masterImage != nullptr;
    if (external && !externalSamplingSupported(context_->api()))
        return makeError(domain::platform, ErrorCode::unsupported, "External GLES resize unavailable");
    std::string source = R"GLSL(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=16) in;
uniform highp sampler2D master_texture;
uniform highp sampler2D slave_texture;
uniform uvec2 size;
layout(rgba16f,binding=0) writeonly uniform highp image2D master_output;
layout(rgba16f,binding=1) writeonly uniform highp image2D slave_output;
void main() {
 uvec2 p=gl_GlobalInvocationID.xy;
 if(any(greaterThanEqual(p,size)))return;
 vec2 uv=(vec2(p)+0.5)/vec2(size);
 imageStore(master_output,ivec2(p),texture(master_texture, uv));
 imageStore(slave_output,ivec2(p),texture(slave_texture, uv));
}
)GLSL";
    if (external) {
        auto rewritten = externalSamplingSource(std::move(source));
        if (!rewritten) return std::move(rewritten).error();
        source = std::move(rewritten).value();
    }
    auto program = context_->computeProgram(external ? "fisheye.resize.external" : "fisheye.resize", source.c_str());
    if (!program) return std::move(program).error();
    const auto& gl = context_->api();
    std::array<GlUint, 2> output{};
    for (unsigned eye = 0; eye < 2; ++eye) {
        auto texture = cache_.texture("fisheye." + slot + std::to_string(eye),
                                     {kGlRgba16f, fisheyeSize_, fisheyeSize_, true});
        if (!texture) return std::move(texture).error();
        output[eye] = texture.value().object;
    }
    // Cache allocation binds textures. Bind both sources only after all output
    // allocation is finished, including the first frame and size changes.
    gl.glUseProgram(program.value());
    for (unsigned eye = 0; eye < 2; ++eye) {
        gl.glActiveTexture(kGlTexture0 + eye);
        gl.glBindTexture(external ? kGlTextureExternalOes : kGlTexture2d, eye ? slave : master);
        const char* name = eye ? kSlaveSamplerName : kMasterSamplerName;
        gl.glUniform1i(gl.glGetUniformLocation(program.value(), name), eye);
        if (external) {
            auto ok = bindExternalSampling(gl, program.value(), name, eye ? *slaveImage : *masterImage);
            if (!ok) return std::move(ok).error();
        }
        gl.glBindImageTexture(eye, output[eye], 0, kGlFalse, 0, kGlWriteOnly, kGlRgba16f);
    }
    gl.glUniform2ui(gl.glGetUniformLocation(program.value(), "size"), fisheyeSize_, fisheyeSize_);
    gl.glDispatchCompute((fisheyeSize_ + 15) / 16, (fisheyeSize_ + 15) / 16, 1);
    gl.glMemoryBarrier(kGlShaderImageAccessBarrierBit | kGlTextureFetchBarrierBit);
    if (auto ok = checkGlError(gl, "Fish-eye resize"); !ok) return std::move(ok).error();
    return output;
}

bool Studio1211GlesCompute::supports(const ComputeRequest& request) const {
    if (!request.output.valid()) return false;
    if (request.kernel == kPanoRectKernel) {
        return request.imageInputCount == 4U && request.bufferInputCount == 2U &&
            request.outputCount == 2U &&
            request.parameterBytes == sizeof(PanoRectKernelParameters) &&
            isBgra8(request.output);
    }
    if (request.kernel == kCylinderKernel) {
        return request.imageInputCount == 3U && request.bufferInputCount == 2U &&
            request.outputCount == 1U &&
            request.parameterBytes == sizeof(CylinderKernelParameters) &&
            isRgba16Float(request.output);
    }
    if (request.kernel == kCylinderCpstKernel) {
        // 三张图 + 七张逐列补偿表，两块网格 texcoord 缓冲，出一张 RGBA16Float。
        // 与 Metal 那一侧逐条相同的判据——三边不一致就等于同一个契约有三种解释。
        return request.imageInputCount == 10U && request.bufferInputCount == 2U &&
            request.outputCount == 1U &&
            request.parameterBytes == sizeof(CylinderCpstKernelParameters) &&
            isRgba16Float(request.output);
    }
    if (request.kernel == kGlobalRotationKernel) {
        // 一张全景进、一张全景出。与另外两个适配逐条相同的判据。
        return request.imageInputCount == 1U && request.bufferInputCount == 0U &&
            request.outputCount == 1U &&
            request.parameterBytes == sizeof(GlobalRotationKernelParameters) &&
            isRgba16Float(request.output);
    }
    // ---- AI 那四步里的**前两步** ----
    //
    // 板子上这条链唯一还掉回 CPU 的就是 AI 那四步，而前两步（降采样、motion 图）
    // 只是同一个重采样 kernel 的两次调用——`kernels/ai_resample.cpp` 早就在，
    // 而且与旧实现的 GLES 级联逐位对照过（`sdk.migration_gles_ai_resample`），
    // 只是没有人把它接到 `ComputeProviding` 上。
    //
    // **这不只是省一次回读。** host 那份降采样用 float 双线性加 half 舍入，
    // 而这一条用整数累加复刻硬件的双线性（权重量化到 1/256、`(sum+2048)>>12`）
    // ——两者**不是**同一个数值契约（`ai_resample.hpp` 的抬头写着"用 float 插值
    // 会在半个量化级上与 GPU 分叉"）。模型的输入因此不同，流场、融合与成片跟着
    // 不同。所以这是一条**对拍**上的差异，不是性能项。
    if (request.kernel == kAiPrepareKernel) {
        // 与 host 那份逐条相同：两张 seam 进、两张模型输入出。
        return request.imageInputCount == 2U && request.bufferInputCount == 0U &&
            request.outputCount == 2U &&
            request.parameterBytes == sizeof(AiPrepareKernelParameters) &&
            isModelInput(request.output);
    }
    if (request.kernel == kAiMotionKernel) {
        return request.imageInputCount == 2U && request.bufferInputCount == 0U &&
            request.outputCount == 2U && request.parameterBytes == 0U &&
            isRgba8(request.output) && request.output.width > 0U &&
            request.output.height > 0U;
    }
    // **`studio1211.ai_compose` 不在这里，而那是有意的。** 那一步是 warp + 时序
    // 滤波 + 融合 + 逐列补偿分析，还带跨帧状态；GLES 侧连平台层的着色器都还没有。
    // 返回 true 然后在里面找一条近似的路，等于发明一个产品没有的行为。
    // **不认 `studio1211.cylinder`（colorAdjust=0）。** GLES 这条着色器与 Metal
    // 那条一样，**总是**应用 CPST（七张查表纹理），所以那条分支在这里没有对应
    // 实现。如实拒绝，而不是拿 CPST 那条顶上——顶上去不会报错，只会让没要求
    // 颜色补偿的那条路多挨一次补偿。
    return false;
}

Result<std::vector<ResourceLease>> Studio1211GlesCompute::submit(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    if (!supports(request)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "GLES 配方 kernel 不支持这次请求：" + request.kernel);
    }
    if (images.size() != request.imageInputCount ||
        buffers.size() != request.bufferInputCount ||
        parameters.size() != request.parameterBytes ||
        outputs.size() != request.outputCount) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "提交的输入或输出数量与请求声明不一致");
    }
    // 两眼可以是 DMA-BUF（板子上解码器的缓冲就在那儿），**其余一律 GLES**。
    //
    // 遮罩、网格与输出不走这条路：这个 adapter 不做跨域搬运，它只是能**直接采**
    // 一块已经协商好可以原生共享的 DMA-BUF。
    // **哪几个输入可以是 DMA-BUF 的两眼。** PanoRect 与 Cylinder 的头两张都是
    // 两眼原图；零拷贝那条入口上它们是解码器的缓冲，由这个适配绑成外部纹理。
    // 其余输入（遮罩、seam、七张补偿表、motion、流场）都是这条链自己产的，必须
    // 在 GLES 域上——那条拒绝要留着：一张走错域的表不报错，只会让某一路补偿失效。
    const std::size_t eyeCount =
        (request.kernel == kPanoRectKernel ||
         request.kernel == kCylinderCpstKernel || request.kernel == kCylinderKernel)
        ? 2U
        : 0U;
    for (std::size_t index = 0; index < images.size(); ++index) {
        const ImageSurface& image = images[index];
        if (!image.valid()) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输入图像无效");
        }
        const bool eye = index < eyeCount;
        const bool onGles = image.domain() == kGlesDomain;
        const bool onDmaBuf = image.domain() == interop::dmabuf::kDmaBufDomain;
        if (onGles) continue;
        if (eye && onDmaBuf) continue;
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         eye ? "两眼输入必须在 GLES 或 DMA-BUF 资源域上"
                             : "除两眼之外的输入必须在 GLES 资源域上")
            .with("index", std::to_string(index))
            .with("domain", std::string{image.domain().name()});
    }
    if (eyeCount == 2U) {
        // **两眼必须同侧。** `PanoRectBindings` 的抬头写着 external 为真时两个
        // 描述都要给；混着来会编译通过而采样到错误的坐标系，且不报错。
        const bool first = images[0].domain() == interop::dmabuf::kDmaBufDomain;
        const bool second = images[1].domain() == interop::dmabuf::kDmaBufDomain;
        if (first != second) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "两眼必须同时是 DMA-BUF 或同时是 GLES 纹理");
        }
        if (first && dmaBufSource_ == nullptr) {
            // 没有池就无从把租约换成原生 `Image`。如实拒绝，而不是悄悄退回一条
            // 经主机内存的路——那正是这条零拷贝边要避免的事。
            return makeError(domain::platform, ErrorCode::unsupported,
                             "这个 adapter 没有 DMA-BUF 的 ImageSource，收不了 DMA-BUF 的两眼");
        }
    }
    for (const BufferSurface& buffer : buffers) {
        if (!buffer.valid() || buffer.domain() != kGlesDomain) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输入缓冲无效或不在 GLES 资源域上");
        }
    }
    for (const WritableLease& output : outputs) {
        if (!output.valid() || output.descriptor().domain != kGlesDomain) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输出写租约无效或不在 GLES 资源域上");
        }
    }
    if (Status current = context_->makeCurrent(); !current) {
        return std::move(current).error();
    }
    if (request.kernel == kCylinderCpstKernel || request.kernel == kCylinderKernel) {
        return submitCylinderCpst(request, images, buffers, parameters, outputs);
    }
    if (request.kernel == kGlobalRotationKernel) {
        return submitGlobalRotation(request, images, parameters, outputs);
    }
    if (request.kernel == kAiPrepareKernel) {
        return submitAiPrepare(request, images, parameters, outputs);
    }
    if (request.kernel == kAiMotionKernel) {
        return submitAiMotion(request, images, outputs);
    }
    return submitPanoRect(request, images, buffers, parameters, outputs);
}

// 级联的二分降采样，与旧实现那一段一字不差：`h > 96*4` 时每轮宽高各减半，
// 直到 `h < 96*4`。
//
// **采样方式是 `native`（驱动的 `texture()`），不是定点那条。** 旧实现 GLES 的
// 产品级联每一次都传 `native=true`；定点那条复刻的是 Apple GPU 的双线性，给
// Metal 那侧与单发的 `aiResample` 用。选错不会报错，只会让模型的输入与产品不同。
//
// **中间那几张仍然按旧实现的约定倒置存**（`flipOutput` 默认真），下一次调用用
// `sourceFlipped` 抵消。这样每一次采样的纹素下标都与旧实现一字不差；自上而下只
// 在**最后一次写回**时出现（见 `submitAiPrepare`），而那是纯粹的行置换。
//
// 返回最后一级的纹理，以及它是否倒置——调用方要据此设置最后那次的
// `sourceFlipped`。没有级联时返回入参（自上而下，因为 D-8 之后 GLES 域如此）。
Result<Studio1211GlesCompute::CascadeResult> Studio1211GlesCompute::encodeAiCascade(
    platforms::gles::GlUint source, std::size_t width, std::size_t height,
    const std::string& prefix) {
    CascadeResult result{source, false};
    std::size_t w = width;
    std::size_t h = height;
    if (h > kAiFlowInputHeight * 4U) {
        unsigned level = 0;
        do {
            w /= 2U;
            h /= 2U;
            if (w == 0U || h == 0U) {
                return makeError(domain::platform, ErrorCode::unsupported,
                                 "AI 二分预处理产生了空纹理");
            }
            platforms::gles::kernels::ResampleOptions options;
            options.filter = platforms::gles::kernels::ResampleFilter::linearHalf;
            options.sampling = platforms::gles::kernels::ResampleSampling::native;
            options.sourceFlipped = result.flipped;
            options.flipOutput = true;
            auto next = platforms::gles::kernels::encodeAiResample(
                *context_, cache_, result.texture, w, h, options,
                prefix + ".cascade." + std::to_string(level++));
            if (!next) return std::move(next).error();
            result.texture = next.value();
            result.flipped = true;
        } while (h >= kAiFlowInputHeight * 4U);
    }
    return result;
}

Status Studio1211GlesCompute::encodeResampleInto(
    platforms::gles::GlUint target, platforms::gles::GlUint source,
    bool sourceFlipped, std::size_t width, std::size_t height,
    platforms::gles::kernels::ResampleFilter filter) {
    platforms::gles::kernels::ResampleOptions options;
    options.filter = filter;
    options.sampling = platforms::gles::kernels::ResampleSampling::native;
    options.sourceFlipped = sourceFlipped;
    // stage 交出去的面在 GLES 域上自上而下（D-8）。
    options.flipOutput = false;
    return platforms::gles::kernels::encodeAiResampleInto(
        *context_, target, source, width, height, options);
}

Result<ResourceLease> Studio1211GlesCompute::publishTexture(
    WritableLease lease) {
    // 与另外三步同理：发布**真的**完成信号。下游可能是 CPU 映射、RGA 或 NPU，
    // 对它们 GL 的内存屏障不作保证。
    auto completion =
        platforms::gles::publishFence(context_->api(), context_->display());
    if (!completion) return std::move(completion).error();
    return std::move(lease).publish(completion.value());
}

Result<std::vector<ResourceLease>> Studio1211GlesCompute::submitAiPrepare(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    AiPrepareKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    // **这条路没有那个开关的实现。** `filterVerticalAlphaEdges` 在旧实现里是
    // `FilterBgraShader` 的一个分支，产品默认关着；接受 1 然后忽略它，等于交出
    // 一份没有做那一步的结果而不报错。
    if (params.filterVerticalAlphaEdges != 0U) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "GLES 这条 AI 降采样没有 filterVerticalAlphaEdges 的实现"
                         "（产品默认关闭）");
    }
    if (!isSeam(images[0].descriptor()) || !isSeam(images[1].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "AI 降采样的两张输入必须是带 alpha 的 8 位 seam");
    }
    if (images[0].descriptor().width != images[1].descriptor().width ||
        images[0].descriptor().height != images[1].descriptor().height) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "两张 seam 的尺寸必须一致");
    }

    std::vector<ResourceLease> published;
    published.reserve(outputs.size());
    for (std::size_t eye = 0; eye < outputs.size(); ++eye) {
        auto source = pool_->textureFor(images[eye].lease().descriptor());
        if (!source) return std::move(source).error();
        const std::string prefix =
            "studio1211.ai.prepare." + std::to_string(eye);
        auto cascaded = encodeAiCascade(source.value(),
                                        images[eye].descriptor().width,
                                        images[eye].descriptor().height, prefix);
        if (!cascaded) return std::move(cascaded).error();

        auto target = pool_->textureFor(outputs[eye].descriptor());
        if (!target) return std::move(target).error();
        // 级联之后到模型尺寸是**一次 5×5 高斯**，与旧实现那一步一字不差。
        if (Status ok = encodeResampleInto(
                target.value(), cascaded.value().texture,
                cascaded.value().flipped, request.output.width,
                request.output.height,
                platforms::gles::kernels::ResampleFilter::gaussianSigma15);
            !ok) {
            return std::move(ok).error();
        }
        auto lease = publishTexture(std::move(outputs[eye]));
        if (!lease) return std::move(lease).error();
        published.push_back(std::move(lease).value());
    }
    ++dispatches_;
    return published;
}

Result<std::vector<ResourceLease>> Studio1211GlesCompute::submitAiMotion(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<WritableLease> outputs) {
    if (!isModelInput(images[0].descriptor()) ||
        !isModelInput(images[1].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "motion 这一步收的是模型输入，不是 seam");
    }
    std::vector<ResourceLease> published;
    published.reserve(outputs.size());
    for (std::size_t eye = 0; eye < outputs.size(); ++eye) {
        auto source = pool_->textureFor(images[eye].lease().descriptor());
        if (!source) return std::move(source).error();
        auto target = pool_->textureFor(outputs[eye].descriptor());
        if (!target) return std::move(target).error();
        // motion 图完全由模型图决定：同一个 5×5 高斯，换一个目标尺寸。
        //
        // **这一步的源是已发布的模型面，自上而下**，而旧实现那一步的源是倒置的
        // 模型纹理配 `sourceFlipped=true`。两者算出同一幅图，但纹素下标互为镜像
        // ——只在采样落在半整数上时逐位相同。产品是 96 → 48（整数倍），所以相同；
        // 非整数倍的 motion 尺寸可能差一个最低位，见 `ai_resample.hpp`。
        if (Status ok = encodeResampleInto(
                target.value(), source.value(), /*sourceFlipped=*/false,
                request.output.width, request.output.height,
                platforms::gles::kernels::ResampleFilter::gaussianSigma15);
            !ok) {
            return std::move(ok).error();
        }
        auto lease = publishTexture(std::move(outputs[eye]));
        if (!lease) return std::move(lease).error();
        published.push_back(std::move(lease).value());
    }
    ++dispatches_;
    return published;
}

Result<std::vector<ResourceLease>> Studio1211GlesCompute::submitGlobalRotation(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    GlobalRotationKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (params.outputWidth != request.output.width ||
        params.outputHeight != request.output.height) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "全局旋转的参数尺寸与输出描述不一致");
    }
    if (!isRgba16Float(images[0].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "全局旋转的输入必须是 RGBA16Float");
    }
    // **输入输出都已经是 GL 纹理。** 走便利入口会让它们从主机字节再走一遍。
    auto source = pool_->textureFor(images[0].lease().descriptor());
    if (!source) return std::move(source).error();
    auto target = pool_->textureFor(outputs[0].descriptor());
    if (!target) return std::move(target).error();

    platforms::gles::kernels::GlobalRotation3 rotation;
    rotation.values = params.rowMajor;
    if (Status ok = platforms::gles::kernels::encodeGlobalRotationInto(
            *context_, target.value(), source.value(), rotation,
            params.outputWidth, params.outputHeight);
        !ok) {
        return std::move(ok).error();
    }
    // 与 PanoRect / Cylinder 同理：发布**真的**完成信号。这一步同样是一次
    // 离屏绘制，消费者可能是 CPU 映射、RGA 或 NPU，对它们屏障不作保证。
    auto completion =
        platforms::gles::publishFence(context_->api(), context_->display());
    if (!completion) return std::move(completion).error();
    auto lease = std::move(outputs[0]).publish(completion.value());
    if (!lease) return std::move(lease).error();
    ++dispatches_;
    std::vector<ResourceLease> published;
    published.push_back(std::move(lease).value());
    return published;
}

Result<std::vector<ResourceLease>> Studio1211GlesCompute::submitPanoRect(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    // GLES 的两眼是 RGBA16Float；DMA-BUF 的两眼是解码器给的原生格式
    // （NV12 / NV15 / AFBC），由导入器绑成外部纹理。两者不是同一个判据。
    const bool externalEyes =
        images[0].domain() == interop::dmabuf::kDmaBufDomain;
    if (!externalEyes &&
        (!isRgba16Float(images[0].descriptor()) ||
         !isRgba16Float(images[1].descriptor()))) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "PanoRect 的两眼输入（GLES 域）必须是 RGBA16Float");
    }
    if (!isMask(images[2].descriptor()) || !isMask(images[3].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "PanoRect 的两张遮罩必须是 4 通道 8 位，"
                         "且显式标明 sRGB 或线性编码");
    }

    PanoRectKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (params.outputWidth != request.output.width ||
        params.outputHeight != request.output.height) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的输出尺寸与请求的输出描述不一致");
    }
    if (params.meshWidth == 0U || params.meshHeight == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的网格尺寸不能为零");
    }
    const std::size_t meshPoints =
        static_cast<std::size_t>(params.meshWidth) * params.meshHeight;
    for (const BufferSurface& buffer : buffers) {
        if (buffer.descriptor().elementStride != sizeof(PanoMeshTexCoord)) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "网格缓冲的元素跨度与 PanoMeshTexCoord 不符");
        }
        if (buffer.descriptor().elementCount() != meshPoints) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "网格缓冲的元素数与网格尺寸不符");
        }
    }

    auto meshTopology = topology(params.meshWidth, params.meshHeight);
    if (!meshTopology) return std::move(meshTopology).error();

    auto masterUv = pool_->bufferFor(buffers[0].lease().descriptor());
    if (!masterUv) return std::move(masterUv).error();
    auto slaveUv = pool_->bufferFor(buffers[1].lease().descriptor());
    if (!slaveUv) return std::move(slaveUv).error();
    if (Status ok = meshSlot_.bindDeviceUv(meshTopology.value(),
                                           /*withModelUv=*/false,
                                           masterUv.value(), slaveUv.value());
        !ok) {
        return std::move(ok).error();
    }

    platforms::gles::kernels::PanoRectBindings bindings;
    const auto texture = [&](const ImageSurface& surface) {
        return pool_->textureFor(surface.lease().descriptor());
    };
    // DMA-BUF 的两眼走 EGL 导入。`retainAllocation` 为真：缓存自己 dup 一份 fd
    // 并按**分配身份**匹配，于是同一块分配跨帧不重复导入而又不拖住分配器。
    interop::dmabuf::Image masterImage;
    interop::dmabuf::Image slaveImage;
    if (externalEyes) {
        auto first = dmaBufSource_->imageFor(images[0].lease().descriptor());
        if (!first) return std::move(first).error();
        auto second = dmaBufSource_->imageFor(images[1].lease().descriptor());
        if (!second) return std::move(second).error();
        masterImage = std::move(first).value();
        slaveImage = std::move(second).value();

        platforms::gles::DmaBufImportCache::Options options;
        options.retainAllocation = true;
        auto masterImport =
            imports_.import("studio1211.pano_rect.master", masterImage, options);
        if (!masterImport) return std::move(masterImport).error();
        auto slaveImport =
            imports_.import("studio1211.pano_rect.slave", slaveImage, options);
        if (!slaveImport) return std::move(slaveImport).error();
        bindings.masterTexture = masterImport.value().texture;
        bindings.slaveTexture = slaveImport.value().texture;
        bindings.external = true;
        bindings.masterImage = &masterImage;
        bindings.slaveImage = &slaveImage;
    }
    if (!externalEyes) {
        auto master = texture(images[0]);
        if (!master) return std::move(master).error();
        auto slave = texture(images[1]);
        if (!slave) return std::move(slave).error();
        bindings.masterTexture = master.value();
        bindings.slaveTexture = slave.value();
    }
    if (fisheyeSize_) {
        auto resized = resizeEyes(bindings.masterTexture, bindings.slaveTexture,
                                  externalEyes ? &masterImage : nullptr,
                                  externalEyes ? &slaveImage : nullptr, "pano_rect");
        if (!resized) return std::move(resized).error();
        bindings.masterTexture = resized.value()[0];
        bindings.slaveTexture = resized.value()[1];
        bindings.external = false;
        bindings.masterImage = bindings.slaveImage = nullptr;
    }
    auto masterMask = texture(images[2]);
    if (!masterMask) return std::move(masterMask).error();
    auto slaveMask = texture(images[3]);
    if (!slaveMask) return std::move(slaveMask).error();
    bindings.masterMask = masterMask.value();
    bindings.slaveMask = slaveMask.value();

    // **顺序按 camera 序号**：outputs[0] = lower = master = camera 0。
    // `PanoRectBindings` 的字段名是 upper/lower，两处顺序不同是有意的，
    // 所以这一步必须显式写出来。
    auto lower = pool_->textureFor(outputs[0].descriptor());
    if (!lower) return std::move(lower).error();
    auto upper = pool_->textureFor(outputs[1].descriptor());
    if (!upper) return std::move(upper).error();
    bindings.lower = lower.value();
    bindings.upper = upper.value();

    auto framebuffer = cache_.framebuffer("studio1211.pano_rect.render");
    if (!framebuffer) return std::move(framebuffer).error();
    bindings.framebuffer = framebuffer.value();

    platforms::gles::kernels::PanoRectGeometry geometry;
    geometry.outputWidth = params.outputWidth;
    // 见 `PanoRectKernelParameters::panoramaHeight`：光栅坐标按**全幅**算，
    // 只渲染 [firstRow, firstRow + 输出面高度) 这几行。
    geometry.outputHeight = params.panoramaHeight != 0U
        ? params.panoramaHeight
        : params.outputHeight;
    geometry.firstRow = params.firstRow;
    geometry.rowCount = params.outputHeight;
    if (geometry.firstRow + geometry.rowCount > geometry.outputHeight) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "PanoRect 的带子越出全幅光栅");
    }

    if (Status ok = platforms::gles::kernels::encodePanoRectInto(
            *context_, meshSlot_, bindings, geometry);
        !ok) {
        return std::move(ok).error();
    }

    // **发布真的完成信号，不是"立即就绪"。**
    //
    // `encodePanoRectInto` 末尾的 `glMemoryBarrier` 只对"同一个 GL 上下文里接着
    // 读"的消费者够用。CPU 映射一块 DMA-BUF 背后的纹理、RGA 读同一块 fd、NPU
    // 绑同一个 fd——这三个都不在那个上下文里，屏障对它们什么也不保证。此前这里
    // 发布的是立即就绪，那对它们是**一句谎话**，而谎话的后果是某几帧的某一块
    // 出现上一帧的内容，且不报错。
    //
    // 拿不到原生 fence 时 `publishFence` 退到 glFinish 再给立即就绪——那是真的，
    // 只是把等待搬到了 CPU 上。
    auto completion =
        platforms::gles::publishFence(context_->api(), context_->display());
    if (!completion) return std::move(completion).error();

    std::vector<ResourceLease> published;
    published.reserve(outputs.size());
    for (WritableLease& output : outputs) {
        // 同一个 fence 交给两张 MRT：它们是同一次绘制的两个附件，就绪时刻相同。
        auto lease = std::move(output).publish(completion.value());
        if (!lease) return std::move(lease).error();
        published.push_back(std::move(lease).value());
    }
    ++dispatches_;
    return published;
}


Status Studio1211GlesCompute::ensureTopology(std::uint32_t meshWidth,
                                            std::uint32_t meshHeight) {
    // 拓扑只由网格尺寸决定，尺寸没变就不重新生成。每帧重建一次 8K 网格的顶点
    // 与索引是白付的 CPU 与带宽。
    if (meshWidth == topologyWidth_ && meshHeight == topologyHeight_ &&
        !positions_.empty()) {
        return success();
    }
    auto grid = buildPanoRectCpuGrid(meshWidth, meshHeight);
    if (!grid) return std::move(grid).error();
    positions_ = std::move(grid).value().vertices;
    indices_ = grid.value().indices;
    topologyWidth_ = meshWidth;
    topologyHeight_ = meshHeight;
    ++topologyBuilds_;
    return success();
}

Result<platforms::gles::GlesMeshSlot::MeshTopology>
Studio1211GlesCompute::topology(std::uint32_t meshWidth,
                                std::uint32_t meshHeight) {
    if (Status ok = ensureTopology(meshWidth, meshHeight); !ok) {
        return std::move(ok).error();
    }
    platforms::gles::GlesMeshSlot::MeshTopology value;
    value.width = meshWidth;
    value.height = meshHeight;
    value.positions = {reinterpret_cast<const float*>(positions_.data()),
                       positions_.size() * 4U};
    value.indices = indices_;
    return value;
}

Result<std::vector<ResourceLease>> Studio1211GlesCompute::submitCylinderCpst(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    const bool cpst = request.kernel == kCylinderCpstKernel;
    // 顺序：slave 原图、master 原图、AI seam，然后七张逐列补偿表。
    // **与 PanoRect 相反**——柱面 framebuffer 顶部用 slave/Camera01。
    //
    // 两眼的判据与 PanoRect 逐字相同：GLES 域上是 RGBA16Float，DMA-BUF 域上是
    // 解码器给的原生格式（外部纹理）。**柱面也要收后者**——板子上旧实现那条零
    // 拷贝链里柱面与 PanoRect 采的是同一对解码器缓冲。
    const bool externalEyes =
        images[0].domain() == interop::dmabuf::kDmaBufDomain;
    if (!externalEyes &&
        (!isRgba16Float(images[0].descriptor()) ||
         !isRgba16Float(images[1].descriptor()))) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "Cylinder 的两眼原图（GLES 域）必须是 RGBA16Float");
    }
    if (externalEyes &&
        images[1].domain() != interop::dmabuf::kDmaBufDomain) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "两眼必须同域：一只 DMA-BUF 一只 GLES 采不到同一个"
                         "坐标系");
    }
    if (externalEyes && dmaBufSource_ == nullptr) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "收到 DMA-BUF 的两眼，但这个适配没有 ImageSource——"
                         "外来的 fd 换不成原生 Image");
    }
    if (!isBgra8(images[2].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "Cylinder 的 seam 输入必须是 BGRA8");
    }
    // 七张表：一行高的 float32。四通道的三个分量装 Y/Cr/Cb，两通道的装
    // master/slave 两路——与 host 和 Metal 两侧逐条相同的判据。
    const bool wide[7] = {true, true, false, false, true, true, false};
    for (unsigned table = 0; cpst && table < 7U; ++table) {
        const ImageDescriptor& descriptor = images[3U + table].descriptor();
        if (descriptor.height != 1U || descriptor.width == 0U ||
            descriptor.sample != SampleType::float32 ||
            descriptor.bitsPerSample != 32) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "逐列补偿表必须是一行高的 float32");
        }
        const ChannelOrder expected =
            wide[table] ? ChannelOrder::rgba : ChannelOrder::rg;
        if (descriptor.channels != expected) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "逐列补偿表的通道数与它承载的分量数不符");
        }
    }

    CylinderCpstKernelParameters params{};
    if (cpst) {
        std::memcpy(&params, parameters.data(), sizeof(params));
    } else {
        CylinderKernelParameters plain{};
        std::memcpy(&plain, parameters.data(), sizeof(plain));
        if (plain.effectTextureHeight < 0)
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "Cylinder effect texture height must not be negative");
        params.outputWidth = plain.outputWidth;
        params.outputHeight = plain.outputHeight;
        params.meshWidth = plain.meshWidth;
        params.meshHeight = plain.meshHeight;
        params.stitchWidth = plain.stitchWidth;
        params.textureScale = 1.0F;
        params.cpstSourceHeight = static_cast<std::int32_t>(images[0].descriptor().height);
    }
    if (params.outputWidth != request.output.width ||
        params.outputHeight != request.output.height) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的输出尺寸与请求的输出描述不一致");
    }
    if (params.meshWidth == 0U || params.meshHeight == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的网格尺寸不能为零");
    }
    // **因子表的宽度必须等于 seam 的宽度。** 着色器把因子的列索引直接当 seam
    // 的列索引用；错位不报错，只会让接缝处颜色整体偏移。
    if (cpst && images[3].descriptor().width != images[2].descriptor().width) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "CPST 因子表的宽度必须等于 seam 宽度");
    }
    if (params.cpstSourceHeight <= 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "CPST 的源图高度必须为正");
    }
    // **GLES 这条链没有纹理缩放的产品用途。** host 那侧只接 1，Metal 那侧把它
    // 传给着色器。这里与 host 取同一条：产品就是 1，接别的值就得发明一个产品
    // 没有的行为——而三个后端对同一个参数给出三种答案，本身就是最难查的那类
    // 分歧（计划编译看不到参数字节，选谁全凭注册顺序）。
    if (params.textureScale != 1.0F) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "GLES 的柱面实现只接 textureScale == 1");
    }

    const std::size_t meshPoints =
        static_cast<std::size_t>(params.meshWidth) * params.meshHeight;
    for (const BufferSurface& buffer : buffers) {
        if (buffer.descriptor().elementStride != sizeof(PanoMeshTexCoord)) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "网格缓冲的元素跨度与 PanoMeshTexCoord 不符");
        }
        if (buffer.descriptor().elementCount() != meshPoints) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "网格缓冲的元素数与网格尺寸不符");
        }
    }

    auto meshTopology = topology(params.meshWidth, params.meshHeight);
    if (!meshTopology) return std::move(meshTopology).error();

    auto masterUv = pool_->bufferFor(buffers[0].lease().descriptor());
    if (!masterUv) return std::move(masterUv).error();
    auto slaveUv = pool_->bufferFor(buffers[1].lease().descriptor());
    if (!slaveUv) return std::move(slaveUv).error();
    // **必须带 model UV**：柱面的顶点着色器取 attribute 3。PanoRect 那条不取，
    // 所以这两条路在同一个槽上会各自重建 VAO——`bindDeviceUv` 把"需求变了"也
    // 算作重建判据，正是为了这一点。
    if (Status ok = meshSlot_.bindDeviceUv(meshTopology.value(),
                                           /*withModelUv=*/true,
                                           masterUv.value(), slaveUv.value());
        !ok) {
        return std::move(ok).error();
    }

    const auto texture = [&](const ImageSurface& surface) {
        return pool_->textureFor(surface.lease().descriptor());
    };
    platforms::gles::kernels::CylinderBindings bindings;
    // **这七张表本来就是 GL 纹理。** 这正是 `CylinderBindings` 存在的理由：
    // 走 `encodeCylinder` 的便利入口会让它们从主机字节再上传一遍。
    //
    // **`nullptr` 那一格是 mean_gray（images[6]）。** 它在契约里占一个输入位
    // （Metal 那侧也占一个纹理编号，着色器里明确 `(void)` 掉了），但 GLES 这条
    // 着色器的绑定表里没有它。表里少一格而下面按下标走，后面每一张都会错位一位
    // ——而错位不报错：第一版把 meanGray 绑成了 edgeFactor00、把 edgeAlpha 整个
    // 丢掉，板子上表现为 32768 个半字里 7166 个不同（边缘补偿那一片）。
    platforms::gles::GlUint* const slots[10] = {
        &bindings.slaveTexture, &bindings.masterTexture, &bindings.seamTexture,
        &bindings.factor00,     &bindings.factor01,      &bindings.alpha,
        nullptr,                &bindings.edgeFactor00,  &bindings.edgeFactor01,
        &bindings.edgeAlpha};
    // 那一格是哪一张表由 `compensation_tables.hpp` 说，不由这张表的写法说。
    static_assert(cylinderCpstImageIndex(CompensationTableSlot::meanGray) == 6U,
                  "空的那一格必须正好是 mean_gray");
    // 两眼在 DMA-BUF 域上时走 EGL 导入，其余（seam 与七张表）照样从池里取。
    // **导入槽名与 PanoRect 那一对不同**：同一帧里两步各导一次同一块分配，
    // 共用槽名会让后一次把前一次的导入顶掉，而那条边正是要靠"按分配身份匹配"
    // 才能跨帧复用。
    interop::dmabuf::Image slaveImage;
    interop::dmabuf::Image masterImage;
    const unsigned firstPooled = externalEyes ? 2U : 0U;
    if (externalEyes) {
        auto first = dmaBufSource_->imageFor(images[0].lease().descriptor());
        if (!first) return std::move(first).error();
        auto second = dmaBufSource_->imageFor(images[1].lease().descriptor());
        if (!second) return std::move(second).error();
        slaveImage = std::move(first).value();
        masterImage = std::move(second).value();

        platforms::gles::DmaBufImportCache::Options options;
        options.retainAllocation = true;
        auto slaveImport =
            imports_.import("studio1211.cylinder.slave", slaveImage, options);
        if (!slaveImport) return std::move(slaveImport).error();
        auto masterImport =
            imports_.import("studio1211.cylinder.master", masterImage, options);
        if (!masterImport) return std::move(masterImport).error();
        bindings.slaveTexture = slaveImport.value().texture;
        bindings.masterTexture = masterImport.value().texture;
        bindings.external = true;
        // **顺序按柱面的绑定顺序**：images[0] 是 slave、images[1] 是 master，
        // 而 `kMasterSamplerName` / `kSlaveSamplerName` 说的是着色器里的名字。
        bindings.slaveImage = &slaveImage;
        bindings.masterImage = &masterImage;
    }
    for (unsigned index = firstPooled; index < (cpst ? 10U : 3U); ++index) {
        if (slots[index] == nullptr) continue;
        auto handle = texture(images[index]);
        if (!handle) return std::move(handle).error();
        *slots[index] = handle.value();
    }
    if (fisheyeSize_) {
        auto resized = resizeEyes(bindings.masterTexture, bindings.slaveTexture,
                                  externalEyes ? &masterImage : nullptr,
                                  externalEyes ? &slaveImage : nullptr, "cylinder");
        if (!resized) return std::move(resized).error();
        bindings.masterTexture = resized.value()[0];
        bindings.slaveTexture = resized.value()[1];
        bindings.external = false;
        bindings.masterImage = bindings.slaveImage = nullptr;
    }
    auto target = pool_->textureFor(outputs[0].descriptor());
    if (!target) return std::move(target).error();
    bindings.target = target.value();
    auto framebuffer = cache_.framebuffer("studio1211.cylinder_cpst.render");
    if (!framebuffer) return std::move(framebuffer).error();
    bindings.framebuffer = framebuffer.value();

    platforms::gles::kernels::CylinderOptions options;
    options.stitchWidth = params.stitchWidth;
    options.textureScale = params.textureScale;
    options.sourceHeight = static_cast<float>(params.cpstSourceHeight);

    platforms::gles::kernels::CylinderCompensationScalars scalars;
    if (!cpst) {
        // Both correction regions are disabled. Complete sampler bindings are
        // still required by GLES even though those shader branches are not run.
        auto placeholder = cache_.texture("studio1211.cylinder.plain.placeholder",
            {platforms::gles::kGlRgba32f, 1, 1, false});
        if (!placeholder) return std::move(placeholder).error();
        bindings.factor00 = bindings.factor01 = bindings.alpha =
            bindings.edgeFactor00 = bindings.edgeFactor01 = bindings.edgeAlpha =
                placeholder.value().object;
        scalars.factorWidth = 1;
    } else {
        scalars.extAlphaHeight = params.extAlphaHeight;
        scalars.edgeExtAlphaHeight = params.edgeExtAlphaHeight;
        // Widths come from the resident table descriptors, not parameter bytes.
        scalars.factorWidth =
            images[cylinderCpstImageIndex(CompensationTableSlot::factor00)]
                .descriptor().width;
        scalars.alphaWidth =
            images[cylinderCpstImageIndex(CompensationTableSlot::alpha)]
                .descriptor().width;
        scalars.edgeFactorWidth =
            images[cylinderCpstImageIndex(CompensationTableSlot::edgeFactor00)]
                .descriptor().width;
        scalars.edgeAlphaWidth =
            images[cylinderCpstImageIndex(CompensationTableSlot::edgeAlpha)]
                .descriptor().width;
    }

    if (Status ok = platforms::gles::kernels::encodeCylinderInto(
            *context_, meshSlot_, bindings, options, scalars, params.outputWidth,
            params.outputHeight);
        !ok) {
        return std::move(ok).error();
    }

    // 与 PanoRect 那一侧同理：发布**真的**完成信号。
    auto completion =
        platforms::gles::publishFence(context_->api(), context_->display());
    if (!completion) return std::move(completion).error();
    auto lease = std::move(outputs[0]).publish(completion.value());
    if (!lease) return std::move(lease).error();
    ++dispatches_;
    std::vector<ResourceLease> published;
    published.push_back(std::move(lease).value());
    return published;
}

}  // namespace pano::recipes::studio1211
