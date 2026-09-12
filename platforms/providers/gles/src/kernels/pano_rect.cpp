#include "pano/platforms/gles/kernels/pano_rect.hpp"

#include "pano/platforms/gles/external_sampling.hpp"

#include <limits>
#include <utility>

#include "pano/platforms/gles/transfer.hpp"

namespace pano::platforms::gles::kernels {
namespace {

constexpr const char* kProgramName = "pano_rect";
// 外部纹理版本必须是**另一个** program 名：同名不同源会被缓存拒绝，而那正是它
// 该做的——两份源码是两个 program。
constexpr const char* kExternalProgramName = "pano_rect.external";

// 两段源码逐字取自旧实现的 kPanoRectVertex / kPanoRectFragment，不重打。
constexpr const char* kPanoRectVertex = R"GLSL(#version 310 es
precision highp float;
layout(location = 0) in vec4 in_position;
layout(location = 1) in vec2 in_master_uv;
layout(location = 2) in vec2 in_slave_uv;
out vec2 v_master_uv;
out vec2 v_slave_uv;
void main() {
    v_master_uv = in_master_uv;
    v_slave_uv = in_slave_uv;
    // **纵向翻一下，让光栅化直接写成自上而下。**
    //
    // GL 的 framebuffer 首行在底部，所以不翻的话这张纹理是自下而上的，而
    // host / Metal / 上传出来的纹理都是自上而下——`ImageDescriptor` 里没有表达
    // 行序的字段，于是同一个 `ImageSurface` 在两个域上含义不同（D-8）。便利入口
    // 读回时翻一次就看不出来，但 `ComputeProviding` 交出去的是**纹理本身**：
    // 混合域的计划上（GLES 光栅 → host AI → GLES 柱面）下一步会把它读反。
    // 板子上实测：与旧实现的 PSNR 15.7 dB（同一条链压到 host 上是 32.6 dB）。
    gl_Position = vec4(in_position.x, -in_position.y, in_position.zw);
}
)GLSL";

constexpr const char* kPanoRectFragment = R"GLSL(#version 310 es
precision highp float;
precision highp sampler2D;
in vec2 v_master_uv;
in vec2 v_slave_uv;
layout(location = 0) out vec4 out_upper;
layout(location = 1) out vec4 out_lower;
uniform highp sampler2D master_texture;
uniform highp sampler2D slave_texture;
uniform highp sampler2D master_mask;
uniform highp sampler2D slave_mask;

bool validUv(vec2 uv) {
    return !any(isinf(uv)) && !any(isnan(uv)) &&
           all(greaterThanEqual(uv, vec2(0.0))) &&
           all(lessThanEqual(uv, vec2(1.0)));
}

void main() {
    out_upper = vec4(0.0);
    out_lower = vec4(0.0);
    if (validUv(v_slave_uv)) {
        vec4 raw = texture(slave_texture, v_slave_uv);
        float alpha = texture(slave_mask, v_slave_uv).r;
        out_upper = vec4(raw.rgb, alpha);
    }
    if (validUv(v_master_uv)) {
        vec4 raw = texture(master_texture, v_master_uv);
        float alpha = texture(master_mask, v_master_uv).r;
        out_lower = vec4(raw.rgb, alpha);
    }
}
)GLSL";

}  // namespace

Status PanoRectGeometry::validate() const {
    if (outputWidth == 0 || outputHeight == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "PanoRect 的输出尺寸为空");
    }
    if (rowCount == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "PanoRect 的行数为零");
    }
    // firstRow + rowCount 必须落在全幅内，而且不能溢出。
    if (firstRow > outputHeight || rowCount > outputHeight - firstRow) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "PanoRect 的行区间超出输出高度");
    }
    constexpr std::size_t kMaximum =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    if (outputWidth > kMaximum || outputHeight > kMaximum) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "PanoRect 的输出尺寸超出 viewport 的 int32 范围");
    }
    return {};
}

Result<PanoRectTargets> encodePanoRect(GlesContext& context,
                                       GlesResourceCache& cache,
                                       GlesMeshSlot& meshSlot,
                                       const WarpMeshView& mesh,
                                       const WarpMaskPair& masks,
                                       const PanoRectGeometry& geometry,
                                       const PanoRectInputs& inputs,
                                       const std::string& slotPrefix) {
    const GlUint masterTexture = inputs.master;
    const GlUint slaveTexture = inputs.slave;
    if (masterTexture == 0 || slaveTexture == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "PanoRect 缺少两眼输入纹理");
    }
    if (inputs.external != (inputs.masterImage != nullptr) ||
        inputs.external != (inputs.slaveImage != nullptr)) {
        // external 与两个描述必须同时有或同时无。只给一半意味着调用方把两条
        // 路径搞混了，而混用的后果是采样到错误的坐标系且不报错。
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "外部输入必须同时给出两眼的 DMA-BUF 描述");
    }
    if (Status ok = geometry.validate(); !ok) return std::move(ok).error();
    if (Status ok = masks.validate(); !ok) return std::move(ok).error();
    if (Status current = context.makeCurrent(); !current) {
        return std::move(current).error();
    }
    // 两眼输入是 DMA-BUF 导入的 YUV / AFBC 时，采样器类型不同，要用改写出来的
    // 那份源码与**另一个** program 名——同名不同源会被 program 缓存拒绝，那正是
    // 它该做的：两份源码必须是两个 program。
    std::string externalFragment;
    if (inputs.external) {
        if (!externalSamplingSupported(context.api())) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "外部纹理输入需要 GL_OES_EGL_image_external_essl3");
        }
        auto rewritten = externalSamplingSource(kPanoRectFragment);
        if (!rewritten) return std::move(rewritten).error();
        externalFragment = std::move(rewritten).value();
    }
    auto program = context.renderProgram(
        inputs.external ? kExternalProgramName : kProgramName, kPanoRectVertex,
        inputs.external ? externalFragment.c_str() : kPanoRectFragment);
    if (!program) return std::move(program).error();

    const GlApi& api = context.api();
    // **遵守描述里的编码方式。**
    //
    // 旧的 GLES 后端从来不读这个标志（`srgb_sampling` 在 `src/gpu_compute_gles.cpp`
    // 里一次都没出现），一律用 SRGB8_ALPHA8；而 Metal 后端与 CPU 光栅器都遵守它。
    // 把它置为 false 的恰恰是 1.2.11 的两个遮罩加载器，也就是本项目的主路径——
    // 所以 Linux 上的 1.2.11 遮罩一直在被当作 sRGB 采样。三条路径里只有 GLES
    // 是例外。
    //
    // **2026-09-12 两条路一起改正**（behavior-baseline 第 4 节第 4 条 / D-5）。
    // 此前这里刻意复现那个缺陷（一个 `forceSrgb` lambda），理由是"修了 Linux 的
    // 输出会变，而端到端对拍正钉着那个输出"——现在那次变更连着它的新基线一起记下来了。
    auto masterMask = cache.maskTexture(slotPrefix + ".master_mask", masks.master);
    if (!masterMask) return std::move(masterMask).error();
    auto slaveMask = cache.maskTexture(slotPrefix + ".slave_mask", masks.slave);
    if (!slaveMask) return std::move(slaveMask).error();

    const TextureDescriptor targetDescriptor{kGlRgba8, geometry.outputWidth,
                                             geometry.rowCount, false};
    auto upper = cache.texture(slotPrefix + ".upper", targetDescriptor);
    if (!upper) return std::move(upper).error();
    auto lower = cache.texture(slotPrefix + ".lower", targetDescriptor);
    if (!lower) return std::move(lower).error();

    if (Status ok = meshSlot.upload(mesh, false); !ok) return std::move(ok).error();

    PanoRectBindings bindings;
    bindings.masterTexture = masterTexture;
    bindings.slaveTexture = slaveTexture;
    bindings.masterMask = masterMask.value();
    bindings.slaveMask = slaveMask.value();
    bindings.upper = upper.value().object;
    bindings.lower = lower.value().object;
    auto framebuffer = cache.framebuffer(slotPrefix + ".render");
    if (!framebuffer) return std::move(framebuffer).error();
    bindings.framebuffer = framebuffer.value();
    bindings.external = inputs.external;
    bindings.masterImage = inputs.masterImage;
    bindings.slaveImage = inputs.slaveImage;
    if (Status ok = encodePanoRectInto(context, meshSlot, bindings, geometry);
        !ok) {
        return std::move(ok).error();
    }
    return PanoRectTargets{upper.value().object, lower.value().object};
}

Status PanoRectBindings::validate() const {
    // 逐个点名，不写成一个"有没有 0"的循环：漏了哪一样，诊断要说得出是哪一样。
    const std::pair<GlUint, const char*> slots[] = {
        {masterTexture, "master 原图"}, {slaveTexture, "slave 原图"},
        {masterMask, "master 遮罩"},   {slaveMask, "slave 遮罩"},
        {upper, "upper 渲染目标"},      {lower, "lower 渲染目标"},
        {framebuffer, "双 MRT 的 framebuffer"},
    };
    for (const auto& slot : slots) {
        if (slot.first == 0U) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             std::string{"PanoRect 缺少"} + slot.second);
        }
    }
    // external 与两个描述必须同时有或同时无。只给一半意味着调用方把两条路径
    // 搞混了，而混用的后果是采样到错误的坐标系且不报错。
    if (external != (masterImage != nullptr) ||
        external != (slaveImage != nullptr)) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "外部输入必须同时给出两眼的 DMA-BUF 描述");
    }
    return success();
}

Status encodePanoRectInto(GlesContext& context, GlesMeshSlot& meshSlot,
                          const PanoRectBindings& bindings,
                          const PanoRectGeometry& geometry) {
    if (Status ok = bindings.validate(); !ok) return ok;
    if (Status ok = geometry.validate(); !ok) return ok;
    if (Status current = context.makeCurrent(); !current) {
        return std::move(current).error();
    }

    std::string externalFragment;
    if (bindings.external) {
        if (!externalSamplingSupported(context.api())) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "外部纹理输入需要 GL_OES_EGL_image_external_essl3");
        }
        auto rewritten = externalSamplingSource(kPanoRectFragment);
        if (!rewritten) return std::move(rewritten).error();
        externalFragment = std::move(rewritten).value();
    }
    auto program = context.renderProgram(
        bindings.external ? kExternalProgramName : kProgramName, kPanoRectVertex,
        bindings.external ? externalFragment.c_str() : kPanoRectFragment);
    if (!program) return std::move(program).error();

    const GlApi& api = context.api();
    api.glBindFramebuffer(kGlFramebuffer, bindings.framebuffer);
    api.glFramebufferTexture2D(kGlFramebuffer, kGlColorAttachment0, kGlTexture2d,
                               bindings.upper, 0);
    api.glFramebufferTexture2D(kGlFramebuffer, kGlColorAttachment1, kGlTexture2d,
                               bindings.lower, 0);
    const GlEnum drawBuffers[] = {kGlColorAttachment0, kGlColorAttachment1};
    api.glDrawBuffers(2, drawBuffers);
    if (api.glCheckFramebufferStatus(kGlFramebuffer) != kGlFramebufferComplete) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "PanoRect 双 MRT 渲染目标不完整");
    }

    api.glDisable(kGlDepthTest);
    api.glDisable(kGlBlend);
    api.glDisable(kGlCullFace);
    // 顶点着色器已经把 y 翻过来了（见那一段），所以 viewport 原点与 Metal
    // **一字不差**：(0, -firstRow) 把全幅第 firstRow 行落到 attachment 的第 0 行。
    // 翻之前这里是 -(outputHeight - firstRow - rowCount)，那是同一件事的镜像写法。
    const GlInt viewportY = -static_cast<GlInt>(geometry.firstRow);
    api.glViewport(0, viewportY, static_cast<GlSizei>(geometry.outputWidth),
                   static_cast<GlSizei>(geometry.outputHeight));
    // 必须清屏：网格只覆盖两路各自的行区间，区间外的像素不会被片元着色器写到。
    api.glClearColor(0.0F, 0.0F, 0.0F, 0.0F);
    api.glClear(kGlColorBufferBit);

    api.glUseProgram(program.value());
    const auto bind = [&](GlUint texture, GlUint unit, GlEnum target) {
        api.glActiveTexture(kGlTexture0 + unit);
        api.glBindTexture(target, texture);
    };
    // 两眼按输入类型绑到不同的 target；遮罩永远是普通 2D 纹理——改写只动了
    // master_texture / slave_texture 两个采样器。
    const GlEnum eyeTarget = bindings.external ? kGlTextureExternalOes : kGlTexture2d;
    bind(bindings.masterTexture, 0U, eyeTarget);
    bind(bindings.slaveTexture, 1U, eyeTarget);
    bind(bindings.masterMask, 2U, kGlTexture2d);
    bind(bindings.slaveMask, 3U, kGlTexture2d);
    if (bindings.external) {
        // 裁剪原点与存储尺寸：EGL 图像覆盖整块存储，导入时没把 crop 告诉驱动。
        if (Status ok = bindExternalSampling(api, program.value(),
                                             kMasterSamplerName,
                                             *bindings.masterImage);
            !ok) {
            return std::move(ok).error();
        }
        if (Status ok = bindExternalSampling(api, program.value(),
                                             kSlaveSamplerName,
                                             *bindings.slaveImage);
            !ok) {
            return std::move(ok).error();
        }
        api.glUseProgram(program.value());
    }
    api.glUniform1i(api.glGetUniformLocation(program.value(), "master_texture"), 0);
    api.glUniform1i(api.glGetUniformLocation(program.value(), "slave_texture"), 1);
    api.glUniform1i(api.glGetUniformLocation(program.value(), "master_mask"), 2);
    api.glUniform1i(api.glGetUniformLocation(program.value(), "slave_mask"), 3);

    api.glDrawElements(kGlTriangleStrip, meshSlot.indexCount(), kGlUnsignedInt,
                       nullptr);
    if (Status ok = checkGlError(api, "PanoRect 绘制"); !ok) {
        return std::move(ok).error();
    }
    api.glMemoryBarrier(kGlFramebufferBarrierBit | kGlTextureFetchBarrierBit);
    return success();
}

Status panoRect(GlesContext& context, GlesResourceCache& cache,
                GlesMeshSlot& meshSlot, const WarpMeshView& mesh,
                const WarpMaskPair& masks, const PanoRectGeometry& geometry,
                const Rgba16FloatSpan& master, const Rgba16FloatSpan& slave,
                std::span<std::uint8_t> upper, std::span<std::uint8_t> lower,
                std::size_t rowStride) {
    if (Status current = context.makeCurrent(); !current) return current;
    const GlApi& api = context.api();
    auto masterTexture =
        uploadRgba16Float(api, cache, "pano_rect.master", master);
    if (!masterTexture) return std::move(masterTexture).error();
    auto slaveTexture = uploadRgba16Float(api, cache, "pano_rect.slave", slave);
    if (!slaveTexture) return std::move(slaveTexture).error();

    auto targets = encodePanoRect(context, cache, meshSlot, mesh, masks, geometry,
                                  PanoRectInputs{masterTexture.value(),
                                                 slaveTexture.value()});
    if (!targets) return std::move(targets).error();

    auto framebuffer = cache.framebuffer("pano_rect.readback");
    if (!framebuffer) return std::move(framebuffer).error();
    // 光栅化产生的纹理首行在底部，读回时翻转。
    // 光栅化现在就写成自上而下，所以读回**不再翻**。
    if (Status ok = readBackBgra8(api, framebuffer.value(), targets.value().upper,
                                  geometry.outputWidth, geometry.rowCount, false,
                                  upper, rowStride);
        !ok) {
        return ok;
    }
    return readBackBgra8(api, framebuffer.value(), targets.value().lower,
                         geometry.outputWidth, geometry.rowCount, false, lower,
                         rowStride);
}

}  // namespace pano::platforms::gles::kernels
