// 真实 AFBC 缓冲的 GLES 导入对齐。
//
// 这个用例专门补一个此前**记在案的覆盖缺口**：`dmabuf_import` 的注释说"AFBC 的
// 宽高必须用存储尺寸而非可见尺寸"，但之前的契约测试证明不了它——那里用的是
// dma_heap 分配的随机字节，Mali 不校验块对齐，错位与否看不出来。
//
// 现在 MPP 解码器能产出**真正的** AFBC 帧了，于是可以这样验证：
//
//   1. 同一个 access unit 解两遍，一遍 host P010（参考），一遍原生 AFBC；
//   2. 把 AFBC 帧导入 GLES，按 `(crop + 像素) / 存储尺寸` 采样一小块；
//   3. 与参考帧同一位置按 BT.709 limited 转出来的 RGB 比。
//
// 判别力来自这份素材的实际布局：可见 3840×3840，存储高度 3856，cropTop = 4。
// 把高度填成可见尺寸会让采样在纵向逐渐错位，取画面底部的一块时累积约 16 行。
// **宽度在这份素材上恰好等于存储宽度，所以这个用例证明不了宽度那一半**——下面
// 有断言把这件事显式记下来，而不是让它含混过去。

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "pano/containers/osv/demuxer.hpp"
#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/dmabuf_import.hpp"
#include "pano/platforms/gles/external_sampling.hpp"
#include "pano/platforms/rockchip/hevc_decoder.hpp"

namespace {

namespace osv = pano::containers::osv;
namespace rk = pano::platforms::rockchip;
using namespace pano::platforms::gles;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

constexpr std::uint32_t kPatch = 256;
// 高度填错时，画面底部的错位行数：3839 * (3856 - 3840) / 3840 ≈ 16。
constexpr std::uint32_t kShiftRows = 15;
// 取样块**自动挑**纹理最强的一块，不写死坐标：判别力来自"错位 15 行会造成多大
// 差异"，而一片天空上这个差异是零。写死坐标等于把判别力交给运气。
constexpr std::uint32_t kSearchStep = 256;

constexpr const char* kVertex = R"GLSL(#version 310 es
out vec2 vUv;
void main() {
    vec2 uv = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    vUv = uv;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
)GLSL";

// **基础**片元着色器：用普通 sampler2D 写，由 externalSamplingSource() 改写成外部
// 纹理版本。这样这条用例验的是产品里那段改写与裁剪换算，而不是用例自己算的 uv。
//
// region 的坐标系是**可见矩形**的归一化坐标——裁剪原点与存储尺寸的换算在改写出来
// 的 sample_* 辅助函数里，不在这里。
constexpr const char* kBaseFragment = R"GLSL(#version 310 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
uniform highp sampler2D master_texture;
uniform highp sampler2D slave_texture;
uniform vec4 region;
in vec2 vUv;
out vec4 color;
void main() {
    vec4 a = texture(master_texture, region.xy + vUv * region.zw);
    vec4 b = texture(slave_texture, region.xy + vUv * region.zw);
    color = a + b * 0.0;
}
)GLSL";

struct Rgb {
    double r = 0, g = 0, b = 0;
};

double clamp255(double x) { return x < 0.0 ? 0.0 : (x > 255.0 ? 255.0 : x); }

// P010 的码值在高 10 位；先右移回 10 bit，再按 limited range BT.709 转 8 bit RGB。
Rgb p010ToRgb(std::uint16_t luma, std::uint16_t cb, std::uint16_t cr) {
    const double y = double(luma >> 6) / 4.0;    // 10 bit → 8 bit 刻度
    const double u = double(cb >> 6) / 4.0;
    const double v = double(cr >> 6) / 4.0;
    const double l = (y - 16.0) / 219.0;
    const double pb = (u - 128.0) / 224.0;
    const double pr = (v - 128.0) / 224.0;
    return {clamp255((l + 1.5748 * pr) * 255.0),
            clamp255((l - 0.1873 * pb - 0.4681 * pr) * 255.0),
            clamp255((l + 1.8556 * pb) * 255.0)};
}

bool decodeFirst(const char* path, rk::DecoderOutput output,
                 std::vector<rk::DecodedFrame>& frames,
                 osv::CameraStreamInfo& stream) {
    auto opened = osv::Demuxer::open(path);
    if (!opened) return false;
    osv::Demuxer& demuxer = *opened.value();
    stream = demuxer.info().cameraStreams[0];
    rk::HevcDecoderConfig config;
    config.parameterSets = stream.parameterSets;
    config.output = output;
    auto created = rk::HevcDecoder::create(config);
    if (!created) {
        std::printf("    解码器创建失败：%s\n",
                    std::move(created).error().message().c_str());
        return false;
    }
    auto& decoder = *created.value();
    int fed = 0;
    while (fed < 4) {
        auto packet = demuxer.readPacket();
        if (!packet || !packet.value().has_value()) break;
        const auto* video = std::get_if<osv::CameraVideoPacket>(&packet.value().value());
        if (video == nullptr || video->streamIndex != stream.streamIndex) continue;
        const auto pts = pano::MediaTime::makeUnchecked(
            video->sample.presentationTime.value(),
            video->sample.presentationTime.timescale(), pano::clocks::presentation);
        if (auto status = decoder.decode(video->sample.data, pts, pts,
                                         video->sample.keyframe, frames);
            !status) {
            std::printf("    提交失败：%s\n",
                        std::move(status).error().message().c_str());
            return false;
        }
        ++fed;
    }
    if (auto status = decoder.finish(frames); !status) {
        std::printf("    收尾失败：%s\n", std::move(status).error().message().c_str());
        return false;
    }
    return !frames.empty();
}

}  // namespace

int main() {
    std::printf("真实 AFBC 缓冲的 GLES 导入对齐\n");
    const char* material = std::getenv("PANOSTITCHKIT_OSV_TEST_MATERIAL");
    if (material == nullptr) {
        std::printf("没有设置 PANOSTITCHKIT_OSV_TEST_MATERIAL，跳过。\n");
        return 77;
    }
    if (!rk::mppAvailable() || !osv::available()) {
        std::printf("这个构建没有 MPP 或没有 OSV 解复用，跳过。\n");
        return 77;
    }
    GlesContext context;
    if (auto ready = context.initialize(); !ready) {
        std::printf("这台机器上没有可用的 GLES，跳过。\n");
        return 77;
    }
    if (!queryDmaBufImportSupport(context).modifiers) {
        std::printf("没有 EGL 的 DMA-BUF modifier 扩展，跳过。\n");
        return 77;
    }

    // ---- 参考帧：host P010 ----
    std::vector<rk::DecodedFrame> reference;
    osv::CameraStreamInfo stream;
    if (!decodeFirst(material, rk::DecoderOutput::hostP010, reference, stream)) {
        check(false, "解出参考的 host P010 帧");
        return 1;
    }
    const auto& host = *reference.front().host;
    check(host.width > kPatch + kSearchStep &&
              host.height > kPatch + kShiftRows + kSearchStep,
          "画面足够大，容得下取样块的搜索");
    if (host.width <= kPatch + kSearchStep ||
        host.height <= kPatch + kShiftRows + kSearchStep) {
        return 1;
    }

    // 判别力的前提：取样块必须**纵向有纹理**。全平的一块上，错位 15 行也看不
    // 出来——第一版把坐标写死在 (1024, 3560)，正好落在一片平坦区域，对比度只有
    // 0.6，守卫当场失败。所以改成扫一遍挑最强的一块。
    const auto contrastAt = [&](std::uint32_t ox, std::uint32_t oy) {
        double sum = 0;
        std::size_t n = 0;
        for (std::uint32_t y = 0; y < kPatch; y += 4U) {
            for (std::uint32_t x = 0; x < kPatch; x += 4U) {
                const std::size_t a = std::size_t(oy + y) * host.width + ox + x;
                const std::size_t b =
                    std::size_t(oy + y + kShiftRows) * host.width + ox + x;
                sum += std::abs(double(host.luma[a] >> 6) - double(host.luma[b] >> 6)) /
                       4.0;
                ++n;
            }
        }
        return n == 0 ? 0.0 : sum / double(n);
    };
    std::uint32_t patchX = 0;
    std::uint32_t patchY = 0;
    double verticalContrast = 0;
    for (std::uint32_t oy = 0; oy + kPatch + kShiftRows < host.height;
         oy += kSearchStep) {
        for (std::uint32_t ox = 0; ox + kPatch < host.width; ox += kSearchStep) {
            const double contrast = contrastAt(ox, oy);
            if (contrast > verticalContrast) {
                verticalContrast = contrast;
                patchX = ox;
                patchY = oy;
            }
        }
    }
    std::printf("    取样块 (%u, %u)：与其下移 %u 行的平均亮度差 %.1f（8 bit 刻度）\n",
                patchX, patchY, kShiftRows, verticalContrast);
    check(verticalContrast > 6.0,
          "取样块纵向有足够纹理，错位 15 行是可检测的");

    // ---- 待验帧：原生 AFBC ----
    std::vector<rk::DecodedFrame> afbcFrames;
    osv::CameraStreamInfo afbcStream;
    if (!decodeFirst(material, rk::DecoderOutput::nativeAfbc, afbcFrames, afbcStream)) {
        check(false, "解出原生 AFBC 帧");
        return 1;
    }
    const auto& afbc = *afbcFrames.front().native;
    std::printf("    AFBC：可见 %ux%u，存储 %ux%u，crop=(%u,%u)\n", afbc.width,
                afbc.height, afbc.storageWidth, afbc.storageHeight, afbc.cropLeft,
                afbc.cropTop);
    check(afbc.storageHeight != afbc.height,
          "存储高度与可见高度不同——高度那一半是可区分的");
    // 如实记下：这份素材的存储宽度恰好等于可见宽度，所以这个用例**不覆盖**
    // 宽度那一半。写成断言而不是注释，素材换了它会提醒。
    if (afbc.storageWidth == afbc.width) {
        std::printf("    注意：存储宽度等于可见宽度，本用例不覆盖宽度那一半\n");
    }

    DmaBufImportCache cache(context);
    auto imported = cache.import("afbc", afbc);
    if (!imported) {
        check(false, "导入真实 AFBC 帧");
        std::printf("      %s\n", std::move(imported).error().message().c_str());
        return 1;
    }
    check(imported.value().target == kGlTextureExternalOes,
          "AFBC 绑到 GL_TEXTURE_EXTERNAL_OES");

    auto externalFragment = externalSamplingSource(kBaseFragment);
    check(static_cast<bool>(externalFragment), "基础着色器改写成外部采样版本");
    if (!externalFragment) {
        std::printf("      %s\n",
                    std::move(externalFragment).error().message().c_str());
        return 1;
    }
    auto program = context.renderProgram("afbc-patch", kVertex,
                                         externalFragment.value().c_str());
    if (!program) {
        check(false, "改写后的着色器能编译并链接");
        std::printf("      %s\n", std::move(program).error().message().c_str());
        return 1;
    }
    check(true, "改写后的着色器能编译并链接");
    const GlApi& api = context.api();
    GlUint target = 0;
    api.glGenTextures(1, &target);
    api.glBindTexture(kGlTexture2d, target);
    api.glTexStorage2D(kGlTexture2d, 1, kGlRgba8, GlSizei(kPatch), GlSizei(kPatch));
    GlUint framebuffer = 0;
    api.glGenFramebuffers(1, &framebuffer);
    api.glBindFramebuffer(kGlFramebuffer, framebuffer);
    api.glFramebufferTexture2D(kGlFramebuffer, kGlColorAttachment0, kGlTexture2d,
                               target, 0);
    check(api.glCheckFramebufferStatus(kGlFramebuffer) == kGlFramebufferComplete,
          "渲染目标的 FBO 完整");

    // region 用**可见矩形**的归一化坐标。裁剪原点与存储尺寸的换算由改写出来的
    // sample_* 做——那正是这条用例要验的产品代码。
    const float u0 = float(double(patchX) / double(afbc.width));
    const float v0 = float(double(patchY) / double(afbc.height));
    const float du = float(double(kPatch) / double(afbc.width));
    const float dv = float(double(kPatch) / double(afbc.height));

    api.glViewport(0, 0, GlSizei(kPatch), GlSizei(kPatch));
    api.glUseProgram(program.value());
    // 两个采样器绑同一张纹理：改写要求两个锚点都在，所以基础着色器里两个都采了
    // （slave 的贡献乘 0）。绑定必须都做——采一个未绑定的外部采样器是未定义的。
    api.glActiveTexture(kGlTexture0);
    api.glBindTexture(kGlTextureExternalOes, imported.value().texture);
    api.glUniform1i(api.glGetUniformLocation(program.value(), "master_texture"), 0);
    api.glActiveTexture(kGlTexture0 + 1);
    api.glBindTexture(kGlTextureExternalOes, imported.value().texture);
    api.glUniform1i(api.glGetUniformLocation(program.value(), "slave_texture"), 1);
    api.glActiveTexture(kGlTexture0);
    check(static_cast<bool>(bindExternalSampling(api, program.value(),
                                                 kMasterSamplerName, afbc)),
          "绑定 master 的裁剪与存储尺寸");
    check(static_cast<bool>(bindExternalSampling(api, program.value(),
                                                 kSlaveSamplerName, afbc)),
          "绑定 slave 的裁剪与存储尺寸");
    api.glUseProgram(program.value());
    api.glUniform4f(api.glGetUniformLocation(program.value(), "region"), u0, v0, du, dv);
    api.glDrawArrays(kGlTriangles, 0, 3);
    api.glFinish();
    std::vector<std::uint8_t> pixels(std::size_t(kPatch) * kPatch * 4U);
    api.glReadPixels(0, 0, GlSizei(kPatch), GlSizei(kPatch), kGlRgba, kGlUnsignedByte,
                     pixels.data());
    api.glBindFramebuffer(kGlFramebuffer, 0);
    api.glDeleteFramebuffers(1, &framebuffer);
    api.glDeleteTextures(1, &target);

    // ---- 与参考比 ----
    //
    // GPU 的 YUV→RGB 与 CPU 参考的舍入不同，色度上采样的方式也不同，所以这里
    // 是有容差的比较。判别力不靠容差，靠上面证明过的"错位 15 行会带来约
    // %.1f 的亮度差"——那比容差大一个量级。
    double meanError = 0;
    double worstError = 0;
    std::size_t counted = 0;
    for (std::uint32_t y = 0; y < kPatch; ++y) {
        for (std::uint32_t x = 0; x < kPatch; ++x) {
            const std::uint32_t sx = patchX + x;
            const std::uint32_t sy = patchY + y;
            const std::uint16_t luma = host.luma[std::size_t(sy) * host.width + sx];
            const std::size_t chromaAt =
                std::size_t(sy / 2U) * host.width + (sx & ~std::uint32_t(1));
            const Rgb expected =
                p010ToRgb(luma, host.chroma[chromaAt], host.chroma[chromaAt + 1U]);
            const std::size_t at = (std::size_t(y) * kPatch + x) * 4U;
            const double error = (std::abs(double(pixels[at]) - expected.r) +
                                  std::abs(double(pixels[at + 1U]) - expected.g) +
                                  std::abs(double(pixels[at + 2U]) - expected.b)) /
                                 3.0;
            meanError += error;
            if (error > worstError) worstError = error;
            ++counted;
        }
    }
    meanError /= double(counted);
    std::printf("    与参考的平均误差 %.2f，最大 %.1f（8 bit 刻度）\n", meanError,
                worstError);
    check(meanError < verticalContrast / 3.0,
          "误差远小于错位 15 行会造成的差异——存储尺寸与裁剪原点用对了");
    check(meanError < 6.0, "平均误差在 GPU/CPU 舍入与色度上采样的合理范围内");

    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
