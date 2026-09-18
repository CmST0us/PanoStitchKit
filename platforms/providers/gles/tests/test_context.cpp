// GLES provider 的契约测试。
//
// 这些是**契约测试**而不是逐位对照：上下文与 program 缓存没有数值输出，
// "逐位相同"无从谈起。被验证的是行为契约——没有 GPU 栈时准确拒绝、
// ES 3.1 才算就绪、缓存命中不重编译、同名不同源被拒、重置后可重新初始化。
//
// 在没有 EGL/GLES 的机器上（比如 macOS）整个用例返回 77，被 CTest 记为跳过。
// 那不是失败：provider 能编译、能加载、能给出 unsupported，本身就是它的契约
// 之一，测试在这里验证到的就是这一条。

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "pano/platforms/gles/context.hpp"
#include "pano/interop/dmabuf/heap.hpp"
#include "pano/interop/dmabuf/image.hpp"
#include "pano/platforms/gles/dmabuf_import.hpp"
#include "pano/platforms/gles/resource_cache.hpp"

namespace {

using namespace pano::platforms::gles;

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what);
    if (!ok) ++failures;
}

// 一段最小但真实的 compute shader：写一个 SSBO，确保它能过驱动的编译器。
constexpr const char* kTrivialCompute = R"GLSL(#version 310 es
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Output { uint values[]; };
void main() { values[gl_GlobalInvocationID.x] = gl_GlobalInvocationID.x; }
)GLSL";

constexpr const char* kOtherCompute = R"GLSL(#version 310 es
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Output { uint values[]; };
void main() { values[gl_GlobalInvocationID.x] = gl_GlobalInvocationID.x + 1u; }
)GLSL";

constexpr const char* kBrokenCompute = R"GLSL(#version 310 es
layout(local_size_x = 1) in;
void main() { this is not glsl }
)GLSL";

void testUninitializedIsRejected() {
    std::printf("未初始化的上下文\n");
    GlesContext context;
    check(context.state() == ContextState::idle, "初始状态是 idle");
    check(context.cachedProgramCount() == 0, "没有缓存的 program");
    auto program = context.computeProgram("trivial", kTrivialCompute);
    check(!program, "未初始化时编译 program 被拒绝");
    check(!context.makeCurrent(), "未初始化时 makeCurrent 被拒绝");
    check(!context.cachedProgram("trivial"), "查不存在的名字被拒绝");
}

void testLifecycle(GlesContext& context) {
    std::printf("生命周期与设备信息\n");
    check(context.state() == ContextState::ready, "初始化后状态是 ready");
    const DeviceInfo& info = context.deviceInfo();
    check(!info.renderer.empty(), "报告了 renderer 名字");
    check(!info.apiVersion.empty(), "报告了 API 版本");
    check(info.maxTextureSize > 0, "报告了最大纹理尺寸");
    // ES 3.1 必须支持 compute；拿不到这个上限说明上下文其实没到 3.1。
    check(info.maxComputeInvocations > 0, "报告了 compute 工作组上限");
    check(context.makeCurrent().operator bool(), "可以重复 makeCurrent");
    std::printf("    renderer=%s  version=%s  软件光栅=%s\n",
                info.renderer.c_str(), info.apiVersion.c_str(),
                info.softwareRasterizer ? "是" : "否");
}

void testProgramCache(GlesContext& context) {
    std::printf("program 缓存\n");
    auto first = context.computeProgram("trivial", kTrivialCompute);
    check(first.operator bool(), "compute program 编译成功");
    if (!first) return;
    check(context.cachedProgramCount() == 1, "缓存里有一个 program");

    auto again = context.computeProgram("trivial", kTrivialCompute);
    check(again.operator bool() && again.value() == first.value(),
          "同名同源返回同一个 program");
    check(context.cachedProgramCount() == 1, "缓存命中没有新建 program");

    auto cached = context.cachedProgram("trivial");
    check(cached.operator bool() && cached.value() == first.value(),
          "cachedProgram 取到同一个 program");

    // 同名不同源必须被拒绝，而不是静默返回旧的那个。
    auto conflict = context.computeProgram("trivial", kOtherCompute);
    check(!conflict, "同名不同源被拒绝");
    check(context.cachedProgramCount() == 1, "被拒绝后缓存没变");

    auto second = context.computeProgram("other", kOtherCompute);
    check(second.operator bool() && second.value() != first.value(),
          "不同名字得到不同的 program");
    check(context.cachedProgramCount() == 2, "缓存里有两个 program");
}

void testCompilerMessageSurvives(GlesContext& context) {
    std::printf("编译失败的诊断\n");
    auto broken = context.computeProgram("broken", kBrokenCompute);
    check(!broken, "坏的着色器被拒绝");
    if (broken) return;
    const std::string message = std::move(broken).error().message();
    check(message.find("broken") != std::string::npos, "诊断里带着 program 名字");
    // 驱动编译器的原话必须带出来，否则调用方只能对着"编译失败"猜。
    check(message.size() > std::string("着色器 broken 编译失败: ").size(),
          "诊断里带着编译器的原始输出");
    check(!context.cachedProgram("broken"), "失败的 program 没有进缓存");
}

void testResetAndReinitialize(GlesContext& context) {
    std::printf("重置与重新初始化\n");
    context.reset();
    check(context.state() == ContextState::idle, "重置后回到 idle");
    check(context.cachedProgramCount() == 0, "重置后缓存清空");
    check(!context.makeCurrent(), "重置后 makeCurrent 被拒绝");

    check(context.initialize().operator bool(), "可以重新初始化");
    check(context.state() == ContextState::ready, "重新初始化后是 ready");
    check(context.cachedProgramCount() == 0, "重新初始化后缓存仍是空的");
    auto program = context.computeProgram("trivial", kTrivialCompute);
    check(program.operator bool(), "重新初始化后可以再编译");
}


void testResourceCacheReuseRules(GlesContext& context) {
    std::printf("资源缓存的复用规则\n");
    GlesResourceCache cache(context.api());
    check(cache.textureCount() == 0, "初始没有纹理");

    const TextureDescriptor base{kGlRgba16f, 64, 32, true};
    auto first = cache.texture("stage.input", base);
    check(first.operator bool(), "建出了纹理");
    if (!first) return;
    check(first.value().rebuilt, "第一次取用是新建");
    check(first.value().generation == 1, "世代号从 1 开始");

    auto same = cache.texture("stage.input", base);
    check(same.operator bool() && same.value().object == first.value().object,
          "描述符一致时复用同一张纹理");
    check(same.operator bool() && !same.value().rebuilt, "复用时不报告重建");
    check(same.operator bool() && same.value().generation == 1, "复用时世代号不变");
    check(cache.textureCount() == 1, "复用没有新增槽");

    // 尺寸变了必须重建：glTexStorage2D 是不可变存储，改不了尺寸；
    // 更大的纹理也不能当小纹理用，采样坐标会错。
    auto resized = cache.texture("stage.input", TextureDescriptor{kGlRgba16f, 128, 32, true});
    check(resized.operator bool() && resized.value().rebuilt, "尺寸变化触发重建");
    check(resized.operator bool() && resized.value().generation == 2, "重建后世代号加一");

    // 只有格式变也必须重建——这一条最容易漏，尺寸没变看起来"可以直接用"。
    auto reformatted = cache.texture("stage.input", TextureDescriptor{kGlRgba8, 128, 32, true});
    check(reformatted.operator bool() && reformatted.value().rebuilt,
          "仅格式变化也触发重建");
    check(reformatted.operator bool() && reformatted.value().generation == 3,
          "格式重建同样推进世代号");

    // 只有滤波方式变也要重建：整数格式用线性插值会把索引插成中间值。
    auto refiltered = cache.texture("stage.input", TextureDescriptor{kGlRgba8, 128, 32, false});
    check(refiltered.operator bool() && refiltered.value().rebuilt,
          "仅滤波方式变化也触发重建");

    check(!cache.texture("stage.zero", TextureDescriptor{kGlRgba16f, 0, 32, true}),
          "零尺寸被拒绝");
    check(!cache.texture("stage.zero", TextureDescriptor{0, 16, 32, true}),
          "零格式被拒绝");

    std::printf("缓冲与帧缓冲\n");
    auto fb = cache.framebuffer("readback");
    check(fb.operator bool() && fb.value() != 0, "建出了 framebuffer");
    auto fbAgain = cache.framebuffer("readback");
    check(fbAgain.operator bool() && fbAgain.value() == fb.value(),
          "framebuffer 一直复用同一个");
    check(cache.framebufferCount() == 1, "framebuffer 只有一个槽");

    auto small = cache.buffer("params", kGlShaderStorageBuffer, 256);
    check(small.operator bool() && small.value() != 0, "建出了缓冲");
    // 缓冲的规则与纹理相反：够大就用，不因为请求变小而重建。
    auto smaller = cache.buffer("params", kGlShaderStorageBuffer, 64);
    check(smaller.operator bool() && smaller.value() == small.value(),
          "请求变小时缓冲不重建");
    check(!cache.buffer("params", kGlShaderStorageBuffer, 0), "零长度被拒绝");

    const std::uint32_t payload[4] = {1, 2, 3, 4};
    check(cache.uploadBuffer("params", kGlShaderStorageBuffer, payload,
                             sizeof(payload)).operator bool(),
          "可以上传到缓冲");
    check(!cache.uploadBuffer("params", kGlShaderStorageBuffer, nullptr, 16),
          "空指针上传被拒绝");
    check(!cache.uploadBuffer("params", kGlShaderStorageBuffer, payload, 0),
          "零长度上传被拒绝");

    cache.clear();
    check(cache.textureCount() == 0 && cache.framebufferCount() == 0 &&
              cache.bufferCount() == 0,
          "clear 之后三类资源都空了");
}

void testResourceCacheWithoutApiIsRejected() {
    std::printf("没有入口表时的资源缓存\n");
    GlApi unloaded;
    GlesResourceCache cache(unloaded);
    check(!cache.texture("x", TextureDescriptor{kGlRgba8, 8, 8, false}),
          "未加载入口表时取纹理被拒绝");
    check(!cache.framebuffer("x"), "未加载入口表时取 framebuffer 被拒绝");
    check(!cache.buffer("x", kGlArrayBuffer, 16), "未加载入口表时取缓冲被拒绝");
}


void testDmaBufImportRejections(GlesContext& context) {
    std::printf("DMA-BUF 导入的拒绝路径\n");
    const DmaBufImportSupport support = queryDmaBufImportSupport(context);
    std::printf("    基础导入=%s  modifier 扩展=%s\n",
                support.basicImport ? "有" : "无", support.modifiers ? "有" : "无");

    DmaBufImportCache cache(context);
    pano::interop::dmabuf::Image image;  // 默认构造：fd 为 -1、没有 lease
    check(!cache.import("probe", image), "非法的 DMA-BUF 描述被拒绝");

    // 容量为零：缓存无处存放导入结果，必须在碰 EGL 之前失败。
    DmaBufImportCache::Options zeroCapacity;
    zeroCapacity.capacity = 0;
    check(!cache.import("probe", image, zeroCapacity), "容量为零被拒绝");

    check(cache.importCount() == 0 && cache.hitCount() == 0,
          "被拒绝的调用不计入导入或命中");

    // 这里钉住的是"描述不合法就不碰 EGL"，以及支持查询的两级结构——AFBC 缺
    // modifier 时必须明确拒绝，而不是退化成线性（那会得到一张错位的图）。
    // 属性表本身的正确性由 testDmaBufRoundTrip* 用真实分配验证。
}

// —— 真实 DMA-BUF 的导入往返 ——
//
// 上面的拒绝路径只走到进 EGL 之前的守卫。`makeAttributes()` 里那几个数——fourcc
// 的字节序、pitch、色度平面偏移、AFBC 的 modifier 与存储尺寸——填错了 EGL
// **不会报错**，只会给出一张错位或错色的图。唯一能钉住它们的办法是真分配一块、
// 填已知内容、导入、读回来逐字节比。
//
// 板子上有 /dev/dma_heap，所以这件事在这一层就能做，不必推给集成测试。

namespace dmabuf = pano::interop::dmabuf;

// 故意选 50：RGBA8 的行长 200 字节，而跨度会被对齐到 256。跨度≠行长时，把
// pitch 填成 width*4 会让每一行错位——填成 stride 才对。宽度取 64 的倍数的话
// 这两者相等，整条属性就测不出来了。
constexpr std::uint32_t kProbeWidth = 50;
// 34 不是 16 的倍数，storageHeight 会是 48。色度平面偏移必须用 storageHeight，
// 用 height 会落进亮度平面的补齐行里——下面正是靠这一点区分对错。
constexpr std::uint32_t kProbeHeight = 34;

std::uint8_t rgbaPattern(std::uint32_t x, std::uint32_t y, std::uint32_t channel) {
    return static_cast<std::uint8_t>((x * 7U + y * 31U + channel * 97U + 5U) & 0xFFU);
}

bool hasGlExtension(const GlApi& api, const char* name) {
    const GlUbyte* extensions = api.glGetString(kGlExtensions);
    return extensions != nullptr &&
           std::strstr(reinterpret_cast<const char*>(extensions), name) != nullptr;
}

// 把一张纹理挂到 FBO 上读回 RGBA8。返回空表示 FBO 不完整。
std::vector<std::uint8_t> readBackTexture(const GlApi& api, GlUint texture,
                                          std::uint32_t width,
                                          std::uint32_t height) {
    GlUint framebuffer = 0;
    api.glGenFramebuffers(1, &framebuffer);
    api.glBindFramebuffer(kGlFramebuffer, framebuffer);
    api.glFramebufferTexture2D(kGlFramebuffer, kGlColorAttachment0, kGlTexture2d,
                               texture, 0);
    std::vector<std::uint8_t> pixels;
    if (api.glCheckFramebufferStatus(kGlFramebuffer) == kGlFramebufferComplete) {
        pixels.resize(std::size_t(width) * height * 4U);
        api.glReadPixels(0, 0, GlSizei(width), GlSizei(height), kGlRgba,
                         kGlUnsignedByte, pixels.data());
    }
    api.glBindFramebuffer(kGlFramebuffer, 0);
    api.glDeleteFramebuffers(1, &framebuffer);
    return pixels;
}

void testDmaBufRoundTripRgba8(GlesContext& context) {
    std::printf("DMA-BUF 往返：RGBA8 直接回读\n");
    auto allocated = dmabuf::allocateFromHeap(kProbeWidth, kProbeHeight,
                                              dmabuf::PixelFormat::rgba8);
    if (!allocated) {
        check(false, "分配 RGBA8 DMA-BUF");
        return;
    }
    const dmabuf::Image& image = allocated.value();
    check(image.strideBytes == 256U && image.strideBytes != kProbeWidth * 4U,
          "跨度被对齐到 256，与行长 200 不同——pitch 属性是可区分的");

    {
        auto mapping = dmabuf::HeapMapping::map(image);
        if (!mapping) {
            check(false, "映射 RGBA8 DMA-BUF");
            return;
        }
        (void)mapping.value().beginCpuAccess();
        // 先把整块填成一个显眼的标记值：跨度或高度填错时，读回来的就是它。
        std::memset(mapping.value().data(), 0xA5, image.sizeBytes);
        for (std::uint32_t y = 0; y < kProbeHeight; ++y) {
            std::uint8_t* row = mapping.value().data() + std::size_t(y) * image.strideBytes;
            for (std::uint32_t x = 0; x < kProbeWidth; ++x) {
                for (std::uint32_t c = 0; c < 4U; ++c) row[x * 4U + c] = rgbaPattern(x, y, c);
            }
        }
        (void)mapping.value().endCpuAccess();
    }

    DmaBufImportCache cache(context);
    auto imported = cache.import("rgba", image);
    if (!imported) {
        check(false, "导入 RGBA8 DMA-BUF");
        std::printf("      %s\n", std::move(imported).error().message().c_str());
        return;
    }
    check(imported.value().imported, "第一次调用真的做了导入");
    check(imported.value().target == kGlTexture2d, "RGBA8 绑到 GL_TEXTURE_2D");

    const GlApi& api = context.api();
    const std::vector<std::uint8_t> pixels =
        readBackTexture(api, imported.value().texture, kProbeWidth, kProbeHeight);
    if (pixels.empty()) {
        check(false, "导入的纹理可以挂到 FBO 上读回");
        return;
    }

    // 同时统计"直读"与"上下翻转"两种解释的吻合数。只断言直读——但把翻转也算
    // 出来，是因为行序错误在别处咬过一次（AI resample 的 imageStore 翻转）。
    std::size_t direct = 0;
    std::size_t flipped = 0;
    std::size_t marker = 0;
    const std::size_t total = std::size_t(kProbeWidth) * kProbeHeight * 4U;
    for (std::uint32_t y = 0; y < kProbeHeight; ++y) {
        for (std::uint32_t x = 0; x < kProbeWidth; ++x) {
            for (std::uint32_t c = 0; c < 4U; ++c) {
                const std::uint8_t expected = rgbaPattern(x, y, c);
                if (pixels[(std::size_t(y) * kProbeWidth + x) * 4U + c] == expected) ++direct;
                const std::size_t mirrored =
                    (std::size_t(kProbeHeight - 1U - y) * kProbeWidth + x) * 4U + c;
                if (pixels[mirrored] == expected) ++flipped;
                if (pixels[(std::size_t(y) * kProbeWidth + x) * 4U + c] == 0xA5U) ++marker;
            }
        }
    }
    if (direct != total) {
        std::printf("      直读吻合 %zu/%zu，翻转吻合 %zu，读到标记值 %zu\n",
                    direct, total, flipped, marker);
    }
    check(direct == total, "回读与写入的内容逐字节相同");
    // 非空洞性：图案必须真的有变化，否则"全都相等"可以是两边全零。
    check(rgbaPattern(0, 0, 0) != rgbaPattern(1, 0, 0) &&
              rgbaPattern(0, 0, 0) != rgbaPattern(0, 1, 0),
          "图案沿 x 与 y 都在变化");
}

// 全屏三角形：用 gl_VertexID 生成，不需要顶点缓冲。
constexpr const char* kExternalVertex = R"GLSL(#version 310 es
out vec2 vUv;
void main() {
    vec2 uv = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    vUv = uv;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
)GLSL";

// samplerExternalOES 由驱动做 YUV→RGB。用的是哪一组系数取决于导入时给的
// EGL 提示——这正是下面要验证的事情之一。
constexpr const char* kExternalFragment = R"GLSL(#version 310 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
uniform samplerExternalOES source;
in vec2 vUv;
out vec4 color;
void main() { color = texture(source, vUv); }
)GLSL";

struct Rgb {
    double r = 0, g = 0, b = 0;
};

// limited range YUV→RGB。bt709 为 false 时用 BT.601 的系数。
Rgb convertLimited(double y, double u, double v, bool bt709) {
    const double luma = (y - 16.0) / 219.0;
    const double cb = (u - 128.0) / 224.0;
    const double cr = (v - 128.0) / 224.0;
    const double kr = bt709 ? 1.5748 : 1.402;
    const double kb = bt709 ? 1.8556 : 1.772;
    const double gb = bt709 ? 0.1873 : 0.344136;
    const double gr = bt709 ? 0.4681 : 0.714136;
    const auto clamp255 = [](double x) {
        return x < 0.0 ? 0.0 : (x > 1.0 ? 255.0 : x * 255.0);
    };
    return {clamp255(luma + kr * cr), clamp255(luma - gb * cb - gr * cr),
            clamp255(luma + kb * cb)};
}

double distance(const Rgb& a, const Rgb& b) {
    return std::sqrt((a.r - b.r) * (a.r - b.r) + (a.g - b.g) * (a.g - b.g) +
                     (a.b - b.b) * (a.b - b.b));
}

void testDmaBufRoundTripNv12(GlesContext& context) {
    std::printf("DMA-BUF 往返：NV12 经 external OES 采样\n");
    const GlApi& api = context.api();
    if (!hasGlExtension(api, "GL_OES_EGL_image_external_essl3")) {
        std::printf("    这台机器没有 GL_OES_EGL_image_external_essl3，跳过\n");
        return;
    }

    auto allocated = dmabuf::allocateFromHeap(kProbeWidth, kProbeHeight,
                                              dmabuf::PixelFormat::nv12);
    if (!allocated) {
        check(false, "分配 NV12 DMA-BUF");
        return;
    }
    const dmabuf::Image& image = allocated.value();
    check(image.storageHeight == 48U && image.storageHeight != kProbeHeight,
          "存储高度 48 与可见高度 34 不同——色度偏移是可区分的");

    // 亮度可见行填 128；亮度的**补齐行**填 16。色度平面填 (64, 192)。
    //
    // 色度偏移若误用 height 而非 storageHeight，读到的就是那些补齐行，即
    // (16, 16)——两者转出来的颜色天差地别，所以这个填法本身就是判别式。
    constexpr std::uint8_t kLuma = 128;
    constexpr std::uint8_t kPadding = 16;
    constexpr std::uint8_t kChromaU = 64;
    constexpr std::uint8_t kChromaV = 192;
    {
        auto mapping = dmabuf::HeapMapping::map(image);
        if (!mapping) {
            check(false, "映射 NV12 DMA-BUF");
            return;
        }
        (void)mapping.value().beginCpuAccess();
        std::uint8_t* base = mapping.value().data();
        for (std::uint32_t y = 0; y < image.storageHeight; ++y) {
            std::memset(base + std::size_t(y) * image.strideBytes,
                        y < kProbeHeight ? kLuma : kPadding, image.strideBytes);
        }
        std::uint8_t* chroma =
            base + std::size_t(image.strideBytes) * image.storageHeight;
        for (std::size_t at = 0; at + 1U < std::size_t(image.strideBytes) *
                                               (image.storageHeight / 2U);
             at += 2U) {
            chroma[at] = kChromaU;
            chroma[at + 1U] = kChromaV;
        }
        (void)mapping.value().endCpuAccess();
    }

    DmaBufImportCache cache(context);
    auto imported = cache.import("nv12", image);
    if (!imported) {
        check(false, "导入 NV12 DMA-BUF");
        std::printf("      %s\n", std::move(imported).error().message().c_str());
        return;
    }
    check(imported.value().target == kGlTextureExternalOes,
          "NV12 绑到 GL_TEXTURE_EXTERNAL_OES");

    auto program = context.renderProgram("external-probe", kExternalVertex,
                                         kExternalFragment);
    if (!program) {
        check(false, "编译 external OES 采样 program");
        std::printf("      %s\n", std::move(program).error().message().c_str());
        return;
    }

    GlUint target = 0;
    api.glGenTextures(1, &target);
    api.glBindTexture(kGlTexture2d, target);
    api.glTexStorage2D(kGlTexture2d, 1, kGlRgba8, GlSizei(kProbeWidth),
                       GlSizei(kProbeHeight));
    GlUint framebuffer = 0;
    api.glGenFramebuffers(1, &framebuffer);
    api.glBindFramebuffer(kGlFramebuffer, framebuffer);
    api.glFramebufferTexture2D(kGlFramebuffer, kGlColorAttachment0, kGlTexture2d,
                               target, 0);
    const bool complete =
        api.glCheckFramebufferStatus(kGlFramebuffer) == kGlFramebufferComplete;
    check(complete, "渲染目标的 FBO 完整");
    std::vector<std::uint8_t> pixels;
    if (complete) {
        api.glViewport(0, 0, GlSizei(kProbeWidth), GlSizei(kProbeHeight));
        api.glClearColor(0.0F, 0.0F, 0.0F, 1.0F);
        api.glClear(kGlColorBufferBit);
        api.glUseProgram(program.value());
        api.glActiveTexture(kGlTexture0);
        api.glBindTexture(kGlTextureExternalOes, imported.value().texture);
        api.glUniform1i(api.glGetUniformLocation(program.value(), "source"), 0);
        api.glDrawArrays(kGlTriangles, 0, 3);
        api.glFinish();
        pixels.resize(std::size_t(kProbeWidth) * kProbeHeight * 4U);
        api.glReadPixels(0, 0, GlSizei(kProbeWidth), GlSizei(kProbeHeight), kGlRgba,
                         kGlUnsignedByte, pixels.data());
    }
    api.glBindFramebuffer(kGlFramebuffer, 0);
    api.glDeleteFramebuffers(1, &framebuffer);
    api.glDeleteTextures(1, &target);
    if (pixels.empty()) return;

    // 只看中间一块：边缘上 GL_LINEAR 可能把夹紧后的邻居掺进来。
    Rgb sampled;
    std::size_t counted = 0;
    for (std::uint32_t y = 4; y + 4 < kProbeHeight; ++y) {
        for (std::uint32_t x = 4; x + 4 < kProbeWidth; ++x) {
            const std::size_t at = (std::size_t(y) * kProbeWidth + x) * 4U;
            sampled.r += pixels[at];
            sampled.g += pixels[at + 1U];
            sampled.b += pixels[at + 2U];
            ++counted;
        }
    }
    sampled.r /= double(counted);
    sampled.g /= double(counted);
    sampled.b /= double(counted);

    const Rgb correct709 = convertLimited(kLuma, kChromaU, kChromaV, true);
    const Rgb correct601 = convertLimited(kLuma, kChromaU, kChromaV, false);
    // 色度偏移填错时会读到亮度的补齐行。
    const Rgb wrongOffset = convertLimited(kLuma, kPadding, kPadding, true);
    std::printf("    采样到 (%.1f, %.1f, %.1f)；BT.709=(%.0f, %.0f, %.0f) "
                "BT.601=(%.0f, %.0f, %.0f) 偏移错=(%.0f, %.0f, %.0f)\n",
                sampled.r, sampled.g, sampled.b, correct709.r, correct709.g,
                correct709.b, correct601.r, correct601.g, correct601.b,
                wrongOffset.r, wrongOffset.g, wrongOffset.b);

    // 第一条与驱动用哪组系数无关：色度必须来自色度平面，而不是亮度的补齐行。
    // 两者差得极远，所以这条即使在别的驱动上也成立。
    const double toCorrect =
        std::min(distance(sampled, correct709), distance(sampled, correct601));
    check(toCorrect < distance(sampled, wrongOffset) / 4.0,
          "色度取自色度平面，不是亮度的补齐行");
    // 非空洞性：两个参考点必须真的隔得开，否则上面那条不成立也测不出来。
    check(distance(correct709, wrongOffset) > 80.0,
          "正确与错误偏移的两个参考色可区分");
    // 第二条才是颜色学的断言：EGL 的提示必须被采纳。
    check(distance(sampled, correct709) < distance(sampled, correct601),
          "驱动采纳了 BT.709 的色彩空间提示");
    check(distance(sampled, correct709) < 12.0, "采样结果落在 BT.709 limited 上");
}

void testDmaBufAfbcAndCache(GlesContext& context) {
    std::printf("DMA-BUF：AFBC 导入与缓存行为\n");

    // —— AFBC ——
    //
    // 内容是无意义的字节，所以这里不能断言像素。能断言的只是**属性表被驱动
    // 接受**。反向验证测过这条断言的敏感范围：
    //
    //   modifier 低位 0x41 → 0x42      被拒绝 ✓
    //   pitch 去掉 3/2 的换算            被拒绝 ✓
    //   宽高改用可见尺寸而非存储尺寸        照样接受 ——这一层测不出来
    //
    // 最后一条不是这一层的缺口，而是这一层的**能力边界**：Mali 不校验 AFBC 的
    // 宽高是否块对齐，而这里的字节是随机的，错位与否看不出来。它由
    // `tests/test_afbc_import_alignment.cpp` 用 MPP 解出来的真实 AFBC 帧钉住
    // ——那里把同一帧的 host P010 当参考，用对存储尺寸时平均误差 0.5，改成
    // 可见尺寸后 38。
    auto afbc = dmabuf::allocateFromHeap(kProbeWidth, kProbeHeight,
                                         dmabuf::PixelFormat::afbcYuv420_10bit);
    if (!afbc) {
        check(false, "分配 AFBC 形状的 DMA-BUF");
        return;
    }
    check(afbc.value().storageWidth == 64U && afbc.value().strideBytes == 80U,
          "AFBC 的存储宽度 64、跨度 80（= 64 * 10 / 8）");

    DmaBufImportCache cache(context);
    const DmaBufImportSupport support = queryDmaBufImportSupport(context);
    auto importedAfbc = cache.import("afbc", afbc.value());
    if (support.modifiers) {
        if (!importedAfbc) {
            std::printf("      %s\n",
                        std::move(importedAfbc).error().message().c_str());
        }
        check(static_cast<bool>(importedAfbc), "AFBC 的属性表被 EGL 接受");
        check(importedAfbc && importedAfbc.value().target == kGlTextureExternalOes,
              "AFBC 绑到 GL_TEXTURE_EXTERNAL_OES");
    } else {
        check(!importedAfbc, "没有 modifier 扩展时 AFBC 被拒绝而不是退化成线性");
    }

    // —— 缓存 ——
    auto first = dmabuf::allocateFromHeap(kProbeWidth, kProbeHeight,
                                          dmabuf::PixelFormat::rgba8);
    auto second = dmabuf::allocateFromHeap(kProbeWidth, kProbeHeight,
                                           dmabuf::PixelFormat::rgba8);
    if (!first || !second) {
        check(false, "分配两块 RGBA8 用于缓存验证");
        return;
    }
    // 两块**不同**的分配，描述字段却完全一样。只比布局的缓存会把它们混为一谈。
    check(!dmabuf::sameIdentity(first.value(), second.value()),
          "两块独立分配不是同一个身份");

    DmaBufImportCache slots(context);
    DmaBufImportCache::Options options;
    options.capacity = 2;
    auto a1 = slots.import("pool", first.value(), options);
    check(static_cast<bool>(a1) && a1.value().imported, "第一块：导入");
    auto a2 = slots.import("pool", first.value(), options);
    check(static_cast<bool>(a2) && !a2.value().imported, "同一块再来：命中缓存");
    check(a1 && a2 && a1.value().texture == a2.value().texture,
          "命中返回的是同一张纹理");
    auto b1 = slots.import("pool", second.value(), options);
    check(static_cast<bool>(b1) && b1.value().imported, "另一块：不命中，重新导入");
    check(a1 && b1 && a1.value().texture != b1.value().texture,
          "两块分配得到不同的纹理");
    check(slots.importCount() == 2 && slots.hitCount() == 1 &&
              slots.evictionCount() == 0,
          "容量 2 时两次导入、一次命中、零淘汰");

    // 容量 1：第三块必须挤掉最久未用的那个。
    DmaBufImportCache bounded(context);
    DmaBufImportCache::Options tight;
    tight.capacity = 1;
    (void)bounded.import("pool", first.value(), tight);
    (void)bounded.import("pool", second.value(), tight);
    check(bounded.evictionCount() == 1, "容量 1 时第二次导入触发淘汰");
    auto back = bounded.import("pool", first.value(), tight);
    check(static_cast<bool>(back) && back.value().imported,
          "被淘汰的那块需要重新导入");
    check(bounded.hitCount() == 0, "容量 1 且轮换访问时缓存一次都没命中");

    // 槽是分开的：同一块分配在两个槽里各导入一次，互不命中。
    DmaBufImportCache split(context);
    (void)split.import("left", first.value());
    auto right = split.import("right", first.value());
    check(static_cast<bool>(right) && right.value().imported,
          "不同槽名不共享导入结果");
    check(split.slotCount() == 2, "两个槽各自存在");

    // retainAllocation：缓存自己 dup 一份 fd，放掉 lease，仍按分配身份命中。
    DmaBufImportCache retained(context);
    DmaBufImportCache::Options retain;
    retain.retainAllocation = true;
    auto r1 = retained.import("retained", first.value(), retain);
    check(static_cast<bool>(r1) && r1.value().imported, "retain 模式：首次导入");
    auto r2 = retained.import("retained", first.value(), retain);
    check(static_cast<bool>(r2) && !r2.value().imported,
          "retain 模式：按分配身份命中");
    auto r3 = retained.import("retained", second.value(), retain);
    check(static_cast<bool>(r3) && r3.value().imported,
          "retain 模式：另一块分配不误命中");
}

}  // namespace

int main() {
    testUninitializedIsRejected();
    testResourceCacheWithoutApiIsRejected();

    GlesContext context;
    if (pano::Status ready = context.initialize(); !ready) {
        std::printf("\n这台机器上没有可用的 GLES：%s\n",
                    std::move(ready).error().message().c_str());
        std::printf("provider 的契约要求这种情况返回错误而不是崩溃——已满足。\n");
        return failures == 0 ? 77 : 1;
    }

    testLifecycle(context);
    testProgramCache(context);
    testCompilerMessageSurvives(context);
    testResourceCacheReuseRules(context);
    testDmaBufImportRejections(context);
    if (dmabuf::heapAvailable(dmabuf::HeapKind::systemUncached) &&
        queryDmaBufImportSupport(context).basicImport) {
        testDmaBufRoundTripRgba8(context);
        testDmaBufRoundTripNv12(context);
        testDmaBufAfbcAndCache(context);
    } else {
        std::printf("\n这台机器没有 dma_heap 或没有 EGL DMA-BUF 导入，跳过往返验证\n");
    }
    testResetAndReinitialize(context);
    // GBM native-display ownership must not terminate a different live context.
    {
        GlesContext second;
        auto ready = second.initialize();
        check(bool(ready), "第二个独立上下文初始化");
        if (ready) {
            context.reset();
            check(bool(second.makeCurrent()), "释放第一个上下文不破坏第二个");
            check(bool(second.computeProgram("independent", kTrivialCompute)),
                  "第二个上下文仍可编译 shader");
        }
    }
    check(bool(context.initialize()), "释放两个上下文后可以再次初始化");

    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
