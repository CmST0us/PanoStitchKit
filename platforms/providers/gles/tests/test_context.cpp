// GLES provider 的契约测试。
//
// 这些是**契约测试**而不是逐位对照：上下文与 program 缓存没有数值输出，
// "逐位相同"无从谈起。被验证的是行为契约——没有 GPU 栈时准确拒绝、
// ES 3.1 才算就绪、缓存命中不重编译、同名不同源被拒、重置后可重新初始化。
//
// 在没有 EGL/GLES 的机器上（比如 macOS）整个用例返回 77，被 CTest 记为跳过。
// 那不是失败：provider 能编译、能加载、能给出 unsupported，本身就是它的契约
// 之一，测试在这里验证到的就是这一条。

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "pano/platforms/gles/context.hpp"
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
    testResetAndReinitialize(context);

    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
