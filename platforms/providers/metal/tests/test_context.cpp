// Metal 上下文的契约测试。
//
// 这条路径不做数值：它管的是**生存期与失败模式**——框架能不能打开、设备
// 有没有、着色器编不编得过、管线缓存命不命中、以及重置后能不能再来一次。
// 这些出错时的表现是崩溃或"失败了但没有原因"，都不是逐位对照能发现的。
//
// 在没有 Metal 的机器上，全部入口必须**返回错误而不是崩溃**；用例因此不
// 跳过，而是按平台断言两种结果之一。

#include <cstring>
#include <iostream>
#include <vector>
#include <string>

#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/resource_cache.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << __FILE__ << ':' << __LINE__                         \
                      << ": CHECK failed: " #condition << '\n';              \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

using namespace pano;
using namespace pano::platforms::metal;

// 一个最小的计算着色器：只把常数写进输出缓冲。够用来证明编译与管线创建
// 这条链是通的。
constexpr const char* kShaderSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

kernel void pano_test_fill(device float* output [[buffer(0)]],
                           uint index [[thread_position_in_grid]]) {
    output[index] = float(index) * 0.5f;
}
)METAL";

void testLifecycle() {
    MetalContext context;
    CHECK(context.state() == ContextState::idle);
    CHECK(context.deviceName().empty());

    const Status ready = context.initialize(kShaderSource);
#if defined(__APPLE__)
    if (!ready) {
        // 机器上没有 GPU 也是合法结果，但必须带原因。
        CHECK(!ready.error().describe().empty());
        std::cout << "Metal unavailable: " << ready.error().describe() << '\n';
        return;
    }
    CHECK(context.state() == ContextState::ready);
    CHECK(!context.deviceName().empty());
    CHECK(context.device() != nullptr);
    CHECK(context.commandQueue() != nullptr);
    CHECK(context.library() != nullptr);
    CHECK(context.runtime().resolved());

    // 管线缓存：同一个函数名第二次必须命中，不重复编译。
    CHECK(context.cachedPipelineCount() == 0);
    auto first = context.computePipeline("pano_test_fill");
    CHECK(static_cast<bool>(first));
    if (!first) {
        std::cerr << "  " << std::move(first).error().describe() << '\n';
        return;
    }
    void* pipeline = std::move(first).value();
    CHECK(pipeline != nullptr);
    CHECK(context.cachedPipelineCount() == 1);
    auto second = context.computePipeline("pano_test_fill");
    CHECK(static_cast<bool>(second));
    if (second) CHECK(std::move(second).value() == pipeline);
    CHECK(context.cachedPipelineCount() == 1);

    // 不存在的函数必须报错，而不是返回空管线让调用方后面崩。
    auto missing = context.computePipeline("pano_no_such_function");
    CHECK(!missing);

    // 重置之后可以重新来一次；缓存也必须清空。
    context.reset();
    CHECK(context.state() == ContextState::idle);
    CHECK(context.cachedPipelineCount() == 0);
    CHECK(static_cast<bool>(context.initialize(kShaderSource)));
    CHECK(context.state() == ContextState::ready);
#else
    // 非 Apple 平台：必须失败且带原因，不能崩。
    CHECK(!ready);
    CHECK(context.state() == ContextState::failed);
    CHECK(!context.computePipeline("pano_test_fill"));
#endif
}

void testUninitializedAccessIsRejected() {
    MetalContext context;
    // 未初始化时取管线必须报错，而不是走进空指针。
    auto pipeline = context.computePipeline("pano_test_fill");
    CHECK(!pipeline);
    // 重复 reset 是安全的。
    context.reset();
    context.reset();
    CHECK(context.state() == ContextState::idle);
}

void testBadShaderReportsTheCompilerMessage() {
    MetalContext context;
    const Status status = context.initialize("this is not metal");
    CHECK(!status);
    if (!status) {
        // 关键在于**带上编译器的原文**：只说"编译失败"等于没说。
        CHECK(!status.error().describe().empty());
    }
    CHECK(context.state() == ContextState::failed);
}

// 资源缓存的复用规则是这条路径最容易写反的地方：纹理必须描述符完全一致
// 才复用（更大的纹理不能当小纹理用，采样坐标会错），而缓冲只看容量够不够。
void testResourceCacheReuseRules() {
#if defined(__APPLE__)
    MetalContext context;
    if (!context.initialize(kShaderSource)) return;

    MetalResourceCache cache(context.runtime(), context.device());
    TextureDescriptor descriptor;
    descriptor.width = 64;
    descriptor.height = 32;
    descriptor.pixelFormat = kPixelFormatRgba8Unorm;

    auto first = cache.texture("stage", descriptor);
    CHECK(static_cast<bool>(first));
    if (!first) return;
    void* handle = std::move(first).value();
    CHECK(handle != nullptr);
    CHECK(cache.textureCount() == 1);

    // 同一描述符：复用同一个对象。
    auto again = cache.texture("stage", descriptor);
    CHECK(static_cast<bool>(again));
    if (again) CHECK(std::move(again).value() == handle);
    CHECK(cache.textureCount() == 1);

    // 尺寸变了：必须重建，槽位数不变。
    TextureDescriptor larger = descriptor;
    larger.width = 128;
    auto rebuilt = cache.texture("stage", larger);
    CHECK(static_cast<bool>(rebuilt));
    if (rebuilt) CHECK(std::move(rebuilt).value() != handle);
    CHECK(cache.textureCount() == 1);

    // 只有格式变了同样要重建——这一条最容易被"尺寸没变就复用"漏掉。
    void* atLarger = cache.texture("stage", larger).value();
    TextureDescriptor otherFormat = larger;
    otherFormat.pixelFormat = kPixelFormatRgba16Float;
    auto reformatted = cache.texture("stage", otherFormat);
    CHECK(static_cast<bool>(reformatted));
    if (reformatted) CHECK(std::move(reformatted).value() != atLarger);

    // 零尺寸必须报错而不是分配一个不能用的纹理。
    TextureDescriptor empty = descriptor;
    empty.height = 0;
    CHECK(!cache.texture("stage", empty));

    // 缓冲：够大就复用，不缩小。
    auto small = cache.buffer("params", 256);
    CHECK(static_cast<bool>(small));
    if (!small) return;
    void* smallBuffer = std::move(small).value().buffer;
    auto smaller = cache.buffer("params", 128);
    CHECK(static_cast<bool>(smaller));
    if (smaller) CHECK(std::move(smaller).value().buffer == smallBuffer);
    auto bigger = cache.buffer("params", 4096);
    CHECK(static_cast<bool>(bigger));
    if (bigger) CHECK(std::move(bigger).value().buffer != smallBuffer);
    CHECK(!cache.buffer("params", 0));

    // 上传后内容可读回：shared 存储的 contents 就是同一段内存。
    const std::vector<std::uint32_t> payload{1, 2, 3, 4};
    CHECK(static_cast<bool>(cache.uploadBuffer(
        "upload", payload.data(), payload.size() * sizeof(std::uint32_t))));
    auto mapped = cache.buffer("upload",
                               payload.size() * sizeof(std::uint32_t));
    CHECK(static_cast<bool>(mapped));
    if (mapped) {
        CHECK(std::memcmp(std::move(mapped).value().contents, payload.data(),
                          payload.size() * sizeof(std::uint32_t)) == 0);
    }

    const std::vector<std::uint8_t> pixels(64 * 32 * 4, 0x5A);
    auto uploaded = cache.uploadTexture("image", 64, 32,
                                        kPixelFormatRgba8Unorm, pixels.data(),
                                        64 * 4);
    CHECK(static_cast<bool>(uploaded));
    CHECK(!cache.uploadTexture("image", 64, 32, kPixelFormatRgba8Unorm,
                               nullptr, 64 * 4));

    cache.clear();
    CHECK(cache.textureCount() == 0);
    CHECK(cache.bufferCount() == 0);
#endif
}

void testResourceCacheWithoutDeviceIsRejected() {
    // 没有设备时必须报错而不是解引用空指针。
    ObjcRuntime runtime;
    MetalResourceCache cache(runtime, nullptr);
    TextureDescriptor descriptor;
    descriptor.width = 4;
    descriptor.height = 4;
    CHECK(!cache.texture("slot", descriptor));
    CHECK(!cache.buffer("slot", 16));
}

}  // namespace

int main() {
    testLifecycle();
    testUninitializedAccessIsRejected();
    testBadShaderReportsTheCompilerMessage();
    testResourceCacheReuseRules();
    testResourceCacheWithoutDeviceIsRejected();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "metal context contract ok\n";
    return 0;
}
