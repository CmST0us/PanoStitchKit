// Metal 上下文的契约测试。
//
// 这条路径不做数值：它管的是**生存期与失败模式**——框架能不能打开、设备
// 有没有、着色器编不编得过、管线缓存命不命中、以及重置后能不能再来一次。
// 这些出错时的表现是崩溃或"失败了但没有原因"，都不是逐位对照能发现的。
//
// 在没有 Metal 的机器上，全部入口必须**返回错误而不是崩溃**；用例因此不
// 跳过，而是按平台断言两种结果之一。

#include <iostream>
#include <string>

#include "pano/platforms/metal/context.hpp"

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

}  // namespace

int main() {
    testLifecycle();
    testUninitializedAccessIsRejected();
    testBadShaderReportsTheCompilerMessage();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "metal context contract ok\n";
    return 0;
}
