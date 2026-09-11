// GPU 原生 fence 的契约。
//
// 它修的是一句谎话：GLES 的 kernel 结尾只有 `glMemoryBarrier`，而适配层此前在
// 它之后发布了**立即就绪**的 Completion。对同一个 GL 上下文里接着读的消费者，
// 屏障够用；对 CPU 映射 DMA-BUF、RGA 读同一个 fd、NPU 绑同一个 fd 的消费者不够。
//
// 这里钉的几条：
//
//   * 没有上下文时如实拒绝，不返回一个"看起来能用"的信号；
//   * 拿不到原生 fence 时退到 glFinish——那不是假装，但**必须能看出来退了**；
//   * 拿到了的话，`wait()` 成功，之后 `state()` 是 ready；
//   * `state()` **不阻塞**：查询的人可能正在决定"要不要等"。

#include <cstdio>
#include <string>

#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/fence.hpp"
#include "pano/platforms/gles/gl_api.hpp"

namespace {

using namespace pano;
using namespace pano::platforms::gles;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

}  // namespace

int main() {
    std::printf("GLES 原生 fence 的契约\n");

    // ---- 没加载入口表时 ----
    {
        GlApi api;
        check(!fenceSupported(api, nullptr),
              "入口表没加载时不报告支持 fence");
        auto refused = publishFence(api, nullptr);
        check(!refused, "入口表没加载时如实拒绝");
    }

    GlesContext context;
    if (Status ready = context.initialize(); !ready) {
        std::printf("  这台机器上没有可用的 GLES：%s\n",
                    std::move(ready).error().message().c_str());
        return failures == 0 ? 77 : 1;
    }
    std::printf("  渲染器：%s\n", context.deviceInfo().renderer.c_str());

    const bool supported = fenceSupported(context.api(), context.display());
    std::printf("  原生 fence：%s\n", supported ? "有" : "没有（退 glFinish）");

    // ---- 插一个 fence ----
    {
        auto completion = publishFence(context.api(), context.display());
        check(completion.hasValue(), "插得出完成信号");
        if (!completion) return 1;

        // `state()` 不该阻塞。**这一条只能这么验**：先问状态、再等，
        // 顺序反了的话等待已经把它推到终态，"不阻塞"就无从观察。
        const CompletionState before = completion.value().state();
        check(before == CompletionState::pending ||
                  before == CompletionState::ready,
              "查询状态给出 pending 或 ready，不是别的");

        auto waited = completion.value().wait();
        check(waited.hasValue(),
              "等待成功：" + (waited ? std::string{} : waited.error().message()));
        check(completion.value().state() == CompletionState::ready,
              "等完之后是 ready");
        check(completion.value().ready(), "ready() 为真");
        check(completion.value().error() == nullptr, "没有错误");

        // 再等一次要立刻返回同一个结果。**幂等**：下游可能有多个消费者各等
        // 一次，第二次不该退化成"已经被别人取走了"。
        check(completion.value().wait().hasValue(), "再等一次仍然成功");
    }

    // ---- 没有原生 fence 时退到 glFinish，而且退了能看出来 ----
    //
    // `fenceSupported()` 是那个"能看出来"。它与 `publishFence` 成功不是一回事：
    // 后者两条路都成功，而只有前者能区分"等在 GPU 上"与"等在 CPU 上"。
    if (!supported) {
        auto completion = publishFence(context.api(), context.display());
        check(completion.hasValue(), "退路也给得出信号");
        if (completion) {
            // glFinish 是阻塞完成，所以退路上的信号一插就是就绪的。
            check(completion.value().ready(),
                  "退到 glFinish 时信号已经就绪（那是真的，不是假装）");
        }
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
