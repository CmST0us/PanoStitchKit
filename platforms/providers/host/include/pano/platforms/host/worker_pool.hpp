#pragma once

// 一组**常驻**的 CPU worker。
//
// `parallelForRows` 在非 Apple 平台上一度是"每次调用现建 N-1 条线程、跑完
// join"。在这条链路上那是纯浪费：一帧里行并行会被走上几十次（投影、融合、
// 补偿、重采样、时序……），每次都要 N-1 次 clone 加 N-1 次 join，而 RK3588
// 上一次 clone/join 往返是几十微秒量级——几十次就是毫秒量级的纯开销，
// 且完全不做任何像素。Apple 那边用 `dispatch_apply` 复用系统池，所以这个
// 代价只在 Linux 上付，也只在 Linux 上看得见。
//
// ## 调用方参与，所以 N 路并行只要 N-1 条线程
//
// 提交之后调用线程自己也去抢块，而不是空等。空等的话名义并行度里有一份是
// 浪费的，而且在 4 核的板子上那一份是 25%。
//
// ## 嵌套调用直接内联
//
// 一个已经在 worker 上跑的回调再要一次 N 路并行，就会把机器超订成 N×N。
// 这里用 thread_local 标记识别嵌套，嵌套时直接串行执行整个区间——**不是**
// 少分几块，是完全不参与调度。
//
// ## 动态分块，不静态等分
//
// 块数远多于 worker，worker 用原子游标抢下一块。静态等分在任何核间速度不均
// 的机器上都会让 barrier 等最慢的那一份——Apple Silicon 的 P/E 核、ARM
// big.LITTLE，以及被其他负载抢占或降频的核都属此列。
//
// ## 回调抛出时
//
// 第一个异常被记下来，其余 worker 尽快停手，`run()` 在调用线程上重抛。
// **不能让异常穿过 worker 线程**——那是 `std::terminate`。

#include <cstddef>
#include <functional>
#include <memory>

namespace pano::platforms::host {

class HostWorkerPool {
public:
    // 硬件并行度，至少 1。
    static std::size_t defaultConcurrency() noexcept;

    explicit HostWorkerPool(std::size_t concurrency = defaultConcurrency());
    ~HostWorkerPool();
    HostWorkerPool(const HostWorkerPool&) = delete;
    HostWorkerPool& operator=(const HostWorkerPool&) = delete;

    std::size_t concurrency() const noexcept;

    // 跑一次动态分块的行并行。`body` 会被同一个 worker 以不同区间反复调用，
    // 因此它必须是纯粹的 [begin, end) 区间处理器，不持有 per-worker 状态。
    void run(std::size_t rowCount,
             const std::function<void(std::size_t, std::size_t)>& body);

    // 进程共享的那一个。**不要**为每个 stage 各建一个池：那样常驻线程数会
    // 随 stage 数增长，而它们大部分时间都在睡。
    static HostWorkerPool& shared();

    // 诊断用。`inlineRunCount` 统计有多少次没有真的并行（并行度为 1、行数太少、
    // 或者嵌套）——它不该在正常的大图链路上增长。
    std::size_t runCount() const noexcept;
    std::size_t inlineRunCount() const noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace pano::platforms::host
