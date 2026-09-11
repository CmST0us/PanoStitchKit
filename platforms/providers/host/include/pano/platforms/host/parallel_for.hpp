#pragma once

// CPU 行并行。
//
// 采用**动态分块**而不是静态等分：块数远多于 worker，worker 用原子游标抢
// 下一块。静态等分在任何核间速度不均的机器上都会让 barrier 等最慢的那一份
// —— Apple Silicon 的 P/E 核、ARM big.LITTLE，以及被其他负载抢占或降频的核
// 都属此列。动态分块把尾部延迟从"最慢核的整份"收敛到"单块粒度"。
//
// 回调必须是纯粹的 [begin, end) 行区间处理器：不持有 per-worker 状态，
// 可以被同一个 worker 以不同区间反复调用。输出区间互不重叠，因此并行与
// 串行执行的结果**逐位相同**——这是数值可复现的前提。

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <thread>
#include <type_traits>
#include <vector>

#include "pano/platforms/host/worker_pool.hpp"

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <pthread.h>
#endif

namespace pano::platforms::host {

// Apple Silicon 是异构核。std::thread 建出的线程默认是 QOS_CLASS_DEFAULT，
// 调度器可能把整批 worker 放到 E-core 上，使吞吐远低于名义并行度。
// 渲染 worker 是用户发起的前台计算，USER_INITIATED 才是正确的意图声明；
// 这不是抢占式提权，系统仍按热与功耗状态调度。
inline void applyWorkerQosClass() noexcept {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
}

// 每个 worker 目标抢 8 块：块足够小才能均衡尾部，又足够大以摊薄原子竞争
// 与调用开销，并保持行方向的连续访问局部性。
inline constexpr std::size_t kTargetChunksPerWorker = 8;
// 行数低于此值时并行的开销超过收益。
inline constexpr std::size_t kMinimumParallelRows = 8;

template <typename Function>
void parallelForRows(std::size_t rowCount, Function&& function) {
    if (rowCount == 0) return;
    const unsigned available = std::thread::hardware_concurrency();
    const std::size_t workerCount = std::min<std::size_t>(
        rowCount, std::max<std::size_t>(1U, static_cast<std::size_t>(available)));
    if (workerCount <= 1 || rowCount < kMinimumParallelRows) {
        function(std::size_t{0}, rowCount);
        return;
    }

#if defined(__APPLE__)
    const std::size_t chunkRows = std::max<std::size_t>(
        1, rowCount / (workerCount * kTargetChunksPerWorker));
    std::atomic<std::size_t> cursor{0};

    // 复用系统 worker 池，而不是为每个图像阶段、每次网格迭代都创建并 join
    // 一组线程。
    struct Context {
        std::atomic<std::size_t>* cursor;
        std::size_t chunk;
        std::size_t count;
        std::remove_reference_t<Function>* function;
    } context{&cursor, chunkRows, rowCount, &function};
    dispatch_apply_f(
        workerCount,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &context,
        [](void* pointer, std::size_t) {
            auto& work = *static_cast<Context*>(pointer);
            for (;;) {
                const std::size_t begin =
                    work.cursor->fetch_add(work.chunk, std::memory_order_relaxed);
                if (begin >= work.count) return;
                (*work.function)(begin,
                                 std::min(begin + work.chunk, work.count));
            }
        });
#else
    // **常驻 worker 池**，不是每次现建现 join。
    //
    // 这里一度就是"建 N-1 条线程、跑完 join"。一帧里这条路会被走上几十次
    // （投影、融合、补偿、重采样、时序……），每次都要 N-1 次 clone 加 N-1 次
    // join，而那是毫秒量级的纯开销、完全不做任何像素。Apple 那边走
    // `dispatch_apply` 复用系统池，所以这个代价只在 Linux 上付，也只在
    // Linux 上看得见——板子正是 Linux。
    //
    // 分块与"调用方也参与"这两件事移进了池里，参数在 `worker_pool.cpp` 里用
    // 的仍是上面那两个常量。
    HostWorkerPool::shared().run(
        rowCount, [&function](std::size_t begin, std::size_t end) {
            function(begin, end);
        });
#endif
}

}  // namespace pano::platforms::host
