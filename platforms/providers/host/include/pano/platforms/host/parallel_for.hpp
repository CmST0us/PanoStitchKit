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

    const std::size_t chunkRows = std::max<std::size_t>(
        1, rowCount / (workerCount * kTargetChunksPerWorker));
    std::atomic<std::size_t> cursor{0};

#if defined(__APPLE__)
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
    std::vector<std::thread> workers;
    workers.reserve(workerCount - 1);
    const auto drain = [&cursor, chunkRows, rowCount, &function] {
        applyWorkerQosClass();
        for (;;) {
            const std::size_t begin =
                cursor.fetch_add(chunkRows, std::memory_order_relaxed);
            if (begin >= rowCount) return;
            function(begin, std::min(begin + chunkRows, rowCount));
        }
    };
    for (std::size_t index = 1; index < workerCount; ++index) {
        workers.emplace_back(drain);
    }
    // 调用线程也参与，而不是空等——否则名义并行度里有一份是浪费的。
    drain();
    for (std::thread& worker : workers) worker.join();
#endif
}

}  // namespace pano::platforms::host
