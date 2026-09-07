#ifndef PANOSTITCHKIT_SRC_PARALLEL_FOR_ROWS_HPP
#define PANOSTITCHKIT_SRC_PARALLEL_FOR_ROWS_HPP

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <thread>
#include <vector>
#include <type_traits>

#if defined(__APPLE__)
#include <pthread.h>
#include <dispatch/dispatch.h>
#endif

// CPU 行并行的统一实现。所有调用点的回调都是纯 [begin, end) 行区间处理器，
// 不持有 per-worker 状态，因此可以被同一个 worker 以不同区间反复调用。

namespace panostitchkit {
namespace internal {

#if defined(__APPLE__)
// Apple Silicon 是异构核（P-core + E-core）。std::thread 建出的线程默认是
// QOS_CLASS_DEFAULT，调度器可能把整批 worker 放到 E-core 上，使吞吐远低于
// 名义并行度。渲染 worker 是用户发起的前台计算，USER_INITIATED 才是正确的
// 意图声明；这不是抢占式提权，系统仍会按热/功耗状态调度。
inline void applyWorkerQosClass() noexcept {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
}
#else
inline void applyWorkerQosClass() noexcept {}
#endif

// 把 row_count 行分配给若干 worker 并行处理。
//
// 采用动态分块而非静态等分：块数远多于 worker，worker 用原子游标抢下一块。
// 静态等分在任何核间速度不均的机器上都会让 barrier 等最慢的那一份——
// Apple Silicon 的 P/E 核、ARM big.LITTLE、以及被其他负载抢占或降频的核
// 都属此列。动态分块把尾部延迟从"最慢核的整份"收敛到"单块粒度"。
template <typename Function>
void parallelForRows(std::size_t row_count, Function&& function) {
    const unsigned available = std::thread::hardware_concurrency();
    const std::size_t worker_count = std::min<std::size_t>(
        row_count,
        std::max<std::size_t>(1U, static_cast<std::size_t>(available)));
    if (worker_count <= 1U || row_count < 8U) {
        function(0U, row_count);
        return;
    }

    // 每个 worker 目标抢 8 块：块足够小才能均衡尾部，又足够大以摊薄原子
    // 竞争与调用开销，并保持行方向的连续访问局部性。
    constexpr std::size_t kTargetChunksPerWorker = 8U;
    const std::size_t chunk_rows = std::max<std::size_t>(
        1U, row_count / (worker_count * kTargetChunksPerWorker));

    std::atomic<std::size_t> cursor{0U};
#if defined(__APPLE__)
    // Reuse the system worker pool instead of creating/joining threads for
    // every image stage and each rolling-mesh iteration.
    struct Context {
        std::atomic<std::size_t>* cursor;
        std::size_t chunk,count;
        std::remove_reference_t<Function>* function;
    } context{&cursor,chunk_rows,row_count,&function};
    dispatch_apply_f(worker_count,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&context,
        [](void* pointer,std::size_t) {
            auto& work=*static_cast<Context*>(pointer);
            for(;;){
                auto begin=work.cursor->fetch_add(work.chunk,std::memory_order_relaxed);
                if(begin>=work.count)return;
                (*work.function)(begin,std::min(begin+work.chunk,work.count));
            }
        });
#else
    std::vector<std::thread> workers;
    workers.reserve(worker_count);
    for (std::size_t worker = 0U; worker < worker_count; ++worker) {
        workers.emplace_back([&cursor, chunk_rows, row_count, &function] {
            applyWorkerQosClass();
            for (;;) {
                const std::size_t begin =
                    cursor.fetch_add(chunk_rows, std::memory_order_relaxed);
                if (begin >= row_count) return;
                function(begin, std::min(begin + chunk_rows, row_count));
            }
        });
    }
    for (std::thread& worker : workers) worker.join();
#endif
}

}  // namespace internal
}  // namespace panostitchkit

#endif  // PANOSTITCHKIT_SRC_PARALLEL_FOR_ROWS_HPP
