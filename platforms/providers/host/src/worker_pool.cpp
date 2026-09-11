#include "pano/platforms/host/worker_pool.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "pano/platforms/host/parallel_for.hpp"

namespace pano::platforms::host {
namespace {

// 这条线程此刻是否正在给某个 job 干活。嵌套调用据此直接内联。
bool& participating() noexcept {
    static thread_local bool active = false;
    return active;
}

struct Participation {
    bool previous = participating();
    Participation() noexcept { participating() = true; }
    ~Participation() noexcept { participating() = previous; }
};

// 一次派发。**它住在调用方的栈上**：调用方是最后一个离开的，所以不需要堆分配，
// 也不需要引用计数。代价是每一个 worker 在放开 job 的锁之后**不得再碰它的任何
// 成员**——那一刻调用方可能已经把它析构了。
struct Job {
    std::size_t tickets = 0;  // 还需要多少条 worker 来认领；由队列锁保护。
    const std::size_t count;
    const std::size_t chunk;
    std::atomic<std::size_t> cursor{0};
    std::atomic<bool> cancelled{false};
    std::mutex mutex;
    std::condition_variable done;
    std::size_t remaining;
    std::exception_ptr error;
    const std::function<void(std::size_t, std::size_t)>* body;

    Job(std::size_t rows, std::size_t block, std::size_t workers,
        const std::function<void(std::size_t, std::size_t)>& callback)
        : tickets(workers - 1),
          count(rows),
          chunk(block),
          remaining(workers),
          body(&callback) {}

    void execute() noexcept {
        Participation participation;
        try {
            while (!cancelled.load(std::memory_order_relaxed)) {
                std::size_t begin = cursor.load(std::memory_order_relaxed);
                std::size_t end = 0;
                bool claimed = false;
                while (begin != count) {
                    end = begin + std::min(chunk, count - begin);
                    if (cursor.compare_exchange_weak(begin, end,
                                                     std::memory_order_relaxed)) {
                        claimed = true;
                        break;
                    }
                }
                if (!claimed) break;
                (*body)(begin, end);
            }
        } catch (...) {
            // 记下第一个异常并让其余 worker 尽快停手。**异常不能穿过 worker
            // 线程**——那是 std::terminate。
            cancelled.store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(mutex);
            if (!error) error = std::current_exception();
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (--remaining == 0) done.notify_one();
        // 这行之后不得再碰 job 的任何成员。
    }

    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        done.wait(lock, [this] { return remaining == 0; });
        if (error) std::rethrow_exception(error);
    }
};

}  // namespace

struct HostWorkerPool::State {
    std::size_t concurrency = 1;
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable available;
    std::deque<Job*> queue;
    bool stopping = false;
    std::atomic<std::size_t> runs{0};
    std::atomic<std::size_t> inlineRuns{0};

    void loop() {
        applyWorkerQosClass();
        for (;;) {
            Job* job = nullptr;
            {
                std::unique_lock<std::mutex> lock(mutex);
                available.wait(lock,
                               [this] { return stopping || !queue.empty(); });
                if (queue.empty()) return;
                job = queue.front();
                // 一个 job 只需要 tickets 条 worker；发完就出队，免得后来的
                // worker 抢到一个已经满员的 job 而队尾的 job 一直没人认领。
                if (--job->tickets == 0) queue.pop_front();
            }
            job->execute();
        }
    }

    void stopAndJoin() noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        available.notify_all();
        for (std::thread& worker : workers) {
            if (worker.joinable()) worker.join();
        }
        workers.clear();
    }
};

std::size_t HostWorkerPool::defaultConcurrency() noexcept {
    const unsigned available = std::thread::hardware_concurrency();
    return std::max<std::size_t>(1U, static_cast<std::size_t>(available));
}

HostWorkerPool::HostWorkerPool(std::size_t concurrency)
    : state_(std::make_unique<State>()) {
    state_->concurrency = std::max<std::size_t>(1U, concurrency);
    state_->workers.reserve(state_->concurrency - 1U);
    try {
        for (std::size_t index = 1; index < state_->concurrency; ++index) {
            state_->workers.emplace_back([this] { state_->loop(); });
        }
    } catch (...) {
        // 建到一半失败时，已经建起来的那些必须收干净——否则它们会在一个正在
        // 析构的 State 上继续跑。
        state_->stopAndJoin();
        throw;
    }
}

HostWorkerPool::~HostWorkerPool() { state_->stopAndJoin(); }

std::size_t HostWorkerPool::concurrency() const noexcept {
    return state_->concurrency;
}

std::size_t HostWorkerPool::runCount() const noexcept {
    return state_->runs.load(std::memory_order_relaxed);
}

std::size_t HostWorkerPool::inlineRunCount() const noexcept {
    return state_->inlineRuns.load(std::memory_order_relaxed);
}

void HostWorkerPool::run(
    std::size_t rowCount,
    const std::function<void(std::size_t, std::size_t)>& body) {
    if (rowCount == 0U) return;
    state_->runs.fetch_add(1, std::memory_order_relaxed);
    const std::size_t workers = std::min(state_->concurrency, rowCount);
    // 行数太少、机器只有一个核、或者已经在 worker 上——三种情况都直接内联。
    if (workers <= 1U || rowCount < kMinimumParallelRows || participating()) {
        state_->inlineRuns.fetch_add(1, std::memory_order_relaxed);
        body(std::size_t{0}, rowCount);
        return;
    }

    const std::size_t chunk = std::max<std::size_t>(
        1U, rowCount / (workers * kTargetChunksPerWorker));
    Job job{rowCount, chunk, workers, body};
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->stopping) {
            throw std::runtime_error("host worker pool is stopping");
        }
        state_->queue.push_back(&job);
    }
    state_->available.notify_all();
    // 调用方自己也去抢块，而不是空等。
    job.execute();
    job.wait();
}

HostWorkerPool& HostWorkerPool::shared() {
    static HostWorkerPool pool;
    return pool;
}

}  // namespace pano::platforms::host
