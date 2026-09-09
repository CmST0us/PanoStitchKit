#ifndef PANOSTITCHKIT_SRC_INTERNAL_ROW_WORKER_POOL_HPP
#define PANOSTITCHKIT_SRC_INTERNAL_ROW_WORKER_POOL_HPP

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace panostitchkit::internal {

// One shared set of CPU workers. A call owns its callback and job until all
// participating workers finish, including when the callback throws. The caller
// participates, so N-way work needs N-1 persistent threads. Nested calls execute
// inline; concurrent outside callers may safely enqueue independent jobs.
class RowWorkerPool {
    static bool& participating() {
        static thread_local bool active = false;
        return active;
    }
    struct Participation {
        bool previous = participating();
        Participation() { participating() = true; }
        ~Participation() { participating() = previous; }
    };
    struct Job {
        Job* next = nullptr; // Queue links and tickets are protected by queue_mutex_.
        std::size_t tickets;
        const std::size_t count, chunk;
        std::atomic<std::size_t> cursor{0};
        std::atomic<bool> cancelled{false};
        std::mutex mutex;
        std::condition_variable done;
        std::size_t remaining;
        std::exception_ptr error;
        Job(std::size_t rows, std::size_t block, std::size_t workers)
            : tickets(workers - 1), count(rows), chunk(block), remaining(workers) {}
        virtual ~Job() = default;
        virtual void invoke(std::size_t begin, std::size_t end) = 0;
        void execute() noexcept {
            Participation participation;
            try {
                for (;;) {
                    if (cancelled.load(std::memory_order_relaxed)) break;
                    auto begin = cursor.load(std::memory_order_relaxed);
                    std::size_t end;
                    do {
                        if (begin == count) goto finished;
                        end = begin + std::min(chunk, count - begin);
                    } while (!cursor.compare_exchange_weak(begin, end, std::memory_order_relaxed));
                    invoke(begin, end);
                }
            } catch (...) {
                cancelled.store(true, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lock(mutex);
                if (!error) error = std::current_exception();
            }
        finished:
            // No job member may be touched after this lock is released: the
            // waiting caller may then destroy its stack-owned callback and job.
            std::lock_guard<std::mutex> lock(mutex);
            if (--remaining == 0) done.notify_one();
        }
        void wait() {
            std::unique_lock<std::mutex> lock(mutex);
            done.wait(lock, [&] { return remaining == 0; });
            if (error) std::rethrow_exception(error);
        }
    };
    const std::size_t concurrency_;
    std::vector<std::thread> workers_;
    std::mutex queue_mutex_;
    std::condition_variable available_;
    Job* head_ = nullptr;
    Job* tail_ = nullptr;
    bool stopping_ = false;

    void workerLoop() {
        for (;;) {
            Job* job;
            {
                std::unique_lock<std::mutex> lock(queue_mutex_);
                available_.wait(lock, [&] { return stopping_ || head_; });
                if (!head_) return;
                job = head_;
                if (--job->tickets == 0) {
                    head_ = job->next;
                    if (!head_) tail_ = nullptr;
                }
            }
            job->execute();
        }
    }
    void stopAndJoin() noexcept {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            stopping_ = true;
        }
        available_.notify_all();
        for (auto& worker : workers_) if (worker.joinable()) worker.join();
    }
public:
    static std::size_t defaultConcurrency() {
        return std::max<std::size_t>(1, std::thread::hardware_concurrency());
    }
    explicit RowWorkerPool(std::size_t concurrency = defaultConcurrency())
        : RowWorkerPool(concurrency, [](auto function) { return std::thread(std::move(function)); }) {}

    // The launch overload permits a deterministic partial-thread-creation test.
    template<class Launch>
    RowWorkerPool(std::size_t concurrency, Launch launch)
        : concurrency_(std::max<std::size_t>(1, concurrency)) {
        workers_.reserve(concurrency_ - 1);
        try {
            for (std::size_t i = 1; i < concurrency_; ++i) {
                workers_.emplace_back(launch([this] { workerLoop(); }));
                if (!workers_.back().joinable()) throw std::runtime_error("Row worker launch failed");
            }
        } catch (...) {
            stopAndJoin();
            throw;
        }
    }
    ~RowWorkerPool() { stopAndJoin(); }
    RowWorkerPool(const RowWorkerPool&) = delete;
    RowWorkerPool& operator=(const RowWorkerPool&) = delete;

    template<class Function>
    void run(std::size_t row_count, Function&& function) {
        const auto count = std::min(concurrency_, row_count);
        if (count <= 1 || row_count < 8 || participating()) {
            function(std::size_t{0}, row_count);
            return;
        }
        using Callback = std::remove_reference_t<Function>;
        struct Work final : Job {
            Callback& function;
            Work(std::size_t rows, std::size_t workers, Callback& callback)
                : Job(rows, std::max<std::size_t>(1, rows / (workers * 8)), workers), function(callback) {}
            void invoke(std::size_t begin, std::size_t end) override { function(begin, end); }
        } job(row_count, count, function);
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (stopping_) throw std::runtime_error("Row worker pool is stopping");
            if (tail_) tail_->next = &job;
            else head_ = &job;
            tail_ = &job;
        }
        available_.notify_all();
        job.execute();
        job.wait();
    }
    static RowWorkerPool& shared() {
        static RowWorkerPool pool;
        return pool;
    }
};

} // namespace panostitchkit::internal
#endif
