#pragma once
#include "../parallel_for_rows.hpp"
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <thread>
#include <type_traits>
namespace panostitchkit::internal {
// A stable worker preserves its thread-local GPU program/scratch caches.
// Pending owns the wait, including when a caller exits through an exception.
template <class T> class Pending {
    std::future<T> future_;

  public:
    explicit Pending(std::future<T> future) : future_(std::move(future)) {}
    Pending(Pending &&) = default;
    Pending &operator=(Pending &&) = delete;
    ~Pending() {
        if (future_.valid())
            future_.wait();
    }
    T get() { return future_.get(); }
};
class SerialWorker {
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::function<void()>> work_;
    bool stopping_ = false;
    std::thread thread_;

  public:
    SerialWorker()
        : thread_([this] {
              applyWorkerQosClass();
              for (;;) {
                  std::function<void()> task;
                  {
                      std::unique_lock<std::mutex> lock(mutex_);
                      ready_.wait(lock, [this] { return stopping_ || !work_.empty(); });
                      if (work_.empty())
                          return;
                      task = std::move(work_.front());
                      work_.pop_front();
                  }
                  task();
              }
          }) {}
    ~SerialWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_one();
        thread_.join();
    }
    template <class F> auto submit(F &&function) {
        using T = std::invoke_result_t<F>;
        auto task = std::make_shared<std::packaged_task<T()>>(std::forward<F>(function));
        auto result = task->get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            work_.emplace_back([task] { (*task)(); });
        }
        ready_.notify_one();
        return Pending<T>(std::move(result));
    }
};
} // namespace panostitchkit::internal
