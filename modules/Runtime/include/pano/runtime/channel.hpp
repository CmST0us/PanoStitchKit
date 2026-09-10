#pragma once

// 有界队列。
//
// close 与 cancel 是两件不同的事，混用它们会得到很难查的收尾 bug：
//
//   close  —— 输入结束。已排队的项仍然会被消费完，然后 pop 返回空。
//              这是 EOF 的语义：尾帧必须走完，不能丢。
//   cancel —— 放弃。丢弃已排队的项，并唤醒所有生产者与消费者。
//              这是取消的语义：不再产出结果，但仍需 drain 在途工作。
//
// 容量有界是背压的实现方式：生产者阻塞在 push 上，而不是在自己那边
// 无界缓存——后者只是把内存压力挪个位置，并让死锁更难定位。

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>

#include "pano/core/result.hpp"

namespace pano {

template <typename T>
class BoundedChannel {
public:
    // 容量必须为正。容量为零的队列不是"无界"，是永远无法推进。
    //
    // 返回 unique_ptr 而不是值：队列持有 mutex 与条件变量，等待者的地址
    // 必须稳定。可移动的队列会诱使调用方在有人等待时把它搬走。
    static Result<std::unique_ptr<BoundedChannel>> make(std::size_t capacity) {
        if (capacity == 0) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "队列容量必须为正");
        }
        return std::unique_ptr<BoundedChannel>{new BoundedChannel{capacity}};
    }

    BoundedChannel(const BoundedChannel&) = delete;
    BoundedChannel& operator=(const BoundedChannel&) = delete;
    BoundedChannel(BoundedChannel&&) = delete;
    BoundedChannel& operator=(BoundedChannel&&) = delete;

    // 阻塞直到有空位。已 close 或 cancel 时返回 false，不接收该项。
    bool push(T item) {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [this] {
            return closed_ || cancelled_ || items_.size() < capacity_;
        });
        if (closed_ || cancelled_) return false;
        items_.push_back(std::move(item));
        lock.unlock();
        changed_.notify_all();
        return true;
    }

    // 阻塞直到有项可取。close 之后仍会把已排队的项取完，取完才返回空；
    // cancel 之后立即返回空。
    std::optional<T> pop() {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [this] {
            return closed_ || cancelled_ || !items_.empty();
        });
        if (cancelled_ || items_.empty()) return std::nullopt;
        T item = std::move(items_.front());
        items_.pop_front();
        lock.unlock();
        changed_.notify_all();
        return item;
    }

    // 输入结束。已排队的项仍会被消费完。
    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
        }
        changed_.notify_all();
    }

    // 放弃。丢弃已排队的项并唤醒所有等待者。
    void cancel() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            cancelled_ = true;
            items_.clear();
        }
        changed_.notify_all();
    }

    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return items_.size();
    }

private:
    explicit BoundedChannel(std::size_t capacity) : capacity_(capacity) {}

    const std::size_t capacity_;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<T> items_;
    bool closed_ = false;
    bool cancelled_ = false;
};

}  // namespace pano
