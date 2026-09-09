#pragma once
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

namespace panostitchkit::internal {
// close drains pending work; cancel discards it and wakes both producers and
// consumers. Owners must join their workers before destroying the channel.
template<class T> class BoundedChannel {
    const std::size_t capacity_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<T> items_;
    bool closed_=false, cancelled_=false;
public:
    explicit BoundedChannel(std::size_t capacity):capacity_(capacity) {
        if(!capacity)throw std::invalid_argument("Channel capacity must be positive");
    }
    bool push(T item) {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock,[&]{return closed_ || cancelled_ || items_.size()<capacity_;});
        if(closed_ || cancelled_)return false;
        items_.push_back(std::move(item));
        lock.unlock();changed_.notify_all();return true;
    }
    std::optional<T> pop() {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock,[&]{return closed_ || cancelled_ || !items_.empty();});
        if(cancelled_ || items_.empty())return std::nullopt;
        T item=std::move(items_.front());items_.pop_front();
        lock.unlock();changed_.notify_all();return item;
    }
    void close() {
        {std::lock_guard<std::mutex> lock(mutex_);closed_=true;}
        changed_.notify_all();
    }
    void cancel() {
        {std::lock_guard<std::mutex> lock(mutex_);cancelled_=true;items_.clear();}
        changed_.notify_all();
    }
};
}
