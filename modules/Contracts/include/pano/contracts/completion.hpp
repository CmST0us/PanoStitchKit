#pragma once

// 提交返回 Completion，不是返回"已经做完了"。
//
// 回调返回、函数返回、拿到裸句柄——这三件事都不代表硬件已经用完那块内存。
// 归还资源、复用池、发布结果都必须以 Completion 为准。失败与取消同样要经过
// 它：被取消不等于设备已经停下，仍然需要 drain。

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>

#include "pano/core/result.hpp"

namespace pano {

enum class CompletionState : std::uint8_t {
    // 已提交，尚未完成。
    pending,
    // 结果可用。
    ready,
    // 失败。error() 给出原因。
    failed,
    // 被取消。在途工作可能仍未停止，调用方仍需 drain。
    cancelled,
};

// provider 侧的信号源。谁创建它，谁负责最终把它推进到终态——包括失败路径。
//
// ## 它是可派生的，而那不是为了灵活
//
// 原生 fence **不是由我们这边推进到终态的**：内核推进它，我们只能通过 poll 一个
// fd 得知。一个只能被创建者 `signal*()` 推进的信号源表达不了那件事——要么给每
// 个 fence 配一条专门的线程去 poll 然后 signal（一帧几个 fence，那是几条线程），
// 要么假装它已经就绪（而"假的已就绪"会让下游读到还没画完的纹理）。
//
// 所以 `state()` / `wait()` / `error()` 是虚的：fence 那一份重写它们，直接 poll。
// 基类的实现仍然是那套"谁创建谁推进"的语义，绝大多数 provider 用的是它。
class CompletionSource {
public:
    CompletionSource() = default;
    virtual ~CompletionSource() = default;
    CompletionSource(const CompletionSource&) = delete;
    CompletionSource& operator=(const CompletionSource&) = delete;

    void signalReady() noexcept;
    void signalFailed(Error error);
    void signalCancelled() noexcept;

    virtual CompletionState state() const noexcept {
        return state_.load(std::memory_order_acquire);
    }
    // 阻塞直到进入终态。ready 返回成功，其余返回对应错误。
    virtual Status wait() const;
    virtual const Error* error() const noexcept;

private:
    void settle(CompletionState state, std::optional<Error> error);

    mutable std::mutex mutex_;
    mutable std::condition_variable settled_;
    std::atomic<CompletionState> state_{CompletionState::pending};
    std::optional<Error> error_;
};

// 消费者侧的句柄。可复制，多个消费者可以等待同一次提交。
class Completion {
public:
    // 默认构造表示"无需等待"，用于纯 CPU 的同步结果。
    Completion() noexcept = default;
    explicit Completion(std::shared_ptr<const CompletionSource> source) noexcept
        : source_(std::move(source)) {}

    CompletionState state() const noexcept {
        return source_ ? source_->state() : CompletionState::ready;
    }
    bool ready() const noexcept { return state() == CompletionState::ready; }
    Status wait() const { return source_ ? source_->wait() : success(); }
    const Error* error() const noexcept {
        return source_ ? source_->error() : nullptr;
    }

private:
    std::shared_ptr<const CompletionSource> source_;
};

// 已经完成的 Completion，供不需要异步的实现使用。
inline Completion immediateCompletion() noexcept { return Completion{}; }

}  // namespace pano
