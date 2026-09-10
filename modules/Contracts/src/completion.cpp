#include "pano/contracts/completion.hpp"

#include <utility>

namespace pano {

void CompletionSource::settle(CompletionState state,
                              std::optional<Error> error) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // 终态不可改写：一次提交只有一个结局。
        if (state_.load(std::memory_order_relaxed) != CompletionState::pending) {
            return;
        }
        error_ = std::move(error);
        state_.store(state, std::memory_order_release);
    }
    settled_.notify_all();
}

void CompletionSource::signalReady() noexcept {
    settle(CompletionState::ready, std::nullopt);
}

void CompletionSource::signalFailed(Error error) {
    settle(CompletionState::failed, std::move(error));
}

void CompletionSource::signalCancelled() noexcept {
    settle(CompletionState::cancelled, std::nullopt);
}

Status CompletionSource::wait() const {
    std::unique_lock<std::mutex> lock(mutex_);
    settled_.wait(lock, [this] {
        return state_.load(std::memory_order_acquire) != CompletionState::pending;
    });
    switch (state_.load(std::memory_order_acquire)) {
        case CompletionState::ready:
            return success();
        case CompletionState::cancelled:
            return makeError(domain::contracts, ErrorCode::cancelled,
                             "提交在完成前被取消");
        case CompletionState::failed:
            return error_ ? Status{*error_}
                          : Status{makeError(domain::contracts,
                                             ErrorCode::internalError,
                                             "失败的 Completion 缺少原因")};
        case CompletionState::pending:
            break;
    }
    return makeError(domain::contracts, ErrorCode::internalError,
                     "Completion 在等待返回后仍处于 pending");
}

const Error* CompletionSource::error() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return error_ ? &*error_ : nullptr;
}

}  // namespace pano
