#include "pano/runtime/session.hpp"

#include <utility>

namespace pano {

std::string_view describe(SessionState state) noexcept {
    switch (state) {
        case SessionState::ready: return "ready";
        case SessionState::running: return "running";
        case SessionState::draining: return "draining";
        case SessionState::completed: return "completed";
        case SessionState::cancelling: return "cancelling";
        case SessionState::cancelled: return "cancelled";
        case SessionState::failing: return "failing";
        case SessionState::failed: return "failed";
    }
    return "unknown";
}

bool isTerminal(SessionState state) noexcept {
    return state == SessionState::completed ||
        state == SessionState::cancelled || state == SessionState::failed;
}

SessionCoordinator::SessionCoordinator(ClipID clip, Epoch epoch)
    : clip_(clip), epoch_(epoch) {}

Status SessionCoordinator::requireIntakeOpen() const {
    switch (state_) {
        case SessionState::ready:
        case SessionState::running:
            return success();
        case SessionState::draining:
            return makeError(domain::runtime, ErrorCode::notReady,
                             "会话正在排空，不再接收新帧");
        case SessionState::cancelling:
        case SessionState::cancelled:
            return makeError(domain::runtime, ErrorCode::cancelled,
                             "会话已取消");
        case SessionState::failing:
        case SessionState::failed:
            return makeError(domain::runtime, ErrorCode::internalError,
                             "会话已失败，不再接收新帧");
        case SessionState::completed:
            return makeError(domain::runtime, ErrorCode::notReady,
                             "会话已完成，终态不可复用");
    }
    return makeError(domain::runtime, ErrorCode::internalError, "未知会话状态");
}

Status SessionCoordinator::accept(const FrameSet& frames) {
    Status open = requireIntakeOpen();
    if (!open) return open;

    const FrameID& id = frames.id();
    if (id.clip != clip_ || id.epoch != epoch_) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "帧不属于本会话的 clip/epoch")
            .at(id);
    }
    if (frames.cameraCount() == 0) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "FrameSet 不含任何观测")
            .at(id);
    }
    if (!lastAccepted_) {
        // 会话的第一帧必须是本 epoch 的 0 号。不允许从中间开始，
        // 那属于新建 epoch 的情况。
        if (id.sequence != 0) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "会话必须从本 epoch 的第 0 帧开始")
                .at(id);
        }
    } else if (!id.follows(*lastAccepted_)) {
        // 严格连续：跳帧和重复都不接受，且不推进状态。离线导出不丢帧。
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "帧序不连续；seek 或算法切换必须建立新 epoch")
            .at(id)
            .with("previousSequence", std::to_string(lastAccepted_->sequence));
    }

    lastAccepted_ = id;
    ++accepted_;
    state_ = SessionState::running;
    journal_[id.sequence];
    return success();
}

Status SessionCoordinator::recordCandidate(const FrameID& frame,
                                           StageStateCandidate candidate) {
    auto entry = journal_.find(frame.sequence);
    if (entry == journal_.end()) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "该帧未被接收，不能记录候选状态")
            .at(frame);
    }
    entry->second.push_back(candidate);
    return success();
}

Status SessionCoordinator::commit(const FrameID& frame) {
    if (state_ != SessionState::running &&
        state_ != SessionState::draining) {
        return makeError(domain::runtime, ErrorCode::notReady,
                         "当前状态不允许提交")
            .at(frame)
            .with("state", std::string{describe(state_)});
    }
    auto entry = journal_.find(frame.sequence);
    if (entry == journal_.end()) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "提交了未被接收的帧")
            .at(frame);
    }
    // 按帧序提交：N+1 不能先于 N 发布。
    if (lastCommitted_ && !frame.follows(*lastCommitted_)) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "提交顺序与帧序不一致")
            .at(frame)
            .with("lastCommitted", std::to_string(lastCommitted_->sequence));
    }
    if (!lastCommitted_ && frame.sequence != 0) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "第一次提交必须是本 epoch 的第 0 帧")
            .at(frame);
    }

    journal_.erase(entry);
    lastCommitted_ = frame;
    ++committed_;
    return success();
}

Status SessionCoordinator::fail(const FrameID& frame, Error error) {
    if (isTerminal(state_)) {
        return makeError(domain::runtime, ErrorCode::notReady,
                         "终态会话不能再次失败");
    }
    // 丢弃该帧及其后所有候选状态：依赖污染状态的帧不能继续推进。
    for (auto entry = journal_.begin(); entry != journal_.end();) {
        entry = entry->first >= frame.sequence ? journal_.erase(entry)
                                               : std::next(entry);
    }
    failure_ = std::move(error).at(frame);
    state_ = SessionState::failing;
    return success();
}

Status SessionCoordinator::beginDrain() {
    if (state_ != SessionState::ready && state_ != SessionState::running) {
        return makeError(domain::runtime, ErrorCode::notReady,
                         "当前状态不能进入排空")
            .with("state", std::string{describe(state_)});
    }
    state_ = SessionState::draining;
    return success();
}

Status SessionCoordinator::finishDrain() {
    if (state_ != SessionState::draining) {
        return makeError(domain::runtime, ErrorCode::notReady,
                         "只有排空中的会话才能完成");
    }
    if (!journal_.empty()) {
        // 还有帧被接收但没提交，说明排空没有真正完成。
        return makeError(domain::runtime, ErrorCode::notReady,
                         "仍有已接收但未提交的帧")
            .with("pendingFrames", std::to_string(journal_.size()));
    }
    state_ = SessionState::completed;
    return success();
}

Status SessionCoordinator::cancel() {
    if (isTerminal(state_)) {
        return makeError(domain::runtime, ErrorCode::notReady,
                         "终态会话不能取消");
    }
    state_ = SessionState::cancelling;
    return success();
}

Status SessionCoordinator::finishCancel() {
    if (state_ != SessionState::cancelling &&
        state_ != SessionState::failing) {
        return makeError(domain::runtime, ErrorCode::notReady,
                         "只有取消中或失败中的会话才能进入终态");
    }
    // 在途工作已经终止或失效后，候选状态整体丢弃。
    journal_.clear();
    state_ = state_ == SessionState::cancelling ? SessionState::cancelled
                                                : SessionState::failed;
    return success();
}

const Error* SessionCoordinator::failure() const noexcept {
    return failure_ ? &*failure_ : nullptr;
}

}  // namespace pano
