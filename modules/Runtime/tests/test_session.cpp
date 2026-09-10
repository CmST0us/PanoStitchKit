// 会话契约：严格帧序、失败停止推进、终态不可复用、提交按序、
// accepted 与 committed 是不同的数。

#include <iostream>

#include "pano/runtime/session.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << __FILE__ << ':' << __LINE__                         \
                      << ": CHECK failed: " #condition << '\n';             \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

using namespace pano;

constexpr ClipID kClip{1};
constexpr Epoch kEpoch{1};
constexpr CameraID kLeft{1};

FrameSet frame(std::uint64_t sequence, ClipID clip = kClip,
               Epoch epoch = kEpoch) {
    std::vector<CameraObservation> observations;
    observations.push_back(CameraObservation{
        kLeft, MediaTime::makeUnchecked(static_cast<std::int64_t>(sequence),
                                        90000, clocks::presentation),
        ImageSurface{}});
    return FrameSet{FrameID{clip, epoch, sequence}, std::move(observations)};
}

void testStartsReady() {
    SessionCoordinator session{kClip, kEpoch};
    // 工厂成功即就绪：不存在"已构造但未初始化"的中间态。
    CHECK(session.state() == SessionState::ready);
    CHECK(!isTerminal(SessionState::ready));
    CHECK(isTerminal(SessionState::completed));
    CHECK(isTerminal(SessionState::cancelled));
    CHECK(isTerminal(SessionState::failed));
}

void testStrictSequenceContinuity() {
    SessionCoordinator session{kClip, kEpoch};
    CHECK(session.accept(frame(0)).hasValue());
    CHECK(session.state() == SessionState::running);
    CHECK(session.accept(frame(1)).hasValue());

    // 跳帧：离线导出不丢帧，因此必须拒绝，且不推进状态。
    auto skipped = session.accept(frame(3));
    CHECK(!skipped.hasValue());
    CHECK(session.acceptedCount() == 2);

    // 重复同一帧同样拒绝。
    CHECK(!session.accept(frame(1)).hasValue());
    CHECK(session.acceptedCount() == 2);

    // 拒绝之后仍能接着收正确的下一帧——失败的校验没有破坏状态。
    CHECK(session.accept(frame(2)).hasValue());
    CHECK(session.acceptedCount() == 3);
}

void testMustStartAtFirstFrame() {
    SessionCoordinator session{kClip, kEpoch};
    // 从中间开始属于新建 epoch 的情形，不能在旧会话里悄悄发生。
    CHECK(!session.accept(frame(5)).hasValue());
    CHECK(session.acceptedCount() == 0);
    CHECK(session.state() == SessionState::ready);
}

void testForeignEpochIsRejected() {
    SessionCoordinator session{kClip, kEpoch};
    CHECK(session.accept(frame(0)).hasValue());
    // seek 之后的帧带着新 epoch：它属于新会话，不能混进来。
    CHECK(!session.accept(frame(1, kClip, Epoch{2})).hasValue());
    // 别的片段同样不行。
    CHECK(!session.accept(frame(1, ClipID{2}, kEpoch)).hasValue());
}

void testCommitFollowsFrameOrder() {
    SessionCoordinator session{kClip, kEpoch};
    CHECK(session.accept(frame(0)).hasValue());
    CHECK(session.accept(frame(1)).hasValue());

    // N+1 不能先于 N 发布。
    CHECK(!session.commit(FrameID{kClip, kEpoch, 1}).hasValue());
    CHECK(session.commit(FrameID{kClip, kEpoch, 0}).hasValue());
    CHECK(session.commit(FrameID{kClip, kEpoch, 1}).hasValue());
    CHECK(session.committedCount() == 2);

    // 没被接收的帧不能提交。
    CHECK(!session.commit(FrameID{kClip, kEpoch, 7}).hasValue());
}

void testAcceptedIsNotCommitted() {
    SessionCoordinator session{kClip, kEpoch};
    CHECK(session.accept(frame(0)).hasValue());
    CHECK(session.accept(frame(1)).hasValue());
    CHECK(session.accept(frame(2)).hasValue());
    // 帧被接收不等于结果已发布：进度必须分别报告。
    CHECK(session.acceptedCount() == 3);
    CHECK(session.committedCount() == 0);
    CHECK(session.commit(FrameID{kClip, kEpoch, 0}).hasValue());
    CHECK(session.acceptedCount() == 3);
    CHECK(session.committedCount() == 1);
}

void testFailureStopsIntakeAndDiscardsCandidates() {
    SessionCoordinator session{kClip, kEpoch};
    CHECK(session.accept(frame(0)).hasValue());
    CHECK(session.accept(frame(1)).hasValue());
    CHECK(session.recordCandidate(FrameID{kClip, kEpoch, 1},
                                  StageStateCandidate{StageID{1}, 0xabc, true})
              .hasValue());

    CHECK(session.fail(FrameID{kClip, kEpoch, 1},
                       makeError(domain::platform, ErrorCode::deviceLost,
                                 "GPU 提交失败"))
              .hasValue());
    CHECK(session.state() == SessionState::failing);
    CHECK(session.failure() != nullptr);
    if (session.failure()) {
        CHECK(session.failure()->code() == ErrorCode::deviceLost);
        // 失败带着帧身份，诊断不用再去别处找是哪一帧。
        CHECK(session.failure()->frame().has_value());
    }

    // 停止后续输入。
    CHECK(!session.accept(frame(2)).hasValue());
    // 被丢弃的帧不能再提交：它依赖的候选状态已经作废。
    CHECK(!session.commit(FrameID{kClip, kEpoch, 1}).hasValue());

    CHECK(session.finishCancel().hasValue());
    CHECK(session.state() == SessionState::failed);
}

void testCandidateRequiresAcceptedFrame() {
    SessionCoordinator session{kClip, kEpoch};
    // 没被接收的帧不能记录候选状态。
    CHECK(!session.recordCandidate(FrameID{kClip, kEpoch, 0},
                                   StageStateCandidate{StageID{1}, 1, true})
               .hasValue());
}

void testDrainRequiresAllFramesCommitted() {
    SessionCoordinator session{kClip, kEpoch};
    CHECK(session.accept(frame(0)).hasValue());
    CHECK(session.beginDrain().hasValue());
    CHECK(session.state() == SessionState::draining);
    // 排空中不再接收新帧。
    CHECK(!session.accept(frame(1)).hasValue());
    // 还有已接收未提交的帧时，排空没有真正完成。
    CHECK(!session.finishDrain().hasValue());

    CHECK(session.commit(FrameID{kClip, kEpoch, 0}).hasValue());
    CHECK(session.finishDrain().hasValue());
    CHECK(session.state() == SessionState::completed);
}

void testTerminalStateIsNotReusable() {
    SessionCoordinator session{kClip, kEpoch};
    CHECK(session.accept(frame(0)).hasValue());
    CHECK(session.commit(FrameID{kClip, kEpoch, 0}).hasValue());
    CHECK(session.beginDrain().hasValue());
    CHECK(session.finishDrain().hasValue());

    // 新片段、seek 或算法切换要创建新 session，而不是 reset + initialize。
    CHECK(!session.accept(frame(1)).hasValue());
    CHECK(!session.beginDrain().hasValue());
    CHECK(!session.cancel().hasValue());
}

void testCancellation() {
    SessionCoordinator session{kClip, kEpoch};
    CHECK(session.accept(frame(0)).hasValue());
    CHECK(session.cancel().hasValue());
    CHECK(session.state() == SessionState::cancelling);
    // 先禁止新提交，再等已提交的设备工作终止。
    CHECK(!session.accept(frame(1)).hasValue());
    CHECK(session.finishCancel().hasValue());
    CHECK(session.state() == SessionState::cancelled);
}

}  // namespace

int main() {
    testStartsReady();
    testStrictSequenceContinuity();
    testMustStartAtFirstFrame();
    testForeignEpochIsRejected();
    testCommitFollowsFrameOrder();
    testAcceptedIsNotCommitted();
    testFailureStopsIntakeAndDiscardsCandidates();
    testCandidateRequiresAcceptedFrame();
    testDrainRequiresAllFramesCommitted();
    testTerminalStateIsNotReusable();
    testCancellation();

    if (failures != 0) {
        std::cerr << failures << " session assertion(s) failed\n";
        return 1;
    }
    std::cout << "session contracts passed\n";
    return 0;
}
