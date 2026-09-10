#pragma once

// 会话的生命周期与状态提交。
//
// 两条规则决定了这里的全部设计：
//
//   1. 半帧成功不能污染下一帧。任一任务失败，就丢弃该帧及其依赖的全部候选
//      状态，停止后续输入并汇合在途任务。v1 不尝试自动重跑污染过的会话。
//   2. 终态不可复用。新片段、seek 或算法切换创建新 session/epoch，
//      而不是 reset + initialize 那种半初始化组合。

#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/runtime/frame_set.hpp"

namespace pano {

enum class SessionState : std::uint8_t {
    // 工厂成功即就绪，不存在"已构造但未初始化"的中间态。
    ready,
    running,
    // EOF 后排空在途工作。
    draining,
    completed,
    cancelling,
    cancelled,
    // 失败后仍需汇合在途任务，之后才是 failed。
    failing,
    failed,
};

std::string_view describe(SessionState state) noexcept;
bool isTerminal(SessionState state) noexcept;

// 一个有状态 stage 在某一帧上的候选状态。
//
// 候选先记进 journal，只有整帧成功后才由 Coordinator 一次性提交。
// 无法隔离自身状态的 provider 声明为 opaqueSequentialState：它的帧间推进
// 必须等待前帧提交，取消或失败后实例销毁。
struct StageStateCandidate {
    StageID stage;
    // 状态描述的指纹。提交的是描述，不是可跨设备复用的句柄。
    std::uint64_t fingerprint = 0;
    bool isolatable = true;
};

// 单生产者的有序执行协调器。
//
// 提交入口只有一个逻辑生产者，同一 session 的 submit 必须按序；调用线程
// 可以变化。取消与进度查询允许从其他线程调用。
class SessionCoordinator {
public:
    explicit SessionCoordinator(ClipID clip, Epoch epoch);

    SessionState state() const noexcept { return state_; }

    // 第一步 Validate：检查 epoch / sequence 与相机集合。失败时不接收该帧，
    // 也不推进任何状态。
    Status accept(const FrameSet& frames);

    // 第二步 Prepare candidate：记录各有状态 stage 的候选状态。
    Status recordCandidate(const FrameID& frame, StageStateCandidate candidate);

    // 第四步 Commit：整帧成功后按帧序一次性提交。提交步骤本身不执行可失败
    // 的设备操作，也不做临时分配。
    Status commit(const FrameID& frame);

    // 任一任务失败：丢弃该帧及其候选，停止接收新输入。
    Status fail(const FrameID& frame, Error error);

    // EOF：停止预取，排空在途，然后进入 completed。
    Status beginDrain();
    Status finishDrain();

    // 取消：先禁止新提交，再等待已提交的设备工作终止。
    Status cancel();
    Status finishCancel();

    // 进度。accepted 与 committed 是不同的数：帧被接收不等于结果已发布。
    std::uint64_t acceptedCount() const noexcept { return accepted_; }
    std::uint64_t committedCount() const noexcept { return committed_; }
    // 失败原因。仅在 failing / failed 状态下有值。
    const Error* failure() const noexcept;

private:
    Status requireIntakeOpen() const;

    ClipID clip_;
    Epoch epoch_;
    SessionState state_ = SessionState::ready;
    std::optional<FrameID> lastAccepted_;
    std::optional<FrameID> lastCommitted_;
    std::uint64_t accepted_ = 0;
    std::uint64_t committed_ = 0;
    std::optional<Error> failure_;
    // 每帧的候选状态，提交或失败时整体处理。
    std::unordered_map<std::uint64_t, std::vector<StageStateCandidate>>
        journal_;
};

}  // namespace pano
