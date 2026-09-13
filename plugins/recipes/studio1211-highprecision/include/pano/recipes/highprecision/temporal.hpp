#pragma once

// HighPrecision 光流模型的**输入状态**：三帧特征滑窗、上一帧的流、逐帧清零的
// 迭代上下文，以及"是不是第一帧"。
//
// ## 这是一个纯操作
//
// 它不改任何状态，只按"当前特征 + 上一帧的输入状态 + 上一帧的结果"算出这一帧
// 该喂给模型的东西。**调用方只有在模型跑成功之后才提交返回的状态**——模型失败
// 时把历史推进一格，下一帧的滑窗里就混进了一帧从未产出结果的特征，而那不会
// 报错，只会让流场慢慢漂。
//
// ## 滑窗的方向
//
// `features[f]` 是从**最旧到最新**的三帧。推进时新的一帧落在末位，最旧的那一
// 帧掉出去：`result[t] = previous[t+1]`（t < 2），`result[2] = current`。
// 写反的话模型看到的是倒序的时间，而输出仍然是一张看起来正常的流场。

#include <array>
#include <cstddef>
#include <vector>
#include <span>
#include <optional>
#include <cstdint>

#include "pano/core/result.hpp"

namespace pano::recipes::highprecision {

// 主干网络四个尺度的特征：s16_00、s16_01、s8_00、s8_01。
using Features = std::array<std::vector<float>, 4>;
// 两个方向的流场。
using Flows = std::array<std::vector<float>, 2>;

struct FlowInputs {
    // 每个尺度三帧，从最旧到最新。
    std::array<std::array<std::vector<float>, 3>, 4> features;
    Flows previousFlow;
    // s16 与 s8 两级的迭代上下文。**每帧清零**——它不跨帧携带信息。
    std::array<std::vector<float>, 2> iterationContext;
    // 第一帧为 1，之后为 0。模型用它决定要不要信任 previousFlow。
    float isFirstFrame = 1.0F;
};

// Borrowed model inputs. Views remain valid until prepare/discard/reset (or
// commit for previousFlow); prediction must consume them synchronously.
struct FlowInputViews {
    std::array<std::array<std::span<const float>, 3>, 4> features;
    std::array<std::span<const float>, 2> previousFlow;
    std::array<std::span<const float>, 2> iterationContext;
    float isFirstFrame = 1.0F;
};
FlowInputViews flowInputViews(const FlowInputs&);

// Three slots: two committed feature frames and one tentative frame. Preparing
// never overwrites the committed pair. Only a successful blend may commit.
class FlowHistory {
public:
    FlowHistory();
    Result<FlowInputViews> prepare(Features&&);
    Status commit(Flows&&);
    void discard() noexcept;
    void reset() noexcept;
    bool pending() const noexcept { return pending_.has_value(); }
    std::uint64_t frameCount() const noexcept { return frames_; }
private:
    std::array<Features, 3> slots_;
    Flows previousFlow_;
    std::array<std::vector<float>, 2> contexts_;
    std::optional<std::size_t> pending_;
    std::size_t latest_ = 0;
    std::uint64_t frames_ = 0;
};

// 两个 previous 指针必须**同时为空或同时非空**。
//
// 只给一半意味着调用方把"第一帧"与"上一帧成功了"这两件事搞混了：给了上一帧的
// 输入却没给结果，模型会拿一张全零的流当成真的上一帧结果用。如实拒绝。
Result<FlowInputs> prepareFlowInputs(const Features& current,
                                     const FlowInputs* previous = nullptr,
                                     const Flows* previousResult = nullptr);

}  // namespace pano::recipes::highprecision
