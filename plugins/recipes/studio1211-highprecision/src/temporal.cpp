#include "pano/recipes/highprecision/temporal.hpp"
#include <algorithm>

namespace pano::recipes::highprecision {
namespace {

// 四个尺度的特征长度。**写死**是有意的：它们是模型的固定形状，从输入推导
// 就等于接受任何形状，而形状错了模型不会报错，只会给出没有意义的流场。
constexpr std::size_t kFeatureSizes[] = {
    2U * 192U * 6U * 48U,   // s16_00
    2U * 192U * 6U * 48U,   // s16_01
    2U * 192U * 12U * 96U,  // s8_00
    2U * 192U * 12U * 96U,  // s8_01
};
constexpr std::size_t kFlowSize = 2U * 96U * 768U;
constexpr std::size_t kContextS16 = 64U * 6U * 48U;
constexpr std::size_t kContextS8 = 64U * 12U * 96U;

}  // namespace

FlowInputViews flowInputViews(const FlowInputs& input) {
    FlowInputViews result;
    for (unsigned f=0; f<4; ++f)
        for (unsigned t=0; t<3; ++t) result.features[f][t] = input.features[f][t];
    for (unsigned i=0; i<2; ++i) {
        result.previousFlow[i] = input.previousFlow[i];
        result.iterationContext[i] = input.iterationContext[i];
    }
    result.isFirstFrame = input.isFirstFrame;
    return result;
}
FlowHistory::FlowHistory() {
    for (auto& flow : previousFlow_) flow.resize(kFlowSize, 0.0F);
    contexts_[0].resize(kContextS16, 0.0F);
    contexts_[1].resize(kContextS8, 0.0F);
}
Result<FlowInputViews> FlowHistory::prepare(Features&& current) {
    if (pending_) return makeError(domain::core, ErrorCode::notReady, "Uncommitted flow history");
    for (unsigned f=0; f<4; ++f)
        if (current[f].size() != kFeatureSizes[f])
            return makeError(domain::core, ErrorCode::invalidArgument, "Invalid feature shape");
    const auto next = frames_ ? (latest_ + 1) % 3 : 0;
    slots_[next] = std::move(current);
    pending_ = next;
    FlowInputViews result;
    for (unsigned f=0; f<4; ++f) {
        result.features[f][0] = slots_[frames_ >= 2 ? (latest_ + 2) % 3 : frames_ ? latest_ : next][f];
        result.features[f][1] = slots_[frames_ ? latest_ : next][f];
        result.features[f][2] = slots_[next][f];
    }
    for (unsigned i=0; i<2; ++i) {
        result.previousFlow[i] = previousFlow_[i];
        result.iterationContext[i] = contexts_[i];
    }
    result.isFirstFrame = frames_ ? 0.0F : 1.0F;
    return result;
}
Status FlowHistory::commit(Flows&& flows) {
    if (!pending_) return makeError(domain::core, ErrorCode::notReady, "No pending flow history");
    for (const auto& flow : flows)
        if (flow.size() != kFlowSize)
            return makeError(domain::core, ErrorCode::invalidArgument, "Invalid flow shape");
    previousFlow_ = std::move(flows);
    latest_ = *pending_;
    pending_.reset();
    ++frames_;
    return success();
}
void FlowHistory::discard() noexcept {
    if (pending_) slots_[*pending_] = Features{};
    pending_.reset();
}
void FlowHistory::reset() noexcept {
    for (auto& slot : slots_) slot = Features{};
    for (auto& flow : previousFlow_) std::fill(flow.begin(), flow.end(), 0.0F);
    pending_.reset(); latest_ = 0; frames_ = 0;
}

Result<FlowInputs> prepareFlowInputs(const Features& current,
                                     const FlowInputs* previous,
                                     const Flows* previousResult) {
    // 两个指针必须同时为空或同时非空——见头文件。
    if (static_cast<bool>(previous) != static_cast<bool>(previousResult)) {
        return makeError(domain::core, ErrorCode::invalidArgument,
                         "HighPrecision 的历史要求同时给出上一帧的输入与结果");
    }
    for (unsigned f = 0; f < 4U; ++f) {
        if (current[f].size() != kFeatureSizes[f]) {
            return makeError(domain::core, ErrorCode::invalidArgument,
                             "HighPrecision 主干特征的形状不符");
        }
        if (previous != nullptr) {
            for (const std::vector<float>& slot : previous->features[f]) {
                if (slot.size() != kFeatureSizes[f]) {
                    return makeError(domain::core, ErrorCode::invalidArgument,
                                     "HighPrecision 特征历史的形状不符");
                }
            }
        }
    }
    if (previousResult != nullptr) {
        for (const std::vector<float>& flow : *previousResult) {
            if (flow.size() != kFlowSize) {
                return makeError(domain::core, ErrorCode::invalidArgument,
                                 "HighPrecision 上一帧流场的形状不符");
            }
        }
    }

    FlowInputs result;
    // 滑窗向前推一格：最旧的掉出去，当前帧落在末位。
    // `t + 1` 这个下标写错方向的话模型看到的是倒序的时间，而输出仍然是一张
    // 看起来正常的流场。
    for (unsigned f = 0; f < 4U; ++f) {
        for (unsigned t = 0; t < 3U; ++t) {
            result.features[f][t] = (previous != nullptr && t < 2U)
                ? previous->features[f][t + 1U]
                : current[f];
        }
    }
    if (previousResult != nullptr) {
        result.previousFlow = *previousResult;
    } else {
        for (std::vector<float>& flow : result.previousFlow) {
            flow.assign(kFlowSize, 0.0F);
        }
    }
    // 迭代上下文**每帧清零**：它不跨帧携带信息。留着上一帧的内容会让
    // 迭代从一个与本帧无关的起点开始。
    result.iterationContext[0].assign(kContextS16, 0.0F);
    result.iterationContext[1].assign(kContextS8, 0.0F);
    result.isFirstFrame = previous != nullptr ? 0.0F : 1.0F;
    return result;
}

}  // namespace pano::recipes::highprecision
