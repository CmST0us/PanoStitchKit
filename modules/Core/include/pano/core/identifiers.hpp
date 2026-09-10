#pragma once

// 身份是领域事实的一部分。用强类型包装而不是裸整数：把相机序号当帧序号
// 传进去应该编译不过，而不是在运行期产生一张错位的全景图。

#include <compare>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>

namespace pano {

// 带标签的整数身份。相同底层类型、不同标签的 ID 之间不可隐式转换。
template <typename Tag, typename Underlying = std::uint64_t>
class Identifier {
public:
    using value_type = Underlying;

    constexpr Identifier() noexcept = default;
    constexpr explicit Identifier(Underlying value) noexcept : value_(value) {}

    constexpr Underlying value() const noexcept { return value_; }
    // 0 保留给"未指定"。缺失的身份和一个恰好为零的身份必须能区分。
    constexpr bool valid() const noexcept { return value_ != 0; }

    friend constexpr auto operator<=>(Identifier, Identifier) noexcept = default;

private:
    Underlying value_{};
};

struct ClipTag;
struct CameraTag;
struct StageTag;
struct SessionTag;
struct PlanTag;

// 一段连续采集的内容标识。
using ClipID = Identifier<ClipTag>;
// rig 中的一路相机。CameraID 是标签，不是数组下标——不要用它的大小关系
// 表达 master/slave。
using CameraID = Identifier<CameraTag, std::uint32_t>;
// 算法图中的一个节点。
using StageID = Identifier<StageTag, std::uint32_t>;
using SessionID = Identifier<SessionTag>;
using PlanID = Identifier<PlanTag>;

// 时间轴的世代。seek、算法切换或新片段都会推进 epoch；同一 epoch 内
// sequence 必须严格连续。跨 epoch 的 sequence 之间没有连续性可言。
using Epoch = Identifier<struct EpochTag, std::uint32_t>;

// 一帧的完整身份。同一 clip 的同一 epoch 内，sequence 从 0 开始严格递增。
struct FrameID {
    ClipID clip;
    Epoch epoch;
    std::uint64_t sequence = 0;

    friend constexpr bool operator==(const FrameID&, const FrameID&) noexcept
        = default;

    // 是否与另一帧处在同一条连续序列上。跨 clip 或跨 epoch 一律为 false。
    constexpr bool sameSequenceAs(const FrameID& other) const noexcept {
        return clip == other.clip && epoch == other.epoch;
    }

    // 本帧是否紧接在 previous 之后。运行时用它执行严格连续帧契约：
    // 不连续不是"跳过几帧"，而是必须显式建立新 epoch。
    constexpr bool follows(const FrameID& previous) const noexcept {
        return sameSequenceAs(previous) && sequence == previous.sequence + 1;
    }

    constexpr FrameID next() const noexcept {
        return FrameID{clip, epoch, sequence + 1};
    }
};

std::string describe(const FrameID& frame);

}  // namespace pano

template <typename Tag, typename Underlying>
struct std::hash<pano::Identifier<Tag, Underlying>> {
    std::size_t operator()(
        pano::Identifier<Tag, Underlying> id) const noexcept {
        return std::hash<Underlying>{}(id.value());
    }
};

template <>
struct std::hash<pano::FrameID> {
    std::size_t operator()(const pano::FrameID& frame) const noexcept {
        const std::size_t clip = std::hash<std::uint64_t>{}(frame.clip.value());
        const std::size_t epoch =
            std::hash<std::uint32_t>{}(frame.epoch.value());
        const std::size_t sequence = std::hash<std::uint64_t>{}(frame.sequence);
        return clip ^ (epoch << 1) ^ (sequence << 2);
    }
};
