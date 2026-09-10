#pragma once

// 按 PTS 配对多路解码输出。
//
// 解码器会重排，两路的输出顺序也不保证一致，因此配对必须按归一化后的
// 呈现时间做，而不是按到达顺序。默认严格匹配：缺眼、重复时间戳都返回明确
// 错误，而不是凑合出一帧。允许容差的配对必须由 profile 显式声明——它不能
// 被当作"更宽容一点"的默认值悄悄套用到所有机型上。

#include <deque>
#include <optional>
#include <unordered_map>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/runtime/frame_set.hpp"

namespace pano {

// 配对策略。
struct JoinPolicy {
    // 允许的时间差。默认零：两路必须落在同一个呈现时刻。
    std::optional<MediaTime> tolerance;
    // 每路允许积压的观测数。超过它说明另一路已经落后太多，属于预算问题，
    // 应当报错而不是无界缓存。
    std::size_t maxPending = 8;
};

class FrameJoiner {
public:
    // expectedCameras 描述这个 rig 有几路、分别是谁。领域可表示 N 路；
    // 具体配方限定 N 的取值。
    FrameJoiner(ClipID clip, Epoch epoch, std::vector<CameraID> expectedCameras,
                JoinPolicy policy = {});

    // 提交一路观测。重复的 (camera, time) 会被拒绝：同一路的同一时刻出现
    // 两次意味着上游有问题，静默覆盖会让问题延后暴露。
    Status submit(CameraObservation observation);

    // 取出一个已完整配对的 FrameSet。尚不完整时返回 nullopt。
    Result<std::optional<FrameSet>> tryJoin();

    // 两路解码都 drain 完毕后调用。此时仍有残留观测说明缺眼，必须报错，
    // 而不是当作正常结束。
    Status endOfStream();

    std::size_t pendingCount(CameraID camera) const noexcept;
    std::uint64_t joinedCount() const noexcept { return nextSequence_; }

private:
    struct Queue {
        CameraID camera;
        std::deque<CameraObservation> observations;
    };
    Queue* queueFor(CameraID camera) noexcept;
    const Queue* queueFor(CameraID camera) const noexcept;
    Result<bool> withinTolerance(const MediaTime& a, const MediaTime& b) const;

    ClipID clip_;
    Epoch epoch_;
    JoinPolicy policy_;
    std::vector<Queue> queues_;
    std::uint64_t nextSequence_ = 0;
    bool endOfStream_ = false;
};

}  // namespace pano
