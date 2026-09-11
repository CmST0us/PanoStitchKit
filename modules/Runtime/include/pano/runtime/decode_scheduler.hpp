#pragma once

// 按 demux **登记过的** PTS 配对多路解码输出。
//
// 与 `frame_joiner.hpp` 是两件事，不要合并：
//
//   * `FrameJoiner` 只看解码输出，按时间容差把各路凑成一帧；
//   * 这里先记录 demux 往每路解码器送了哪些 PTS，再用那份登记决定**应该**出现
//     哪些帧对、以什么顺序出现。
//
// 差别不是"更严格一点"。只看输出的话，一路少解出一帧时另一路的后续帧会顺势
// 和更晚的帧配上——时间容差放宽一点就更容易发生——结果是整段视频从某一帧起
// 两眼错开一帧，画面仍然合理，接缝却全程偏。有登记在手，缺帧当场报错。
//
// ## 三条彼此独立的单调性
//
//   1. 每一路**登记**的 PTS 必须严格递增；
//   2. 每一路**解码输出**的 PTS 必须来自登记且不重复（解码器会重排，所以
//      这里不要求递增）；
//   3. **输出**的帧对 PTS 必须严格递增。
//
// 三条都要单独检查：只查第 1 条会漏掉解码器重复吐同一帧，只查第 3 条会让
// 一路的缺帧被另一路的后续帧掩盖。
//
// ## PTS 比较用交叉相乘，不转公共 timescale
//
// 两路的 timescale 可以不同。转到公共 timescale 需要 lcm 存在且不溢出；
// 交叉相乘只需要一个更宽的中间类型，而 `MediaTime` 的比较已经这么做了。

#include <cstddef>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/core/time.hpp"
#include "pano/runtime/frame_set.hpp"

namespace pano {

class DecodeScheduler {
public:
    // `cameras` 是这个 rig 的全部路数。顺序不承载语义——配对靠 CameraID，
    // 不靠位置。重复或空的列表是构造错误。
    DecodeScheduler(ClipID clip, Epoch epoch, std::vector<CameraID> cameras);
    ~DecodeScheduler();
    DecodeScheduler(DecodeScheduler&&) noexcept;
    DecodeScheduler& operator=(DecodeScheduler&&) noexcept;
    DecodeScheduler(const DecodeScheduler&) = delete;
    DecodeScheduler& operator=(const DecodeScheduler&) = delete;

    // demux 把一个包送进某一路解码器时调用。
    Status registerSubmitted(CameraID camera, const MediaTime& presentationTime);

    // 解码器异步吐出一帧时调用。PTS 必须已经登记过。
    Status pushDecoded(CameraID camera, CameraObservation observation);

    // 成功但返回空，表示当前最早的那一对还没到齐——**不会**跳过它去输出更晚的。
    Result<std::optional<FrameSet>> popReady();

    // 允许在解码器的异步输出全部回调之前就标记输入结束；此后仍可继续
    // `pushDecoded()`。
    Status endInput(CameraID camera);

    // 所有路都 EOF、所有帧对都已取走之后调用，做一致性收尾检查。
    Status finish();

    std::size_t emittedCount() const noexcept;
    std::size_t pendingDecodedCount() const noexcept;
    bool failed() const noexcept;
    bool finished() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace pano
