#pragma once

#include <cstddef>
#include <memory>
#include <optional>

#include "panostitchkit/osv_demuxer.hpp"
#include "panostitchkit/status.hpp"
#include "panostitchkit/video_toolbox_codec.hpp"

namespace panostitchkit {

struct OsvDecodedFramePair {
    VideoCodecTime pts;
    DecodedVideoFrame camera01_slave;
    DecodedVideoFrame camera00_master;
};

// 双路 OSV 硬解的有序屏障。调用方按 demux 顺序先登记每个已提交给 decoder
// 的 PTS，再把任意回调顺序的解码帧送入；只有当前最小期望 PTS 的两眼都到齐，
// popReady() 才会返回一对。这样异步 VideoToolbox 回调不会改变有状态
// MNN/CPST/EIS 的 frame_index 顺序。
//
// 每路输入 PTS 必须严格递增，两路集合必须完全相同。重复 PTS、缺眼、未登记
// 的解码输出、EOF 后仍缺帧或 finish 前未消费完都会使实例永久失败闭合。
class OsvDualCameraFrameScheduler {
public:
    OsvDualCameraFrameScheduler();
    ~OsvDualCameraFrameScheduler();
    OsvDualCameraFrameScheduler(OsvDualCameraFrameScheduler&&) noexcept;
    OsvDualCameraFrameScheduler& operator=(
        OsvDualCameraFrameScheduler&&) noexcept;
    OsvDualCameraFrameScheduler(const OsvDualCameraFrameScheduler&) = delete;
    OsvDualCameraFrameScheduler& operator=(
        const OsvDualCameraFrameScheduler&) = delete;

    Status registerSubmittedFrame(OsvCamera camera, VideoCodecTime pts);
    Status pushDecodedFrame(OsvCamera camera, DecodedVideoFrame frame);

    // 成功且 optional 为空表示当前最小 PTS 尚未双眼到齐，不能越过它输出更晚帧。
    Result<std::optional<OsvDecodedFramePair>> popReady();

    // 可以在 decoder 的异步输出全部回调前标记输入 EOF；此后仍允许 push 解码
    // 输出。两路都 end 后必须消费完所有 pair，再调用 finish() 完成一致性检查。
    Status endInput(OsvCamera camera);
    Status finish();

    std::size_t emittedPairCount() const noexcept;
    std::size_t pendingDecodedFrameCount() const noexcept;
    bool failed() const noexcept;
    bool finished() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace panostitchkit
