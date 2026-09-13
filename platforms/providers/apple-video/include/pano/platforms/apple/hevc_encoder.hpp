#pragma once

// VideoToolbox 的 HEVC Main10 编码器。**没有软件回退**（`requireHardware` 为真时）。
//
// 输出是 `containers::hevc::Sample`——与解复用器产出、MP4 muxer 消费的是**同一个
// 类型**。编码器产出自己的样本类型，然后在某处逐字段拷贝过去，是这条链上最容易
// 出错的地方：拷漏一个 optional 字段不报错，只是某一帧的 hvcC 不见了。
//
// ## 同步帧上必须带两样东西
//
// 参数集（VPS/SPS/PPS）与完整的 hvcC。两者都从 VideoToolbox 的 format description
// 取，**而不是**从参数集重新组装——重新组装要猜 profile compatibility、constraint、
// level 与 temporal-layer 字段，猜错了播放端才发现。
//
// ## 时间
//
// `decodeTime` 在禁止帧重排时 VideoToolbox 常给 invalid，表示与 pts 相同；这时补齐。
// **允许重排时绝不补**——那时 invalid 意味着真的缺失，猜一个值会把整条流的顺序搞错。

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "pano/containers/hevc/bitstream.hpp"
#include "pano/contracts/image.hpp"
#include "pano/contracts/p010.hpp"
#include "pano/core/result.hpp"
#include "pano/core/time.hpp"

namespace pano::platforms::apple {

struct HevcEncoderConfig {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t averageBitrate = 0;
    std::uint32_t keyframeInterval = 60;
    std::uint32_t frameRateNumerator = 30000;
    std::uint32_t frameRateDenominator = 1001;
    ColorSpec color;
    bool realTime = false;
    // 未设置时完全沿用编码器在给定码率下的默认策略。
    std::optional<double> quality;
    // 只在调用方明确选择时设置；VideoToolbox 不支持该属性时创建失败，不静默忽略。
    bool prioritizeSpeedOverQuality = false;
    bool allowFrameReordering = false;
    bool requireHardware = true;
};

// 配置是否可用。**不碰 VideoToolbox**，因此在任何平台都能跑。
Status validateEncoderConfig(const HevcEncoderConfig& config);

bool videoToolboxEncoderAvailable() noexcept;

class HevcEncoder {
public:
    static Result<std::unique_ptr<HevcEncoder>> create(const HevcEncoderConfig& config);
    ~HevcEncoder();
    HevcEncoder(const HevcEncoder&) = delete;
    HevcEncoder& operator=(const HevcEncoder&) = delete;

    bool hardwareAccelerated() const noexcept;

    // 提交一帧 host P010。尺寸必须与配置一致。
    Status encode(const ConstP010Image& frame, MediaTime presentationTime,
                  MediaTime duration,
                  std::vector<containers::hevc::Sample>& completed);

    // The alias points to a CVPixelBuffer and pins all producer resources until
    // the encode callback completes (including dropped/error callbacks).
    Status encodeNative(std::shared_ptr<void> frame, MediaTime presentationTime,
                        MediaTime duration, std::vector<containers::hevc::Sample>& completed);

    Status drain(std::vector<containers::hevc::Sample>& completed);
    Status finish(std::vector<containers::hevc::Sample>& completed);

private:
    struct State;
    explicit HevcEncoder(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

}  // namespace pano::platforms::apple
