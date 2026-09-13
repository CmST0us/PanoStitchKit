#pragma once

// VideoToolbox 的 HEVC Main10 解码器。**没有软件回退**。
//
// 与 Rockchip MPP 那个解码器刻意保持同一形状：同样的参数集来源
// （`pano/containers/hevc`）、同样的时间类型（`MediaTime`）、同样的输出缓冲
// （`pano::P010Buffer`）。两个平台实现同一份契约，这是架构要证明的事情之一。
//
// 不同的地方也说清楚：
//
//   输出种类   MPP 能交出原生 DMA-BUF（NV15 / AFBC），这里交出的是 CVPixelBuffer。
//              默认输出 host P010；retainNative 保留 CVPixelBuffer，供组合根导入 Metal。
//   颜色附件   VideoToolbox 解出来的 buffer 在某些 macOS / 码流 VUI 组合下附件不
//              完整。旧实现用已经 fail-closed 校验过的 decoder config 补齐，
//              这里照搬——否则"缺标签"会被下游静默当成 BT.709。
//
// 调用必须串行。`finish()` 排空延迟帧并等待异步解码结束。

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "pano/containers/hevc/bitstream.hpp"
#include "pano/contracts/image.hpp"
#include "pano/contracts/p010.hpp"
#include "pano/core/result.hpp"
#include "pano/core/time.hpp"

namespace pano::platforms::apple {

struct HevcDecoderConfig {
    containers::hevc::ParameterSets parameterSets;
    // 解码输出的附件不完整时用它补齐。必须显式给，不默认 BT.709——默认值会把
    // "调用方没想清楚"变成一个看起来正常的结果。
    ColorSpec color;
    // 为 false 时允许软件解码器。产品路径应保持 true。
    bool requireHardware = true;
    bool retainNative = false;
};

// 配置是否可解。**不碰 VideoToolbox**，因此在非 Apple 机器上也能跑——"这份参数集
// 不是 4:2:0 Main10"的答案不该因为换了台机器而不同。
Status validateDecoderConfig(const HevcDecoderConfig& config);

struct DecodedFrame {
    MediaTime presentationTime;
    MediaTime duration;
    std::shared_ptr<P010Buffer> host;
    std::shared_ptr<void> native;
    ImageDescriptor descriptor;
};

// 这台机器上有没有 VideoToolbox。
bool videoToolboxAvailable() noexcept;

class HevcDecoder {
public:
    static Result<std::unique_ptr<HevcDecoder>> create(const HevcDecoderConfig& config);
    ~HevcDecoder();
    HevcDecoder(const HevcDecoder&) = delete;
    HevcDecoder& operator=(const HevcDecoder&) = delete;

    bool hardwareAccelerated() const noexcept;

    // 提交一个 **4 字节长度前缀**的 access unit（不是 Annex-B）。
    Status decode(std::span<const std::uint8_t> accessUnit, MediaTime presentationTime,
                  MediaTime decodeTime, MediaTime duration,
                  std::vector<DecodedFrame>& completed);

    Status drain(std::vector<DecodedFrame>& completed);
    Status finish(std::vector<DecodedFrame>& completed);

private:
    struct State;
    explicit HevcDecoder(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

}  // namespace pano::platforms::apple
