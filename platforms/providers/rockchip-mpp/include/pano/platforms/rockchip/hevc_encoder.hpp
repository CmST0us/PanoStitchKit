#pragma once

// Rockchip MPP 的 HEVC 编码器：Main/8-bit 与 **Main10/P010** 两档。**没有软件回退**。
//
// 理由与解码侧逐字相同：一个悄悄降级到软件编码的路径会以"慢十倍"的形式出现，
// 而不是以错误的形式——那种问题要靠看时间才能发现。这里宁可失败。
//
// ## 为什么要它：新架构在板子上**出不了片**
//
// 解码侧已经有 `MppVideoDecoding`，输出端却只有 Apple 那一个 `VideoEncoderFactory`。
// 于是板子上的 `PanoramaSession` 即使能解码、能拼接，`encodesOutput()` 那条口也开不
// 出编码器——也就是说新链在 Linux 上**没有产品路径的出口**。这是 P5 的必要条件之一。
//
// ## 两种输入，来源不同
//
//   hostNv12     主机内存里的 NV12。要一次上传，但任何后端都能喂。
//   hostP010     主机内存里的 P010（10 bit 在 uint16 的**高**位）。产品的 ordinary
//                Main10 链就是这一档：新架构在板子上此前**出不了 10 bit 片**——
//                这个编码器只认 8 位，而产品的输出格式是 P010，于是
//                `session.openEncoder()` 在真素材上直接失败（"这个编码器只接 NV12
//                或 RGBA8 的 8 位输入"）。
//   nativeNv12   DMA-BUF 里的 NV12。零拷贝，由 RGA 或 GLES 的产物直接进编码器。
//   nativeRgba8  DMA-BUF 里的 RGBA8。硬件自己做 RGB→YUV，**它的舍入与 RGA 不一定
//                相同**——所以这是一个显式选项，不是"顺手也支持"。
//
// 三者不是同一件事的三档：选了 native 之后帧的所有权与对齐要求都变了
// （64 字节行跨度、16 行存储高度），所以它是配置项而不是运行期的自动选择。
//
// ## 输出
//
// 4 字节长度前缀的 HEVC（不是 Annex-B），同步帧带完整的 hvcC。
//
// **档次由输入决定，并且要核对 MPP 真的产出了它**：8 位输入要 Main（profileIdc 1、
// bitDepth 8），P010 输入要 Main10（profileIdc 2、bitDepth 10）。配了不等于给了
// ——MPP 交出别的档次时构造直接失败，而不是让封装器隐式收下这些样本。
//
// ## 定序
//
// 调用必须串行，`encode*` 是同步的、一次返回一个 access unit，PTS 必须严格递增。
// `last=true` 提交 EOS，之后不能再有帧。

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "pano/containers/hevc/bitstream.hpp"
#include "pano/containers/hevc/configuration.hpp"
#include "pano/core/result.hpp"
#include "pano/core/time.hpp"
#include "pano/interop/dmabuf/image.hpp"

namespace pano::platforms::rockchip {

enum class EncoderInput : std::uint8_t {
    hostNv12,
    hostP010,
    nativeNv12,
    nativeRgba8,
};

struct HevcEncoderConfig {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t frameRateNumerator = 30;
    std::uint32_t frameRateDenominator = 1;
    std::uint32_t keyframeInterval = 30;
    // 固定 QP。码率控制模式是 FIXQP——**不是**"没实现码率控制"，而是导出要的是
    // 可复现的输出，而 ABR 的码率决策依赖运行时间。
    unsigned quantizer = 26;
    EncoderInput input = EncoderInput::hostNv12;
};

// 配置是否可解。**不碰 MPP**，所以在没有 librockchip_mpp 的机器上也给同样的答案
// ——"这组尺寸/帧率/GOP 合不合法"不该因为换了台机器而不同。
Status validateEncoderConfig(const HevcEncoderConfig& config);

// 这台机器上有没有 MPP。
bool mppEncoderAvailable() noexcept;

// 这块硬件到底能不能编 **Main10**。
//
// **这件事只能量，不能从配置里读。** RK3588 上 `h265:profile = 2` 配得下去、
// `MPP_ENC_SET_CFG` 也返回成功，而它交回来的参数集仍然是 profileIdc 1 / bitDepth 8
// （板子实测）。于是"支持"这个问题只有一个可靠的问法：真的建一个 Main10 编码器，
// 看它交出来的档次是什么。第一次调用时量一次并记住——建一个 64×64 的上下文再销毁，
// 比在 `openEncoder` 上失败便宜得多，而那种失败正是 `supports()` 协议明确禁止的
// 答法（"不要返回 true 然后在第一帧失败"）。
bool mppMain10EncoderAvailable() noexcept;

// 主机内存里的一帧 NV12。两个平面的行跨度由调用方声明，它们可以不等于宽度。
struct HostNv12Frame {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    const std::uint8_t* luma = nullptr;
    const std::uint8_t* chroma = nullptr;
    std::size_t lumaRowStride = 0;
    std::size_t chromaRowStride = 0;
};

// 主机内存里的一帧 P010，**编码器的输入**。两个平面的行跨度按字节声明，可以带
// padding。
//
// 名字带 `Encode` 是因为解码那一侧已经有一个 `HostP010Frame`（`P010Buffer` 的别名，
// 解码器**产**出的那一份）。两者都在 `pano::platforms::rockchip` 里，同名会在同时
// 包含两个头的 TU 上直接编译失败——板子上就是这么发现的。
//
// 10 bit 的样本在 uint16 的**高**位（P010 的约定），低 6 位是 0。与 NV12 那一条
// 分开而不是加一个位深字段：两者的平面指针类型、行跨度单位与合法黑值都不同，
// 合成一个入口会让每次调用都要先判断自己走的是哪一半。
struct HostP010EncodeFrame {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    const std::uint16_t* luma = nullptr;
    const std::uint16_t* chroma = nullptr;
    std::size_t lumaRowStrideBytes = 0;
    std::size_t chromaRowStrideBytes = 0;
};

struct EncodedAccessUnit {
    std::vector<std::uint8_t> data;
    MediaTime presentationTime;
    MediaTime duration;
    bool keyframe = false;
    // 仅同步帧：完整的 hvcC 与它的参数集。非同步帧是**根本没有**，与"有一个长度
    // 为零的配置"不是一回事。
    std::optional<std::vector<std::uint8_t>> configuration;
    std::optional<containers::hevc::ParameterSets> parameterSets;
};

class HevcEncoder {
public:
    static Result<std::unique_ptr<HevcEncoder>> create(
        const HevcEncoderConfig& config);
    ~HevcEncoder();
    HevcEncoder(const HevcEncoder&) = delete;
    HevcEncoder& operator=(const HevcEncoder&) = delete;

    // 主机 NV12。配置成 native 时拒绝——不要悄悄替调用方上传。
    Result<EncodedAccessUnit> encodeHost(const HostNv12Frame& frame,
                                         MediaTime presentationTime,
                                         MediaTime duration, bool last = false);
    // 主机 P010。配置成别的输入时拒绝——不要替调用方做位深转换。
    Result<EncodedAccessUnit> encodeHostP010(const HostP010EncodeFrame& frame,
                                             MediaTime presentationTime,
                                             MediaTime duration,
                                             bool last = false);
    // DMA-BUF。格式必须与配置一致，行跨度必须已经按 64 字节 / 16 行对齐。
    // **调用方要先等它的生产者完成**：这里不为另一个设备的写入定序。
    Result<EncodedAccessUnit> encodeDmaBuf(const interop::dmabuf::Image& image,
                                           MediaTime presentationTime,
                                           MediaTime duration,
                                           bool last = false);

    bool finished() const noexcept;
    // 配置要求的行跨度与存储高度。DMA-BUF 的调用方要按它分配。
    std::uint32_t requiredRowStride() const noexcept;
    std::uint32_t requiredStorageHeight() const noexcept;

    // 两条 encode 都汇到这里。公开两个入口而不是一个带联合体的参数，是因为
    // "主机帧"与"DMA-BUF"的前置条件完全不同（前者要平面指针与行跨度，后者要
    // 对齐与生产者已完成）；合成一个会让每次调用都要先判断自己走的是哪一半。
    struct State;

private:
    Result<EncodedAccessUnit> encodeInternal(const HostNv12Frame* host,
                                             const HostP010EncodeFrame* hostP010,
                                             const interop::dmabuf::Image* native,
                                             MediaTime presentationTime,
                                             MediaTime duration, bool last);

    explicit HevcEncoder(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

}  // namespace pano::platforms::rockchip
