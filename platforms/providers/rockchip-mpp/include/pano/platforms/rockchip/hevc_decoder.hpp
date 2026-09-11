#pragma once

// Rockchip MPP 的 HEVC Main10 解码器。**没有软件回退**。
//
// 没有回退是有意的：一个悄悄降级到软件解码的路径会在板子上以"慢十倍"的形式
// 表现出来，而不是以错误的形式——那种问题要靠看时间才能发现。这里宁可失败。
//
// ## 三种输出，不是两种
//
//   hostP010     解包成 P010 交给 CPU。要跨 PCIe 式的拷贝，但任何后端都能用。
//   nativeNv15   原生 DMA-BUF，线性 NV15。零拷贝，可直接导入 GLES 或喂 RGA。
//   nativeAfbc   原生 DMA-BUF，稀疏 AFBC。零拷贝且带宽最省，但**只能**由
//                GLES 直接导入——RGA 不接受 AFBC 面。
//
// 三者不是"同一件事的三档质量"：选了 native 之后，帧的所有权、生存期与可用的
// 下游都变了。因此它是配置项而不是运行期的自动选择——自动选择会让调用方以为
// 拿到的永远是同一种东西。
//
// ## 帧的生存期
//
// native 输出的 `Image` 持有一份对 MPP 缓冲的引用（lease）。**不放掉它，解码器
// 的缓冲池就会耗尽**，而耗尽表现为 `decode()` 超时，不是一个明确的错误。调用方
// 必须在设备端用完之后尽快释放。
//
// ## 定序
//
// 调用必须串行。`finish()` 排空到 EOS，并核对**每一个提交的 access unit 都恰好
// 产出了一帧**——少一帧意味着码流或解码器出了问题，静默少一帧会让后续的时间戳
// 整体错位。

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "pano/containers/hevc/bitstream.hpp"
#include "pano/contracts/p010.hpp"
#include "pano/core/result.hpp"
#include "pano/core/time.hpp"
#include "pano/interop/dmabuf/image.hpp"

namespace pano::platforms::rockchip {

enum class DecoderOutput : std::uint8_t {
    hostP010,
    nativeNv15,
    nativeAfbc,
};

struct HevcDecoderConfig {
    containers::hevc::ParameterSets parameterSets;
    DecoderOutput output = DecoderOutput::hostP010;
};

// 配置是否可解。**不碰 MPP**，因此在没有 librockchip_mpp 的机器上也能跑——
// "这份参数集不是 4:2:0 Main10"的答案不该因为换了台机器而不同。
Status validateDecoderConfig(const HevcDecoderConfig& config);

// 解包好的 P010 帧，自带存储。
struct HostP010Frame {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    // luma 为 width×height；chroma 为交错 CbCr，width×(height/2)。
    std::vector<std::uint16_t> luma;
    std::vector<std::uint16_t> chroma;

    ConstP010Image view() const noexcept;
};

struct DecodedFrame {
    MediaTime presentationTime;
    MediaTime duration;
    // 二者恰有其一非空，由配置的 output 决定。
    std::shared_ptr<HostP010Frame> host;
    std::shared_ptr<interop::dmabuf::Image> native;
};

// 这台机器是否有 MPP。
bool mppAvailable() noexcept;

class HevcDecoder {
public:
    static Result<std::unique_ptr<HevcDecoder>> create(const HevcDecoderConfig& config);
    ~HevcDecoder();
    HevcDecoder(const HevcDecoder&) = delete;
    HevcDecoder& operator=(const HevcDecoder&) = delete;

    // 提交一个 **4 字节长度前缀**的 access unit（不是 Annex-B）。产出的帧追加到
    // completed——一次提交可能产出零帧、一帧，或补上之前积压的若干帧。
    //
    // `keyframe` 由调用方（容器）告知，解码器**不从码流推导**：哪一帧需要重发
    // 参数集是容器的语义。第一帧与每个同步帧之前会带上 VPS/SPS/PPS，否则随机
    // 访问时那一帧无法独立解码——而解码器不会因此报错，只会给出错误的画面。
    Status decode(std::span<const std::uint8_t> accessUnit, MediaTime presentationTime,
                  MediaTime duration, bool keyframe,
                  std::vector<DecodedFrame>& completed);

    // 取走当前已经解出来的帧，不发 EOS。
    Status drain(std::vector<DecodedFrame>& completed);

    // 发 EOS 并排空。之后这个实例不再接受提交。
    Status finish(std::vector<DecodedFrame>& completed);

private:
    struct State;
    explicit HevcDecoder(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

}  // namespace pano::platforms::rockchip
