#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "panostitchkit/status.hpp"
#include "panostitchkit/video_toolbox_codec.hpp"

namespace panostitchkit {

// 非 Apple 平台的 HEVC Main10 硬件编解码，经由 libavcodec 的 hwaccel 通道
// 使用 VAAPI（Intel/AMD）或 CUDA（NVIDIA NVENC/NVDEC）。
//
// 与 VideoToolbox 模块共用同一组数据契约：输入输出是 P010，压缩样本是
// 4 字节 length-prefixed（hvcC 风格）HEVC access unit，同步帧携带 VPS/SPS/PPS
// 与完整 HEVCDecoderConfigurationRecord。因此本模块可以直接接到既有的
// OsvDemuxer / HevcMp4Muxer 两端，不需要额外的比特流转换。
//
// 本模块只做已解复用的视频访问单元与 P010 图像之间的编解码；容器、音频与
// 音视频交织都不属于这里。
//
// 边界说明：当前实现在 CPU 边界交换 P010 帧——编码时把 P010 上传到硬件帧，
// 解码时把硬件帧回读为 P010。VAAPI/CUDA 表面与 OpenGL/CUDA 计算后端之间的
// 零拷贝互操作（DMA-BUF / cuGraphicsGLRegisterImage）尚未实现。

enum class HwVideoCodecBackend : int {
    // 按可用性挑选：优先 VAAPI，其次 CUDA。
    automatic = 0,
    vaapi = 1,
    cuda = 2,
    // 纯软件 HEVC（libx265 / 内建 hevc 解码器）。它不是硬件加速路径，只用于
    // 没有 GPU 的构建机上验证比特流契约，或作为调用方显式选择的回退。
    // require_hardware=true 时绝不会被自动选中。
    software = 3,
};

struct HwVideoCodecCapabilities {
    HwVideoCodecBackend backend = HwVideoCodecBackend::automatic;
    // libavcodec 中实际使用的编解码器名，例如 "hevc_vaapi"、"hevc_nvenc"。
    std::string encoder_name;
    std::string decoder_name;
    // 设备节点或驱动描述，例如 "/dev/dri/renderD128"。
    std::string device;
    bool hevc_main10_hardware_decode = false;
    bool hevc_main10_hardware_encode = false;
    std::string detail;
};

// 枚举当前进程可用的硬件编解码后端。只做设备探测，不创建长期资源；
// 没有任何可用后端时返回空 vector 而不是错误。
Result<std::vector<HwVideoCodecCapabilities>> queryHwVideoCodecBackends();

struct HwHevcEncoderConfig {
    HwVideoCodecBackend backend = HwVideoCodecBackend::automatic;
    // 为空时由后端选择默认设备（VAAPI 走 /dev/dri/renderD128 起的枚举）。
    std::string device;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t average_bitrate = 0;
    std::uint32_t keyframe_interval = 60;
    std::uint32_t frame_rate_numerator = 30000;
    std::uint32_t frame_rate_denominator = 1001;
    VideoToolboxPixelFormat input_format =
        VideoToolboxPixelFormat::p010_video_range;
    VideoColorInfo color;
    // true 时禁止回退到软件编码器；没有可用硬件时 create 失败。
    bool require_hardware = true;
};

struct HwHevcDecoderConfig {
    HwVideoCodecBackend backend = HwVideoCodecBackend::automatic;
    std::string device;
    // 必须是 4 字节 NAL length 的 hvcC 参数集，与 OsvDemuxer 输出一致。
    HevcParameterSets parameter_sets;
    VideoToolboxPixelFormat output_format =
        VideoToolboxPixelFormat::p010_video_range;
    VideoColorInfo color;
    bool require_hardware = true;
};

class HwHevcEncoder {
public:
    ~HwHevcEncoder();
    HwHevcEncoder(HwHevcEncoder&&) noexcept;
    HwHevcEncoder& operator=(HwHevcEncoder&&) noexcept;
    HwHevcEncoder(const HwHevcEncoder&) = delete;
    HwHevcEncoder& operator=(const HwHevcEncoder&) = delete;

    // 固定创建 HEVC Main10。配置不完整、P010 不受支持或
    // require_hardware 下没有硬件时返回错误，不会降成 8 位 HEVC。
    static Result<std::unique_ptr<HwHevcEncoder>> create(
        const HwHevcEncoderConfig& config);

    // 同一实例的 encode/drain/finish 由调用方串行调用。
    bool hardwareAccelerated() const noexcept;
    HwVideoCodecBackend backend() const noexcept;
    std::string codecName() const;

    // completed 可为空；非空时追加当前已完成的压缩样本。编码器存在前瞻延迟，
    // 提交一帧不保证立即产生一个样本，结束时必须调用 finish。
    Status encode(const P010FrameView& frame,
                  std::vector<EncodedVideoSample>* completed);
    Status drain(std::vector<EncodedVideoSample>* completed);
    Status finish(std::vector<EncodedVideoSample>* completed);

private:
    struct Impl;
    explicit HwHevcEncoder(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

class HwHevcDecoder {
public:
    ~HwHevcDecoder();
    HwHevcDecoder(HwHevcDecoder&&) noexcept;
    HwHevcDecoder& operator=(HwHevcDecoder&&) noexcept;
    HwHevcDecoder(const HwHevcDecoder&) = delete;
    HwHevcDecoder& operator=(const HwHevcDecoder&) = delete;

    static Result<std::unique_ptr<HwHevcDecoder>> create(
        const HwHevcDecoderConfig& config);

    bool hardwareAccelerated() const noexcept;
    HwVideoCodecBackend backend() const noexcept;
    std::string codecName() const;

    // sample.data 必须是与 parameter_sets.nal_length_size 一致的
    // length-prefixed HEVC access unit；本模块不猜测或转换 Annex-B。
    Status decode(const EncodedVideoSample& sample,
                  std::vector<P010Frame>* completed);
    Status drain(std::vector<P010Frame>* completed);
    Status finish(std::vector<P010Frame>* completed);

private:
    struct Impl;
    explicit HwHevcDecoder(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace panostitchkit
