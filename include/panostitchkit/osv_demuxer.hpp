#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "panostitchkit/hevc_configuration.hpp"
#include "panostitchkit/status.hpp"
#include "panostitchkit/video_toolbox_codec.hpp"

namespace panostitchkit {

struct OsvRational {
    std::int32_t numerator = 0;
    std::int32_t denominator = 0;

    bool valid() const noexcept {
        return numerator > 0 && denominator > 0;
    }
};

using OsvTimeBase = OsvRational;

// 保留容器中的原始 tick 与 time_base；EncodedVideoSample 同时给出等价的
// value/timescale 时间，便于直接送 VideoToolbox。AV_NOPTS_VALUE 映射为 nullopt。
struct OsvPacketTiming {
    OsvTimeBase time_base;
    std::optional<std::int64_t> pts;
    std::optional<std::int64_t> dts;
    std::int64_t duration = 0;
};

enum class OsvCamera {
    // DJI OQ101 OSV 的固定双路顺序：第一路 HEVC 是 Camera01/slave。
    camera01_slave,
    // 第二路 HEVC 是 Camera00/master。
    camera00_master,
};

enum class OsvMediaType {
    video,
    audio,
    data,
    subtitle,
    attachment,
    unknown,
};

struct OsvCameraStreamInfo {
    OsvCamera camera = OsvCamera::camera01_slave;
    std::int32_t stream_index = -1;
    std::uint32_t camera_order = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    OsvTimeBase time_base;
    OsvRational r_frame_rate;
    OsvRational average_frame_rate;
    VideoToolboxPixelFormat pixel_format =
        VideoToolboxPixelFormat::p010_video_range;
    VideoColorInfo color;
    std::uint32_t codec_tag = 0;
    std::string codec_tag_fourcc;
    // 原始 hvcC 及严格解析结果均保留，便于后续原样写 container 或重建。
    std::vector<std::uint8_t> hvcc;
    HevcDecoderConfigurationRecord decoder_configuration;
    HevcParameterSets parameter_sets;
};

// 除两路主 HEVC 外的所有 stream 都进入 opaque passthrough，包括 AAC、djmd、
// dbgi、预览 MJPEG 等。本层不解析、不转码这些 payload。
struct OsvOpaqueStreamInfo {
    std::int32_t stream_index = -1;
    OsvMediaType media_type = OsvMediaType::unknown;
    std::string codec_name;
    std::uint32_t codec_tag = 0;
    std::string codec_tag_fourcc;
    OsvTimeBase time_base;
    std::vector<std::uint8_t> codec_extradata;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t sample_rate = 0;
    std::uint32_t channel_count = 0;
};

struct OsvDemuxInfo {
    std::string container_name;
    std::optional<std::int64_t> duration_microseconds;
    // 严格固定为原 stream 顺序：[0]=Camera01/slave，[1]=Camera00/master。
    std::array<OsvCameraStreamInfo, 2> camera_streams;
    // 按原 AVStream index 升序排列。
    std::vector<OsvOpaqueStreamInfo> opaque_streams;
};

struct OsvPacketSideData {
    // 保留 FFmpeg AVPacketSideDataType 的整数值；payload 不解释，供后续 mux adapter
    // 原样映射。该整数只应在同一 FFmpeg ABI 世代内用于回写。
    std::int32_t type = 0;
    std::vector<std::uint8_t> data;
};

struct OsvCameraVideoPacket {
    OsvCamera camera = OsvCamera::camera01_slave;
    std::int32_t stream_index = -1;
    OsvPacketTiming original_timing;
    std::vector<OsvPacketSideData> side_data;
    // 数据始终为 4-byte length-prefixed HEVC access unit。同步帧携带对应
    // stream 的 VPS/SPS/PPS 与完整 hvcC；本层从不调用软件解码器。
    EncodedVideoSample sample;
};

struct OsvOpaquePacket {
    std::int32_t stream_index = -1;
    OsvPacketTiming original_timing;
    std::vector<std::uint8_t> data;
    std::vector<OsvPacketSideData> side_data;
    bool keyframe = false;
    bool corrupt = false;
    bool discard = false;
};

using OsvDemuxedPacket =
    std::variant<OsvCameraVideoPacket, OsvOpaquePacket>;

// 只有构建时检测到 libavformat/libavcodec/libavutil 才返回 true。使用 libavcodec
// 仅为 AVPacket/codec parameters 基础 ABI；实现不会查找、打开或调用 decoder。
bool ffmpegOsvDemuxAvailable() noexcept;

class OsvDemuxer {
public:
    ~OsvDemuxer();
    OsvDemuxer(OsvDemuxer&&) noexcept;
    OsvDemuxer& operator=(OsvDemuxer&&) noexcept;
    OsvDemuxer(const OsvDemuxer&) = delete;
    OsvDemuxer& operator=(const OsvDemuxer&) = delete;

    // fail-closed 打开：要求 ISO BMFF/MOV 家族容器中恰有两路 HEVC hvc1/hev1；
    // 两路 hvcC 都必须是 4:2:0 10-bit Main10、4-byte NAL length，且尺寸与
    // time_base 相同。其他视频/音频/data stream 保留为 opaque passthrough。
    static Result<std::unique_ptr<OsvDemuxer>> open(
        const std::string& path);

    const OsvDemuxInfo& info() const noexcept;

    // 成功且 optional 为空表示 EOF。packet 顺序与 av_read_frame/container 顺序
    // 完全一致；同一实例由调用方串行读取。
    Result<std::optional<OsvDemuxedPacket>> readPacket();

private:
    struct Impl;
    explicit OsvDemuxer(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace panostitchkit
