#pragma once

// DJI OQ101 的 OSV 容器解复用。
//
// OSV 是 ISO BMFF / MOV 家族的容器，里面**恰好**两路 HEVC（Camera01/slave 在前、
// Camera00/master 在后），其余全部 stream——AAC、djmd 元数据、dbgi、预览 MJPEG
// ——一律作为 opaque passthrough 原样交出。本层不解析也不转码那些 payload。
//
// 打开是 **fail-closed** 的：两路 hvcC 都必须是 4:2:0 10-bit Main10、4 字节 NAL
// 长度字段，而且尺寸与 time_base 相同。不满足就失败，不猜、不降级——猜错的代价
// 是整片颜色或时间轴错掉，而那要等到导出完成才看得出来。
//
// ## 时间
//
// 容器里的原始 tick 与 time_base 保留在 `PacketTiming` 里；**样本时间**用
// `pano::MediaTime`，它带时钟标签。旧实现这里用的是无标签的
// `VideoCodecTime{value, timescale}`，把 PTS 和 DTS 放进同一个类型——那正是
// `MediaTime` 的 ClockID 要防的错误，所以迁移时换成了带标签的那个。
// `AV_NOPTS_VALUE` 映射为 nullopt，不映射成 0。

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "pano/containers/hevc/configuration.hpp"
#include "pano/contracts/image.hpp"
#include "pano/core/result.hpp"
#include "pano/core/time.hpp"

namespace pano::containers::osv {

struct Rational {
    std::int32_t numerator = 0;
    std::int32_t denominator = 0;

    bool valid() const noexcept { return numerator > 0 && denominator > 0; }
    friend bool operator==(const Rational&, const Rational&) noexcept = default;
};

using TimeBase = Rational;

// 容器里的原始 tick。AV_NOPTS_VALUE 是 nullopt，不是 0——0 是一个合法的时间戳。
struct PacketTiming {
    TimeBase timeBase;
    std::optional<std::int64_t> presentationTicks;
    std::optional<std::int64_t> decodeTicks;
    std::int64_t durationTicks = 0;
};

enum class Camera : std::uint8_t {
    // OSV 的固定双路顺序：第一路 HEVC 是 Camera01/slave。
    camera01Slave,
    // 第二路 HEVC 是 Camera00/master。
    camera00Master,
};

enum class MediaKind : std::uint8_t {
    video,
    audio,
    data,
    subtitle,
    attachment,
    unknown,
};

// P010 的取值范围。OSV 只出现这两种。
enum class PixelRange : std::uint8_t {
    videoRange,
    fullRange,
};

struct CameraStreamInfo {
    Camera camera = Camera::camera01Slave;
    std::int32_t streamIndex = -1;
    std::uint32_t cameraOrder = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    TimeBase timeBase;
    Rational rFrameRate;
    Rational averageFrameRate;
    PixelRange pixelRange = PixelRange::videoRange;
    // 颜色学用契约层的 ColorSpec：primaries / transfer / matrix / range 四项
    // 分开声明，不打包成一个"色彩空间"枚举。
    ColorSpec color;
    std::uint32_t codecTag = 0;
    std::string codecTagFourcc;
    // 原始 hvcC 字节与严格解析结果都保留：前者用于原样回写 container，
    // 后者用于重建解码器。
    std::vector<std::uint8_t> hvcc;
    hevc::DecoderConfigurationRecord decoderConfiguration;
    hevc::ParameterSets parameterSets;
};

// 两路主 HEVC 之外的所有 stream。
struct OpaqueStreamInfo {
    std::int32_t streamIndex = -1;
    MediaKind mediaKind = MediaKind::unknown;
    std::string codecName;
    std::uint32_t codecTag = 0;
    std::string codecTagFourcc;
    TimeBase timeBase;
    std::vector<std::uint8_t> codecExtradata;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t sampleRate = 0;
    std::uint32_t channelCount = 0;
};

struct DemuxInfo {
    std::string containerName;
    std::optional<std::int64_t> durationMicroseconds;
    // 严格按原 stream 顺序：[0] = Camera01/slave，[1] = Camera00/master。
    std::array<CameraStreamInfo, 2> cameraStreams;
    // 按原 AVStream index 升序。
    std::vector<OpaqueStreamInfo> opaqueStreams;
};

struct PacketSideData {
    // 保留 FFmpeg AVPacketSideDataType 的整数值，payload 不解释，供后续 mux
    // 原样回写。**这个整数只在同一个 FFmpeg ABI 世代内有意义**——跨世代回写
    // 会把某种 side data 当成另一种。
    std::int32_t type = 0;
    std::vector<std::uint8_t> data;
};

// 一个 HEVC 样本。数据始终是 4 字节长度前缀的 access unit，不是 Annex-B。
struct VideoSample {
    std::vector<std::uint8_t> data;
    // 分属不同时钟：presentation 与 decode。类型带 ClockID，混用编译不过。
    MediaTime presentationTime;
    MediaTime decodeTime;
    MediaTime duration;
    bool keyframe = false;
    // 同步帧上携带该路的 VPS/SPS/PPS。
    std::optional<hevc::ParameterSets> parameterSets;
    // 同步帧上携带该路完整的 hvcC（atom payload，不含 atom header）。
    // 用 optional 而不是空 vector 表示"没有"：非同步帧是**根本没有** hvcC，
    // 与"有一个长度为零的 hvcC"不是一回事，后者是坏数据。
    std::optional<std::vector<std::uint8_t>> decoderConfigurationRecord;
};

struct CameraVideoPacket {
    Camera camera = Camera::camera01Slave;
    std::int32_t streamIndex = -1;
    PacketTiming originalTiming;
    std::vector<PacketSideData> sideData;
    VideoSample sample;
};

struct OpaquePacket {
    std::int32_t streamIndex = -1;
    PacketTiming originalTiming;
    std::vector<std::uint8_t> data;
    std::vector<PacketSideData> sideData;
    bool keyframe = false;
    bool corrupt = false;
    bool discard = false;
};

using DemuxedPacket = std::variant<CameraVideoPacket, OpaquePacket>;

// 构建时检测到 libavformat / libavcodec / libavutil 才返回 true。
//
// 用到 libavcodec 只是为了 AVPacket 与 codec parameters 的基础 ABI：这个实现
// **从不**查找、打开或调用任何 decoder。
bool available() noexcept;

class Demuxer {
public:
    ~Demuxer();
    Demuxer(Demuxer&&) noexcept;
    Demuxer& operator=(Demuxer&&) noexcept;
    Demuxer(const Demuxer&) = delete;
    Demuxer& operator=(const Demuxer&) = delete;

    static Result<std::unique_ptr<Demuxer>> open(const std::string& path);

    const DemuxInfo& info() const noexcept;

    // 成功且 optional 为空表示 EOF。packet 顺序与 av_read_frame / 容器顺序完全
    // 一致；同一实例由调用方串行读取。
    Result<std::optional<DemuxedPacket>> readPacket();

private:
    struct Impl;
    explicit Demuxer(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace pano::containers::osv
