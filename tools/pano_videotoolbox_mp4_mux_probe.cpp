#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include <sys/stat.h>

#include "panostitchkit/hevc_configuration.hpp"
#include "panostitchkit/hevc_mp4_muxer.hpp"
#include "panostitchkit/video_toolbox_codec.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/packet.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/common.h>
#include <libavutil/error.h>
}

namespace {

using panostitchkit::EncodedVideoSample;
using panostitchkit::ErrorCode;
using panostitchkit::HevcMp4Muxer;
using panostitchkit::HevcMp4MuxerConfig;
using panostitchkit::P010Frame;
using panostitchkit::Status;
using panostitchkit::VideoCodecTime;
using panostitchkit::VideoToolboxEncoderConfig;
using panostitchkit::VideoToolboxHevcEncoder;

constexpr std::uint32_t kWidth = 640U;
constexpr std::uint32_t kHeight = 360U;
constexpr std::size_t kDefaultFrameCount = 12U;
constexpr std::size_t kMaximumFrameCount = 120U;

int fail(const std::string& operation, const Status& status) {
    std::cerr << operation << ": " << status.message << '\n';
    return 1;
}

Status ffmpegStatus(const char* operation, int code) {
    char detail[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(code, detail, sizeof(detail));
    return Status::error(ErrorCode::io_error,
                         std::string(operation) + " 失败：" + detail);
}

bool parseFrameCount(const char* text, std::size_t* output) {
    if (text == nullptr || output == nullptr || *text == '\0' || *text == '-') {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed == 0U ||
        parsed > kMaximumFrameCount) {
        return false;
    }
    *output = static_cast<std::size_t>(parsed);
    return true;
}

P010Frame makeFrame(std::uint32_t frame_index) {
    P010Frame frame;
    frame.width = kWidth;
    frame.height = kHeight;
    frame.y_plane.resize(static_cast<std::size_t>(kWidth) * kHeight);
    frame.uv_plane.resize(static_cast<std::size_t>(kWidth) * (kHeight / 2U));
    frame.pts = VideoCodecTime{
        static_cast<std::int64_t>(frame_index) * 1001, 30000};
    frame.duration = VideoCodecTime{1001, 30000};

    for (std::uint32_t y = 0; y < kHeight; ++y) {
        for (std::uint32_t x = 0; x < kWidth; ++x) {
            const std::uint32_t code =
                64U + ((x + y + frame_index * 13U) % 800U);
            frame.y_plane[static_cast<std::size_t>(y) * kWidth + x] =
                static_cast<std::uint16_t>(code << 6U);
        }
    }
    for (std::size_t index = 0; index < frame.uv_plane.size(); index += 2U) {
        frame.uv_plane[index] = static_cast<std::uint16_t>(512U << 6U);
        frame.uv_plane[index + 1U] =
            static_cast<std::uint16_t>(512U << 6U);
    }
    return frame;
}

bool timeLess(VideoCodecTime left, VideoCodecTime right) {
    return static_cast<__int128>(left.value) * right.timescale <
           static_cast<__int128>(right.value) * left.timescale;
}

struct ReadbackInfo {
    std::size_t packet_count = 0U;
    std::int64_t first_pts = 0;
    std::int64_t last_end_pts = 0;
    std::int32_t time_base_numerator = 0;
    std::int32_t time_base_denominator = 0;
    int profile = 0;
    std::int64_t file_size = 0;
};

panostitchkit::Result<ReadbackInfo> inspectMp4(const std::string& path,
                                               std::size_t expected_frames) {
    AVFormatContext* format = nullptr;
    int result = avformat_open_input(&format, path.c_str(), nullptr, nullptr);
    if (result < 0 || format == nullptr) {
        return ffmpegStatus("重新打开 MP4", result);
    }
    struct FormatGuard {
        AVFormatContext** value;
        ~FormatGuard() { avformat_close_input(value); }
    } format_guard{&format};

    // MOV sample entry 已携带全部验证字段；不调用 find_stream_info，避免任何
    // decoder probe。输出应严格只有一个 HEVC video stream。
    if (format->nb_streams != 1U || format->streams[0] == nullptr ||
        format->streams[0]->codecpar == nullptr) {
        return Status::error(ErrorCode::invalid_format,
                             "MP4 readback 不是单视频轨");
    }
    AVStream* stream = format->streams[0];
    AVCodecParameters* parameters = stream->codecpar;
    if (parameters->codec_type != AVMEDIA_TYPE_VIDEO ||
        parameters->codec_id != AV_CODEC_ID_HEVC ||
        parameters->codec_tag != MKTAG('h', 'v', 'c', '1') ||
        parameters->width != static_cast<int>(kWidth) ||
        parameters->height != static_cast<int>(kHeight) ||
        parameters->color_range != AVCOL_RANGE_MPEG ||
        parameters->color_primaries != AVCOL_PRI_BT709 ||
        parameters->color_trc != AVCOL_TRC_BT709 ||
        parameters->color_space != AVCOL_SPC_BT709) {
        std::ostringstream detail;
        detail << "MP4 readback 的 hvc1/Main10/尺寸/BT.709 limited 标签不一致"
               << " codec=" << parameters->codec_id
               << " tag=" << parameters->codec_tag
               << " size=" << parameters->width << 'x' << parameters->height
               << " profile=" << parameters->profile
               << " range=" << parameters->color_range
               << " primaries=" << parameters->color_primaries
               << " trc=" << parameters->color_trc
               << " matrix=" << parameters->color_space;
        return Status::error(
            ErrorCode::invalid_format, detail.str());
    }
    if (stream->time_base.num != 1 || stream->time_base.den != 30000 ||
        stream->r_frame_rate.num != 30000 ||
        stream->r_frame_rate.den != 1001 ||
        stream->avg_frame_rate.num != 30000 ||
        stream->avg_frame_rate.den != 1001) {
        return Status::error(ErrorCode::invalid_format,
                             "MP4 readback 的 time_base/frame_rate 不一致");
    }
    if (parameters->extradata == nullptr || parameters->extradata_size <= 0) {
        return Status::error(ErrorCode::invalid_format,
                             "MP4 readback 缺少 hvcC");
    }
    auto parsed = panostitchkit::parseHevcDecoderConfigurationRecord(
        parameters->extradata,
        static_cast<std::size_t>(parameters->extradata_size));
    if (!parsed || parsed.value().profile_idc != 2U ||
        parsed.value().chroma_format_idc != 1U ||
        parsed.value().bit_depth_luma_minus8 != 2U ||
        parsed.value().bit_depth_chroma_minus8 != 2U ||
        parsed.value().nal_length_size != 4U) {
        return Status::error(ErrorCode::invalid_format,
                             "MP4 readback hvcC 不是 Main10 4:2:0/4-byte");
    }

    AVPacket* packet = av_packet_alloc();
    if (packet == nullptr) {
        return Status::error(ErrorCode::io_error,
                             "无法分配 readback AVPacket");
    }
    struct PacketGuard {
        AVPacket** value;
        ~PacketGuard() { av_packet_free(value); }
    } packet_guard{&packet};

    ReadbackInfo info;
    info.time_base_numerator = stream->time_base.num;
    info.time_base_denominator = stream->time_base.den;
    // 不调用 find_stream_info 时 codecpar->profile 可以保持 UNKNOWN；Main10
    // 结论来自上面 dependency-free 的完整 hvcC 严格解析。
    info.profile = static_cast<int>(parsed.value().profile_idc);
    std::int64_t previous_dts = std::numeric_limits<std::int64_t>::min();
    while ((result = av_read_frame(format, packet)) >= 0) {
        if (packet->stream_index != stream->index ||
            packet->pts == AV_NOPTS_VALUE || packet->dts == AV_NOPTS_VALUE ||
            packet->duration <= 0 ||
            (info.packet_count != 0U && packet->dts <= previous_dts)) {
            return Status::error(ErrorCode::invalid_format,
                                 "MP4 packet 时间戳或 stream index 非法");
        }
        if (info.packet_count == 0U) {
            if ((packet->flags & AV_PKT_FLAG_KEY) == 0) {
                return Status::error(ErrorCode::invalid_format,
                                     "MP4 首包不是同步帧");
            }
            info.first_pts = packet->pts;
        }
        previous_dts = packet->dts;
        info.last_end_pts = packet->pts + packet->duration;
        ++info.packet_count;
        av_packet_unref(packet);
    }
    if (result != AVERROR_EOF) return ffmpegStatus("读取 MP4 packet", result);
    if (info.packet_count != expected_frames || info.first_pts != 0 ||
        info.last_end_pts !=
            static_cast<std::int64_t>(expected_frames) * 1001) {
        return Status::error(ErrorCode::invalid_format,
                             "MP4 帧数、起始 PTS 或结尾时刻不一致");
    }
    struct stat file_info {};
    if (::stat(path.c_str(), &file_info) != 0 || file_info.st_size <= 0) {
        return Status::error(ErrorCode::io_error,
                             "MP4 输出文件不存在或为空");
    }
    info.file_size = file_info.st_size;
    return info;
}

int run(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "usage: pano_videotoolbox_mp4_mux_probe "
                     "<output.mp4> [frame-count]\n";
        return 2;
    }
    std::size_t frame_count = kDefaultFrameCount;
    if (argc == 3 && !parseFrameCount(argv[2], &frame_count)) {
        std::cerr << "frame-count 必须位于 1.." << kMaximumFrameCount << '\n';
        return 2;
    }
    if (!panostitchkit::ffmpegHevcMp4MuxAvailable()) {
        std::cerr << "当前构建没有 FFmpeg HEVC MP4 mux 支持\n";
        return 77;
    }

    const auto start = std::chrono::steady_clock::now();
    VideoToolboxEncoderConfig encoder_config;
    encoder_config.width = kWidth;
    encoder_config.height = kHeight;
    encoder_config.average_bitrate = 2'000'000U;
    encoder_config.keyframe_interval = 30U;
    encoder_config.frame_rate_numerator = 30000U;
    encoder_config.frame_rate_denominator = 1001U;
    encoder_config.allow_frame_reordering = false;
    encoder_config.require_hardware = true;
    auto encoder_result = VideoToolboxHevcEncoder::create(encoder_config);
    if (!encoder_result) return fail("创建 VideoToolbox 编码器",
                                     encoder_result.status());
    auto encoder = std::move(encoder_result).value();
    if (!encoder->hardwareAccelerated()) {
        std::cerr << "VideoToolbox 没有确认使用硬件编码器\n";
        return 1;
    }

    std::vector<EncodedVideoSample> encoded;
    for (std::size_t index = 0; index < frame_count; ++index) {
        const P010Frame frame = makeFrame(static_cast<std::uint32_t>(index));
        const Status status = encoder->encode(frame.view(), &encoded);
        if (!status) return fail("硬件编码 P010", status);
    }
    Status status = encoder->finish(&encoded);
    if (!status) return fail("结束 VideoToolbox 编码", status);
    if (encoded.size() != frame_count) {
        std::cerr << "VideoToolbox 输出帧数不一致: " << encoded.size() << '\n';
        return 1;
    }
    for (std::size_t index = 0; index < encoded.size(); ++index) {
        const auto& sample = encoded[index];
        if (!sample.pts.valid() || !sample.dts.valid() ||
            !sample.duration.valid()) {
            std::cerr << "VideoToolbox 样本 " << index
                      << " 时间字段非法: pts=" << sample.pts.valid()
                      << " dts=" << sample.dts.valid()
                      << " duration=" << sample.duration.valid() << '\n';
            return 1;
        }
    }
    std::sort(encoded.begin(), encoded.end(),
              [](const EncodedVideoSample& left,
                 const EncodedVideoSample& right) {
                  return timeLess(left.dts, right.dts);
              });

    HevcMp4MuxerConfig mux_config;
    mux_config.output_path = argv[1];
    mux_config.width = kWidth;
    mux_config.height = kHeight;
    auto muxer_result = HevcMp4Muxer::create(mux_config);
    if (!muxer_result) return fail("创建 HEVC MP4 muxer",
                                   muxer_result.status());
    auto muxer = std::move(muxer_result).value();
    for (const auto& sample : encoded) {
        status = muxer->writeSample(sample);
        if (!status) return fail("写 HEVC MP4 sample", status);
    }
    status = muxer->finish();
    if (!status) return fail("完成 HEVC MP4", status);

    auto readback = inspectMp4(argv[1], frame_count);
    if (!readback) return fail("libavformat readback", readback.status());
    const auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start);
    const double duration_seconds =
        static_cast<double>(readback.value().last_end_pts -
                            readback.value().first_pts) /
        readback.value().time_base_denominator;
    std::cout << "videotoolbox_mp4_mux_ok=1"
              << " hardware_encode=1 container_only_mux=1"
              << " ffmpeg_encoder_calls=0 ffmpeg_decoder_calls=0"
              << " frames=" << readback.value().packet_count
              << " width=" << kWidth << " height=" << kHeight
              << " codec=hevc profile=main10 tag=hvc1"
              << " encoder_input=p010_video_range"
              << " color_range=video color_primaries=bt709"
              << " color_transfer=bt709 color_matrix=bt709"
              << " time_base=" << readback.value().time_base_numerator << '/'
              << readback.value().time_base_denominator
              << " frame_rate=30000/1001"
              << " duration_seconds=" << std::fixed << std::setprecision(6)
              << duration_seconds
              << " readback_hvcc=main10_420_10bit"
              << " file_bytes=" << readback.value().file_size
              << " elapsed_ms=" << std::setprecision(3) << elapsed.count()
              << " output=" << argv[1] << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
