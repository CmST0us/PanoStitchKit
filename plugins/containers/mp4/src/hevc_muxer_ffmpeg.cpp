#include "pano/containers/mp4/hevc_muxer.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <utility>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>


#include "pano/containers/hevc/configuration.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/packet.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/common.h>
#include <libavutil/error.h>
#include <libavutil/mem.h>
#include <libavutil/pixfmt.h>
}

namespace pano::containers::mp4 {
namespace {

// 时间戳换算要在 int64 乘法上保留全部精度，所以用编译器的 128 位整数扩展。
// `__int128` 不属于 ISO C++，GCC 的 -Wpedantic 会为每一次出现都报警；
// `__extension__` 是 GCC/Clang 共同支持的抑制方式，集中在一个别名上即可让
// 各平台都保持零警告构建。
#if defined(__SIZEOF_INT128__)
__extension__ using Int128 = __int128;
#else
#error "MP4 封装需要编译器提供 128 位整数扩展（__int128）"
#endif


constexpr std::size_t kMaximumSampleSize = 512U * 1024U * 1024U;
constexpr std::size_t kMaximumAudioPrefixBytes = 8U * 1024U * 1024U;

Status validateAudioStreams(const std::vector<osv::OpaqueStreamInfo>& streams) {
    if (streams.size() > 8) {
        return makeError(domain::contracts, ErrorCode::outOfBounds, "MP4 最多接受 8 路 AAC 音轨");
    }
    constexpr unsigned rates[]{96000, 88200, 64000, 48000, 44100, 32000,
                               24000, 22050, 16000, 12000, 11025, 8000, 7350};
    for (std::size_t i = 0; i < streams.size(); ++i) {
        const auto& s = streams[i];
        if (s.streamIndex < 0 || s.mediaKind != osv::MediaKind::audio ||
            s.codecName != "aac" || !s.timeBase.valid() ||
            s.channelCount < 1 || s.channelCount > 2 || s.codecExtradata.size() != 2) {
            return makeError(domain::contracts, ErrorCode::unsupported,
                "MP4 audio requires AAC-LC mono/stereo with a 2-byte AudioSpecificConfig");
        }
        const auto asc = (unsigned(s.codecExtradata[0]) << 8) | s.codecExtradata[1];
        const auto rate_index = (asc >> 7) & 15U;
        if ((asc >> 11) != 2 || rate_index >= 13 || rates[rate_index] != s.sampleRate ||
            ((asc >> 3) & 15U) != s.channelCount || (asc & 7U) != 0) {
            return makeError(domain::contracts, ErrorCode::unsupported,
                "AAC-LC AudioSpecificConfig 与采样率/声道数或 1024-sample frame 契约不一致");
        }
        for (std::size_t j = 0; j < i; ++j) if (streams[j].streamIndex == s.streamIndex) {
            return makeError(domain::contracts, ErrorCode::invalidArgument, "AAC 原 stream_index 重复");
        }
    }
    return success();
}

Result<std::int64_t> audioTicks(std::int64_t value, osv::TimeBase source, unsigned rate) {
    if (!source.valid() || value == AV_NOPTS_VALUE) {
        return makeError(domain::contracts, ErrorCode::invalidArgument, "AAC 时间戳或 time_base 无效");
    }
    const Int128 n = static_cast<Int128>(value) * source.numerator * rate;
    const auto ticks = n / source.denominator;
    if (n % source.denominator != 0 || ticks <= std::numeric_limits<std::int64_t>::min() ||
        ticks > std::numeric_limits<std::int64_t>::max()) {
        return makeError(domain::contracts, ErrorCode::outOfBounds, "AAC 时间戳无法精确换算为 sample ticks");
    }
    return static_cast<std::int64_t>(ticks);
}

bool pathEntryExists(const std::string& path) noexcept {
    struct stat info {};
    return ::lstat(path.c_str(), &info) == 0;
}

Error errnoStatus(const char* operation, int error_number) {
    std::ostringstream message;
    message << operation << " 失败（errno " << error_number << "）："
            << std::strerror(error_number);
    return makeError(domain::contracts, ErrorCode::ioError, message.str());
}

Result<std::string> createTemporaryOutput(const std::string& outputPath) {
    const std::filesystem::path target(outputPath);
    const std::string filename = target.filename().string();
    if (filename.empty() || filename == "." || filename == "..") {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "MP4 输出路径必须包含普通文件名");
    }
    const std::filesystem::path parent = target.has_parent_path()
        ? target.parent_path()
        : std::filesystem::path(".");
    std::string pattern =
        (parent / ("." + filename + ".panostitchkit-XXXXXX")).string();
    std::vector<char> writable(pattern.begin(), pattern.end());
    writable.push_back('\0');
    const int descriptor = ::mkstemp(writable.data());
    if (descriptor < 0) {
        return errnoStatus("在目标目录创建 MP4 临时文件", errno);
    }
    const std::string created(writable.data());
    if (::close(descriptor) != 0) {
        const int close_error = errno;
        ::unlink(created.c_str());
        return errnoStatus("关闭 MP4 临时文件描述符", close_error);
    }
    return created;
}

Error ffmpegStatus(const char* operation, int code) {
    char detail[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(code, detail, sizeof(detail));
    std::ostringstream message;
    message << operation << " 失败（FFmpeg " << code << "）：" << detail;
    return makeError(domain::contracts, ErrorCode::ioError, message.str());
}

bool sameColor(const ColorSpec& left, const ColorSpec& right) noexcept {
    // 只比 primaries / transfer / matrix，与旧实现一致；range 由 pixelRange
    // 单独检查。
    return left.primaries == right.primaries && left.transfer == right.transfer &&
           left.matrix == right.matrix;
}

bool sameParameterSets(const hevc::ParameterSets& left,
                       const hevc::ParameterSets& right) noexcept {
    return left.nalLengthSize == right.nalLengthSize &&
           left.vps == right.vps && left.sps == right.sps &&
           left.pps == right.pps;
}

bool profileCompatible(
    const hevc::DecoderConfigurationRecord& configuration, std::uint32_t profile) noexcept {
    const bool compatibility =
        (configuration.profileCompatibilityFlags &
         (1U << (31U - profile))) != 0U;
    return configuration.profileIdc == profile || compatibility;
}

Status validateConfig(const MuxerConfig& config) {
    if (config.outputPath.empty()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "MP4 输出路径不能为空");
    }
    if (config.outputPath.find("://") != std::string::npos) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                             "MP4 mux 第一版只允许本地文件路径");
    }
    if (!config.overwriteExisting && pathEntryExists(config.outputPath)) {
        return makeError(domain::contracts, 
            ErrorCode::invalidArgument,
            "MP4 输出路径已存在；必须显式允许原子覆盖");
    }
    if (config.width == 0U || config.height == 0U ||
        (config.width % 2U) != 0U || (config.height % 2U) != 0U ||
        config.width >
            static_cast<std::uint32_t>(std::numeric_limits<int>::max()) ||
        config.height >
            static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "MP4 视频宽高必须为 int 范围内的非零偶数");
    }
    if (!config.timeBase.valid() || !config.frameRate.valid()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "MP4 time_base/frameRate 必须为正有理数");
    }
    if (std::gcd(config.timeBase.numerator,
                 config.timeBase.denominator) != 1 ||
        std::gcd(config.frameRate.numerator,
                 config.frameRate.denominator) != 1) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "MP4 time_base/frameRate 必须使用最简分数");
    }
    if (config.streamFormat != StreamFormat::main10_420 &&
        config.streamFormat != StreamFormat::main_420_8bit)
        return makeError(domain::contracts, ErrorCode::invalidArgument, "Unknown MP4 HEVC stream format");
    // 要求 limited-range BT.709。旧实现用默认构造的 VideoColorInfo 表达这三项，
    // 这里显式写出来——默认值哪天变了，这条约束不该跟着无声变。
    const ColorSpec required_color{ColorSpec::Primaries::bt709,
                                   ColorSpec::Transfer::bt709,
                                   ColorSpec::Matrix::bt709,
                                   ColorSpec::Range::limited};
    if ((config.streamFormat == StreamFormat::main10_420 &&
         config.pixelRange != osv::PixelRange::videoRange) ||
        !sameColor(config.color, required_color)) {
        return makeError(domain::contracts, 
            ErrorCode::unsupported,
            "MP4 mux requires limited-range BT.709 (P010 for Main10)");
    }
    return success();
}

// 把带时钟标签的样本时间精确换算到轨道时基。
//
// **不取整**：换算不尽就失败。静默取整会在长片上累积成可见的时间漂移，而那要
// 到播放时才发现。中间量用 int128，因为 value × denominator 在长片上会溢出 int64。
Result<std::int64_t> exactTicks(const MediaTime& time, const Rational& time_base,
                                const char* label) {
    if (time.timescale() <= 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             std::string(label) + " 缺失");
    }
    const Int128 numerator =
        static_cast<Int128>(time.value()) * time_base.denominator;
    const Int128 denominator =
        static_cast<Int128>(time.timescale()) * time_base.numerator;
    if (denominator <= 0 || numerator % denominator != 0) {
        return makeError(domain::contracts, 
            ErrorCode::invalidArgument,
            std::string(label) + " 无法无损换算到配置的 MP4 time_base");
    }
    const Int128 ticks = numerator / denominator;
    if (ticks < std::numeric_limits<std::int64_t>::min() ||
        ticks > std::numeric_limits<std::int64_t>::max()) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             std::string(label) + " 换算后超过 int64");
    }
    return static_cast<std::int64_t>(ticks);
}

Result<bool> accessUnitHasIrap(const std::vector<std::uint8_t>& data) {
    if (Status validation = hevc::validateAccessUnit(data, 4U); !validation) {
        return std::move(validation).error();
    }
    bool found_irap = false;
    std::size_t offset = 0U;
    while (offset < data.size()) {
        const std::uint32_t nal_size =
            (static_cast<std::uint32_t>(data[offset]) << 24U) |
            (static_cast<std::uint32_t>(data[offset + 1U]) << 16U) |
            (static_cast<std::uint32_t>(data[offset + 2U]) << 8U) |
            static_cast<std::uint32_t>(data[offset + 3U]);
        offset += 4U;
        const std::uint8_t nal_type =
            static_cast<std::uint8_t>((data[offset] >> 1U) & 0x3fU);
        if (nal_type >= 16U && nal_type <= 23U) found_irap = true;
        offset += nal_size;
    }
    return found_irap;
}

Result<hevc::DecoderConfigurationRecord> validateDecoderConfiguration(
    const std::vector<std::uint8_t>& bytes, StreamFormat format) {
    const bool main8 = format == StreamFormat::main_420_8bit;
    const unsigned depth = main8 ? 0U : 2U;
    auto parsed = hevc::parseConfigurationRecord(bytes);
    if (!parsed) return parsed.error();
    if (!profileCompatible(parsed.value(), main8 ? 1U : 2U) ||
        parsed.value().chromaFormatIdc != 1U ||
        parsed.value().bitDepthLumaMinus8 != depth ||
        parsed.value().bitDepthChromaMinus8 != depth ||
        parsed.value().nalLengthSize != 4U) {
        return makeError(domain::contracts, 
            ErrorCode::unsupported,
            "MP4 hvcC profile/bit depth must match the selected 4:2:0 stream format with 4-byte NAL lengths");
    }
    auto sets = hevc::extractParameterSets(parsed.value());
    if (!sets) return sets.error();
    return std::move(parsed).value();
}

}  // namespace

struct HevcMuxer::Impl {
    explicit Impl(MuxerConfig value) : config(std::move(value)) {}

    ~Impl() {
        cleanup();
    }

    Status abort(Status status) {
        if (!failed) {
            failure_status = std::move(status);
            failed = true;
        }
        cleanup();
        return failure_status;
    }

    void cleanup() noexcept {
        audio_prefix.clear();
        audio_prefix_bytes = 0;
        for (auto& track : audio) track.stream = nullptr;
        if (format != nullptr && format->pb != nullptr) {
            avio_closep(&format->pb);
        }
        if (format != nullptr) {
            avformat_free_context(format);
            format = nullptr;
            stream = nullptr;
        }
        if (!temporary_path.empty()) {
            std::remove(temporary_path.c_str());
            temporary_path.clear();
        }
    }

    Status commitOutput() {
        if (temporary_path.empty()) {
            return makeError(domain::contracts, ErrorCode::ioError,
                                 "MP4 临时输出路径为空，无法提交");
        }
        if (config.overwriteExisting) {
            if (::rename(temporary_path.c_str(), config.outputPath.c_str()) !=
                0) {
                return errnoStatus("原子替换 MP4 输出", errno);
            }
            temporary_path.clear();
            return success();
        }

        // 临时文件位于目标目录，因此 link+unlink 不跨文件系统。link 在目标已
        // 存在时以 EEXIST 失败，提供没有检查/打开竞态的 no-replace 提交语义。
        if (::link(temporary_path.c_str(), config.outputPath.c_str()) != 0) {
            return errnoStatus("原子提交未覆盖 MP4 输出", errno);
        }
        if (::unlink(temporary_path.c_str()) == 0) {
            temporary_path.clear();
        }
        return success();
    }

    Status initializeOutput(
        const std::vector<std::uint8_t>& decoder_configuration,
        const hevc::DecoderConfigurationRecord& parsed) {
        auto temporary = createTemporaryOutput(config.outputPath);
        if (!temporary) return abort(temporary.error());
        temporary_path = std::move(temporary).value();

        int result = avformat_alloc_output_context2(
            &format, nullptr, "mp4", config.outputPath.c_str());
        if (result < 0 || format == nullptr) {
            return abort(ffmpegStatus("创建 MP4 output context", result));
        }
        if (format->oformat == nullptr ||
            (format->oformat->flags & AVFMT_NOFILE) != 0) {
            return abort(makeError(domain::contracts, 
                ErrorCode::unsupported,
                "FFmpeg 没有返回普通文件型 MP4 muxer"));
        }
        format->avoid_negative_ts = AVFMT_AVOID_NEG_TS_DISABLED;

        stream = avformat_new_stream(format, nullptr);
        if (stream == nullptr || stream->codecpar == nullptr) {
            return abort(makeError(domain::contracts, ErrorCode::ioError,
                                       "无法创建 MP4 HEVC stream"));
        }
        stream->time_base =
            AVRational{config.timeBase.numerator,
                       config.timeBase.denominator};
        stream->r_frame_rate =
            AVRational{config.frameRate.numerator,
                       config.frameRate.denominator};
        stream->avg_frame_rate = stream->r_frame_rate;
        stream->sample_aspect_ratio = AVRational{1, 1};

        AVCodecParameters* parameters = stream->codecpar;
        parameters->codec_type = AVMEDIA_TYPE_VIDEO;
        parameters->codec_id = AV_CODEC_ID_HEVC;
        parameters->codec_tag = MKTAG('h', 'v', 'c', '1');
        const bool main8 = config.streamFormat == StreamFormat::main_420_8bit;
        parameters->format = main8 ? AV_PIX_FMT_NV12 : AV_PIX_FMT_P010LE;
        parameters->profile = main8 ? AV_PROFILE_HEVC_MAIN : AV_PROFILE_HEVC_MAIN_10;
        parameters->level = parsed.levelIdc;
        parameters->width = static_cast<int>(config.width);
        parameters->height = static_cast<int>(config.height);
        parameters->sample_aspect_ratio = AVRational{1, 1};
        parameters->framerate = stream->r_frame_rate;
        parameters->field_order = AV_FIELD_PROGRESSIVE;
        parameters->bits_per_raw_sample = main8 ? 8 : 10;
        parameters->color_range = AVCOL_RANGE_MPEG;
        parameters->color_primaries = AVCOL_PRI_BT709;
        parameters->color_trc = AVCOL_TRC_BT709;
        parameters->color_space = AVCOL_SPC_BT709;
        parameters->chroma_location = AVCHROMA_LOC_LEFT;

        if (decoder_configuration.size() >
            static_cast<std::size_t>(std::numeric_limits<int>::max()) -
                AV_INPUT_BUFFER_PADDING_SIZE) {
            return abort(makeError(domain::contracts, ErrorCode::outOfBounds,
                                       "MP4 hvcC 超过 FFmpeg int 范围"));
        }
        parameters->extradata = static_cast<std::uint8_t*>(av_mallocz(
            decoder_configuration.size() + AV_INPUT_BUFFER_PADDING_SIZE));
        if (parameters->extradata == nullptr) {
            return abort(makeError(domain::contracts, ErrorCode::ioError,
                                       "无法分配 MP4 hvcC extradata"));
        }
        std::memcpy(parameters->extradata, decoder_configuration.data(),
                    decoder_configuration.size());
        parameters->extradata_size =
            static_cast<int>(decoder_configuration.size());

        if (!audio.empty()) format->max_interleave_delta = AV_TIME_BASE;
        for (auto& track : audio) {
            track.stream = avformat_new_stream(format, nullptr);
            if (!track.stream || !track.stream->codecpar) {
                return abort(makeError(domain::contracts, ErrorCode::ioError, "无法创建 MP4 AAC stream"));
            }
            track.stream->time_base = {1, static_cast<int>(track.config.sampleRate)};
            auto* p = track.stream->codecpar;
            p->codec_type = AVMEDIA_TYPE_AUDIO;
            p->codec_id = AV_CODEC_ID_AAC;
            p->codec_tag = MKTAG('m', 'p', '4', 'a');
            p->profile = AV_PROFILE_AAC_LOW;
            p->sample_rate = static_cast<int>(track.config.sampleRate);
            p->frame_size = 1024;
            av_channel_layout_default(&p->ch_layout, static_cast<int>(track.config.channelCount));
            p->extradata = static_cast<std::uint8_t*>(av_mallocz(2 + AV_INPUT_BUFFER_PADDING_SIZE));
            if (!p->extradata) return abort(makeError(domain::contracts, ErrorCode::ioError, "无法分配 AAC extradata"));
            std::memcpy(p->extradata, track.config.codecExtradata.data(), 2);
            p->extradata_size = 2;
        }

        result = avio_open(&format->pb, temporary_path.c_str(),
                           AVIO_FLAG_WRITE);
        if (result < 0) {
            return abort(ffmpegStatus("打开 MP4 输出文件", result));
        }
        result = avformat_write_header(format, nullptr);
        if (result < 0) {
            return abort(ffmpegStatus("写 MP4 header", result));
        }
        header_written = true;
        if (stream->time_base.num != config.timeBase.numerator ||
            stream->time_base.den != config.timeBase.denominator ||
            parameters->codec_tag != MKTAG('h', 'v', 'c', '1')) {
            return abort(makeError(domain::contracts, 
                ErrorCode::unsupported,
                "MP4 muxer 改写了显式 time_base 或 hvc1 sample entry"));
        }
        for (const auto& track : audio) {
            if (track.stream->time_base.num != 1 ||
                track.stream->time_base.den != static_cast<int>(track.config.sampleRate)) {
                return abort(makeError(domain::contracts, ErrorCode::unsupported, "MP4 改写 AAC time_base"));
            }
        }
        return success();
    }

    struct AudioTrack {
        osv::OpaqueStreamInfo config;
        AVStream* stream = nullptr;
        std::optional<std::int64_t> last_dts;
        std::size_t count = 0;
    };

    Status writeAudio(const osv::OpaquePacket& source) {
        auto it = std::find_if(audio.begin(), audio.end(), [&](const auto& t) {
            return t.config.streamIndex == source.streamIndex;
        });
        AVPacket* packet = av_packet_alloc();
        if (!packet) return makeError(domain::contracts, ErrorCode::ioError, "无法分配 AAC packet");
        auto free_packet = [](AVPacket* p) { av_packet_free(&p); };
        std::unique_ptr<AVPacket, decltype(free_packet)> owner(packet, free_packet);
        const int allocation = av_new_packet(packet, static_cast<int>(source.data.size()));
        if (allocation < 0) return ffmpegStatus("分配 AAC payload", allocation);
        std::memcpy(packet->data, source.data.data(), source.data.size());
        packet->stream_index = it->stream->index;
        packet->time_base = it->stream->time_base;
        packet->pts = packet->dts = audioTicks(*source.originalTiming.decodeTicks,
            source.originalTiming.timeBase, it->config.sampleRate).value();
        packet->duration = audioTicks(source.originalTiming.durationTicks,
            source.originalTiming.timeBase, it->config.sampleRate).value();
        packet->pos = -1;
        packet->flags = (source.keyframe ? AV_PKT_FLAG_KEY : 0) |
            (source.corrupt ? AV_PKT_FLAG_CORRUPT : 0) | (source.discard ? AV_PKT_FLAG_DISCARD : 0);
        for (const auto& side : source.sideData) {
            auto* data = av_packet_new_side_data(packet, AV_PKT_DATA_SKIP_SAMPLES, side.data.size());
            if (!data) return makeError(domain::contracts, ErrorCode::ioError, "无法分配 AAC side data");
            std::memcpy(data, side.data.data(), side.data.size());
        }
        const int result = av_interleaved_write_frame(format, packet);
        return result < 0 ? ffmpegStatus("写 MP4 AAC packet", result) : success();
    }

    MuxerConfig config;
    AVFormatContext* format = nullptr;
    AVStream* stream = nullptr;
    std::vector<AudioTrack> audio;
    std::vector<osv::OpaquePacket> audio_prefix;
    std::size_t audio_prefix_bytes = 0;
    std::vector<std::uint8_t> decoder_configuration;
    hevc::ParameterSets parameterSets;
    std::optional<std::int64_t> last_dts;
    std::size_t sample_count = 0U;
    std::string temporary_path;
    bool header_written = false;
    bool is_finished = false;
    bool failed = false;
    Status failure_status = success();
};

bool available() noexcept { return true; }

HevcMuxer::HevcMuxer(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
HevcMuxer::~HevcMuxer() = default;
HevcMuxer::HevcMuxer(HevcMuxer&&) noexcept = default;
HevcMuxer& HevcMuxer::operator=(HevcMuxer&&) noexcept = default;

Result<std::unique_ptr<HevcMuxer>> HevcMuxer::create(
    const MuxerConfig& config) {
    return create(config, {});
}

Result<std::unique_ptr<HevcMuxer>> HevcMuxer::create(
    const MuxerConfig& config, const std::vector<osv::OpaqueStreamInfo>& audio_streams) {
    if (Status validation = validateConfig(config); !validation) {
        return std::move(validation).error();
    }
    if (Status validation = validateAudioStreams(audio_streams); !validation) {
        return std::move(validation).error();
    }
    auto impl = std::make_unique<Impl>(config);
    for (const auto& stream : audio_streams) impl->audio.push_back({stream, nullptr, {}, 0});
    return std::unique_ptr<HevcMuxer>(
        new HevcMuxer(std::move(impl)));
}

Status HevcMuxer::writeAudioPacket(const osv::OpaquePacket& packet) {
    if (!impl_ || impl_->is_finished) {
        return makeError(domain::contracts, ErrorCode::invalidArgument, "MP4 muxer 为空或已经 finish");
    }
    if (impl_->failed) return impl_->failure_status;
    auto track = std::find_if(impl_->audio.begin(), impl_->audio.end(), [&](const auto& t) {
        return t.config.streamIndex == packet.streamIndex;
    });
    const auto& time = packet.originalTiming;
    if (track == impl_->audio.end() || !time.presentationTicks ||
        !time.decodeTicks || time.presentationTicks != time.decodeTicks ||
        time.durationTicks <= 0 || packet.data.empty() || packet.data.size() > 1024U * 1024U) {
        return impl_->abort(makeError(domain::contracts, ErrorCode::invalidArgument,
            "AAC packet stream/timing/payload 无效（payload 上限 1 MiB，PTS 必须等于 DTS）"));
    }
    auto dts = audioTicks(*time.decodeTicks, time.timeBase, track->config.sampleRate);
    auto duration = audioTicks(time.durationTicks, time.timeBase, track->config.sampleRate);
    if (!dts) return impl_->abort(dts.error());
    if (!duration) return impl_->abort(duration.error());
    if (duration.value() <= 0 || dts.value() > std::numeric_limits<std::int64_t>::max() - duration.value() ||
        (track->last_dts && dts.value() <= *track->last_dts)) {
        return impl_->abort(makeError(domain::contracts, ErrorCode::invalidArgument, "AAC DTS 非递增或结束时间溢出"));
    }
    if (packet.sideData.size() > 1 || (!packet.sideData.empty() &&
        (packet.sideData[0].type != AV_PKT_DATA_SKIP_SAMPLES || packet.sideData[0].data.size() != 10))) {
        return impl_->abort(makeError(domain::contracts, ErrorCode::unsupported,
            "AAC passthrough 只接受 10-byte SKIP_SAMPLES side data"));
    }
    if (!impl_->header_written) {
        const auto bytes = packet.data.size() + (packet.sideData.empty() ? 0 : 10);
        if (impl_->audio_prefix.size() >= 4096 || bytes > kMaximumAudioPrefixBytes - impl_->audio_prefix_bytes) {
            return impl_->abort(makeError(domain::contracts, ErrorCode::outOfBounds, "首视频样本前 AAC 缓存超过 4096 packets / 8 MiB"));
        }
        impl_->audio_prefix.push_back(packet);
        impl_->audio_prefix_bytes += bytes;
    } else {
        const auto result = impl_->writeAudio(packet);
        if (!result) return impl_->abort(result);
    }
    track->last_dts = dts.value();
    ++track->count;
    return success();
}

Status HevcMuxer::writeSample(const VideoSample& sample) {
    if (impl_ == nullptr) {
        return makeError(domain::contracts, ErrorCode::invalidArgument, "MP4 muxer 为空");
    }
    if (impl_->failed) return impl_->failure_status;
    if (impl_->is_finished) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "MP4 muxer 已经 finish");
    }
    if (sample.data.empty() || sample.data.size() > kMaximumSampleSize ||
        sample.data.size() >
            static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return impl_->abort(makeError(domain::contracts, 
            ErrorCode::outOfBounds,
            "HEVC access unit 为空、超过 512 MiB 或超过 FFmpeg int 范围"));
    }
    auto has_irap = accessUnitHasIrap(sample.data);
    if (!has_irap) return impl_->abort(has_irap.error());
    if (sample.keyframe != has_irap.value()) {
        return impl_->abort(makeError(domain::contracts, 
            ErrorCode::invalidFormat,
            "HEVC keyframe 标志与 access unit 的 IRAP NAL 不一致"));
    }
    if (!sample.keyframe &&
        (sample.parameterSets.has_value() ||
         sample.decoderConfigurationRecord.has_value())) {
        return impl_->abort(makeError(domain::contracts, 
            ErrorCode::invalidFormat,
            "非同步样本不应携带 VPS/SPS/PPS 或 hvcC 配置"));
    }

    auto pts = exactTicks(sample.presentationTime, impl_->config.timeBase, "PTS");
    if (!pts) return impl_->abort(pts.error());
    auto dts = exactTicks(sample.decodeTime, impl_->config.timeBase, "DTS");
    if (!dts) return impl_->abort(dts.error());
    auto duration =
        exactTicks(sample.duration, impl_->config.timeBase, "duration");
    if (!duration) return impl_->abort(duration.error());
    if (duration.value() <= 0) {
        return impl_->abort(makeError(domain::contracts, ErrorCode::invalidArgument,
                                          "MP4 sample duration 必须大于零"));
    }
    if (impl_->last_dts.has_value() && dts.value() <= *impl_->last_dts) {
        return impl_->abort(makeError(domain::contracts, 
            ErrorCode::invalidArgument,
            "MP4 sample DTS 必须按 stream time_base 严格递增"));
    }

    if (impl_->sample_count == 0U) {
        if (!sample.keyframe ||
            !sample.decoderConfigurationRecord.has_value()) {
            return impl_->abort(makeError(domain::contracts, 
                ErrorCode::invalidFormat,
                "MP4 首样本必须是携带完整 hvcC 的同步帧"));
        }
        auto parsed = validateDecoderConfiguration(
            *sample.decoderConfigurationRecord, impl_->config.streamFormat);
        if (!parsed) return impl_->abort(parsed.error());
        auto parameterSets = hevc::extractParameterSets(parsed.value());
        if (!parameterSets) return impl_->abort(parameterSets.error());
        if (sample.parameterSets.has_value() &&
            !sameParameterSets(*sample.parameterSets,
                               parameterSets.value())) {
            return impl_->abort(makeError(domain::contracts, 
                ErrorCode::invalidFormat,
                "首同步样本的 VPS/SPS/PPS 与完整 hvcC 不一致"));
        }
        impl_->decoder_configuration =
            *sample.decoderConfigurationRecord;
        impl_->parameterSets = std::move(parameterSets).value();
        Status initialization = impl_->initializeOutput(
            impl_->decoder_configuration, parsed.value());
        if (!initialization) return initialization;
    } else {
        if (sample.decoderConfigurationRecord.has_value()) {
            auto parsed = validateDecoderConfiguration(
                *sample.decoderConfigurationRecord, impl_->config.streamFormat);
            if (!parsed) return impl_->abort(parsed.error());
            if (*sample.decoderConfigurationRecord !=
                impl_->decoder_configuration) {
                return impl_->abort(makeError(domain::contracts, 
                    ErrorCode::invalidFormat,
                    "视频中途出现不同的 hvcC 配置"));
            }
        }
        if (sample.parameterSets.has_value() &&
            !sameParameterSets(*sample.parameterSets,
                               impl_->parameterSets)) {
            return impl_->abort(makeError(domain::contracts, 
                ErrorCode::invalidFormat,
                "视频中途出现不同的 VPS/SPS/PPS"));
        }
    }

    AVPacket* packet = av_packet_alloc();
    if (packet == nullptr) {
        return impl_->abort(makeError(domain::contracts, ErrorCode::ioError,
                                          "无法分配 MP4 AVPacket"));
    }
    const int allocation = av_new_packet(
        packet, static_cast<int>(sample.data.size()));
    if (allocation < 0) {
        av_packet_free(&packet);
        return impl_->abort(ffmpegStatus("分配 MP4 packet payload", allocation));
    }
    std::memcpy(packet->data, sample.data.data(), sample.data.size());
    packet->stream_index = impl_->stream->index;
    packet->pts = pts.value();
    packet->dts = dts.value();
    packet->duration = duration.value();
    packet->time_base = impl_->stream->time_base;
    packet->pos = -1;
    if (sample.keyframe) packet->flags |= AV_PKT_FLAG_KEY;

    const int write_result = impl_->audio.empty() ? av_write_frame(impl_->format, packet)
                                                 : av_interleaved_write_frame(impl_->format, packet);
    av_packet_free(&packet);
    if (write_result < 0) {
        return impl_->abort(ffmpegStatus("写 MP4 HEVC packet", write_result));
    }
    impl_->last_dts = dts.value();
    ++impl_->sample_count;
    for (const auto& audio : impl_->audio_prefix) {
        const auto result = impl_->writeAudio(audio);
        if (!result) return impl_->abort(result);
    }
    impl_->audio_prefix.clear();
    impl_->audio_prefix_bytes = 0;
    return success();
}

Status HevcMuxer::finish() {
    if (impl_ == nullptr) {
        return makeError(domain::contracts, ErrorCode::invalidArgument, "MP4 muxer 为空");
    }
    if (impl_->failed) return impl_->failure_status;
    if (impl_->is_finished) return success();
    if (!impl_->header_written || impl_->sample_count == 0U ||
        impl_->format == nullptr) {
        return impl_->abort(makeError(domain::contracts, ErrorCode::invalidArgument,
                                          "空 MP4 不能 finish"));
    }

    for (const auto& track : impl_->audio) if (track.count == 0) {
        return impl_->abort(makeError(domain::contracts, ErrorCode::invalidArgument, "声明的 AAC 音轨没有 packet"));
    }
    const int trailer_result = av_write_trailer(impl_->format);
    if (trailer_result < 0) {
        return impl_->abort(ffmpegStatus("写 MP4 trailer", trailer_result));
    }
    int close_result = 0;
    if (impl_->format->pb != nullptr) {
        close_result = avio_closep(&impl_->format->pb);
    }
    avformat_free_context(impl_->format);
    impl_->format = nullptr;
    impl_->stream = nullptr;
    for (auto& track : impl_->audio) track.stream = nullptr;
    if (close_result < 0) {
        return impl_->abort(ffmpegStatus("关闭 MP4 输出文件", close_result));
    }
    const Status commit_status = impl_->commitOutput();
    if (!commit_status) return impl_->abort(commit_status);
    impl_->is_finished = true;
    return success();
}

std::size_t HevcMuxer::sampleCount() const noexcept {
    return impl_ != nullptr ? impl_->sample_count : 0U;
}

std::size_t HevcMuxer::audioSampleCount() const noexcept {
    std::size_t count = 0;
    if (impl_) for (const auto& track : impl_->audio) count += track.count;
    return count;
}

bool HevcMuxer::finished() const noexcept {
    return impl_ != nullptr && impl_->is_finished;
}

}  // namespace pano::containers::mp4
