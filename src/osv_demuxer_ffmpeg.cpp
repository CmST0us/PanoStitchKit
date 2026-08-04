#include "panostitchkit/osv_demuxer.hpp"

extern "C" {
#include <libavcodec/codec_id.h>
#include <libavcodec/packet.h>
#include <libavcodec/version_major.h>
#include <libavformat/avformat.h>
#include <libavutil/error.h>
}

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <utility>

namespace panostitchkit {
namespace {

constexpr std::size_t kMaximumExtradataSize = 16U * 1024U * 1024U;
constexpr std::size_t kMaximumPacketSize = 512U * 1024U * 1024U;
constexpr std::size_t kMaximumPacketSideDataSize = 64U * 1024U * 1024U;

Status ffmpegStatus(const char* operation,
                    int error,
                    ErrorCode code = ErrorCode::io_error) {
    std::array<char, AV_ERROR_MAX_STRING_SIZE> text{};
    if (av_strerror(error, text.data(), text.size()) < 0) {
        std::snprintf(text.data(), text.size(), "FFmpeg error %d", error);
    }
    std::ostringstream message;
    message << operation << " 失败：" << text.data() << " (" << error << ')';
    return Status::error(code, message.str());
}

bool isIsoBmffName(const char* name) {
    if (name == nullptr) {
        return false;
    }
    const std::string value(name);
    return value.find("mov") != std::string::npos ||
           value.find("mp4") != std::string::npos;
}

OsvMediaType mediaType(AVMediaType value) {
    switch (value) {
        case AVMEDIA_TYPE_VIDEO:
            return OsvMediaType::video;
        case AVMEDIA_TYPE_AUDIO:
            return OsvMediaType::audio;
        case AVMEDIA_TYPE_DATA:
            return OsvMediaType::data;
        case AVMEDIA_TYPE_SUBTITLE:
            return OsvMediaType::subtitle;
        case AVMEDIA_TYPE_ATTACHMENT:
            return OsvMediaType::attachment;
        default:
            return OsvMediaType::unknown;
    }
}

std::string fourcc(std::uint32_t tag) {
    std::string result(4, '.');
    for (unsigned index = 0; index < 4; ++index) {
        const unsigned value = (tag >> (index * 8U)) & 0xffU;
        if (value >= 0x20U && value <= 0x7eU) {
            result[index] = static_cast<char>(value);
        }
    }
    return result;
}

std::string codecName(AVCodecID codec_id, std::uint32_t codec_tag) {
    switch (codec_id) {
        case AV_CODEC_ID_HEVC:
            return "hevc";
        case AV_CODEC_ID_H264:
            return "h264";
        case AV_CODEC_ID_AAC:
            return "aac";
        case AV_CODEC_ID_MJPEG:
            return "mjpeg";
        case AV_CODEC_ID_MOV_TEXT:
            return "mov_text";
        case AV_CODEC_ID_NONE:
            return codec_tag != 0 ? fourcc(codec_tag) : "none";
        default:
            return "codec_id:" + std::to_string(static_cast<int>(codec_id));
    }
}

Result<OsvTimeBase> timeBase(AVRational value) {
    if (value.num <= 0 || value.den <= 0) {
        return Status::error(ErrorCode::invalid_format,
                             "stream time_base 必须为正数");
    }
    return OsvTimeBase{value.num, value.den};
}

Result<OsvRational> frameRate(AVRational value, const char* label) {
    if (value.num <= 0 || value.den <= 0) {
        return Status::error(ErrorCode::invalid_format,
                             std::string(label) + " 必须为正有理数");
    }
    return OsvRational{value.num, value.den};
}

bool equalTimeBase(const OsvTimeBase& left, const OsvTimeBase& right) {
    return static_cast<std::int64_t>(left.numerator) * right.denominator ==
           static_cast<std::int64_t>(right.numerator) * left.denominator;
}


bool equalColorInfo(const VideoColorInfo& left, const VideoColorInfo& right) {
    return left.primaries == right.primaries &&
           left.transfer == right.transfer && left.matrix == right.matrix;
}

Result<VideoToolboxPixelFormat> pixelFormatForRange(AVColorRange range) {
    switch (range) {
        case AVCOL_RANGE_MPEG:
            return VideoToolboxPixelFormat::p010_video_range;
        case AVCOL_RANGE_JPEG:
            return VideoToolboxPixelFormat::p010_full_range;
        default:
            return Status::error(
                ErrorCode::unsupported,
                "camera color_range 必须明确为 video/MPEG 或 full/JPEG");
    }
}

Result<VideoColorPrimaries> colorPrimaries(AVColorPrimaries primaries) {
    switch (primaries) {
        case AVCOL_PRI_BT709:
            return VideoColorPrimaries::bt709;
        case AVCOL_PRI_BT2020:
            return VideoColorPrimaries::bt2020;
        default:
            return Status::error(
                ErrorCode::unsupported,
                "camera color_primaries 只支持明确的 BT.709/BT.2020");
    }
}

Result<VideoTransferFunction> transferFunction(
    AVColorTransferCharacteristic transfer) {
    switch (transfer) {
        case AVCOL_TRC_BT709:
            return VideoTransferFunction::bt709;
        case AVCOL_TRC_SMPTE2084:
            return VideoTransferFunction::pq;
        case AVCOL_TRC_ARIB_STD_B67:
            return VideoTransferFunction::hlg;
        default:
            return Status::error(
                ErrorCode::unsupported,
                "camera color_transfer 只支持明确的 BT.709/PQ/HLG");
    }
}

Result<VideoYCbCrMatrix> yCbCrMatrix(AVColorSpace matrix) {
    switch (matrix) {
        case AVCOL_SPC_BT709:
            return VideoYCbCrMatrix::bt709;
        case AVCOL_SPC_BT2020_NCL:
        case AVCOL_SPC_BT2020_CL:
            return VideoYCbCrMatrix::bt2020;
        default:
            return Status::error(
                ErrorCode::unsupported,
                "camera color_space 只支持明确的 BT.709/BT.2020");
    }
}

Result<VideoCodecTime> codecTime(
    const std::optional<std::int64_t>& ticks,
    const OsvTimeBase& time_base) {
    if (!ticks.has_value()) {
        return VideoCodecTime{};
    }
    const std::int32_t divisor =
        std::gcd(time_base.numerator, time_base.denominator);
    const std::int64_t numerator = time_base.numerator / divisor;
    const std::int32_t denominator = time_base.denominator / divisor;
    if (*ticks > std::numeric_limits<std::int64_t>::max() / numerator) {
        return Status::error(ErrorCode::out_of_bounds,
                             "packet 时间戳乘 time_base 后溢出 int64");
    }
    if (*ticks < std::numeric_limits<std::int64_t>::min() / numerator) {
        return Status::error(ErrorCode::out_of_bounds,
                             "packet 负时间戳乘 time_base 后溢出 int64");
    }
    return VideoCodecTime{*ticks * numerator, denominator};
}

Result<OsvPacketTiming> packetTiming(const AVPacket& packet,
                                     const OsvTimeBase& time_base) {
    if (packet.duration < 0) {
        return Status::error(ErrorCode::invalid_format,
                             "packet duration 不能为负数");
    }
    OsvPacketTiming timing;
    timing.time_base = time_base;
    if (packet.pts != AV_NOPTS_VALUE) {
        timing.pts = packet.pts;
    }
    if (packet.dts != AV_NOPTS_VALUE) {
        timing.dts = packet.dts;
    }
    timing.duration = packet.duration;
    return timing;
}

Result<std::vector<std::uint8_t>> copyBytes(const std::uint8_t* data,
                                            std::size_t size,
                                            std::size_t maximum,
                                            const char* label) {
    if (size > maximum) {
        return Status::error(ErrorCode::out_of_bounds,
                             std::string(label) + " 超过安全上限");
    }
    if (size != 0 && data == nullptr) {
        return Status::error(ErrorCode::invalid_format,
                             std::string(label) + " 指针为空但长度非零");
    }
    if (size == 0) {
        return std::vector<std::uint8_t>{};
    }
    return std::vector<std::uint8_t>(data, data + size);
}

Result<std::vector<OsvPacketSideData>> copySideData(const AVPacket& packet) {
    if (packet.side_data_elems < 0 || packet.side_data_elems > 1024) {
        return Status::error(ErrorCode::out_of_bounds,
                             "packet side-data 数量越界");
    }
    std::vector<OsvPacketSideData> result;
    result.reserve(static_cast<std::size_t>(packet.side_data_elems));
    std::size_t total_size = 0;
    for (int index = 0; index < packet.side_data_elems; ++index) {
        const AVPacketSideData& source = packet.side_data[index];
        if (source.size > kMaximumPacketSideDataSize - total_size) {
            return Status::error(ErrorCode::out_of_bounds,
                                 "packet side-data 总大小超过安全上限");
        }
        total_size += source.size;
        auto data = copyBytes(source.data, source.size,
                              kMaximumPacketSideDataSize, "packet side-data");
        if (!data) {
            return data.status();
        }
        result.push_back(OsvPacketSideData{
            static_cast<std::int32_t>(source.type),
            std::move(data).value(),
        });
    }
    return result;
}

bool isHevcSampleEntry(std::uint32_t codec_tag) {
    return codec_tag == MKTAG('h', 'v', 'c', '1') ||
           codec_tag == MKTAG('h', 'e', 'v', '1');
}

bool main10ProfileCompatible(
    const HevcDecoderConfigurationRecord& configuration) {
    constexpr unsigned kMain10ProfileIdc = 2;
    const bool compatibility =
        (configuration.profile_compatibility_flags &
         (1U << (31U - kMain10ProfileIdc))) != 0;
    return configuration.profile_idc == kMain10ProfileIdc || compatibility;
}

Result<OsvCameraStreamInfo> parseCameraStream(const AVStream& stream,
                                              std::uint32_t camera_order) {
    const AVCodecParameters* parameters = stream.codecpar;
    if (parameters == nullptr || parameters->codec_type != AVMEDIA_TYPE_VIDEO ||
        parameters->codec_id != AV_CODEC_ID_HEVC) {
        return Status::error(ErrorCode::invalid_format,
                             "camera stream 不是 HEVC video");
    }
    if (!isHevcSampleEntry(parameters->codec_tag)) {
        return Status::error(ErrorCode::unsupported,
                             "camera HEVC sample entry 必须是 hvc1 或 hev1");
    }
    if (parameters->width <= 0 || parameters->height <= 0 ||
        (parameters->width % 2) != 0 || (parameters->height % 2) != 0) {
        return Status::error(ErrorCode::invalid_format,
                             "camera HEVC 尺寸必须为正偶数");
    }
    if (parameters->extradata_size <= 0 || parameters->extradata == nullptr ||
        static_cast<std::size_t>(parameters->extradata_size) >
            kMaximumExtradataSize) {
        return Status::error(ErrorCode::invalid_format,
                             "camera stream 缺少有效 hvcC extradata");
    }

    std::vector<std::uint8_t> hvcc(
        parameters->extradata,
        parameters->extradata + parameters->extradata_size);
    auto configuration = parseHevcDecoderConfigurationRecord(hvcc);
    if (!configuration) {
        return configuration.status();
    }
    if (!main10ProfileCompatible(configuration.value()) ||
        configuration.value().chroma_format_idc != 1 ||
        configuration.value().bit_depth_luma_minus8 != 2 ||
        configuration.value().bit_depth_chroma_minus8 != 2 ||
        configuration.value().nal_length_size != 4) {
        return Status::error(
            ErrorCode::unsupported,
            "camera hvcC 必须为 Main10 4:2:0 10-bit/4-byte NAL length");
    }
    auto parameter_sets = extractHevcParameterSets(configuration.value());
    if (!parameter_sets) {
        return parameter_sets.status();
    }
    auto stream_time_base = timeBase(stream.time_base);
    if (!stream_time_base) {
        return stream_time_base.status();
    }
    auto real_frame_rate = frameRate(stream.r_frame_rate, "r_frame_rate");
    if (!real_frame_rate) {
        return real_frame_rate.status();
    }
    auto average_frame_rate =
        frameRate(stream.avg_frame_rate, "average_frame_rate");
    if (!average_frame_rate) {
        return average_frame_rate.status();
    }
    auto pixel_format = pixelFormatForRange(parameters->color_range);
    if (!pixel_format) {
        return pixel_format.status();
    }
    auto primaries = colorPrimaries(parameters->color_primaries);
    if (!primaries) {
        return primaries.status();
    }
    auto transfer = transferFunction(parameters->color_trc);
    if (!transfer) {
        return transfer.status();
    }
    auto matrix = yCbCrMatrix(parameters->color_space);
    if (!matrix) {
        return matrix.status();
    }

    OsvCameraStreamInfo result;
    result.camera = camera_order == 0 ? OsvCamera::camera01_slave
                                      : OsvCamera::camera00_master;
    result.stream_index = stream.index;
    result.camera_order = camera_order;
    result.width = static_cast<std::uint32_t>(parameters->width);
    result.height = static_cast<std::uint32_t>(parameters->height);
    result.time_base = stream_time_base.value();
    result.r_frame_rate = real_frame_rate.value();
    result.average_frame_rate = average_frame_rate.value();
    result.pixel_format = pixel_format.value();
    result.color = VideoColorInfo{
        primaries.value(), transfer.value(), matrix.value()};
    result.codec_tag = parameters->codec_tag;
    result.codec_tag_fourcc = fourcc(parameters->codec_tag);
    result.hvcc = std::move(hvcc);
    result.decoder_configuration = std::move(configuration).value();
    result.parameter_sets = std::move(parameter_sets).value();
    return result;
}

Result<OsvOpaqueStreamInfo> parseOpaqueStream(const AVStream& stream) {
    const AVCodecParameters* parameters = stream.codecpar;
    if (parameters == nullptr) {
        return Status::error(ErrorCode::invalid_format,
                             "AVStream 缺少 codec parameters");
    }
    auto stream_time_base = timeBase(stream.time_base);
    if (!stream_time_base) {
        return stream_time_base.status();
    }
    if (parameters->extradata_size < 0 ||
        static_cast<std::size_t>(parameters->extradata_size) >
            kMaximumExtradataSize ||
        (parameters->extradata_size != 0 && parameters->extradata == nullptr)) {
        return Status::error(ErrorCode::invalid_format,
                             "opaque stream extradata 非法或过大");
    }

    OsvOpaqueStreamInfo result;
    result.stream_index = stream.index;
    result.media_type = mediaType(parameters->codec_type);
    result.codec_name = codecName(parameters->codec_id, parameters->codec_tag);
    result.codec_tag = parameters->codec_tag;
    result.codec_tag_fourcc = fourcc(parameters->codec_tag);
    result.time_base = stream_time_base.value();
    if (parameters->extradata_size != 0) {
        result.codec_extradata.assign(
            parameters->extradata,
            parameters->extradata + parameters->extradata_size);
    }
    if (parameters->width > 0) {
        result.width = static_cast<std::uint32_t>(parameters->width);
    }
    if (parameters->height > 0) {
        result.height = static_cast<std::uint32_t>(parameters->height);
    }
    if (parameters->sample_rate > 0) {
        result.sample_rate =
            static_cast<std::uint32_t>(parameters->sample_rate);
    }
#if LIBAVCODEC_VERSION_MAJOR >= 59
    if (parameters->ch_layout.nb_channels > 0) {
        result.channel_count =
            static_cast<std::uint32_t>(parameters->ch_layout.nb_channels);
    }
#else
    if (parameters->channels > 0) {
        result.channel_count =
            static_cast<std::uint32_t>(parameters->channels);
    }
#endif
    return result;
}

struct PacketUnrefGuard {
    explicit PacketUnrefGuard(AVPacket* value) : packet(value) {}
    ~PacketUnrefGuard() { av_packet_unref(packet); }
    AVPacket* packet;
};

}  // namespace

struct OsvDemuxer::Impl {
    ~Impl() {
        if (packet != nullptr) {
            av_packet_free(&packet);
        }
        if (format != nullptr) {
            avformat_close_input(&format);
        }
    }

    AVFormatContext* format = nullptr;
    AVPacket* packet = nullptr;
    OsvDemuxInfo info;
    std::vector<std::int32_t> camera_slot_by_stream;
    bool eof = false;
};

bool ffmpegOsvDemuxAvailable() noexcept { return true; }

OsvDemuxer::OsvDemuxer(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
OsvDemuxer::~OsvDemuxer() = default;
OsvDemuxer::OsvDemuxer(OsvDemuxer&&) noexcept = default;
OsvDemuxer& OsvDemuxer::operator=(OsvDemuxer&&) noexcept = default;

Result<std::unique_ptr<OsvDemuxer>> OsvDemuxer::open(
    const std::string& path) {
    if (path.empty()) {
        return Status::error(ErrorCode::invalid_argument,
                             "OSV 路径不能为空");
    }
    if (path.find("://") != std::string::npos) {
        return Status::error(ErrorCode::unsupported,
                             "OSV demux 第一版只允许本地文件路径");
    }

    auto impl = std::make_unique<Impl>();
    int result = avformat_open_input(&impl->format, path.c_str(), nullptr, nullptr);
    if (result < 0 || impl->format == nullptr) {
        return ffmpegStatus("打开 OSV", result);
    }
    if (impl->format->iformat == nullptr ||
        !isIsoBmffName(impl->format->iformat->name)) {
        return Status::error(ErrorCode::unsupported,
                             "OSV 必须是 ISO BMFF/MOV 家族容器");
    }
    if (impl->format->nb_streams == 0 ||
        impl->format->nb_streams >
            static_cast<unsigned>(std::numeric_limits<std::int32_t>::max())) {
        return Status::error(ErrorCode::invalid_format,
                             "OSV stream 数量为空或越界");
    }

    // 故意不调用 avformat_find_stream_info：MOV sample entries 已提供所需
    // codec parameters/hvcC；避免该函数为探测信息而尝试打开软件 decoder。
    impl->info.container_name = impl->format->iformat->name;
    if (impl->format->duration != AV_NOPTS_VALUE &&
        impl->format->duration >= 0) {
        impl->info.duration_microseconds = impl->format->duration;
    }

    std::vector<OsvCameraStreamInfo> camera_streams;
    camera_streams.reserve(2);
    for (unsigned index = 0; index < impl->format->nb_streams; ++index) {
        const AVStream* stream = impl->format->streams[index];
        if (stream == nullptr || stream->codecpar == nullptr) {
            return Status::error(ErrorCode::invalid_format,
                                 "OSV 含空 AVStream/codecpar");
        }
        if (stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO &&
            stream->codecpar->codec_id == AV_CODEC_ID_HEVC) {
            auto camera = parseCameraStream(
                *stream, static_cast<std::uint32_t>(camera_streams.size()));
            if (!camera) {
                return camera.status();
            }
            camera_streams.push_back(std::move(camera).value());
        } else {
            auto opaque = parseOpaqueStream(*stream);
            if (!opaque) {
                return opaque.status();
            }
            impl->info.opaque_streams.push_back(std::move(opaque).value());
        }
    }
    if (camera_streams.size() != 2) {
        return Status::error(
            ErrorCode::invalid_format,
            "OSV 必须恰有两路 HEVC Main10 camera stream");
    }
    if (camera_streams[0].width != camera_streams[1].width ||
        camera_streams[0].height != camera_streams[1].height ||
        !equalTimeBase(camera_streams[0].time_base,
                       camera_streams[1].time_base) ||
        !equalTimeBase(camera_streams[0].r_frame_rate,
                       camera_streams[1].r_frame_rate) ||
        !equalTimeBase(camera_streams[0].average_frame_rate,
                       camera_streams[1].average_frame_rate) ||
        camera_streams[0].pixel_format != camera_streams[1].pixel_format ||
        !equalColorInfo(camera_streams[0].color,
                        camera_streams[1].color)) {
        return Status::error(
            ErrorCode::invalid_format,
            "两路 camera stream 的尺寸、时间、range 或色彩标签不一致");
    }
    impl->info.camera_streams[0] = std::move(camera_streams[0]);
    impl->info.camera_streams[1] = std::move(camera_streams[1]);

    impl->camera_slot_by_stream.assign(impl->format->nb_streams, -1);
    for (std::int32_t slot = 0; slot < 2; ++slot) {
        const std::int32_t stream_index =
            impl->info.camera_streams[static_cast<std::size_t>(slot)]
                .stream_index;
        if (stream_index < 0 ||
            static_cast<std::size_t>(stream_index) >=
                impl->camera_slot_by_stream.size()) {
            return Status::error(ErrorCode::invalid_format,
                                 "camera stream index 越界");
        }
        impl->camera_slot_by_stream[static_cast<std::size_t>(stream_index)] =
            slot;
    }

    impl->packet = av_packet_alloc();
    if (impl->packet == nullptr) {
        return Status::error(ErrorCode::io_error,
                             "无法分配 FFmpeg AVPacket");
    }
    return std::unique_ptr<OsvDemuxer>(new OsvDemuxer(std::move(impl)));
}

const OsvDemuxInfo& OsvDemuxer::info() const noexcept {
    static const OsvDemuxInfo empty;
    return impl_ != nullptr ? impl_->info : empty;
}

Result<std::optional<OsvDemuxedPacket>> OsvDemuxer::readPacket() {
    if (impl_ == nullptr || impl_->format == nullptr || impl_->packet == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "OSV demuxer 为空或已被 move");
    }
    if (impl_->eof) {
        return std::optional<OsvDemuxedPacket>{};
    }

    av_packet_unref(impl_->packet);
    const int result = av_read_frame(impl_->format, impl_->packet);
    if (result == AVERROR_EOF) {
        impl_->eof = true;
        return std::optional<OsvDemuxedPacket>{};
    }
    if (result < 0) {
        return ffmpegStatus("读取 OSV packet", result);
    }
    PacketUnrefGuard unref(impl_->packet);
    const AVPacket& packet = *impl_->packet;
    if (packet.stream_index < 0 ||
        static_cast<std::size_t>(packet.stream_index) >=
            impl_->camera_slot_by_stream.size() ||
        packet.size < 0 ||
        static_cast<std::size_t>(packet.size) > kMaximumPacketSize ||
        (packet.size != 0 && packet.data == nullptr)) {
        return Status::error(ErrorCode::invalid_format,
                             "OSV packet stream/size/data 非法");
    }

    const AVStream* stream = impl_->format->streams[packet.stream_index];
    auto stream_time_base = timeBase(stream->time_base);
    if (!stream_time_base) {
        return stream_time_base.status();
    }
    auto timing = packetTiming(packet, stream_time_base.value());
    if (!timing) {
        return timing.status();
    }
    auto side_data = copySideData(packet);
    if (!side_data) {
        return side_data.status();
    }
    auto payload = copyBytes(packet.data, static_cast<std::size_t>(packet.size),
                             kMaximumPacketSize, "OSV packet");
    if (!payload) {
        return payload.status();
    }

    const std::int32_t camera_slot =
        impl_->camera_slot_by_stream[packet.stream_index];
    if (camera_slot >= 0) {
        const auto& camera_info =
            impl_->info.camera_streams[static_cast<std::size_t>(camera_slot)];
        const Status access_unit_status =
            validateLengthPrefixedHevcAccessUnit(
                payload.value(), camera_info.parameter_sets.nal_length_size);
        if (!access_unit_status) {
            return access_unit_status;
        }
        auto pts = codecTime(timing.value().pts, timing.value().time_base);
        auto dts = codecTime(timing.value().dts, timing.value().time_base);
        auto duration = codecTime(
            std::optional<std::int64_t>(timing.value().duration),
            timing.value().time_base);
        if (!pts) {
            return pts.status();
        }
        if (!dts) {
            return dts.status();
        }
        if (!duration) {
            return duration.status();
        }

        OsvCameraVideoPacket output;
        output.camera = camera_info.camera;
        output.stream_index = packet.stream_index;
        output.original_timing = timing.value();
        output.side_data = std::move(side_data).value();
        output.sample.data = std::move(payload).value();
        output.sample.pts = pts.value();
        output.sample.dts = dts.value();
        output.sample.duration = duration.value();
        output.sample.keyframe = (packet.flags & AV_PKT_FLAG_KEY) != 0;
        if (output.sample.keyframe) {
            output.sample.parameter_sets = camera_info.parameter_sets;
            output.sample.decoder_configuration_record = camera_info.hvcc;
        }
        return std::optional<OsvDemuxedPacket>(
            OsvDemuxedPacket(std::move(output)));
    }

    OsvOpaquePacket output;
    output.stream_index = packet.stream_index;
    output.original_timing = timing.value();
    output.data = std::move(payload).value();
    output.side_data = std::move(side_data).value();
    output.keyframe = (packet.flags & AV_PKT_FLAG_KEY) != 0;
    output.corrupt = (packet.flags & AV_PKT_FLAG_CORRUPT) != 0;
    output.discard = (packet.flags & AV_PKT_FLAG_DISCARD) != 0;
    return std::optional<OsvDemuxedPacket>(
        OsvDemuxedPacket(std::move(output)));
}

}  // namespace panostitchkit
