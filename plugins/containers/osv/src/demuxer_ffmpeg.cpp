#include "pano/containers/osv/demuxer.hpp"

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

namespace pano::containers::osv {
namespace {

constexpr std::size_t kMaximumExtradataSize = 16U * 1024U * 1024U;
constexpr std::size_t kMaximumPacketSize = 512U * 1024U * 1024U;
constexpr std::size_t kMaximumPacketSideDataSize = 64U * 1024U * 1024U;

Error ffmpegStatus(const char* operation,
                    int error,
                    ErrorCode code = ErrorCode::ioError) {
    std::array<char, AV_ERROR_MAX_STRING_SIZE> text{};
    if (av_strerror(error, text.data(), text.size()) < 0) {
        std::snprintf(text.data(), text.size(), "FFmpeg error %d", error);
    }
    std::ostringstream message;
    message << operation << " 失败：" << text.data() << " (" << error << ')';
    return makeError(domain::contracts, code, message.str());
}

bool isIsoBmffName(const char* name) {
    if (name == nullptr) {
        return false;
    }
    const std::string value(name);
    return value.find("mov") != std::string::npos ||
           value.find("mp4") != std::string::npos;
}

MediaKind mediaType(AVMediaType value) {
    switch (value) {
        case AVMEDIA_TYPE_VIDEO:
            return MediaKind::video;
        case AVMEDIA_TYPE_AUDIO:
            return MediaKind::audio;
        case AVMEDIA_TYPE_DATA:
            return MediaKind::data;
        case AVMEDIA_TYPE_SUBTITLE:
            return MediaKind::subtitle;
        case AVMEDIA_TYPE_ATTACHMENT:
            return MediaKind::attachment;
        default:
            return MediaKind::unknown;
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

std::string codecName(AVCodecID codec_id, std::uint32_t codecTag) {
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
            return codecTag != 0 ? fourcc(codecTag) : "none";
        default:
            return "codec_id:" + std::to_string(static_cast<int>(codec_id));
    }
}

Result<TimeBase> timeBase(AVRational value) {
    if (value.num <= 0 || value.den <= 0) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "stream timeBase 必须为正数");
    }
    return TimeBase{value.num, value.den};
}

Result<Rational> frameRate(AVRational value, const char* label) {
    if (value.num <= 0 || value.den <= 0) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             std::string(label) + " 必须为正有理数");
    }
    return Rational{value.num, value.den};
}

bool equalTimeBase(const TimeBase& left, const TimeBase& right) {
    return static_cast<std::int64_t>(left.numerator) * right.denominator ==
           static_cast<std::int64_t>(right.numerator) * left.denominator;
}


bool equalColorInfo(const ColorSpec& left, const ColorSpec& right) {
    // 只比 primaries / transfer / matrix 三项，与旧实现一致：range 由
    // pixelRange 单独表达，两路必须一致这件事在下面按 pixelRange 检查。
    return left.primaries == right.primaries && left.transfer == right.transfer &&
           left.matrix == right.matrix;
}

Result<PixelRange> pixelFormatForRange(AVColorRange range) {
    switch (range) {
        case AVCOL_RANGE_MPEG:
            return PixelRange::videoRange;
        case AVCOL_RANGE_JPEG:
            return PixelRange::fullRange;
        default:
            return makeError(domain::contracts, 
                ErrorCode::unsupported,
                "camera color_range 必须明确为 video/MPEG 或 full/JPEG");
    }
}

Result<ColorSpec::Primaries> colorPrimaries(AVColorPrimaries primaries) {
    switch (primaries) {
        case AVCOL_PRI_BT709:
            return ColorSpec::Primaries::bt709;
        case AVCOL_PRI_BT2020:
            return ColorSpec::Primaries::bt2020;
        default:
            return makeError(domain::contracts, 
                ErrorCode::unsupported,
                "camera color_primaries 只支持明确的 BT.709/BT.2020");
    }
}

Result<ColorSpec::Transfer> transferFunction(
    AVColorTransferCharacteristic transfer) {
    switch (transfer) {
        case AVCOL_TRC_BT709:
            return ColorSpec::Transfer::bt709;
        case AVCOL_TRC_SMPTE2084:
            return ColorSpec::Transfer::pq;
        case AVCOL_TRC_ARIB_STD_B67:
            return ColorSpec::Transfer::hlg;
        default:
            return makeError(domain::contracts, 
                ErrorCode::unsupported,
                "camera color_transfer 只支持明确的 BT.709/PQ/HLG");
    }
}

Result<ColorSpec::Matrix> yCbCrMatrix(AVColorSpace matrix) {
    switch (matrix) {
        case AVCOL_SPC_BT709:
            return ColorSpec::Matrix::bt709;
        case AVCOL_SPC_BT2020_NCL:
        case AVCOL_SPC_BT2020_CL:
            return ColorSpec::Matrix::bt2020Ncl;
        default:
            return makeError(domain::contracts, 
                ErrorCode::unsupported,
                "camera color_space 只支持明确的 BT.709/BT.2020");
    }
}

// 把容器 tick 换算成带时钟标签的 MediaTime。
//
// 约分逻辑逐字保留旧实现：先用 gcd 约掉 timeBase，再乘 tick。顺序不能反——
// 先乘后约会在长片上更早溢出 int64。
//
// 没有时间戳时返回一个默认构造的 MediaTime（timescale 为 0，即无效），
// 与旧实现返回默认 VideoCodecTime{} 的语义相同。
Result<MediaTime> codecTime(const std::optional<std::int64_t>& ticks,
                            const TimeBase& timeBase, ClockID clock) {
    if (!ticks.has_value()) {
        return MediaTime{};
    }
    const std::int32_t divisor =
        std::gcd(timeBase.numerator, timeBase.denominator);
    const std::int64_t numerator = timeBase.numerator / divisor;
    const std::int32_t denominator = timeBase.denominator / divisor;
    if (*ticks > std::numeric_limits<std::int64_t>::max() / numerator) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "packet 时间戳乘 timeBase 后溢出 int64");
    }
    if (*ticks < std::numeric_limits<std::int64_t>::min() / numerator) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "packet 负时间戳乘 timeBase 后溢出 int64");
    }
    return MediaTime::make(*ticks * numerator, denominator, clock);
}

Result<PacketTiming> packetTiming(const AVPacket& packet,
                                     const TimeBase& timeBase) {
    if (packet.duration < 0) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "packet duration 不能为负数");
    }
    PacketTiming timing;
    timing.timeBase = timeBase;
    if (packet.pts != AV_NOPTS_VALUE) {
        timing.presentationTicks = packet.pts;
    }
    if (packet.dts != AV_NOPTS_VALUE) {
        timing.decodeTicks = packet.dts;
    }
    timing.durationTicks = packet.duration;
    return timing;
}

Result<std::vector<std::uint8_t>> copyBytes(const std::uint8_t* data,
                                            std::size_t size,
                                            std::size_t maximum,
                                            const char* label) {
    if (size > maximum) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             std::string(label) + " 超过安全上限");
    }
    if (size != 0 && data == nullptr) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             std::string(label) + " 指针为空但长度非零");
    }
    if (size == 0) {
        return std::vector<std::uint8_t>{};
    }
    return std::vector<std::uint8_t>(data, data + size);
}

Result<std::vector<PacketSideData>> copySideData(const AVPacket& packet) {
    if (packet.side_data_elems < 0 || packet.side_data_elems > 1024) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "packet side-data 数量越界");
    }
    std::vector<PacketSideData> result;
    result.reserve(static_cast<std::size_t>(packet.side_data_elems));
    std::size_t total_size = 0;
    for (int index = 0; index < packet.side_data_elems; ++index) {
        const AVPacketSideData& source = packet.side_data[index];
        if (source.size > kMaximumPacketSideDataSize - total_size) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                                 "packet side-data 总大小超过安全上限");
        }
        total_size += source.size;
        auto data = copyBytes(source.data, source.size,
                              kMaximumPacketSideDataSize, "packet side-data");
        if (!data) {
            return data.error();
        }
        result.push_back(PacketSideData{
            static_cast<std::int32_t>(source.type),
            std::move(data).value(),
        });
    }
    return result;
}

bool isHevcSampleEntry(std::uint32_t codecTag) {
    return codecTag == MKTAG('h', 'v', 'c', '1') ||
           codecTag == MKTAG('h', 'e', 'v', '1');
}

bool main10ProfileCompatible(
    const hevc::DecoderConfigurationRecord& configuration) {
    constexpr unsigned kMain10ProfileIdc = 2;
    const bool compatibility =
        (configuration.profileCompatibilityFlags &
         (1U << (31U - kMain10ProfileIdc))) != 0;
    return configuration.profileIdc == kMain10ProfileIdc || compatibility;
}

Result<CameraStreamInfo> parseCameraStream(const AVStream& stream,
                                              std::uint32_t cameraOrder) {
    const AVCodecParameters* parameters = stream.codecpar;
    if (parameters == nullptr || parameters->codec_type != AVMEDIA_TYPE_VIDEO ||
        parameters->codec_id != AV_CODEC_ID_HEVC) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "camera stream 不是 HEVC video");
    }
    if (!isHevcSampleEntry(parameters->codec_tag)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                             "camera HEVC sample entry 必须是 hvc1 或 hev1");
    }
    if (parameters->width <= 0 || parameters->height <= 0 ||
        (parameters->width % 2) != 0 || (parameters->height % 2) != 0) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "camera HEVC 尺寸必须为正偶数");
    }
    if (parameters->extradata_size <= 0 || parameters->extradata == nullptr ||
        static_cast<std::size_t>(parameters->extradata_size) >
            kMaximumExtradataSize) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "camera stream 缺少有效 hvcC extradata");
    }

    std::vector<std::uint8_t> hvcc(
        parameters->extradata,
        parameters->extradata + parameters->extradata_size);
    auto configuration = hevc::parseConfigurationRecord(hvcc);
    if (!configuration) {
        return configuration.error();
    }
    if (!main10ProfileCompatible(configuration.value()) ||
        configuration.value().chromaFormatIdc != 1 ||
        configuration.value().bitDepthLumaMinus8 != 2 ||
        configuration.value().bitDepthChromaMinus8 != 2 ||
        configuration.value().nalLengthSize != 4) {
        return makeError(domain::contracts, 
            ErrorCode::unsupported,
            "camera hvcC 必须为 Main10 4:2:0 10-bit/4-byte NAL length");
    }
    auto parameterSets = hevc::extractParameterSets(configuration.value());
    if (!parameterSets) {
        return parameterSets.error();
    }
    auto stream_time_base = timeBase(stream.time_base);
    if (!stream_time_base) {
        return stream_time_base.error();
    }
    auto real_frame_rate = frameRate(stream.r_frame_rate, "rFrameRate");
    if (!real_frame_rate) {
        return real_frame_rate.error();
    }
    auto averageFrameRate =
        frameRate(stream.avg_frame_rate, "averageFrameRate");
    if (!averageFrameRate) {
        return averageFrameRate.error();
    }
    auto pixel_format = pixelFormatForRange(parameters->color_range);
    if (!pixel_format) {
        return pixel_format.error();
    }
    auto primaries = colorPrimaries(parameters->color_primaries);
    if (!primaries) {
        return primaries.error();
    }
    auto transfer = transferFunction(parameters->color_trc);
    if (!transfer) {
        return transfer.error();
    }
    auto matrix = yCbCrMatrix(parameters->color_space);
    if (!matrix) {
        return matrix.error();
    }

    CameraStreamInfo result;
    result.camera = cameraOrder == 0 ? Camera::camera01Slave
                                      : Camera::camera00Master;
    result.streamIndex = stream.index;
    result.cameraOrder = cameraOrder;
    result.width = static_cast<std::uint32_t>(parameters->width);
    result.height = static_cast<std::uint32_t>(parameters->height);
    result.timeBase = stream_time_base.value();
    result.rFrameRate = real_frame_rate.value();
    result.averageFrameRate = averageFrameRate.value();
    result.pixelRange = pixel_format.value();
    result.color = ColorSpec{primaries.value(), transfer.value(), matrix.value(),
                             result.pixelRange == PixelRange::videoRange
                                 ? ColorSpec::Range::limited
                                 : ColorSpec::Range::full};
    result.codecTag = parameters->codec_tag;
    result.codecTagFourcc = fourcc(parameters->codec_tag);
    result.hvcc = std::move(hvcc);
    result.decoderConfiguration = std::move(configuration).value();
    result.parameterSets = std::move(parameterSets).value();
    return result;
}

Result<OpaqueStreamInfo> parseOpaqueStream(const AVStream& stream) {
    const AVCodecParameters* parameters = stream.codecpar;
    if (parameters == nullptr) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "AVStream 缺少 codec parameters");
    }
    auto stream_time_base = timeBase(stream.time_base);
    if (!stream_time_base) {
        return stream_time_base.error();
    }
    if (parameters->extradata_size < 0 ||
        static_cast<std::size_t>(parameters->extradata_size) >
            kMaximumExtradataSize ||
        (parameters->extradata_size != 0 && parameters->extradata == nullptr)) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "opaque stream extradata 非法或过大");
    }

    OpaqueStreamInfo result;
    result.streamIndex = stream.index;
    result.mediaKind = mediaType(parameters->codec_type);
    result.codecName = codecName(parameters->codec_id, parameters->codec_tag);
    result.codecTag = parameters->codec_tag;
    result.codecTagFourcc = fourcc(parameters->codec_tag);
    result.timeBase = stream_time_base.value();
    if (parameters->extradata_size != 0) {
        result.codecExtradata.assign(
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
        result.sampleRate =
            static_cast<std::uint32_t>(parameters->sample_rate);
    }
#if LIBAVCODEC_VERSION_MAJOR >= 59
    if (parameters->ch_layout.nb_channels > 0) {
        result.channelCount =
            static_cast<std::uint32_t>(parameters->ch_layout.nb_channels);
    }
#else
    if (parameters->channels > 0) {
        result.channelCount =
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

struct Demuxer::Impl {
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
    DemuxInfo info;
    std::vector<std::int32_t> camera_slot_by_stream;
    bool eof = false;
};

bool available() noexcept { return true; }

Demuxer::Demuxer(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
Demuxer::~Demuxer() = default;
Demuxer::Demuxer(Demuxer&&) noexcept = default;
Demuxer& Demuxer::operator=(Demuxer&&) noexcept = default;

Result<std::unique_ptr<Demuxer>> Demuxer::open(
    const std::string& path) {
    if (path.empty()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "OSV 路径不能为空");
    }
    if (path.find("://") != std::string::npos) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                             "OSV demux 第一版只允许本地文件路径");
    }

    auto impl = std::make_unique<Impl>();
    int result = avformat_open_input(&impl->format, path.c_str(), nullptr, nullptr);
    if (result < 0 || impl->format == nullptr) {
        return ffmpegStatus("打开 OSV", result);
    }
    if (impl->format->iformat == nullptr ||
        !isIsoBmffName(impl->format->iformat->name)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                             "OSV 必须是 ISO BMFF/MOV 家族容器");
    }
    if (impl->format->nb_streams == 0 ||
        impl->format->nb_streams >
            static_cast<unsigned>(std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "OSV stream 数量为空或越界");
    }

    // 故意不调用 avformat_find_stream_info：MOV sample entries 已提供所需
    // codec parameters/hvcC；避免该函数为探测信息而尝试打开软件 decoder。
    impl->info.containerName = impl->format->iformat->name;
    if (impl->format->duration != AV_NOPTS_VALUE &&
        impl->format->duration >= 0) {
        impl->info.durationMicroseconds = impl->format->duration;
    }

    std::vector<CameraStreamInfo> cameraStreams;
    cameraStreams.reserve(2);
    for (unsigned index = 0; index < impl->format->nb_streams; ++index) {
        const AVStream* stream = impl->format->streams[index];
        if (stream == nullptr || stream->codecpar == nullptr) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                                 "OSV 含空 AVStream/codecpar");
        }
        if (stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO &&
            stream->codecpar->codec_id == AV_CODEC_ID_HEVC) {
            auto camera = parseCameraStream(
                *stream, static_cast<std::uint32_t>(cameraStreams.size()));
            if (!camera) {
                return camera.error();
            }
            cameraStreams.push_back(std::move(camera).value());
        } else {
            auto opaque = parseOpaqueStream(*stream);
            if (!opaque) {
                return opaque.error();
            }
            impl->info.opaqueStreams.push_back(std::move(opaque).value());
        }
    }
    if (cameraStreams.size() != 2) {
        return makeError(domain::contracts, 
            ErrorCode::invalidFormat,
            "OSV 必须恰有两路 HEVC Main10 camera stream");
    }
    if (cameraStreams[0].width != cameraStreams[1].width ||
        cameraStreams[0].height != cameraStreams[1].height ||
        !equalTimeBase(cameraStreams[0].timeBase,
                       cameraStreams[1].timeBase) ||
        !equalTimeBase(cameraStreams[0].rFrameRate,
                       cameraStreams[1].rFrameRate) ||
        !equalTimeBase(cameraStreams[0].averageFrameRate,
                       cameraStreams[1].averageFrameRate) ||
        cameraStreams[0].pixelRange != cameraStreams[1].pixelRange ||
        !equalColorInfo(cameraStreams[0].color,
                        cameraStreams[1].color)) {
        return makeError(domain::contracts, 
            ErrorCode::invalidFormat,
            "两路 camera stream 的尺寸、时间、range 或色彩标签不一致");
    }
    impl->info.cameraStreams[0] = std::move(cameraStreams[0]);
    impl->info.cameraStreams[1] = std::move(cameraStreams[1]);

    impl->camera_slot_by_stream.assign(impl->format->nb_streams, -1);
    for (std::int32_t slot = 0; slot < 2; ++slot) {
        const std::int32_t streamIndex =
            impl->info.cameraStreams[static_cast<std::size_t>(slot)]
                .streamIndex;
        if (streamIndex < 0 ||
            static_cast<std::size_t>(streamIndex) >=
                impl->camera_slot_by_stream.size()) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                                 "camera stream index 越界");
        }
        impl->camera_slot_by_stream[static_cast<std::size_t>(streamIndex)] =
            slot;
    }

    impl->packet = av_packet_alloc();
    if (impl->packet == nullptr) {
        return makeError(domain::contracts, ErrorCode::ioError,
                             "无法分配 FFmpeg AVPacket");
    }
    return std::unique_ptr<Demuxer>(new Demuxer(std::move(impl)));
}

const DemuxInfo& Demuxer::info() const noexcept {
    static const DemuxInfo empty;
    return impl_ != nullptr ? impl_->info : empty;
}

Result<std::optional<DemuxedPacket>> Demuxer::readPacket() {
    if (impl_ == nullptr || impl_->format == nullptr || impl_->packet == nullptr) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "OSV demuxer 为空或已被 move");
    }
    if (impl_->eof) {
        return std::optional<DemuxedPacket>{};
    }

    av_packet_unref(impl_->packet);
    const int result = av_read_frame(impl_->format, impl_->packet);
    if (result == AVERROR_EOF) {
        impl_->eof = true;
        return std::optional<DemuxedPacket>{};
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
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "OSV packet stream/size/data 非法");
    }

    const AVStream* stream = impl_->format->streams[packet.stream_index];
    auto stream_time_base = timeBase(stream->time_base);
    if (!stream_time_base) {
        return stream_time_base.error();
    }
    auto timing = packetTiming(packet, stream_time_base.value());
    if (!timing) {
        return timing.error();
    }
    auto sideData = copySideData(packet);
    if (!sideData) {
        return sideData.error();
    }
    auto payload = copyBytes(packet.data, static_cast<std::size_t>(packet.size),
                             kMaximumPacketSize, "OSV packet");
    if (!payload) {
        return payload.error();
    }

    const std::int32_t camera_slot =
        impl_->camera_slot_by_stream[packet.stream_index];
    if (camera_slot >= 0) {
        const auto& camera_info =
            impl_->info.cameraStreams[static_cast<std::size_t>(camera_slot)];
        const Status access_unit_status =
            hevc::validateAccessUnit(
                payload.value(), camera_info.parameterSets.nalLengthSize);
        if (!access_unit_status) {
            return std::move(access_unit_status).error();
        }
        // 三个时间分属不同时钟：PTS 在 presentation 上，DTS 在 decode 上。
        // duration 是 presentation 上的间隔。类型带 ClockID，混用编译不过——
        // 旧实现三者同类型，混用只会静默算错。
        auto pts = codecTime(timing.value().presentationTicks,
                             timing.value().timeBase, clocks::presentation);
        auto dts = codecTime(timing.value().decodeTicks, timing.value().timeBase,
                             clocks::decode);
        auto duration = codecTime(
            std::optional<std::int64_t>(timing.value().durationTicks),
            timing.value().timeBase, clocks::presentation);
        if (!pts) {
            return pts.error();
        }
        if (!dts) {
            return dts.error();
        }
        if (!duration) {
            return duration.error();
        }

        CameraVideoPacket output;
        output.camera = camera_info.camera;
        output.streamIndex = packet.stream_index;
        output.originalTiming = timing.value();
        output.sideData = std::move(sideData).value();
        output.sample.data = std::move(payload).value();
        output.sample.presentationTime = pts.value();
        output.sample.decodeTime = dts.value();
        output.sample.duration = duration.value();
        output.sample.keyframe = (packet.flags & AV_PKT_FLAG_KEY) != 0;
        if (output.sample.keyframe) {
            output.sample.parameterSets = camera_info.parameterSets;
            output.sample.decoderConfigurationRecord = camera_info.hvcc;
        }
        return std::optional<DemuxedPacket>(
            DemuxedPacket(std::move(output)));
    }

    OpaquePacket output;
    output.streamIndex = packet.stream_index;
    output.originalTiming = timing.value();
    output.data = std::move(payload).value();
    output.sideData = std::move(sideData).value();
    output.keyframe = (packet.flags & AV_PKT_FLAG_KEY) != 0;
    output.corrupt = (packet.flags & AV_PKT_FLAG_CORRUPT) != 0;
    output.discard = (packet.flags & AV_PKT_FLAG_DISCARD) != 0;
    return std::optional<DemuxedPacket>(
        DemuxedPacket(std::move(output)));
}

}  // namespace pano::containers::osv
