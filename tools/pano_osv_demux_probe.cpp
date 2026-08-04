#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "panostitchkit/osv_demuxer.hpp"

namespace {

const char* cameraName(panostitchkit::OsvCamera camera) {
    switch (camera) {
        case panostitchkit::OsvCamera::camera01_slave:
            return "Camera01/slave";
        case panostitchkit::OsvCamera::camera00_master:
            return "Camera00/master";
    }
    return "unknown";
}

const char* mediaTypeName(panostitchkit::OsvMediaType type) {
    switch (type) {
        case panostitchkit::OsvMediaType::video:
            return "video";
        case panostitchkit::OsvMediaType::audio:
            return "audio";
        case panostitchkit::OsvMediaType::data:
            return "data";
        case panostitchkit::OsvMediaType::subtitle:
            return "subtitle";
        case panostitchkit::OsvMediaType::attachment:
            return "attachment";
        case panostitchkit::OsvMediaType::unknown:
            return "unknown";
    }
    return "unknown";
}

const char* rangeName(panostitchkit::VideoToolboxPixelFormat format) {
    return format ==
                   panostitchkit::VideoToolboxPixelFormat::p010_video_range
               ? "video"
               : "full";
}

const char* primariesName(panostitchkit::VideoColorPrimaries value) {
    return value == panostitchkit::VideoColorPrimaries::bt709 ? "bt709"
                                                               : "bt2020";
}

const char* transferName(panostitchkit::VideoTransferFunction value) {
    switch (value) {
        case panostitchkit::VideoTransferFunction::bt709:
            return "bt709";
        case panostitchkit::VideoTransferFunction::pq:
            return "pq";
        case panostitchkit::VideoTransferFunction::hlg:
            return "hlg";
    }
    return "unknown";
}

const char* matrixName(panostitchkit::VideoYCbCrMatrix value) {
    return value == panostitchkit::VideoYCbCrMatrix::bt709 ? "bt709"
                                                            : "bt2020";
}

bool parseCount(const char* text, std::size_t* value) {
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0' || parsed == 0 ||
        parsed > std::numeric_limits<std::size_t>::max()) {
        return false;
    }
    *value = static_cast<std::size_t>(parsed);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "usage: pano_osv_demux_probe INPUT.OSV [packet-count]\n";
        return 2;
    }
    std::size_t packet_limit = 128;
    if (argc == 3 && !parseCount(argv[2], &packet_limit)) {
        std::cerr << "packet-count 必须为正整数\n";
        return 2;
    }
    if (!panostitchkit::ffmpegOsvDemuxAvailable()) {
        std::cerr << "当前构建没有 FFmpeg OSV demux feature\n";
        return 77;
    }

    auto opened = panostitchkit::OsvDemuxer::open(argv[1]);
    if (!opened) {
        std::cerr << "打开失败: " << opened.status().message << '\n';
        return 1;
    }
    auto demuxer = std::move(opened).value();
    const auto& info = demuxer->info();
    std::cout << "container=" << info.container_name;
    if (info.duration_microseconds.has_value()) {
        std::cout << " duration_us=" << *info.duration_microseconds;
    }
    std::cout << '\n';

    int maximum_stream_index = -1;
    for (const auto& camera : info.camera_streams) {
        maximum_stream_index =
            std::max(maximum_stream_index, camera.stream_index);
        std::cout << "camera_order=" << camera.camera_order
                  << " camera=" << cameraName(camera.camera)
                  << " stream=" << camera.stream_index
                  << " codec_tag=" << camera.codec_tag_fourcc
                  << " size=" << camera.width << 'x' << camera.height
                  << " time_base=" << camera.time_base.numerator << '/'
                  << camera.time_base.denominator
                  << " r_frame_rate=" << camera.r_frame_rate.numerator << '/'
                  << camera.r_frame_rate.denominator
                  << " avg_frame_rate="
                  << camera.average_frame_rate.numerator << '/'
                  << camera.average_frame_rate.denominator
                  << " range=" << rangeName(camera.pixel_format)
                  << " primaries=" << primariesName(camera.color.primaries)
                  << " transfer=" << transferName(camera.color.transfer)
                  << " matrix=" << matrixName(camera.color.matrix)
                  << " profile_idc="
                  << static_cast<unsigned>(
                         camera.decoder_configuration.profile_idc)
                  << " chroma="
                  << static_cast<unsigned>(
                         camera.decoder_configuration.chroma_format_idc)
                  << " bit_depth="
                  << static_cast<unsigned>(
                         camera.decoder_configuration.bit_depth_luma_minus8 + 8)
                  << " nal_length="
                  << static_cast<unsigned>(camera.parameter_sets.nal_length_size)
                  << " vps=" << camera.parameter_sets.vps.size()
                  << " sps=" << camera.parameter_sets.sps.size()
                  << " pps=" << camera.parameter_sets.pps.size() << '\n';
    }
    for (const auto& stream : info.opaque_streams) {
        maximum_stream_index =
            std::max(maximum_stream_index, stream.stream_index);
        std::cout << "opaque stream=" << stream.stream_index
                  << " type=" << mediaTypeName(stream.media_type)
                  << " codec=" << stream.codec_name
                  << " tag=" << stream.codec_tag_fourcc
                  << " time_base=" << stream.time_base.numerator << '/'
                  << stream.time_base.denominator
                  << " extradata=" << stream.codec_extradata.size();
        if (stream.sample_rate != 0) {
            std::cout << " sample_rate=" << stream.sample_rate
                      << " channels=" << stream.channel_count;
        }
        if (stream.width != 0) {
            std::cout << " size=" << stream.width << 'x' << stream.height;
        }
        std::cout << '\n';
    }

    std::vector<std::size_t> packet_counts(
        static_cast<std::size_t>(maximum_stream_index + 1), 0);
    std::vector<std::size_t> byte_counts(packet_counts.size(), 0);
    std::size_t camera_packets = 0;
    std::size_t opaque_packets = 0;
    std::size_t packets_read = 0;
    for (; packets_read < packet_limit; ++packets_read) {
        auto packet = demuxer->readPacket();
        if (!packet) {
            std::cerr << "读取失败: " << packet.status().message << '\n';
            return 1;
        }
        if (!packet.value().has_value()) {
            break;
        }
        const auto& value = *packet.value();
        if (std::holds_alternative<panostitchkit::OsvCameraVideoPacket>(
                value)) {
            const auto& video =
                std::get<panostitchkit::OsvCameraVideoPacket>(value);
            ++packet_counts[static_cast<std::size_t>(video.stream_index)];
            byte_counts[static_cast<std::size_t>(video.stream_index)] +=
                video.sample.data.size();
            ++camera_packets;
            if (!video.sample.pts.valid() || !video.sample.dts.valid() ||
                video.sample.data.empty()) {
                std::cerr << "camera packet 时间戳或 payload 非法\n";
                return 1;
            }
            if (video.sample.keyframe &&
                (!video.sample.parameter_sets.has_value() ||
                 !video.sample.decoder_configuration_record.has_value())) {
                std::cerr << "camera 同步包缺少 VPS/SPS/PPS 或完整 hvcC\n";
                return 1;
            }
        } else {
            const auto& opaque =
                std::get<panostitchkit::OsvOpaquePacket>(value);
            ++packet_counts[static_cast<std::size_t>(opaque.stream_index)];
            byte_counts[static_cast<std::size_t>(opaque.stream_index)] +=
                opaque.data.size();
            ++opaque_packets;
        }
    }

    for (std::size_t stream = 0; stream < packet_counts.size(); ++stream) {
        if (packet_counts[stream] != 0) {
            std::cout << "packet_stream=" << stream
                      << " count=" << packet_counts[stream]
                      << " bytes=" << byte_counts[stream] << '\n';
        }
    }
    const auto camera0 = static_cast<std::size_t>(
        info.camera_streams[0].stream_index);
    const auto camera1 = static_cast<std::size_t>(
        info.camera_streams[1].stream_index);
    if (packet_counts[camera0] == 0 || packet_counts[camera1] == 0) {
        std::cerr << "探针窗口没有同时读到两路 camera packet\n";
        return 1;
    }
    std::cout << "demux_ok=1 packets=" << packets_read
              << " camera_packets=" << camera_packets
              << " opaque_packets=" << opaque_packets
              << " software_decode_calls=0\n";
    return 0;
}
