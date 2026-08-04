#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <CoreVideo/CoreVideo.h>
#endif

#include "panostitchkit/hevc_configuration.hpp"
#include "panostitchkit/video_toolbox_codec.hpp"

namespace {

using panostitchkit::DecodedVideoFrame;
using panostitchkit::EncodedVideoSample;
using panostitchkit::HevcParameterSets;
using panostitchkit::P010Frame;
using panostitchkit::Status;
using panostitchkit::VideoCodecTime;
using panostitchkit::VideoToolboxDecoderConfig;
using panostitchkit::VideoToolboxEncoderConfig;
using panostitchkit::VideoToolboxHevcDecoder;
using panostitchkit::VideoToolboxHevcEncoder;

int fail(const std::string& operation, const Status& status) {
    std::cerr << operation << ": " << status.message << '\n';
    return 1;
}

P010Frame makeFrame(std::uint32_t width,
                    std::uint32_t height,
                    std::uint32_t frame_index) {
    P010Frame frame;
    frame.width = width;
    frame.height = height;
    frame.y_plane.resize(static_cast<std::size_t>(width) * height);
    frame.uv_plane.resize(static_cast<std::size_t>(width) * (height / 2U));
    frame.pts = VideoCodecTime{
        static_cast<std::int64_t>(frame_index) * 1001, 30000};
    frame.duration = VideoCodecTime{1001, 30000};

    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::uint32_t gradient =
                (876U * (x + frame_index * 17U)) / (width + 34U);
            const std::uint16_t code =
                static_cast<std::uint16_t>(64U + gradient);
            frame.y_plane[static_cast<std::size_t>(y) * width + x] =
                static_cast<std::uint16_t>(code << 6U);
        }
    }
    for (std::size_t index = 0; index < frame.uv_plane.size(); index += 2) {
        frame.uv_plane[index] = static_cast<std::uint16_t>(512U << 6U);
        frame.uv_plane[index + 1] = static_cast<std::uint16_t>(512U << 6U);
    }
    return frame;
}

#if defined(__APPLE__)
Status copyToNativePixelBuffer(
    const P010Frame& frame,
    const panostitchkit::VideoToolboxPixelBuffer& destination) {
    auto pixel_buffer =
        static_cast<CVPixelBufferRef>(destination.nativeHandle());
    if (pixel_buffer == nullptr ||
        CVPixelBufferGetPlaneCount(pixel_buffer) != 2) {
        return Status::error(panostitchkit::ErrorCode::invalid_format,
                             "pool 没有返回双平面 CVPixelBuffer");
    }
    const CVReturn lock_result = CVPixelBufferLockBaseAddress(pixel_buffer, 0);
    if (lock_result != kCVReturnSuccess) {
        return Status::error(panostitchkit::ErrorCode::io_error,
                             "无法锁定 pool CVPixelBuffer");
    }
    auto* y = static_cast<std::uint8_t*>(
        CVPixelBufferGetBaseAddressOfPlane(pixel_buffer, 0));
    auto* uv = static_cast<std::uint8_t*>(
        CVPixelBufferGetBaseAddressOfPlane(pixel_buffer, 1));
    const std::size_t y_stride =
        CVPixelBufferGetBytesPerRowOfPlane(pixel_buffer, 0);
    const std::size_t uv_stride =
        CVPixelBufferGetBytesPerRowOfPlane(pixel_buffer, 1);
    const std::size_t row_bytes =
        static_cast<std::size_t>(frame.width) * sizeof(std::uint16_t);
    if (y == nullptr || uv == nullptr || y_stride < row_bytes ||
        uv_stride < row_bytes) {
        CVPixelBufferUnlockBaseAddress(pixel_buffer, 0);
        return Status::error(panostitchkit::ErrorCode::invalid_format,
                             "pool CVPixelBuffer stride 非法");
    }
    const auto* source_y = reinterpret_cast<const std::uint8_t*>(
        frame.y_plane.data());
    const auto* source_uv = reinterpret_cast<const std::uint8_t*>(
        frame.uv_plane.data());
    for (std::uint32_t row = 0; row < frame.height; ++row) {
        std::memcpy(y + row * y_stride, source_y + row * row_bytes,
                    row_bytes);
    }
    for (std::uint32_t row = 0; row < frame.height / 2U; ++row) {
        std::memcpy(uv + row * uv_stride, source_uv + row * row_bytes,
                    row_bytes);
    }
    CVPixelBufferUnlockBaseAddress(pixel_buffer, 0);
    return Status::success();
}
#endif

}  // namespace

int main(int argc, char** argv) {
    const bool probe_8k =
        argc == 2 && std::string(argv[1]) == "--8k";
    if (argc > 2 || (argc == 2 && !probe_8k)) {
        std::cerr << "usage: pano_videotoolbox_probe [--8k]\n";
        return 2;
    }
    auto capabilities = panostitchkit::queryVideoToolboxCapabilities();
    if (!capabilities) {
        std::cerr << "VideoToolbox probe 不可用: "
                  << capabilities.status().message << '\n';
        return 77;
    }
    std::cout << "hardware_decode="
              << capabilities.value().hevc_hardware_decode
              << " main10_encode="
              << capabilities.value().hevc_main10_hardware_encode
              << " p010=" << capabilities.value().p010_video_range
              << " detail=" << capabilities.value().detail << '\n';
    if (!capabilities.value().hevc_hardware_decode ||
        !capabilities.value().hevc_main10_hardware_encode ||
        !capabilities.value().p010_video_range) {
        std::cerr << "当前机器没有完整 HEVC Main10/P010 硬编解能力\n";
        return 77;
    }

    const std::uint32_t width = probe_8k ? 7680U : 640U;
    const std::uint32_t height = probe_8k ? 3840U : 360U;
    const std::uint32_t frame_count = probe_8k ? 1U : 3U;

    VideoToolboxEncoderConfig encoder_config;
    encoder_config.width = width;
    encoder_config.height = height;
    encoder_config.average_bitrate =
        probe_8k ? 120'000'000U : 2'000'000U;
    encoder_config.keyframe_interval = 30;
    encoder_config.frame_rate_numerator = 30000;
    encoder_config.frame_rate_denominator = 1001;
    encoder_config.allow_frame_reordering = false;
    encoder_config.require_hardware = true;

    auto encoder_result = VideoToolboxHevcEncoder::create(encoder_config);
    if (!encoder_result) {
        return fail("创建硬件编码器", encoder_result.status());
    }
    auto encoder = std::move(encoder_result).value();
    std::vector<EncodedVideoSample> encoded;
    bool pool_buffer_used = false;
    bool pool_has_io_surface = false;
    for (std::uint32_t index = 0; index < frame_count; ++index) {
        const P010Frame frame = makeFrame(width, height, index);
        Status status;
        if (index == 0) {
            auto native_frame = encoder->allocateInputPixelBuffer();
            if (!native_frame) {
                return fail("从编码器 pool 分配 P010", native_frame.status());
            }
#if defined(__APPLE__)
            status = copyToNativePixelBuffer(frame, native_frame.value());
            if (!status) {
                return fail("写入原生 P010", status);
            }
            pool_has_io_surface = CVPixelBufferGetIOSurface(
                                      static_cast<CVPixelBufferRef>(
                                          native_frame.value().nativeHandle())) !=
                                  nullptr;
#endif
            status = encoder->encode(native_frame.value(), frame.pts,
                                     frame.duration, &encoded);
            pool_buffer_used = true;
        } else {
            status = encoder->encode(frame.view(), &encoded);
        }
        if (!status) {
            return fail("编码 P010 帧", status);
        }
    }
    Status status = encoder->finish(&encoded);
    if (!status) {
        return fail("结束编码", status);
    }
    if (encoded.size() != frame_count) {
        std::cerr << "编码输出帧数错误: " << encoded.size() << '\n';
        return 1;
    }

    HevcParameterSets parameter_sets;
    bool found_parameter_sets = false;
    std::vector<std::uint8_t> decoder_configuration_record;
    std::size_t encoded_bytes = 0;
    for (const auto& sample : encoded) {
        if (!sample.pts.valid() || !sample.dts.valid() ||
            !sample.duration.valid()) {
            std::cerr << "编码样本缺少 PTS/DTS/duration："
                      << sample.pts.valid() << '/'
                      << sample.dts.valid() << '/'
                      << sample.duration.valid() << '\n';
            return 1;
        }
        encoded_bytes += sample.data.size();
        if (sample.parameter_sets.has_value()) {
            parameter_sets = *sample.parameter_sets;
            found_parameter_sets = true;
        }
        if (sample.decoder_configuration_record.has_value()) {
            decoder_configuration_record =
                *sample.decoder_configuration_record;
        }
    }
    if (!found_parameter_sets) {
        std::cerr << "同步帧没有返回 VPS/SPS/PPS\n";
        return 1;
    }
    if (decoder_configuration_record.empty()) {
        std::cerr << "同步帧没有返回完整 hvcC\n";
        return 1;
    }
    auto parsed_configuration =
        panostitchkit::parseHevcDecoderConfigurationRecord(
            decoder_configuration_record);
    if (!parsed_configuration) {
        return fail("解析编码器 hvcC", parsed_configuration.status());
    }
    auto hvcc_parameter_sets = panostitchkit::extractHevcParameterSets(
        parsed_configuration.value());
    if (!hvcc_parameter_sets ||
        hvcc_parameter_sets.value().vps != parameter_sets.vps ||
        hvcc_parameter_sets.value().sps != parameter_sets.sps ||
        hvcc_parameter_sets.value().pps != parameter_sets.pps) {
        std::cerr << "hvcC 与独立 VPS/SPS/PPS 不一致\n";
        return 1;
    }

    VideoToolboxDecoderConfig decoder_config;
    decoder_config.parameter_sets = parameter_sets;
    decoder_config.require_hardware = true;
    auto decoder_result = VideoToolboxHevcDecoder::create(decoder_config);
    if (!decoder_result) {
        return fail("创建硬件解码器", decoder_result.status());
    }
    auto decoder = std::move(decoder_result).value();
    std::vector<DecodedVideoFrame> decoded;
    for (const auto& sample : encoded) {
        status = decoder->decode(sample, &decoded);
        if (!status) {
            return fail("解码 HEVC 样本", status);
        }
    }
    status = decoder->finish(&decoded);
    if (!status) {
        return fail("结束解码", status);
    }
    if (decoded.size() != frame_count) {
        std::cerr << "解码输出帧数错误: " << decoded.size() << '\n';
        return 1;
    }

    std::uint64_t luma_sum = 0;
    std::size_t luma_count = 0;
    for (const auto& decoded_frame : decoded) {
        if (!decoded_frame.pixel_buffer.valid() ||
            decoded_frame.pixel_buffer.nativeHandle() == nullptr ||
            decoded_frame.pixel_buffer.width() != width ||
            decoded_frame.pixel_buffer.height() != height) {
            std::cerr << "解码器没有返回有效原生 P010 CVPixelBuffer\n";
            return 1;
        }
        auto cpu_frame = decoded_frame.pixel_buffer.copyToP010();
        if (!cpu_frame) {
            return fail("P010 CPU readback", cpu_frame.status());
        }
        if (cpu_frame.value().y_plane.size() !=
                static_cast<std::size_t>(width) * height ||
            cpu_frame.value().uv_plane.size() !=
                static_cast<std::size_t>(width) * (height / 2U)) {
            std::cerr << "P010 readback 平面尺寸错误\n";
            return 1;
        }
        for (const std::uint16_t value : cpu_frame.value().y_plane) {
            luma_sum += value >> 6U;
            ++luma_count;
        }
    }
    const double mean_luma =
        static_cast<double>(luma_sum) / static_cast<double>(luma_count);
    if (!(mean_luma > 64.0 && mean_luma < 940.0)) {
        std::cerr << "解码 P010 平均亮度异常: " << mean_luma << '\n';
        return 1;
    }

    std::cout << "roundtrip_ok=1 encoded_frames=" << encoded.size()
              << " decoded_frames=" << decoded.size()
              << " width=" << width << " height=" << height
              << " encoded_bytes=" << encoded_bytes
              << " mean_luma_10bit=" << mean_luma
              << " vps=" << parameter_sets.vps.size()
              << " sps=" << parameter_sets.sps.size()
              << " pps=" << parameter_sets.pps.size()
              << " hvcc=" << decoder_configuration_record.size()
              << " native_cv_pixel_buffer=1"
              << " pool_native_encode=" << pool_buffer_used
              << " pool_iosurface=" << pool_has_io_surface << '\n';
    return 0;
}
