#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "panostitchkit/hevc_configuration.hpp"
#include "panostitchkit/hw_video_codec.hpp"

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

const char* backendName(panostitchkit::HwVideoCodecBackend backend) {
    switch (backend) {
        case panostitchkit::HwVideoCodecBackend::vaapi: return "vaapi";
        case panostitchkit::HwVideoCodecBackend::cuda: return "cuda";
        case panostitchkit::HwVideoCodecBackend::software: return "software";
        case panostitchkit::HwVideoCodecBackend::automatic: break;
    }
    return "automatic";
}

// 造一帧有结构的 P010：10 位有效值位于 uint16 高 10 位。
struct TestFrame {
    std::vector<std::uint16_t> y;
    std::vector<std::uint16_t> uv;
};

TestFrame makeP010(std::uint32_t width, std::uint32_t height,
                   std::uint32_t phase) {
    TestFrame frame;
    frame.y.resize(static_cast<std::size_t>(width) * height);
    frame.uv.resize(static_cast<std::size_t>(width) * (height / 2U));
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::uint32_t code =
                64U + ((x * 3U + y * 5U + phase * 17U) % 800U);
            frame.y[static_cast<std::size_t>(y) * width + x] =
                static_cast<std::uint16_t>(code << 6);
        }
    }
    for (std::uint32_t y = 0; y < height / 2U; ++y) {
        for (std::uint32_t x = 0; x < width / 2U; ++x) {
            const std::uint32_t cb = 512U + ((x * 7U + phase) % 200U);
            const std::uint32_t cr = 512U - ((y * 5U + phase) % 200U);
            frame.uv[static_cast<std::size_t>(y) * width + x * 2U] =
                static_cast<std::uint16_t>(cb << 6);
            frame.uv[static_cast<std::size_t>(y) * width + x * 2U + 1U] =
                static_cast<std::uint16_t>(cr << 6);
        }
    }
    return frame;
}

// 参数不合法时必须在触及任何编解码器资源之前失败。
void testEncoderArgumentContract() {
    panostitchkit::HwHevcEncoderConfig config;
    config.backend = panostitchkit::HwVideoCodecBackend::software;
    config.require_hardware = false;
    config.width = 0U;
    config.height = 64U;
    auto rejected = panostitchkit::HwHevcEncoder::create(config);
    require(!rejected.ok(), "零宽度必须被拒绝");
    require(rejected.status().code ==
                panostitchkit::ErrorCode::invalid_argument,
            "零宽度必须返回 invalid_argument");

    config.width = 65U;
    config.height = 64U;
    auto odd = panostitchkit::HwHevcEncoder::create(config);
    require(!odd.ok(), "奇数宽度必须被拒绝");

    config.width = 64U;
    config.require_hardware = true;
    auto forced = panostitchkit::HwHevcEncoder::create(config);
    require(!forced.ok(),
            "require_hardware=true 时不能显式选择 software 后端");
    require(forced.status().code ==
                panostitchkit::ErrorCode::invalid_argument,
            "software + require_hardware 必须返回 invalid_argument");
}

void testDecoderArgumentContract() {
    panostitchkit::HwHevcDecoderConfig config;
    config.backend = panostitchkit::HwVideoCodecBackend::software;
    config.require_hardware = false;
    config.parameter_sets.nal_length_size = 2U;
    auto rejected = panostitchkit::HwHevcDecoder::create(config);
    require(!rejected.ok(), "非 4 字节 NAL 长度必须被拒绝");
    require(rejected.status().code ==
                panostitchkit::ErrorCode::invalid_argument,
            "非 4 字节 NAL 长度必须返回 invalid_argument");
}

// 用软件后端跑完整 encode -> 样本契约 -> decode 回环。硬件后端只是换了
// codec 名与帧上传路径，比特流契约完全相同。
bool testRoundTrip(panostitchkit::HwVideoCodecBackend backend,
                   bool require_hardware) {
    constexpr std::uint32_t kWidth = 320U;
    constexpr std::uint32_t kHeight = 192U;
    constexpr std::uint32_t kFrames = 6U;

    panostitchkit::HwHevcEncoderConfig encoder_config;
    encoder_config.backend = backend;
    encoder_config.require_hardware = require_hardware;
    encoder_config.width = kWidth;
    encoder_config.height = kHeight;
    encoder_config.average_bitrate = 4'000'000U;
    encoder_config.keyframe_interval = 30U;
    encoder_config.frame_rate_numerator = 30U;
    encoder_config.frame_rate_denominator = 1U;
    encoder_config.color.primaries =
        panostitchkit::VideoColorPrimaries::bt2020;
    encoder_config.color.transfer = panostitchkit::VideoTransferFunction::pq;
    encoder_config.color.matrix = panostitchkit::VideoYCbCrMatrix::bt2020;

    auto encoder = panostitchkit::HwHevcEncoder::create(encoder_config);
    if (!encoder) {
        std::cout << "  " << backendName(backend)
                  << " 编码器不可用: " << encoder.status().message << '\n';
        return false;
    }
    std::cout << "  encoder " << backendName(backend) << " -> "
              << encoder.value()->codecName()
              << (encoder.value()->hardwareAccelerated() ? " (hw)" : " (sw)")
              << '\n';

    std::vector<panostitchkit::EncodedVideoSample> samples;
    std::vector<TestFrame> sources;
    for (std::uint32_t index = 0; index < kFrames; ++index) {
        sources.push_back(makeP010(kWidth, kHeight, index));
        panostitchkit::P010FrameView view;
        view.width = kWidth;
        view.height = kHeight;
        view.y_plane = sources.back().y.data();
        view.y_stride_bytes = static_cast<std::size_t>(kWidth) * 2U;
        view.uv_plane = sources.back().uv.data();
        view.uv_stride_bytes = static_cast<std::size_t>(kWidth) * 2U;
        view.pts = {static_cast<std::int64_t>(index), 30};
        view.duration = {1, 30};
        view.color = encoder_config.color;
        const panostitchkit::Status status =
            encoder.value()->encode(view, &samples);
        require(status.ok(), "编码失败: " + status.message);
    }
    const panostitchkit::Status finished =
        encoder.value()->finish(&samples);
    require(finished.ok(), "编码 finish 失败: " + finished.message);
    require(!samples.empty(), "编码没有产出任何样本");
    std::cout << "  encoded " << samples.size() << " samples\n";

    // 首样本必须是同步帧并携带完整 hvcC，这是 HevcMp4Muxer 的硬性前置条件。
    require(samples.front().keyframe, "首样本必须是同步帧");
    require(samples.front().decoder_configuration_record.has_value(),
            "同步帧必须携带 HEVCDecoderConfigurationRecord");
    require(samples.front().parameter_sets.has_value(),
            "同步帧必须携带 VPS/SPS/PPS");
    require(samples.front().parameter_sets->nal_length_size == 4U,
            "参数集必须声明 4 字节 NAL 长度");

    // hvcC 必须能被 SDK 自己的严格解析器接受，且是 Main10 4:2:0 10-bit。
    auto record = panostitchkit::parseHevcDecoderConfigurationRecord(
        *samples.front().decoder_configuration_record);
    require(record.ok(),
            "生成的 hvcC 无法被 SDK 解析器接受: " + record.status().message);
    require(record.value().bit_depth_luma_minus8 == 2U &&
                record.value().bit_depth_chroma_minus8 == 2U,
            "hvcC 必须声明 10-bit");
    require(record.value().chroma_format_idc == 1U,
            "hvcC 必须声明 4:2:0");
    require(record.value().nal_length_size == 4U,
            "hvcC 必须声明 4 字节 NAL 长度");

    // 每个样本都必须是结构合法的 length-prefixed access unit。
    for (const auto& sample : samples) {
        const panostitchkit::Status valid =
            panostitchkit::validateLengthPrefixedHevcAccessUnit(sample.data,
                                                                4U);
        require(valid.ok(),
                "样本不是合法的 4 字节 length-prefixed AU: " + valid.message);
        require(sample.pts.valid(), "样本必须携带有效 PTS");
        if (!sample.keyframe) {
            require(!sample.decoder_configuration_record.has_value(),
                    "非同步样本不应携带 hvcC");
        }
    }

    // 解码回环：用编码器产出的参数集建解码器，逐样本解回 P010。
    panostitchkit::HwHevcDecoderConfig decoder_config;
    decoder_config.backend = backend;
    decoder_config.require_hardware = require_hardware;
    decoder_config.parameter_sets = *samples.front().parameter_sets;
    decoder_config.color = encoder_config.color;
    auto decoder = panostitchkit::HwHevcDecoder::create(decoder_config);
    if (!decoder) {
        std::cout << "  " << backendName(backend)
                  << " 解码器不可用: " << decoder.status().message << '\n';
        return false;
    }
    std::cout << "  decoder " << backendName(backend) << " -> "
              << decoder.value()->codecName()
              << (decoder.value()->hardwareAccelerated() ? " (hw)" : " (sw)")
              << '\n';

    std::vector<panostitchkit::P010Frame> decoded;
    for (const auto& sample : samples) {
        const panostitchkit::Status status =
            decoder.value()->decode(sample, &decoded);
        require(status.ok(), "解码失败: " + status.message);
    }
    const panostitchkit::Status drained = decoder.value()->finish(&decoded);
    require(drained.ok(), "解码 finish 失败: " + drained.message);
    require(decoded.size() == samples.size(),
            "解码帧数与样本数不一致: " + std::to_string(decoded.size()) +
                " vs " + std::to_string(samples.size()));

    for (const auto& frame : decoded) {
        require(frame.width == kWidth && frame.height == kHeight,
                "解码输出尺寸与编码尺寸不一致");
        require(frame.y_plane.size() ==
                    static_cast<std::size_t>(kWidth) * kHeight,
                "解码 Y 平面大小不正确");
        require(frame.uv_plane.size() ==
                    static_cast<std::size_t>(kWidth) * (kHeight / 2U),
                "解码 UV 平面大小不正确");
        // P010 的低 6 位必须为零：有效值在高 10 位。
        for (std::size_t index = 0; index < frame.y_plane.size();
             index += 97U) {
            require((frame.y_plane[index] & 0x3fU) == 0U,
                    "P010 亮度低 6 位必须为零");
        }
    }

    // 有损编码只保证整体接近，不做逐像素相等；这里检查第一帧亮度的平均误差
    // 落在合理范围，足以抓住平面错位、位深错误或 UV 解交错反了这类结构性问题。
    double total = 0.0;
    for (std::size_t index = 0; index < decoded[0].y_plane.size(); ++index) {
        const int a = decoded[0].y_plane[index] >> 6;
        const int b = sources[0].y[index] >> 6;
        total += std::abs(a - b);
    }
    const double mean = total / static_cast<double>(decoded[0].y_plane.size());
    std::cout << "  first-frame luma mean|diff| = " << mean << " (10-bit 码值)\n";
    require(mean < 24.0,
            "解码亮度与编码输入的平均偏差过大，可能是平面布局错误: " +
                std::to_string(mean));
    return true;
}

}  // namespace

int main() {
    testEncoderArgumentContract();
    testDecoderArgumentContract();

    auto backends = panostitchkit::queryHwVideoCodecBackends();
    require(backends.ok(), "枚举硬件编解码后端失败");
    if (backends.value().empty()) {
        std::cout
            << "hw_video_codec tests skipped: 本次构建没有 FFmpeg 编解码后端\n";
        return 77;
    }
    for (const auto& info : backends.value()) {
        std::cout << "backend: " << backendName(info.backend)
                  << " encoder=" << info.encoder_name
                  << " decoder=" << info.decoder_name
                  << " device=" << info.device
                  << " hw_encode=" << info.hevc_main10_hardware_encode
                  << " hw_decode=" << info.hevc_main10_hardware_decode << '\n';
    }

    bool exercised = false;
    for (const auto& info : backends.value()) {
        const bool hardware =
            info.backend != panostitchkit::HwVideoCodecBackend::software;
        if (testRoundTrip(info.backend, hardware)) exercised = true;
    }
    if (!exercised) {
        std::cout << "hw_video_codec tests skipped: 没有后端能完成回环\n";
        return 77;
    }
    std::cout << "hw_video_codec tests passed\n";
    return 0;
}
