#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <utility>

#include "panostitchkit/image16.hpp"
#include "panostitchkit/metal_p010.hpp"
#include "panostitchkit/video_toolbox_codec.hpp"

namespace {

struct Options {
    std::size_t width = 3840U;
    std::size_t height = 2160U;
    std::size_t iterations = 5U;
};

bool parsePositive(const char* text, std::size_t* output) {
    if (text == nullptr || *text == '\0') return false;
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0' || value == 0ULL ||
        value > std::numeric_limits<std::size_t>::max()) {
        return false;
    }
    *output = static_cast<std::size_t>(value);
    return true;
}

bool parseOptions(int argc, char** argv, Options* options) {
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--4k") {
            options->width = 3840U;
            options->height = 2160U;
        } else if (argument == "--8k") {
            options->width = 7680U;
            options->height = 4320U;
            options->iterations = 3U;
        } else if (argument == "--iterations" && index + 1 < argc) {
            if (!parsePositive(argv[++index], &options->iterations)) {
                return false;
            }
        } else {
            return false;
        }
    }
    return true;
}

panostitchkit::Result<panostitchkit::Rgba16FloatImage> makeFixture(
    std::size_t width,
    std::size_t height) {
    auto allocated =
        panostitchkit::Rgba16FloatImage::allocate(width, height);
    if (!allocated) return allocated.status();
    auto image = std::move(allocated).value();
    for (std::size_t y = 0U; y < height; ++y) {
        for (std::size_t x = 0U; x < width; ++x) {
            const float fx = static_cast<float>(x) /
                static_cast<float>(width - 1U);
            const float fy = static_cast<float>(y) /
                static_cast<float>(height - 1U);
            const float pattern =
                static_cast<float>((x * 17U + y * 31U) & 1023U) /
                1023.0F;
            std::uint16_t* pixel =
                image.half_bits.data() + (y * width + x) * 4U;
            pixel[0] = panostitchkit::encodeIeee754Binary16(fx);
            pixel[1] = panostitchkit::encodeIeee754Binary16(fy);
            pixel[2] = panostitchkit::encodeIeee754Binary16(pattern);
            pixel[3] = panostitchkit::encodeIeee754Binary16(1.0F);
        }
    }
    return image;
}

std::uint64_t checksum(
    const panostitchkit::Rgba16FloatImage& image) noexcept {
    std::uint64_t hash = 1469598103934665603ULL;
    // 全量遍历可防止优化器消掉 readback，同时不把 checksum 放进计时区间。
    for (const std::uint16_t word : image.half_bits) {
        hash ^= word;
        hash *= 1099511628211ULL;
    }
    return hash;
}

double milliseconds(std::chrono::steady_clock::duration duration,
                    std::size_t iterations) {
    return std::chrono::duration<double, std::milli>(duration).count() /
        static_cast<double>(iterations);
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    if (!parseOptions(argc, argv, &options)) {
        std::cerr << "用法: " << argv[0]
                  << " [--4k|--8k] [--iterations N]\n";
        return 2;
    }

    auto fixture = makeFixture(options.width, options.height);
    if (!fixture) {
        std::cerr << "创建 RGBA16Float fixture 失败: "
                  << fixture.status().message << '\n';
        return 1;
    }
    panostitchkit::MetalP010Session session;
    const panostitchkit::Status initialized = session.initialize();
    if (!initialized) {
        std::cerr << "Metal P010 初始化不可用（没有 CPU fallback）: "
                  << initialized.message << '\n';
        return 77;
    }

    panostitchkit::VideoToolboxEncoderConfig config;
    config.width = static_cast<std::uint32_t>(options.width);
    config.height = static_cast<std::uint32_t>(options.height);
    config.average_bitrate = options.width >= 7000U
        ? 120'000'000U
        : 40'000'000U;
    config.keyframe_interval = 30U;
    config.require_hardware = true;
    auto encoder_result =
        panostitchkit::VideoToolboxHevcEncoder::create(config);
    if (!encoder_result) {
        std::cerr << "该尺寸的 VideoToolbox Main10 硬件 encoder pool 不可用: "
                  << encoder_result.status().message << '\n';
        return 77;
    }
    auto encoder = std::move(encoder_result).value();

    // 预热会同时验证 encoder pool、两个 CVMetalTexture plane 与 readback 链路。
    auto native = session.convertRgba16FloatToEncoderP010(
        fixture.value().view(), *encoder);
    if (!native) {
        std::cerr << "Metal encode 预热失败: " << native.status().message
                  << '\n';
        return 1;
    }
    auto decoded = session.readP010Bt709LimitedToRgba16Float(native.value());
    if (!decoded) {
        std::cerr << "Metal decode 预热失败: " << decoded.status().message
                  << '\n';
        return 1;
    }

    panostitchkit::VideoToolboxPixelBuffer last_native;
    const auto encode_begin = std::chrono::steady_clock::now();
    for (std::size_t index = 0U; index < options.iterations; ++index) {
        auto result = session.convertRgba16FloatToEncoderP010(
            fixture.value().view(), *encoder);
        if (!result) {
            std::cerr << "Metal encode benchmark 失败: "
                      << result.status().message << '\n';
            return 1;
        }
        last_native = std::move(result).value();
    }
    const auto encode_end = std::chrono::steady_clock::now();

    panostitchkit::Rgba16FloatImage last_rgba;
    const auto decode_begin = std::chrono::steady_clock::now();
    for (std::size_t index = 0U; index < options.iterations; ++index) {
        auto result =
            session.readP010Bt709LimitedToRgba16Float(last_native);
        if (!result) {
            std::cerr << "Metal decode benchmark 失败: "
                      << result.status().message << '\n';
            return 1;
        }
        last_rgba = std::move(result).value();
    }
    const auto decode_end = std::chrono::steady_clock::now();

    const double encode_ms = milliseconds(
        encode_end - encode_begin, options.iterations);
    const double decode_ms = milliseconds(
        decode_end - decode_begin, options.iterations);
    const double megapixels =
        static_cast<double>(options.width * options.height) / 1'000'000.0;
    std::cout << std::fixed << std::setprecision(3)
              << "device: " << session.deviceName() << '\n'
              << "size: " << options.width << 'x' << options.height
              << ", iterations: " << options.iterations << '\n'
              << "RGBA16Float CPU upload -> encoder-pool P010: "
              << encode_ms << " ms/frame, " << 1000.0 / encode_ms
              << " fps, " << megapixels * 1000.0 / encode_ms
              << " MPix/s\n"
              << "native P010 -> RGBA16Float CPU readback: "
              << decode_ms << " ms/frame, " << 1000.0 / decode_ms
              << " fps, " << megapixels * 1000.0 / decode_ms
              << " MPix/s\n"
              << "output: encoder-pool="
              << (last_native.nativeHandle() != nullptr ? "yes" : "no")
              << ", checksum=" << checksum(last_rgba) << '\n';
    return 0;
}
