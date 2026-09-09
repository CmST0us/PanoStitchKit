// Portable, explicitly basic calibration-only OSV stitching. No AI or EIS.
#include "panostitchkit/panostitchkit.hpp"
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace panostitchkit;
static void check(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}
static std::size_t dimension(const char* text) {
    std::size_t consumed = 0;
    const auto value = std::stoul(text, &consumed);
    check(consumed == std::string(text).size() && value >= 2 && value <= 8192,
          "Dimension must be between 2 and 8192");
    return value;
}
int main(int argc, char** argv) try {
    check(argc == 5, "Usage: pano_stitch_basic_stream metadata.OSV eye-size output-width frames");
    const auto eye = dimension(argv[2]), width = dimension(argv[3]);
    check(width % 4 == 0, "Output width must be divisible by four");
    const auto frames = std::stoull(argv[4]);
    check(frames > 0, "Frame count must be positive");
    auto parsed = readDjiVideoMetadata(argv[1]);
    check(parsed.ok(), parsed.status().message);
    const auto& metadata = parsed.value();
    check((metadata.product_schema == "oq101" || metadata.product_schema == "oq102") &&
          metadata.calibration.has_value(), "Expected calibrated OQ101 or OQ102 input");
    check(metadata.sensor_width == 3840U && metadata.sensor_height == 3840U,
          "Basic profile currently requires 3840-square source eyes");
    check(frames <= metadata.imu_frames.size(), "Frame range exceeds metadata coverage");
    RemapOptions options;
    options.output_width = width; options.output_height = width / 2;
    auto remap = buildPanoramaRemap(*metadata.calibration, eye, eye, eye, eye, options);
    check(remap.ok(), remap.status().message);
    std::cerr << "mode=basic-calibration ai=off stabilization=off bit_depth=8\n";
    std::vector<std::uint8_t> input(eye * eye * 8);
    const auto stride = eye * 8;
    // hstack stream order is OSV video 0 then 1. OQ102 reverses OQ101's roles.
    const bool oq102 = metadata.product_schema == "oq102";
    for (std::size_t frame = 0; frame < frames; ++frame) {
        std::cin.read(reinterpret_cast<char*>(input.data()), input.size());
        check(std::size_t(std::cin.gcount()) == input.size(), "Truncated decoded frame");
        ConstImageView master{input.data() + (oq102 ? 0 : eye * 4), eye, eye, stride, PixelFormat::bgra8};
        ConstImageView slave{input.data() + (oq102 ? eye * 4 : 0), eye, eye, stride, PixelFormat::bgra8};
        auto output = applyPanoramaRemap(master, slave, remap.value());
        check(output.ok(), output.status().message);
        std::cout.write(reinterpret_cast<const char*>(output.value().pixels.data()), output.value().pixels.size());
        check(bool(std::cout), "Output pipe closed");
        std::cerr << "frame=" << frame + 1 << '/' << frames << '\n';
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
