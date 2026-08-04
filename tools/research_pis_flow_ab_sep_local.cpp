// PISFlowAB_Sep 正式 runtime Host 的本地契约与产品哈希复核工具。

#include "panostitchkit/pis_flow_ab_sep.hpp"

#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using panostitchkit::ConstImageView;
using panostitchkit::DjiPisFlowAbSepFrameOptions;
using panostitchkit::DjiPisFlowAbSepHost;
using panostitchkit::DjiPisFlowAbSepOptions;
using panostitchkit::ErrorCode;
using panostitchkit::PixelFormat;

std::uint64_t fnv1a64(const std::vector<std::uint8_t>& bytes) {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (std::uint8_t value : bytes) {
        hash ^= value;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

std::vector<std::uint8_t> makeFixture(std::size_t width,
                                      std::size_t height,
                                      bool upper,
                                      int frame,
                                      std::size_t stride) {
    std::vector<std::uint8_t> bytes(stride * height, 0x5aU);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t offset = y * stride + x * 4U;
            if (upper) {
                bytes[offset] = static_cast<std::uint8_t>(
                    17U + (x * 13U + y * 3U + frame * 7U) % 181U);
                bytes[offset + 1U] = static_cast<std::uint8_t>(
                    29U + (x * 5U + y * 11U + frame * 3U) % 173U);
                bytes[offset + 2U] = static_cast<std::uint8_t>(
                    41U + (x * 7U + y * 17U + frame * 5U) % 157U);
            } else {
                bytes[offset] = static_cast<std::uint8_t>(
                    231U - (x * 3U + y * 19U + frame * 5U) % 181U);
                bytes[offset + 1U] = static_cast<std::uint8_t>(
                    219U - (x * 17U + y * 5U + frame * 7U) % 173U);
                bytes[offset + 2U] = static_cast<std::uint8_t>(
                    207U - (x * 11U + y * 7U + frame * 3U) % 157U);
            }
            bytes[offset + 3U] = 255U;
        }
    }
    return bytes;
}

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

}  // 命名空间

int main(int argc, char** argv) {
    try {
        constexpr std::size_t width = 960U;
        constexpr std::size_t height = 96U;
        constexpr std::size_t stride = width * 4U + 32U;
        const std::string product = argc > 1 ? argv[1] : "00.1.0";
        const bool use_rgba = argc > 2 && std::string(argv[2]) == "rgba";
        const bool low_color_adjust =
            argc > 3 && std::string(argv[3]) == "color-adjust";
        const PixelFormat pixel_format =
            use_rgba ? PixelFormat::rgba8 : PixelFormat::bgra8;
        const std::string frameworks =
            "/Applications/DJI Studio.app/Contents/Frameworks/";

        DjiPisFlowAbSepOptions options;
        options.paths.dual_stitcher_library =
            frameworks +
            "DualStitcher.framework/Versions/A/DualStitcher";
        options.paths.openmcv_library =
            frameworks + "openmcv2.framework/openmcv2";
        options.paths.ml_fis_library = frameworks + "ml_fis.framework/ml_fis";
        options.paths.mnn_library = frameworks + "libMNN.3.1.2.dylib";
        options.paths.dinfer_library = frameworks + "libdInfer.dylib";
        options.paths.default_metallib =
            frameworks +
            "DualStitcher.framework/Versions/A/Resources/default.metallib";
        options.paths.model_root =
            frameworks +
            "DualStitcher.framework/Versions/A/Resources/"
            "Stitcher-Mac.bundle/case_00/ai_stitcher_model";
        options.product_version = product;
        options.seam_width = width;
        options.seam_height = height;
        options.pixel_format = pixel_format;
        options.low_level_color_adjust = low_color_adjust;

        DjiPisFlowAbSepOptions rejected = options;
        rejected.product_version = "53.0.0";
        const auto rejected_status =
            panostitchkit::validateDjiPisFlowAbSep1145Resources(rejected);
        require(!rejected_status.ok() &&
                    rejected_status.code == ErrorCode::unsupported,
                "Host 未拒绝不在并行白名单中的 product");
        rejected.product_version = "unknown.product";
        const auto unknown_status =
            panostitchkit::validateDjiPisFlowAbSep1145Resources(rejected);
        require(!unknown_status.ok() &&
                    unknown_status.code == ErrorCode::unsupported,
                "Host 未拒绝未知 product");

        DjiPisFlowAbSepHost host;
        const auto initialized = host.initialize(options);
        require(initialized.ok(), initialized.message.c_str());
        require(host.productVersion() == product, "Host product getter 不一致");
        require(host.seamWidth() == width && host.seamHeight() == height,
                "Host seam getter 不一致");

        const auto run_frame = [&](int frame,
                                   DjiPisFlowAbSepFrameOptions frame_options) {
            const auto upper = makeFixture(width, height, true, frame, stride);
            const auto lower = makeFixture(width, height, false, frame, stride);
            const ConstImageView upper_view{
                upper.data(), width, height, stride, pixel_format};
            const ConstImageView lower_view{
                lower.data(), width, height, stride, pixel_format};
            auto result = host.stitch(upper_view, lower_view, frame_options);
            require(result.ok(), result.status().message.c_str());
            require(result.value().flow_width == 300U &&
                        result.value().flow_height == 30U,
                    "Host flow 几何不符合产品公式");
            return fnv1a64(result.value().blended.pixels);
        };

        const std::uint64_t first = run_frame(0, {});
        const std::uint64_t second = run_frame(1, {});
        require(host.frameCount() == 2U, "Host frameCount 未更新");
        const auto reset = host.resetTemporalState();
        require(reset.ok(), reset.message.c_str());
        require(host.frameCount() == 0U, "resetTemporalState 未清空帧计数");
        const std::uint64_t first_after_reset = run_frame(0, {});
        require(first == first_after_reset,
                "resetTemporalState 后首帧哈希未恢复");

        auto invalid_upper = makeFixture(
            width, height, true, 0, width * 4U);
        auto invalid_lower = makeFixture(
            width, height, false, 0, width * 4U);
        const PixelFormat wrong_format = use_rgba ? PixelFormat::bgra8
                                                  : PixelFormat::rgba8;
        const ConstImageView wrong_upper{
            invalid_upper.data(), width, height, width * 4U, wrong_format};
        const ConstImageView valid_lower{
            invalid_lower.data(), width, height, width * 4U, pixel_format};
        const auto invalid = host.stitch(wrong_upper, valid_lower);
        require(!invalid.ok() &&
                    invalid.status().code == ErrorCode::invalid_format,
                "Host 未拒绝 RGBA/BGRA 物理格式错配");

        const auto nil_reset = host.resetTemporalState();
        require(nil_reset.ok(), nil_reset.message.c_str());
        DjiPisFlowAbSepFrameOptions nil_sg_options;
        nil_sg_options.enable_sun_glare = true;
        const std::uint64_t nil_sg_output = run_frame(0, nil_sg_options);
        require(nil_sg_output == first,
                "enable=true、gamma=nil 不应执行 SunGlare render");

        const auto sg_reset = host.resetTemporalState();
        require(sg_reset.ok(), sg_reset.message.c_str());
        constexpr std::size_t gamma_width = 128U;
        constexpr std::size_t gamma_height = 64U;
        constexpr std::size_t gamma_stride = gamma_width * 4U + 16U;
        const auto gamma_bytes = makeFixture(
            gamma_width, gamma_height, true, 9, gamma_stride);
        const ConstImageView gamma{
            gamma_bytes.data(),
            gamma_width,
            gamma_height,
            gamma_stride,
            pixel_format};
        DjiPisFlowAbSepFrameOptions sg_options;
        sg_options.enable_sun_glare = true;
        sg_options.sun_glare_gamma = &gamma;
        const std::uint64_t sg_output = run_frame(0, sg_options);

        std::cout << "product=" << product
                  << " format=" << (use_rgba ? "RGBA8" : "BGRA8")
                  << " first=0x" << std::hex
                  << std::setw(16) << std::setfill('0') << first
                  << " second=0x" << std::setw(16) << second
                  << " reset_first=0x" << std::setw(16) << first_after_reset
                  << " sg_output=0x" << std::setw(16) << sg_output
                  << " nil_sg_output=0x" << std::setw(16) << nil_sg_output
                  << std::dec << std::setfill(' ') << '\n'
                  << "PISFlowAB_Sep Host 契约与时序 reset 验证通过\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "research_pis_flow_ab_sep_local: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
