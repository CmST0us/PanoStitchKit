// PanoStitchKit 的 DJI Studio 1.1.45 PISFlowAiAB runtime Host 对照工具。
// fixture 必须与 research_pis_flow_ai_ab_oracle.mm 完全相同；两者的输出哈希
// 一致，才说明纯 C++ 动态 Objective-C/Metal ABI 封装没有改变产品行为。

#include "panostitchkit/pis_flow_ai_ab.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

int parseDimension(const char* text, const char* name) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value <= 0 ||
        value > std::numeric_limits<std::int32_t>::max()) {
        fail(std::string("无效的 ") + name + ": " + text);
    }
    return static_cast<int>(value);
}

std::vector<std::uint8_t> makeFixture(int width, int height, bool upper) {
    std::vector<std::uint8_t> bytes(
        static_cast<std::size_t>(width) * height * 4U);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t offset =
                (static_cast<std::size_t>(y) * width + x) * 4U;
            if (upper) {
                bytes[offset + 0] =
                    static_cast<std::uint8_t>(17 + (x * 13 + y * 3) % 181);
                bytes[offset + 1] =
                    static_cast<std::uint8_t>(29 + (x * 5 + y * 11) % 173);
                bytes[offset + 2] =
                    static_cast<std::uint8_t>(41 + (x * 7 + y * 17) % 157);
            } else {
                bytes[offset + 0] =
                    static_cast<std::uint8_t>(231 - (x * 3 + y * 19) % 181);
                bytes[offset + 1] =
                    static_cast<std::uint8_t>(219 - (x * 17 + y * 5) % 173);
                bytes[offset + 2] =
                    static_cast<std::uint8_t>(207 - (x * 11 + y * 7) % 157);
            }
            bytes[offset + 3] = 255;
        }
    }
    return bytes;
}

std::uint64_t fnv1a64(const std::vector<std::uint8_t>& bytes) {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (const std::uint8_t value : bytes) {
        hash ^= value;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

std::uint64_t fnv1a64Words(const std::vector<std::uint16_t>& words) {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (const std::uint16_t word : words) {
        hash ^= static_cast<std::uint8_t>(word & 0xffU);
        hash *= UINT64_C(1099511628211);
        hash ^= static_cast<std::uint8_t>(word >> 8U);
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

void printHash(const char* name, const std::vector<std::uint8_t>& bytes) {
    std::cout << name << "=0x" << std::hex << std::setw(16)
              << std::setfill('0') << fnv1a64(bytes) << std::dec
              << std::setfill(' ') << '\n';
}

void requireOracleHash(int width,
                       int height,
                       const std::vector<std::uint8_t>& upper,
                       const std::vector<std::uint8_t>& lower,
                       const std::vector<std::uint8_t>& output) {
    std::uint64_t expected_upper = 0;
    std::uint64_t expected_lower = 0;
    std::uint64_t expected_output = 0;
    std::uint64_t alternate_output = 0;
    if (width == 960 && height == 96) {
        expected_upper = UINT64_C(0x23dcd924c18638ad);
        expected_lower = UINT64_C(0x4d32073ce4536452);
        expected_output = UINT64_C(0x8216304a224858f5);
    } else if (width == 3840 && height == 384) {
        expected_upper = UINT64_C(0x0bda81ddba7cabf5);
        expected_lower = UINT64_C(0x337faec2306cab6e);
        expected_output = UINT64_C(0x9473b8648ab1f1bf);
        // DJI 原始 Objective-C++ oracle 本身会跨进程出现这一第二结果；
        // Host 只接受产品实测集合，不把其中任一个误报为 ABI 偏差。
        alternate_output = UINT64_C(0x7c9781f30249ee07);
    } else {
        return;
    }
    const std::uint64_t output_hash = fnv1a64(output);
    if (fnv1a64(upper) != expected_upper ||
        fnv1a64(lower) != expected_lower ||
        (output_hash != expected_output &&
         output_hash != alternate_output)) {
        fail("Host 输出与 DJI Studio 1.1.45 直接 oracle 哈希不一致");
    }
    std::cout << "oracle_hash=PASS variant=0x" << std::hex
              << std::setw(16) << std::setfill('0') << output_hash
              << std::dec << std::setfill(' ') << '\n';
}

struct PaddedFixture {
    std::vector<std::uint8_t> bytes;
    std::size_t row_stride = 0;
};

PaddedFixture padFixture(const std::vector<std::uint8_t>& tight,
                         int width,
                         int height) {
    PaddedFixture padded;
    const std::size_t tight_row = static_cast<std::size_t>(width) * 4U;
    padded.row_stride = tight_row + 32U;
    padded.bytes.assign(padded.row_stride * static_cast<std::size_t>(height),
                        0xa5U);
    for (int y = 0; y < height; ++y) {
        std::memcpy(padded.bytes.data() + static_cast<std::size_t>(y) *
                                              padded.row_stride,
                    tight.data() + static_cast<std::size_t>(y) * tight_row,
                    tight_row);
    }
    return padded;
}

void requireStatus(const panostitchkit::Status& status, const char* operation) {
    if (!status) {
        fail(std::string(operation) + " 失败: " + status.message);
    }
}

void requireError(bool condition, const char* operation) {
    if (!condition) {
        fail(std::string(operation) + " 未按契约返回错误");
    }
}

panostitchkit::DjiPisFlowAiAbOptions makeOptions(int width, int height) {
    constexpr const char* kFrameworks =
        "/Applications/DJI Studio.app/Contents/Frameworks";
    constexpr const char* kDual =
        "/Applications/DJI Studio.app/Contents/Frameworks/"
        "DualStitcher.framework";
    panostitchkit::DjiPisFlowAiAbOptions options;
    options.seam_width = static_cast<std::size_t>(width);
    options.seam_height = static_cast<std::size_t>(height);
    options.paths.dual_stitcher_library =
        std::string(kDual) + "/Versions/A/DualStitcher";
    options.paths.openmcv_library =
        std::string(kFrameworks) + "/openmcv2.framework/openmcv2";
    options.paths.ml_fis_library =
        std::string(kFrameworks) + "/ml_fis.framework/ml_fis";
    options.paths.mnn_library =
        std::string(kFrameworks) + "/libMNN.3.1.2.dylib";
    options.paths.dinfer_library =
        std::string(kFrameworks) + "/libdInfer.dylib";
    options.paths.default_metallib =
        std::string(kDual) + "/Resources/default.metallib";
    options.paths.model_root =
        std::string(kDual) +
        "/Resources/Stitcher-Mac.bundle/case_00/ai_stitcher_model";
    return options;
}

}  // 命名空间

int main(int argc, char** argv) {
    try {
        const int width = argc > 1 ? parseDimension(argv[1], "width") : 960;
        const int height = argc > 2 ? parseDimension(argv[2], "height") : 96;
        const std::string mode = argc > 3 ? argv[3] : "";
        const bool run_contracts = mode == "contracts";
        const bool run_sun_glare = mode == "sg";
        const auto options = makeOptions(width, height);
        panostitchkit::DjiPisFlowAiAbHost host;
        const panostitchkit::Status initialized = host.initialize(options);
        if (!initialized) {
            fail(initialized.message);
        }
        std::vector<std::uint8_t> upper = makeFixture(width, height, true);
        std::vector<std::uint8_t> lower = makeFixture(width, height, false);
        const panostitchkit::ConstImageView upper_view{
            upper.data(),
            static_cast<std::size_t>(width),
            static_cast<std::size_t>(height),
            static_cast<std::size_t>(width) * 4U,
            panostitchkit::PixelFormat::bgra8,
        };
        const panostitchkit::ConstImageView lower_view{
            lower.data(),
            static_cast<std::size_t>(width),
            static_cast<std::size_t>(height),
            static_cast<std::size_t>(width) * 4U,
            panostitchkit::PixelFormat::bgra8,
        };
        if (run_contracts) {
            panostitchkit::ConstImageView wrong_format = upper_view;
            wrong_format.format = panostitchkit::PixelFormat::rgba8;
            requireError(!host.stitch(wrong_format, lower_view),
                         "RGBA8 物理格式拒绝");
        }

        std::vector<std::uint16_t> gamma_bits;
        panostitchkit::DjiPisFlowAiAbGammaView gamma_view;
        if (run_sun_glare) {
            if (height < 292) {
                fail("正向 SunGlare oracle 要求 seam 高度至少为 292");
            }
            gamma_bits.resize(789U * 394U * 4U);
            gamma_view = {gamma_bits.data(), 789U, 394U, 789U * 8U};
        }
        auto stitched = host.stitch(
            upper_view,
            lower_view,
            run_sun_glare,
            run_sun_glare ? &gamma_view : nullptr);
        if (!stitched) {
            fail(stitched.status().message);
        }
        const auto& result = stitched.value();
        printHash("upper", upper);
        printHash("lower", lower);
        printHash("output", result.blended.pixels);
        std::cout << "output_size=" << result.blended.width << 'x'
                  << result.blended.height << " status=" << result.stitch_status
                  << " frame_count=" << host.frameCount() << '\n';
        if (!run_sun_glare) {
            requireOracleHash(width, height, upper, lower,
                              result.blended.pixels);
        }
        if (run_sun_glare) {
            if (!result.has_gamma || result.gamma.width != 789U ||
                result.gamma.height != 394U) {
                fail("SunGlare 没有返回预期的 RGBA16Float gamma");
            }
            std::cout << "gamma=0x" << std::hex << std::setw(16)
                      << std::setfill('0')
                      << fnv1a64Words(result.gamma.pixels) << std::dec
                      << std::setfill(' ') << '\n';
        }

        if (run_contracts) {
            const std::vector<std::uint8_t> first_output = result.blended.pixels;

            // 产品先调用 enableSG:，随后只有 enable=true 且 gamma 非空时才进入
            // SunGlare render。四种组合都必须是合法调用，且每组之间重置 EMA。
            requireStatus(host.resetTemporalState(), "gamma 组合前 resetTemporalState");
            auto enabled_without_gamma =
                host.stitch(upper_view, lower_view, true, nullptr);
            if (!enabled_without_gamma) {
                fail("enableSG=true/gamma=nil 失败: " +
                     enabled_without_gamma.status().message);
            }
            if (enabled_without_gamma.value().has_gamma ||
                enabled_without_gamma.value().blended.pixels != first_output) {
                fail("enableSG=true/gamma=nil 没有保持产品的无 SG 首帧行为");
            }

            constexpr std::size_t kInactiveGammaWidth = 128U;
            constexpr std::size_t kInactiveGammaHeight = 4U;
            constexpr std::size_t kInactiveGammaRowWords =
                kInactiveGammaWidth * 4U + 11U;
            std::vector<std::uint16_t> inactive_gamma_padded(
                kInactiveGammaRowWords * kInactiveGammaHeight, 0x3555U);
            std::vector<std::uint16_t> inactive_gamma_expected(
                kInactiveGammaWidth * kInactiveGammaHeight * 4U);
            for (std::size_t y = 0; y < kInactiveGammaHeight; ++y) {
                for (std::size_t x = 0; x < kInactiveGammaWidth; ++x) {
                    for (std::size_t channel = 0; channel < 4U; ++channel) {
                        const std::uint16_t value = static_cast<std::uint16_t>(
                            0x2000U + ((y * 521U + x * 7U + channel) & 0x0fffU));
                        inactive_gamma_padded[
                            y * kInactiveGammaRowWords + x * 4U + channel] = value;
                        inactive_gamma_expected[
                            (y * kInactiveGammaWidth + x) * 4U + channel] = value;
                    }
                }
            }
            const panostitchkit::DjiPisFlowAiAbGammaView inactive_gamma_view{
                inactive_gamma_padded.data(),
                kInactiveGammaWidth,
                kInactiveGammaHeight,
                kInactiveGammaRowWords * sizeof(std::uint16_t),
            };
            requireStatus(host.resetTemporalState(),
                          "关闭 SG 且带 gamma 前 resetTemporalState");
            auto disabled_with_gamma =
                host.stitch(upper_view, lower_view, false, &inactive_gamma_view);
            if (!disabled_with_gamma) {
                fail("enableSG=false/gamma!=nil 失败: " +
                     disabled_with_gamma.status().message);
            }
            if (!disabled_with_gamma.value().has_gamma ||
                disabled_with_gamma.value().gamma.width !=
                    kInactiveGammaWidth ||
                disabled_with_gamma.value().gamma.height !=
                    kInactiveGammaHeight ||
                disabled_with_gamma.value().gamma.row_stride !=
                    kInactiveGammaWidth * 8U ||
                disabled_with_gamma.value().gamma.pixels !=
                    inactive_gamma_expected ||
                disabled_with_gamma.value().blended.pixels != first_output) {
                fail("关闭 SG 时 gamma 未按产品语义原样返回");
            }

            bool active_gamma_checked = false;
            if (height >= 292) {
                std::vector<std::uint16_t> active_gamma_bits(
                    789U * 394U * 4U);
                const panostitchkit::DjiPisFlowAiAbGammaView active_gamma_view{
                    active_gamma_bits.data(), 789U, 394U, 789U * 8U};
                requireStatus(host.resetTemporalState(),
                              "启用 SG 且带 gamma 前 resetTemporalState");
                auto enabled_with_gamma =
                    host.stitch(upper_view, lower_view, true, &active_gamma_view);
                if (!enabled_with_gamma) {
                    fail("enableSG=true/gamma!=nil 失败: " +
                         enabled_with_gamma.status().message);
                }
                if (!enabled_with_gamma.value().has_gamma ||
                    enabled_with_gamma.value().gamma.width != 789U ||
                    enabled_with_gamma.value().gamma.height != 394U ||
                    enabled_with_gamma.value().gamma.pixels ==
                        active_gamma_bits) {
                    fail("启用 SG 后没有返回 789×394 RGBA16Float gamma");
                }
                active_gamma_checked = true;
            }

            PaddedFixture padded_upper =
                padFixture(upper, width, height);
            PaddedFixture padded_lower =
                padFixture(lower, width, height);
            const panostitchkit::ConstImageView padded_upper_view{
                padded_upper.bytes.data(),
                static_cast<std::size_t>(width),
                static_cast<std::size_t>(height),
                padded_upper.row_stride,
                panostitchkit::PixelFormat::bgra8,
            };
            const panostitchkit::ConstImageView padded_lower_view{
                padded_lower.bytes.data(),
                static_cast<std::size_t>(width),
                static_cast<std::size_t>(height),
                padded_lower.row_stride,
                panostitchkit::PixelFormat::bgra8,
            };
            requireStatus(host.resetTemporalState(), "首次 resetTemporalState");
            auto padded_first = host.stitch(padded_upper_view, padded_lower_view);
            if (!padded_first) {
                fail("padded stride 首帧失败: " +
                     padded_first.status().message);
            }
            if (padded_first.value().blended.pixels != first_output) {
                fail("padded stride 首帧与 tight stride 首帧不一致");
            }
            auto padded_second = host.stitch(padded_upper_view, padded_lower_view);
            if (!padded_second) {
                fail("padded stride 次帧失败: " +
                     padded_second.status().message);
            }
            if (host.frameCount() != 2U) {
                fail("连续两帧后 frameCount 不等于 2");
            }
            printHash("second_output",
                      padded_second.value().blended.pixels);
            requireStatus(host.resetTemporalState(), "第二次 resetTemporalState");
            auto after_reset = host.stitch(padded_upper_view, padded_lower_view);
            if (!after_reset) {
                fail("reset 后首帧失败: " + after_reset.status().message);
            }
            if (after_reset.value().blended.pixels != first_output ||
                host.frameCount() != 1U) {
                fail("reset 后没有恢复首帧输出/计数");
            }
            std::cout << "contracts=PASS padded_stride=PASS reset=PASS "
                         "gamma_combinations="
                      << (active_gamma_checked ? "PASS" : "PARTIAL")
                      << " format=PASS\n";
        }
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "错误: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
