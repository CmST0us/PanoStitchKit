// DJI Studio 1.1.45 traditional Host 的纯初始化合同探针。
// 不创建 Metal device；只验证 ratio 浮点边界在进入私有 runtime 前被正确处理。
//
// 编译：
//   clang++ -std=c++17 -Wall -Wextra -Wpedantic -Werror -Iinclude \
//     tools/research_traditional_geometry_contract.cpp \
//     src/traditional_compensation.cpp \
//     -o /private/tmp/research_traditional_geometry_contract

#include "panostitchkit/traditional_compensation.hpp"

#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using panostitchkit::DjiTraditionalCompensationBackend;
using panostitchkit::DjiTraditionalCompensationOptions;
using panostitchkit::ErrorCode;
using panostitchkit::PixelFormat;
using panostitchkit::Status;

constexpr const char* kFrameworks =
    "/Applications/DJI Studio.app/Contents/Frameworks";
constexpr const char* kDualRoot =
    "/Applications/DJI Studio.app/Contents/Frameworks/"
    "DualStitcher.framework/Versions/A";

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

void require(bool condition, const char* message) {
    if (!condition) fail(message);
}

DjiTraditionalCompensationOptions baseOptions() {
    DjiTraditionalCompensationOptions options;
    options.paths.dual_stitcher_library =
        std::string(kDualRoot) + "/DualStitcher";
    options.paths.openmcv_library =
        std::string(kFrameworks) + "/openmcv2.framework/openmcv2";
    options.paths.ml_fis_library =
        std::string(kFrameworks) + "/ml_fis.framework/ml_fis";
    options.paths.mnn_library =
        std::string(kFrameworks) + "/libMNN.3.1.2.dylib";
    options.paths.dinfer_library =
        std::string(kFrameworks) + "/libdInfer.dylib";
    options.paths.default_metallib =
        std::string(kDualRoot) + "/Resources/default.metallib";
    options.paths.model_root =
        std::string(kDualRoot) +
        "/Resources/Stitcher-Mac.bundle/case_00/ai_stitcher_model";
    options.backend = DjiTraditionalCompensationBackend::ai_flow;
    options.product_version = "10.1.0";
    options.seam_width = 960U;
    options.seam_height = 96U;
    options.pixel_format = PixelFormat::bgra8;
    return options;
}

}  // 匿名命名空间

int main() {
    try {
        DjiTraditionalCompensationOptions adjacent = baseOptions();
        adjacent.crop_ratio_top = 1.0F;
        adjacent.crop_ratio_bottom = std::nextafter(
            1.0F, std::numeric_limits<float>::infinity());
        const Status adjacent_status =
            panostitchkit::validateDjiTraditionalCompensation1145Resources(
                adjacent);
        require(adjacent_status.ok(),
                "1.0 与相邻 float 的差值应小于 need_crop 阈值，且 96 行 "
                "core 应保持 Hwide");

        DjiTraditionalCompensationOptions overflow = baseOptions();
        overflow.crop_ratio_top = FLT_MAX;
        overflow.crop_ratio_bottom = FLT_MAX;
        const Status overflow_status =
            panostitchkit::validateDjiTraditionalCompensation1145Resources(
                overflow);
        require(!overflow_status.ok() &&
                    overflow_status.code == ErrorCode::invalid_argument,
                "FLT_MAX/FLT_MAX 必须在 inf/inf core 计算后被拒绝");

        DjiTraditionalCompensationOptions contradictory = baseOptions();
        contradictory.crop_ratio_top = 1.0F;
        contradictory.crop_ratio_bottom = 1.0F;
        for (int step = 0; step < 8; ++step) {
            contradictory.crop_ratio_bottom = std::nextafter(
                contradictory.crop_ratio_bottom,
                std::numeric_limits<float>::infinity());
        }
        require(static_cast<double>(std::fabs(
                    contradictory.crop_ratio_top -
                    contradictory.crop_ratio_bottom)) <= 1.0e-6,
                "合同探针本身必须位于 need_crop 阈值内");
        contradictory.seam_height = static_cast<std::size_t>(
            std::numeric_limits<std::int32_t>::max());
        const Status contradictory_status =
            panostitchkit::validateDjiTraditionalCompensation1145Resources(
                contradictory);
        require(!contradictory_status.ok() &&
                    contradictory_status.code == ErrorCode::unsupported,
                "need_crop=false 但 float factor 令 core != Hwide 时必须拒绝");

        std::cout << "traditional geometry contracts: ok\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "research_traditional_geometry_contract: "
                  << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
