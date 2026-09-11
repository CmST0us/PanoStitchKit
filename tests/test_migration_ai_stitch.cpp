// 迁移等价性对照：AI 光流拼接的编排。
//
// 与 flow 那条链的差别不止"换了个估流器"：它先往里裁一层 core，推理与融合都只在
// core 上做，上下两块 cap 最后原样回填；接缝也不是调用方给的，而是在光流网格上
// 用动态规划求出再精确放大回来。
//
// 对照因此要同时钉住三件事：core/cap 的高度（两级不同精度的舍入）、cap 回填的
// **方向**、以及接缝坐标从 core 域平移回 seam 域再平移回全景域的两次搬运。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "panostitchkit/dng_metadata.hpp"
#include "panostitchkit/stitcher.hpp"

#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/studio1211/ai_stitch.hpp"

namespace {

namespace recipe = pano::recipes::studio1211;
namespace host = pano::platforms::host;

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

bool sameBytes(const panostitchkit::Image& want, const host::ImageBuffer& got) {
    if (got.descriptor.width != want.width ||
        got.descriptor.height != want.height) {
        return false;
    }
    for (std::size_t y = 0; y < want.height; ++y) {
        if (std::memcmp(want.pixels.data() + y * want.row_stride,
                        got.pixels.data() + y * got.rowStride,
                        want.width * 4U) != 0) {
            return false;
        }
    }
    return true;
}

// 一对已提取的 Hwide seam。两路内容相同但纵向错开，且 alpha 羽化——没有位移
// 时 AI 光流解出来全是零，对齐 warp 退化成恒等，整条链无从区分。
struct SeamPair {
    panostitchkit::Image legacyUpper;
    panostitchkit::Image legacyLower;
    host::ImageBuffer upper;
    host::ImageBuffer lower;
};

bool makeSeamPair(std::size_t width, std::size_t height, SeamPair& out) {
    pano::ImageDescriptor descriptor;
    descriptor.width = static_cast<std::uint32_t>(width);
    descriptor.height = static_cast<std::uint32_t>(height);
    descriptor.sample = pano::SampleType::unorm8;
    descriptor.channels = pano::ChannelOrder::rgba;
    auto upperAllocated = host::ImageBuffer::allocate(descriptor);
    auto lowerAllocated = host::ImageBuffer::allocate(descriptor);
    auto legacyUpperAllocated = panostitchkit::Image::allocate(
        width, height, panostitchkit::PixelFormat::rgba8);
    auto legacyLowerAllocated = panostitchkit::Image::allocate(
        width, height, panostitchkit::PixelFormat::rgba8);
    if (!upperAllocated || !lowerAllocated || !legacyUpperAllocated.ok() ||
        !legacyLowerAllocated.ok()) {
        return false;
    }
    out.upper = std::move(upperAllocated).value();
    out.lower = std::move(lowerAllocated).value();
    out.legacyUpper = std::move(legacyUpperAllocated).value();
    out.legacyLower = std::move(legacyLowerAllocated).value();

    for (std::size_t y = 0; y < height; ++y) {
        std::uint8_t* upperRow = out.upper.row(y);
        std::uint8_t* lowerRow = out.lower.row(y);
        std::uint8_t* legacyUpperRow =
            out.legacyUpper.pixels.data() + y * out.legacyUpper.row_stride;
        std::uint8_t* legacyLowerRow =
            out.legacyLower.pixels.data() + y * out.legacyLower.row_stride;
        const double row = static_cast<double>(y);
        const double upperCoverage = std::clamp(
            (static_cast<double>(height) * 0.72 - row) / 3.0, 0.0, 1.0);
        const double lowerCoverage = std::clamp(
            (row - static_cast<double>(height) * 0.28) / 3.0, 0.0, 1.0);
        for (std::size_t x = 0; x < width; ++x) {
            const double longitude = 2.0 * 3.14159265358979 *
                                     static_cast<double>(x) /
                                     static_cast<double>(width);
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const double base =
                    122.0 + 62.0 * std::sin(4.0 * longitude + 0.3 * row) +
                    11.0 * static_cast<double>(channel);
                const double shifted =
                    122.0 + 62.0 * std::sin(4.0 * longitude + 0.3 * (row + 2.0)) +
                    11.0 * static_cast<double>(channel);
                const auto upperValue = static_cast<std::uint8_t>(
                    std::lround(std::clamp(base, 0.0, 255.0)));
                const auto lowerValue = static_cast<std::uint8_t>(
                    std::lround(std::clamp(shifted, 0.0, 255.0)));
                upperRow[x * 4U + channel] = upperValue;
                lowerRow[x * 4U + channel] = lowerValue;
                legacyUpperRow[x * 4U + channel] = upperValue;
                legacyLowerRow[x * 4U + channel] = lowerValue;
            }
            const auto upperAlpha =
                static_cast<std::uint8_t>(std::lround(upperCoverage * 255.0));
            const auto lowerAlpha =
                static_cast<std::uint8_t>(std::lround(lowerCoverage * 255.0));
            upperRow[x * 4U + 3U] = upperAlpha;
            lowerRow[x * 4U + 3U] = lowerAlpha;
            legacyUpperRow[x * 4U + 3U] = upperAlpha;
            legacyLowerRow[x * 4U + 3U] = lowerAlpha;
        }
    }
    return true;
}

}  // namespace

int main() {
    std::printf("AI 光流拼接编排的迁移对照\n");

    // ---- core/cap 高度 ----
    //
    // 旧的 `calculateDjiAiRuntimeSeamGeometry` 在 stitcher.cpp 的匿名命名空间里，
    // 测试够不到，所以这里**没有**直接的穷举对照。它经由 seam 入口的输出高度间接
    // 钉住：不对称时输出是 2*Hwide-core，对称时等于 Hwide，逐字节对照本身就覆盖了
    // core/cap 的每一个取值。下面的比例组合因此要同时含对称与不对称。
    //
    // 拒绝路径可以直接测。
    {
        check(!recipe::calculateAiRuntimeSeamGeometry(0, 1.0F, 1.0F),
              "Hwide 为零被拒绝");
        check(!recipe::calculateAiRuntimeSeamGeometry(64, 0.5F, 1.0F),
              "小于 1 的裁切比例被拒绝");
        check(!recipe::calculateAiRuntimeSeamGeometry(
                  64, std::numeric_limits<float>::infinity(), 1.0F),
              "无穷的裁切比例被拒绝");
        // 对称时没有 cap，输出等于输入。
        auto symmetric = recipe::calculateAiRuntimeSeamGeometry(64, 2.0F, 2.0F);
        check(symmetric && symmetric.value().capHeight == 0U &&
                  symmetric.value().outputHeight == 64U,
              "对称比例不产生 cap");
        // 不对称时 core 被取偶，输出高于输入。
        auto asymmetric = recipe::calculateAiRuntimeSeamGeometry(64, 1.0F, 3.0F);
        check(asymmetric && asymmetric.value().coreHeight % 2U == 0U &&
                  asymmetric.value().outputHeight > 64U,
              "不对称比例产生偶数 core 与更高的输出");
    }

    // ---- seam 入口：对称与不对称两条路 ----
    constexpr std::size_t kWidth = 320;
    constexpr std::size_t kHeight = 48;
    // 不对称裁切要另一张更高的 seam：AI 模型对输入的宽高比有范围限制，320×48 裁掉
    // 一半只剩 24 行，320:24 已经超出 480×48 网格能接受的范围而被拒绝。用 320×64 时
    // core 正好是 32，宽高比落在 10:1。
    constexpr std::size_t kAsymmetricHeight = 64;
    // 第三张是为了让 core 的**取偶**那一步承重：1:2 的比例给出 factor = 2/3，
    // 50 * 2/3 = 33.33 舍入成 33（奇数），取偶后变 32。只有 1:3 那组的话
    // round(64*0.5) = 32 本来就是偶数，把取偶去掉跑对照是 0 处失败。
    constexpr std::size_t kOddCoreHeight = 50;
    SeamPair pair;
    SeamPair tallPair;
    SeamPair oddPair;
    check(makeSeamPair(kWidth, kHeight, pair), "夹具：seam 对建起来了");
    check(makeSeamPair(kWidth, kAsymmetricHeight, tallPair),
          "夹具：更高的 seam 对建起来了");
    check(makeSeamPair(kWidth, kOddCoreHeight, oddPair),
          "夹具：core 舍入为奇数的 seam 对建起来了");
    if (failures != 0) {
        std::printf("\n%d 处不一致\n", failures);
        return 1;
    }

    struct Case {
        const char* name;
        float top;
        float bottom;
        bool compensate;
        panostitchkit::BlendMode legacyMode;
        recipe::BlendMode mode;
        // 0 = 默认, 1 = 更高, 2 = core 舍入为奇数
        int fixture;
    };
    const Case cases[] = {
        {"对称 / seamLinear", 1.0F, 1.0F, false,
         panostitchkit::BlendMode::seam_linear, recipe::BlendMode::seamLinear,
         0},
        {"不对称 / seamLinear", 1.0F, 3.0F, false,
         panostitchkit::BlendMode::seam_linear, recipe::BlendMode::seamLinear,
         1},
        {"不对称 1:2 / core 舍入为奇数", 1.0F, 2.0F, false,
         panostitchkit::BlendMode::seam_linear, recipe::BlendMode::seamLinear,
         2},
        {"对称 / 补偿", 1.0F, 1.0F, true,
         panostitchkit::BlendMode::seam_linear, recipe::BlendMode::seamLinear,
         0},
        {"对称 / multibandSeam", 1.0F, 1.0F, false,
         panostitchkit::BlendMode::multiband_seam_low_high,
         recipe::BlendMode::multibandSeamLowHigh, 0},
        {"对称 / novelLinear（不读接缝）", 1.0F, 1.0F, false,
         panostitchkit::BlendMode::novel_linear, recipe::BlendMode::novelLinear,
         0},
    };

    std::vector<std::vector<std::uint8_t>> outputs;
    bool sawNonZeroSeamSpread = false;
    for (const Case& item : cases) {
        panostitchkit::DjiAiFlowStitchOptions legacyOptions;
        recipe::AiFlowStitchOptions options;
        legacyOptions.seam_crop_ratio_top = item.top;
        legacyOptions.seam_crop_ratio_bottom = item.bottom;
        legacyOptions.compensate = item.compensate;
        legacyOptions.blend.mode = item.legacyMode;
        options.seamCropRatioTop = item.top;
        options.seamCropRatioBottom = item.bottom;
        options.compensate = item.compensate;
        options.blend.mode = item.mode;

        const SeamPair& source = item.fixture == 2   ? oddPair
                                 : item.fixture == 1 ? tallPair
                                                     : pair;
        auto want = panostitchkit::stitchDjiSeamsWithDjiPisFlowAi(
            source.legacyUpper.view(), source.legacyLower.view(), legacyOptions);
        auto got = recipe::stitchAiFlowSeams(source.upper.span(),
                                             source.lower.span(), options);
        check(want.ok() == got.operator bool(),
              std::string(item.name) + "：成败判断一致");
        if (!want.ok() || !got) continue;
        check(sameBytes(want.value().seam, got.value().seam),
              std::string(item.name) + "：seam 逐字节相同");
        check(want.value().seam_y == got.value().seamRow,
              std::string(item.name) + "：逐列接缝一致");
        check(want.value().boundaries.imageL_last_valid_row ==
                      got.value().boundaries.firstImageLastValidRow &&
                  want.value().boundaries.imageR_first_valid_row ==
                      got.value().boundaries.secondImageFirstValidRow,
              std::string(item.name) + "：两条逐列边界一致");
        outputs.push_back(got.value().seam.pixels);
        // 非空性：接缝必须真的起伏，全是同一行的话动态规划等于没跑。
        if (!got.value().seamRow.empty()) {
            const auto [low, high] = std::minmax_element(
                got.value().seamRow.begin(), got.value().seamRow.end());
            if (*high > *low) sawNonZeroSeamSpread = true;
        }
    }
    check(outputs.size() == 6U, "六种组合都跑到了");
    check(sawNonZeroSeamSpread, "动态接缝逐列确实起伏（不是一条直线）");
    if (outputs.size() == 6U) {
        check(outputs[0] != outputs[1],
              "对称与不对称裁切给出不同的 seam（后者还更高）");
        check(outputs[1] != outputs[2], "1:3 与 1:2 的裁切给出不同的 seam");
        check(outputs[0] != outputs[3], "补偿确实改变了输出");
        check(outputs[0] != outputs[4], "seamLinear 与 multibandSeam 给出不同的图");
        check(outputs[0] != outputs[5], "读接缝与不读接缝给出不同的图");
    }

    // 不对称时输出必须**比输入更高**——那正是 cap 回填的证据。
    {
        panostitchkit::DjiAiFlowStitchOptions legacyOptions;
        recipe::AiFlowStitchOptions options;
        legacyOptions.seam_crop_ratio_bottom = 3.0F;
        options.seamCropRatioBottom = 3.0F;
        auto got = recipe::stitchAiFlowSeams(tallPair.upper.span(),
                                             tallPair.lower.span(), options);
        check(got.operator bool(), "不对称裁切跑通");
        if (got) {
            check(got.value().seam.descriptor.height > kAsymmetricHeight,
                  "不对称裁切的输出高于输入（cap 被回填了）");
        }
    }

    // ---- 便捷入口：对称可用，不对称明确拒绝 ----
    {
        constexpr std::size_t kSource = 128;
        panostitchkit::PanoramaCalibration legacyCalibration;
        recipe::DualLensCalibration calibration;
        const auto fill = [](double pitch, double yaw, double roll,
                             panostitchkit::FactoryLensCalibration& legacy,
                             recipe::LensCalibration& migrated) {
            const double scale = static_cast<double>(kSource) / 1920.0;
            legacy.fx = 548.0 * scale;
            legacy.fy = 548.5 * scale;
            legacy.cx = 959.5 * scale;
            legacy.cy = 959.5 * scale;
            legacy.radial_count = 5;
            legacy.tangential_count = 2;
            legacy.image_width = static_cast<std::uint32_t>(kSource);
            legacy.image_height = static_cast<std::uint32_t>(kSource);
            legacy.pitch = pitch;
            legacy.yaw = yaw;
            legacy.roll = roll;
            const double radial[5] = {-0.021, 0.0037, -0.00042, 5.5e-5, -3.1e-6};
            for (int index = 0; index < 5; ++index) legacy.radial[index] = radial[index];
            legacy.tangential[0] = 1.2e-4;
            legacy.tangential[1] = -8.0e-5;
            migrated.fx = legacy.fx;
            migrated.fy = legacy.fy;
            migrated.cx = legacy.cx;
            migrated.cy = legacy.cy;
            migrated.radialCount = 5;
            migrated.tangentialCount = 2;
            migrated.imageWidth = static_cast<std::uint16_t>(kSource);
            migrated.imageHeight = static_cast<std::uint16_t>(kSource);
            migrated.pitch = pitch;
            migrated.yaw = yaw;
            migrated.roll = roll;
            for (int index = 0; index < 5; ++index) migrated.radial[index] = radial[index];
            migrated.tangential[0] = 1.2e-4;
            migrated.tangential[1] = -8.0e-5;
        };
        fill(0.0, 1.25, -0.75, legacyCalibration.master, calibration.master);
        fill(180.0, -2.10, 1.60, legacyCalibration.slave, calibration.slave);

        pano::ImageDescriptor sourceDescriptor;
        sourceDescriptor.width = kSource;
        sourceDescriptor.height = kSource;
        sourceDescriptor.sample = pano::SampleType::unorm8;
        sourceDescriptor.channels = pano::ChannelOrder::rgba;
        auto newMasterAllocated = host::ImageBuffer::allocate(sourceDescriptor);
        auto newSlaveAllocated = host::ImageBuffer::allocate(sourceDescriptor);
        auto legacyMasterAllocated = panostitchkit::Image::allocate(
            kSource, kSource, panostitchkit::PixelFormat::rgba8);
        auto legacySlaveAllocated = panostitchkit::Image::allocate(
            kSource, kSource, panostitchkit::PixelFormat::rgba8);
        check(newMasterAllocated && newSlaveAllocated &&
                  legacyMasterAllocated.ok() && legacySlaveAllocated.ok(),
              "全程夹具：四块源图分配成功");
        if (newMasterAllocated && newSlaveAllocated && legacyMasterAllocated.ok() &&
            legacySlaveAllocated.ok()) {
            host::ImageBuffer newMaster = std::move(newMasterAllocated).value();
            host::ImageBuffer newSlave = std::move(newSlaveAllocated).value();
            panostitchkit::Image legacyMaster =
                std::move(legacyMasterAllocated).value();
            panostitchkit::Image legacySlave =
                std::move(legacySlaveAllocated).value();
            const double radius = static_cast<double>(kSource) * 0.5;
            for (std::size_t y = 0; y < kSource; ++y) {
                std::uint8_t* masterRow = newMaster.row(y);
                std::uint8_t* slaveRow = newSlave.row(y);
                std::uint8_t* legacyMasterRow =
                    legacyMaster.pixels.data() + y * legacyMaster.row_stride;
                std::uint8_t* legacySlaveRow =
                    legacySlave.pixels.data() + y * legacySlave.row_stride;
                for (std::size_t x = 0; x < kSource; ++x) {
                    const double dx = static_cast<double>(x) + 0.5 - radius;
                    const double dy = static_cast<double>(y) + 0.5 - radius;
                    const double normalized =
                        std::min(std::hypot(dx, dy) / radius, 1.0);
                    const double azimuth = std::atan2(dy, dx);
                    for (std::size_t channel = 0; channel < 3; ++channel) {
                        const double value = std::clamp(
                            96.0 + 72.0 * normalized +
                                36.0 * std::cos(2.0 * azimuth) +
                                18.0 * static_cast<double>(channel),
                            0.0, 255.0);
                        const auto masterValue =
                            static_cast<std::uint8_t>(std::lround(value));
                        const auto slaveValue = static_cast<std::uint8_t>(
                            std::lround(std::clamp(value * 0.9, 0.0, 255.0)));
                        masterRow[x * 4U + channel] = masterValue;
                        slaveRow[x * 4U + channel] = slaveValue;
                        legacyMasterRow[x * 4U + channel] = masterValue;
                        legacySlaveRow[x * 4U + channel] = slaveValue;
                    }
                    const auto alpha = static_cast<std::uint8_t>(std::lround(
                        std::clamp((1.0 - normalized) / 0.12, 0.0, 1.0) * 255.0));
                    masterRow[x * 4U + 3U] = alpha;
                    slaveRow[x * 4U + 3U] = alpha;
                    legacyMasterRow[x * 4U + 3U] = alpha;
                    legacySlaveRow[x * 4U + 3U] = alpha;
                }
            }

            panostitchkit::RemapOptions legacyRemapOptions;
            legacyRemapOptions.output_width = 320;
            legacyRemapOptions.output_height = 160;
            legacyRemapOptions.master_overlap_begin = 0.20;
            legacyRemapOptions.master_overlap_end = 0.80;
            recipe::RemapOptions remapOptions{320, 160, 0.20, 0.80};
            panostitchkit::DjiAiFlowStitchOptions legacyOptions;
            recipe::AiFlowStitchOptions options;
            legacyOptions.seam_inner_ratio = 0.3F;
            options.seamInnerRatio = 0.3F;

            auto want = panostitchkit::stitchDualFisheyeWithDjiPisFlowAi(
                legacyMaster.view(), legacySlave.view(), legacyCalibration,
                legacyRemapOptions, panostitchkit::ViewHoldOptions{}, legacyOptions);
            auto got = recipe::stitchDualFisheyeWithAiFlow(
                newMaster.span(), newSlave.span(), calibration, remapOptions,
                recipe::ViewHoldOptions{}, options);
            check(want.ok() == got.operator bool(), "全程：成败判断一致");
            if (want.ok() && got) {
                check(sameBytes(want.value().panorama, got.value().panorama),
                      "全程：全景逐字节相同");
                check(want.value().seam_y == got.value().seamRow,
                      "全程：换算到全景坐标的接缝一致");
                check(want.value().seam_crop_y == got.value().seamCropY &&
                          want.value().seam_crop_height ==
                              got.value().seamCropHeight,
                      "全程：seam 带的行范围一致");
            }

            // 非对称比例：两边都必须**拒绝**。
            legacyOptions.seam_crop_ratio_bottom = 3.0F;
            options.seamCropRatioBottom = 3.0F;
            auto wantAsymmetric = panostitchkit::stitchDualFisheyeWithDjiPisFlowAi(
                legacyMaster.view(), legacySlave.view(), legacyCalibration,
                legacyRemapOptions, panostitchkit::ViewHoldOptions{}, legacyOptions);
            auto gotAsymmetric = recipe::stitchDualFisheyeWithAiFlow(
                newMaster.span(), newSlave.span(), calibration, remapOptions,
                recipe::ViewHoldOptions{}, options);
            check(!wantAsymmetric.ok() && !gotAsymmetric,
                  "便捷入口对非对称裁切两边都拒绝");
        }
    }

    if (failures == 0) {
        std::printf("\n全部一致\n");
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
