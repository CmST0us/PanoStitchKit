// 迁移等价性对照：光流对齐的拼接编排。
//
// 与 simple 那条链只差一步——融合之前先估一次双向光流把两路对齐——但那一步牵出
// 一条**隐含的顺序**：产品在去眩光之前只构建一次 low，估流复用那两张 low，warp
// 读的却是可能已被去眩光改写的 full。从改写后的 full 重新下采样会得到不同的光流，
// 而画面看起来仍然合理。对照必须把这条钉住。
//
// 另外覆盖：动态边界与静态边界两条路、multiband（光流路径的产品默认）经由
// blendWarpedByMode 的路由、以及从鱼眼原图走完整条的便捷入口。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/dng_metadata.hpp"
#include "panostitchkit/stitcher.hpp"

#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/studio1211/flow_stitch.hpp"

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

bool sameBytes(const panostitchkit::Image& want, const host::ImageBuffer& got,
               std::size_t width, std::size_t height) {
    if (got.descriptor.width != width || got.descriptor.height != height) {
        return false;
    }
    for (std::size_t y = 0; y < height; ++y) {
        if (std::memcmp(want.pixels.data() + y * want.row_stride,
                        got.pixels.data() + y * got.rowStride, width * 4U) != 0) {
            return false;
        }
    }
    return true;
}

bool sameFlow(const panostitchkit::DjiBidirectionalFlow& want,
              const recipe::BidirectionalFlow& got) {
    const auto sameField = [](const panostitchkit::FlowField& a,
                              const host::FlowBuffer& b) {
        if (a.width != b.width || a.height != b.height) return false;
        for (std::size_t index = 0; index < a.values.size(); ++index) {
            std::uint32_t x = 0;
            std::uint32_t y = 0;
            std::memcpy(&x, &a.values[index], sizeof(x));
            std::memcpy(&y, &b.values[index], sizeof(y));
            if (x != y) return false;
        }
        return true;
    };
    return sameField(want.first_to_second, got.firstToSecond) &&
           sameField(want.second_to_first, got.secondToFirst);
}

}  // namespace

int main() {
    std::printf("光流拼接编排的迁移对照\n");

    constexpr std::size_t kWidth = 128;
    constexpr std::size_t kHeight = 48;

    pano::ImageDescriptor descriptor;
    descriptor.width = kWidth;
    descriptor.height = kHeight;
    descriptor.sample = pano::SampleType::unorm8;
    descriptor.channels = pano::ChannelOrder::rgba;
    auto newUpperAllocated = host::ImageBuffer::allocate(descriptor);
    auto newLowerAllocated = host::ImageBuffer::allocate(descriptor);
    auto legacyUpperAllocated = panostitchkit::Image::allocate(
        kWidth, kHeight, panostitchkit::PixelFormat::rgba8);
    auto legacyLowerAllocated = panostitchkit::Image::allocate(
        kWidth, kHeight, panostitchkit::PixelFormat::rgba8);
    check(newUpperAllocated && newLowerAllocated && legacyUpperAllocated.ok() &&
              legacyLowerAllocated.ok(),
          "夹具：四块缓冲分配成功");
    if (!newUpperAllocated || !newLowerAllocated || !legacyUpperAllocated.ok() ||
        !legacyLowerAllocated.ok()) {
        std::printf("\n%d 处不一致\n", failures);
        return 1;
    }
    host::ImageBuffer newUpper = std::move(newUpperAllocated).value();
    host::ImageBuffer newLower = std::move(newLowerAllocated).value();
    panostitchkit::Image legacyUpper = std::move(legacyUpperAllocated).value();
    panostitchkit::Image legacyLower = std::move(legacyLowerAllocated).value();

    // 两路内容相同但**有一点纵向位移**——没有位移的话光流解出来全是零，
    // 对齐 warp 退化成恒等，整条链与 simple 那条无从区分。
    for (std::size_t y = 0; y < kHeight; ++y) {
        std::uint8_t* upperRow = newUpper.row(y);
        std::uint8_t* lowerRow = newLower.row(y);
        std::uint8_t* legacyUpperRow =
            legacyUpper.pixels.data() + y * legacyUpper.row_stride;
        std::uint8_t* legacyLowerRow =
            legacyLower.pixels.data() + y * legacyLower.row_stride;
        const double row = static_cast<double>(y);
        // upper 覆盖上 2/3、lower 覆盖下 2/3，边缘羽化。
        const double upperCoverage =
            std::clamp((static_cast<double>(kHeight) * 0.70 - row) / 3.0, 0.0, 1.0);
        const double lowerCoverage =
            std::clamp((row - static_cast<double>(kHeight) * 0.30) / 3.0, 0.0, 1.0);
        for (std::size_t x = 0; x < kWidth; ++x) {
            const double longitude =
                2.0 * 3.14159265358979 * static_cast<double>(x) /
                static_cast<double>(kWidth);
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const double base =
                    124.0 + 60.0 * std::sin(3.0 * longitude + 0.22 * row) +
                    12.0 * static_cast<double>(channel);
                // lower 的同一处景物往上挪 1.5 行：这就是光流要解出来的位移。
                const double shifted =
                    124.0 + 60.0 * std::sin(3.0 * longitude + 0.22 * (row + 1.5)) +
                    12.0 * static_cast<double>(channel);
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

    // ---- seam 入口：五种开关组合 ----
    struct Switches {
        const char* name;
        bool enableSunGlare;
        bool compensate;
        bool dynamicBoundaries;
        panostitchkit::BlendMode legacyMode;
        recipe::BlendMode mode;
    };
    const Switches switches[] = {
        {"multiband / 动态边界", false, false, true,
         panostitchkit::BlendMode::multiband_low_high,
         recipe::BlendMode::multibandLowHigh},
        {"multiband / 静态边界", false, false, false,
         panostitchkit::BlendMode::multiband_low_high,
         recipe::BlendMode::multibandLowHigh},
        {"multiband / 去眩光", true, false, true,
         panostitchkit::BlendMode::multiband_low_high,
         recipe::BlendMode::multibandLowHigh},
        {"multiband / 补偿", false, true, true,
         panostitchkit::BlendMode::multiband_low_high,
         recipe::BlendMode::multibandLowHigh},
        {"novelLinear / 动态边界", false, false, true,
         panostitchkit::BlendMode::novel_linear, recipe::BlendMode::novelLinear},
    };

    panostitchkit::DjiWarpedMaskBoundaries legacyStatic;
    host::WarpedMaskBoundaries staticBoundaries;
    legacyStatic.imageL_last_valid_row.assign(kWidth, 30);
    legacyStatic.imageR_first_valid_row.assign(kWidth, 12);
    staticBoundaries.firstImageLastValidRow.assign(kWidth, 30);
    staticBoundaries.secondImageFirstValidRow.assign(kWidth, 12);

    std::vector<std::vector<std::uint8_t>> seamOutputs;
    for (const Switches& option : switches) {
        panostitchkit::DjiFlowStitchOptions legacyOptions;
        recipe::FlowStitchOptions options;
        legacyOptions.enable_sun_glare = option.enableSunGlare;
        legacyOptions.compensate = option.compensate;
        legacyOptions.update_dynamic_boundaries = option.dynamicBoundaries;
        legacyOptions.blend.mode = option.legacyMode;
        options.enableSunGlare = option.enableSunGlare;
        options.compensate = option.compensate;
        options.updateDynamicBoundaries = option.dynamicBoundaries;
        options.blend.mode = option.mode;

        auto want = panostitchkit::stitchDjiSeamsWithDjiPisFlow(
            legacyUpper.view(), legacyLower.view(), legacyOptions,
            option.dynamicBoundaries ? nullptr : &legacyStatic);
        auto got = recipe::stitchFlowSeams(
            newUpper.span(), newLower.span(), options,
            option.dynamicBoundaries ? nullptr : &staticBoundaries);
        check(want.ok() == got.operator bool(),
              std::string(option.name) + "：成败判断一致");
        if (!want.ok() || !got) continue;
        check(sameBytes(want.value().seam, got.value().seam, kWidth, kHeight),
              std::string(option.name) + "：seam 逐字节相同");
        check(sameFlow(want.value().flow, got.value().flow),
              std::string(option.name) + "：双向光流逐位相同");
        check(want.value().boundaries.imageL_last_valid_row ==
                      got.value().boundaries.firstImageLastValidRow &&
                  want.value().boundaries.imageR_first_valid_row ==
                      got.value().boundaries.secondImageFirstValidRow,
              std::string(option.name) + "：两条逐列边界一致");
        seamOutputs.push_back(got.value().seam.pixels);
    }
    check(seamOutputs.size() == 5U, "五种开关组合都跑到了");
    if (seamOutputs.size() == 5U) {
        // 非空性：每个开关都得真的改变输出，否则这一整组对照只证明了"两边都算了
        // 同一件事"。
        check(seamOutputs[0] != seamOutputs[1], "动态与静态边界给出不同的图");
        check(seamOutputs[0] != seamOutputs[3], "补偿确实改变了输出");
        check(seamOutputs[0] != seamOutputs[4], "multiband 与线性给出不同的图");
    }

    // 非空性：光流必须真的解出了位移，否则对齐 warp 是恒等，整条链没被测到。
    {
        panostitchkit::DjiFlowStitchOptions legacyOptions;
        auto want = panostitchkit::stitchDjiSeamsWithDjiPisFlow(
            legacyUpper.view(), legacyLower.view(), legacyOptions, nullptr);
        check(want.ok(), "夹具：旧的 seam 光流拼接跑通");
        if (want.ok()) {
            float maximum = 0.0F;
            for (float value : want.value().flow.first_to_second.values) {
                maximum = std::max(maximum, std::abs(value));
            }
            check(maximum > 0.05F, "光流解出了非零位移（夹具的两路确实错开）");
        }
    }

    // ---- 拒绝路径 ----
    {
        recipe::FlowStitchOptions options;
        options.updateDynamicBoundaries = false;
        check(!recipe::stitchFlowSeams(newUpper.span(), newLower.span(), options,
                                       nullptr),
              "关闭动态边界却不给静态边界被拒绝");
        host::WarpedMaskBoundaries truncated = staticBoundaries;
        truncated.firstImageLastValidRow.pop_back();
        check(!recipe::stitchFlowSeams(newUpper.span(), newLower.span(), options,
                                       &truncated),
              "静态边界列数不足被拒绝");
    }

    // ---- 从鱼眼原图走完整条 ----
    {
        constexpr std::size_t kSource = 96;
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
            legacyRemapOptions.output_width = 128;
            legacyRemapOptions.output_height = 64;
            legacyRemapOptions.master_overlap_begin = 0.20;
            legacyRemapOptions.master_overlap_end = 0.80;
            recipe::RemapOptions remapOptions{128, 64, 0.20, 0.80};
            panostitchkit::DjiFlowStitchOptions legacyOptions;
            recipe::FlowStitchOptions options;
            // 重叠比例放大，让近似 seam 带高一些——0.038 在 128 宽上只有 10 行，
            // 光流网格会退化。
            legacyOptions.seam_overlap_ratio = 0.12F;
            options.seamOverlapRatio = 0.12F;

            auto want = panostitchkit::stitchDualFisheyeWithDjiPisFlow(
                legacyMaster.view(), legacySlave.view(), legacyCalibration,
                legacyRemapOptions, panostitchkit::ViewHoldOptions{}, legacyOptions);
            auto got = recipe::stitchDualFisheyeWithFlow(
                newMaster.span(), newSlave.span(), calibration, remapOptions,
                recipe::ViewHoldOptions{}, options);
            check(want.ok() == got.operator bool(), "全程：成败判断一致");
            if (want.ok() && got) {
                check(sameBytes(want.value().panorama, got.value().panorama, 128,
                                64),
                      "全程：全景逐字节相同");
                check(want.value().seam_crop_y == got.value().seamCropY &&
                          want.value().seam_crop_height == got.value().seamCropHeight,
                      "全程：seam 带的行范围一致");
                check(want.value().boundaries.imageL_last_valid_row ==
                              got.value().boundaries.firstImageLastValidRow &&
                          want.value().boundaries.imageR_first_valid_row ==
                              got.value().boundaries.secondImageFirstValidRow,
                      "全程：搬回全景坐标系的边界一致");
                check(got.value().seamCropHeight > 0 &&
                          got.value().seamCropHeight < 64,
                      "全程：seam 带确实只是全景的一条（不是整幅）");
            }
        }
    }

    if (failures == 0) {
        std::printf("\n全部一致\n");
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
