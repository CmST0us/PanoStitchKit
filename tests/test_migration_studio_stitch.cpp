// 迁移等价性对照：产品级的拼接分派。
//
// 这一层**不算像素**，它决定"走哪条链、用什么参数"，以及——同样重要——"哪些组合
// 必须明确拒绝"。产品的若干条路由由版本锁定的 DJI Host 实现，那些 Host 已按 P0
// 迁出产品库；分派对它们返回 unsupported，而不是静默改走精度不同的实现。
//
// 所以对照扫的是**配置空间**：拼接类型 × 产品版本 × 高精度 × 并行 × 补偿 ×
// 三个低级开关，逐一比较"接受还是拒绝"，接受时再逐字节比较输出。
//
// 光有"成败判断一致"是不够的——两边同时拒绝也算一致。因此每一轮都统计接受与
// 拒绝各有多少、接受的里面出现过几种解析类型，全部作为非空性守卫。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "panostitchkit/stitcher.hpp"

#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/studio1211/studio_stitch.hpp"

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

}  // namespace

int main() {
    std::printf("产品级拼接分派的迁移对照\n");

    constexpr std::size_t kWidth = 192;
    constexpr std::size_t kHeight = 48;

    pano::ImageDescriptor descriptor;
    descriptor.width = kWidth;
    descriptor.height = kHeight;
    descriptor.sample = pano::SampleType::unorm8;
    descriptor.channels = pano::ChannelOrder::rgba;
    auto upperAllocated = host::ImageBuffer::allocate(descriptor);
    auto lowerAllocated = host::ImageBuffer::allocate(descriptor);
    auto legacyUpperAllocated = panostitchkit::Image::allocate(
        kWidth, kHeight, panostitchkit::PixelFormat::rgba8);
    auto legacyLowerAllocated = panostitchkit::Image::allocate(
        kWidth, kHeight, panostitchkit::PixelFormat::rgba8);
    check(upperAllocated && lowerAllocated && legacyUpperAllocated.ok() &&
              legacyLowerAllocated.ok(),
          "夹具：四块缓冲分配成功");
    if (!upperAllocated || !lowerAllocated || !legacyUpperAllocated.ok() ||
        !legacyLowerAllocated.ok()) {
        std::printf("\n%d 处不一致\n", failures);
        return 1;
    }
    host::ImageBuffer upper = std::move(upperAllocated).value();
    host::ImageBuffer lower = std::move(lowerAllocated).value();
    panostitchkit::Image legacyUpper = std::move(legacyUpperAllocated).value();
    panostitchkit::Image legacyLower = std::move(legacyLowerAllocated).value();

    for (std::size_t y = 0; y < kHeight; ++y) {
        std::uint8_t* upperRow = upper.row(y);
        std::uint8_t* lowerRow = lower.row(y);
        std::uint8_t* legacyUpperRow =
            legacyUpper.pixels.data() + y * legacyUpper.row_stride;
        std::uint8_t* legacyLowerRow =
            legacyLower.pixels.data() + y * legacyLower.row_stride;
        const double row = static_cast<double>(y);
        const double upperCoverage = std::clamp(
            (static_cast<double>(kHeight) * 0.72 - row) / 3.0, 0.0, 1.0);
        const double lowerCoverage = std::clamp(
            (row - static_cast<double>(kHeight) * 0.28) / 3.0, 0.0, 1.0);
        for (std::size_t x = 0; x < kWidth; ++x) {
            const double longitude = 2.0 * 3.14159265358979 *
                                     static_cast<double>(x) /
                                     static_cast<double>(kWidth);
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const double base =
                    120.0 + 58.0 * std::sin(3.0 * longitude + 0.25 * row) +
                    13.0 * static_cast<double>(channel);
                const double shifted =
                    120.0 + 58.0 * std::sin(3.0 * longitude + 0.25 * (row + 1.5)) +
                    13.0 * static_cast<double>(channel);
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

    const std::string_view versions[] = {"10.1.0", "10.2.0", "53.0.0", "00.1.0",
                                         "unknown"};
    std::size_t accepted = 0;
    std::size_t rejected = 0;
    std::set<std::int32_t> acceptedTypes;
    std::set<std::vector<std::uint8_t>> distinctSeams;

    for (std::int32_t stitchType = -1; stitchType <= 6; ++stitchType) {
        for (std::string_view version : versions) {
            for (bool highPrecision : {false, true}) {
                for (bool parallel : {false, true}) {
                    for (bool compensate : {false, true}) {
                        for (bool colorAdjust : {false, true}) {
                            for (bool colorBlend : {false, true}) {
                                panostitchkit::DjiStudioStitchOptions legacyOptions;
                                recipe::StudioStitchOptions options;
                                legacyOptions.stitch_type = stitchType;
                                legacyOptions.product_version =
                                    std::string(version);
                                legacyOptions.high_precision = highPrecision;
                                legacyOptions.enable_parallel_stitching = parallel;
                                legacyOptions.compensate = compensate;
                                legacyOptions.low_level_color_adjust = colorAdjust;
                                legacyOptions.low_level_color_blend = colorBlend;
                                options.stitchType = stitchType;
                                options.productVersion = std::string(version);
                                options.highPrecision = highPrecision;
                                options.enableParallelStitching = parallel;
                                options.compensate = compensate;
                                options.lowLevelColorAdjust = colorAdjust;
                                options.lowLevelColorBlend = colorBlend;

                                auto want = panostitchkit::
                                    stitchExtractedDjiSeamsWithDjiStudioDispatch(
                                        legacyUpper.view(), legacyLower.view(),
                                        legacyOptions, nullptr);
                                auto got =
                                    recipe::stitchExtractedSeamsWithStudioDispatch(
                                        upper.span(), lower.span(), options,
                                        nullptr);
                                const std::string label =
                                    "type=" + std::to_string(stitchType) + " v=" +
                                    std::string(version) + " hp=" +
                                    std::to_string(highPrecision) + " par=" +
                                    std::to_string(parallel) + " comp=" +
                                    std::to_string(compensate) + " adj=" +
                                    std::to_string(colorAdjust) + " blend=" +
                                    std::to_string(colorBlend);
                                if (want.ok() != static_cast<bool>(got)) {
                                    check(false, label + "：接受/拒绝的判断不一致");
                                    continue;
                                }
                                if (!want.ok()) {
                                    ++rejected;
                                    continue;
                                }
                                ++accepted;
                                acceptedTypes.insert(static_cast<std::int32_t>(
                                    got.value().resolvedType));
                                check(static_cast<std::int32_t>(
                                          want.value().resolved_type) ==
                                          static_cast<std::int32_t>(
                                              got.value().resolvedType),
                                      label + "：解析出的拼接类型一致");
                                check(static_cast<std::int32_t>(
                                          want.value().device_type) ==
                                          static_cast<std::int32_t>(
                                              got.value().deviceType),
                                      label + "：解析出的设备类型一致");
                                check(want.value().used_nn_color_adjustment ==
                                          got.value().usedNnColorAdjustment,
                                      label + "：NNColor 标记一致");
                                check(sameBytes(want.value().seam, got.value().seam),
                                      label + "：seam 逐字节相同");
                                distinctSeams.insert(got.value().seam.pixels);
                            }
                        }
                    }
                }
            }
        }
    }

    std::printf("    接受 %zu 组、拒绝 %zu 组\n", accepted, rejected);
    // 非空性：两边同时拒绝也算"判断一致"，所以必须证明真的有走通的组合。
    check(accepted >= 50U, "有足够多的组合真的走通了（不是全靠拒绝对上的）");
    check(rejected >= 50U, "也有足够多的组合被拒绝（拒绝路径被覆盖到）");
    check(acceptedTypes.size() >= 3U, "走通的组合覆盖了至少三种解析类型");
    check(distinctSeams.size() >= 3U, "走通的组合给出了至少三幅不同的图");

    // ---- 单独钉住几条"必须拒绝"的路由 ----
    {
        struct Reject {
            const char* name;
            std::int32_t stitchType;
            const char* version;
            bool parallel;
            bool compensate;
            bool highPrecision;
        };
        const Reject rejects[] = {
            {"并行 dynamic", 0, "10.1.0", true, false, false},
            {"并行 AI", 3, "10.2.0", true, false, false},
            {"dynamic 的补偿分派", 0, "53.0.0", false, true, false},
            {"ordinary AI 的严格分派", 3, "10.2.0", false, false, false},
            {"53.0.0 的 AI 分派", 3, "53.0.0", false, false, false},
            {"高精度但没注入管线", 1, "53.0.0", false, false, true},
        };
        for (const Reject& item : rejects) {
            panostitchkit::DjiStudioStitchOptions legacyOptions;
            recipe::StudioStitchOptions options;
            legacyOptions.stitch_type = item.stitchType;
            legacyOptions.product_version = item.version;
            legacyOptions.enable_parallel_stitching = item.parallel;
            legacyOptions.compensate = item.compensate;
            legacyOptions.high_precision = item.highPrecision;
            options.stitchType = item.stitchType;
            options.productVersion = item.version;
            options.enableParallelStitching = item.parallel;
            options.compensate = item.compensate;
            options.highPrecision = item.highPrecision;
            auto want = panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
                legacyUpper.view(), legacyLower.view(), legacyOptions, nullptr);
            auto got = recipe::stitchExtractedSeamsWithStudioDispatch(
                upper.span(), lower.span(), options, nullptr);
            check(!want.ok() && !got,
                  std::string(item.name) + "：两边都明确拒绝");
        }
    }

    // AI selector 不接受注入的静态边界。
    {
        host::WarpedMaskBoundaries boundaries;
        boundaries.firstImageLastValidRow.assign(kWidth, 30);
        boundaries.secondImageFirstValidRow.assign(kWidth, 12);
        panostitchkit::DjiWarpedMaskBoundaries legacyBoundaries;
        legacyBoundaries.imageL_last_valid_row.assign(kWidth, 30);
        legacyBoundaries.imageR_first_valid_row.assign(kWidth, 12);
        panostitchkit::DjiStudioStitchOptions legacyOptions;
        recipe::StudioStitchOptions options;
        legacyOptions.stitch_type = 3;
        legacyOptions.product_version = "10.2.0";
        legacyOptions.enable_parallel_stitching = false;
        options.stitchType = 3;
        options.productVersion = "10.2.0";
        options.enableParallelStitching = false;
        auto want = panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            legacyUpper.view(), legacyLower.view(), legacyOptions,
            &legacyBoundaries);
        auto got = recipe::stitchExtractedSeamsWithStudioDispatch(
            upper.span(), lower.span(), options, &boundaries);
        check(!want.ok() && !got, "AI selector 拒绝注入的静态边界");
    }

    // dynamic 走静态边界时两边都要接受，并且输出与动态边界不同。
    {
        host::WarpedMaskBoundaries boundaries;
        boundaries.firstImageLastValidRow.assign(kWidth, 30);
        boundaries.secondImageFirstValidRow.assign(kWidth, 12);
        panostitchkit::DjiWarpedMaskBoundaries legacyBoundaries;
        legacyBoundaries.imageL_last_valid_row.assign(kWidth, 30);
        legacyBoundaries.imageR_first_valid_row.assign(kWidth, 12);
        panostitchkit::DjiStudioStitchOptions legacyOptions;
        recipe::StudioStitchOptions options;
        legacyOptions.stitch_type = 0;
        legacyOptions.product_version = "53.0.0";
        legacyOptions.enable_parallel_stitching = false;
        legacyOptions.flow.update_dynamic_boundaries = false;
        options.stitchType = 0;
        options.productVersion = "53.0.0";
        options.enableParallelStitching = false;
        options.flow.updateDynamicBoundaries = false;
        auto want = panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            legacyUpper.view(), legacyLower.view(), legacyOptions,
            &legacyBoundaries);
        auto got = recipe::stitchExtractedSeamsWithStudioDispatch(
            upper.span(), lower.span(), options, &boundaries);
        check(want.ok() && got, "dynamic 的静态边界路径两边都接受");
        if (want.ok() && got) {
            check(sameBytes(want.value().seam, got.value().seam),
                  "dynamic 的静态边界路径：seam 逐字节相同");
        }
    }

    // ---- 便捷入口：默认 fail-closed ----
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
            legacyRemapOptions.output_width = 192;
            legacyRemapOptions.output_height = 96;
            legacyRemapOptions.master_overlap_begin = 0.20;
            legacyRemapOptions.master_overlap_end = 0.80;
            recipe::RemapOptions remapOptions{192, 96, 0.20, 0.80};

            // NNColor 那条分支只在「dynamic + 补偿 + DEVICE_TYPE 4 + 低级颜色
            // 调整」同时成立时选中，而 seam 入口对 dynamic+补偿一律拒绝——**只有
            // 便捷入口能走到它**。少了这一组，`usedNnColorAdjustment` 在整个对照
            // 里永远是 false，那条路由等于没测。
            // 版本要扫到 DEVICE_TYPE 4 **之外**的：`nnColorSelected` 的三个条件
            // 里，只有"设备类型是 4"这一条能被非 4 的版本证伪。少了它，把那个条件
            // 去掉跑对照是 0 处失败——补偿 + 颜色调整在 type 2/3 上必须**拒绝**
            // （产品要走传统补偿器的 useLSC/color-adjust 路由，那只有 Host 有），
            // 而放宽判据会让它错误地走通。
            for (std::string_view nnVersion : {"10.2.0", "53.0.0", "10.1.0"}) {
            for (bool colorBlend : {false, true}) {
                panostitchkit::DjiStudioStitchOptions legacyOptions;
                recipe::StudioStitchOptions options;
                legacyOptions.stitch_type = 0;
                legacyOptions.product_version = std::string(nnVersion);
                legacyOptions.enable_parallel_stitching = false;
                legacyOptions.allow_approximate_pano_passes = true;
                legacyOptions.compensate = true;
                legacyOptions.low_level_color_adjust = true;
                legacyOptions.low_level_color_blend = colorBlend;
                legacyOptions.flow.seam_overlap_ratio = 0.12F;
                options.stitchType = 0;
                options.productVersion = std::string(nnVersion);
                options.enableParallelStitching = false;
                options.allowApproximatePanoPasses = true;
                options.compensate = true;
                options.lowLevelColorAdjust = true;
                options.lowLevelColorBlend = colorBlend;
                options.flow.seamOverlapRatio = 0.12F;
                auto want = panostitchkit::stitchDualFisheyeWithDjiStudioDispatch(
                    legacyMaster.view(), legacySlave.view(), legacyCalibration,
                    legacyRemapOptions, panostitchkit::ViewHoldOptions{},
                    legacyOptions);
                auto got = recipe::stitchDualFisheyeWithStudioDispatch(
                    newMaster.span(), newSlave.span(), calibration, remapOptions,
                    recipe::ViewHoldOptions{}, options);
                const std::string label = "NNColor v=" +
                                          std::string(nnVersion) +
                                          " blend=" + std::to_string(colorBlend);
                check(want.ok() == static_cast<bool>(got),
                      label + "：接受/拒绝的判断一致");
                if (nnVersion == "10.2.0") {
                    check(got.operator bool(), label + "：DEVICE_TYPE 4 走通");
                } else {
                    check(!got, label + "：非 DEVICE_TYPE 4 明确拒绝");
                }
                if (want.ok() && got) {
                    check(got.value().usedNnColorAdjustment,
                          label + "：确实走了 NNColor 分支");
                    check(want.value().used_nn_color_adjustment ==
                              got.value().usedNnColorAdjustment,
                          label + "：NNColor 标记一致");
                    check(sameBytes(want.value().panorama, got.value().panorama),
                          label + "：全景逐字节相同");
                }
            }
            }

            for (std::int32_t stitchType : {1, 2, 4, 0, 5}) {
                for (bool allow : {false, true}) {
                    panostitchkit::DjiStudioStitchOptions legacyOptions;
                    recipe::StudioStitchOptions options;
                    legacyOptions.stitch_type = stitchType;
                    legacyOptions.product_version = "53.0.0";
                    legacyOptions.enable_parallel_stitching = false;
                    legacyOptions.allow_approximate_pano_passes = allow;
                    legacyOptions.flow.seam_overlap_ratio = 0.12F;
                    options.stitchType = stitchType;
                    options.productVersion = "53.0.0";
                    options.enableParallelStitching = false;
                    options.allowApproximatePanoPasses = allow;
                    options.flow.seamOverlapRatio = 0.12F;
                    auto want = panostitchkit::stitchDualFisheyeWithDjiStudioDispatch(
                        legacyMaster.view(), legacySlave.view(), legacyCalibration,
                        legacyRemapOptions, panostitchkit::ViewHoldOptions{},
                        legacyOptions);
                    auto got = recipe::stitchDualFisheyeWithStudioDispatch(
                        newMaster.span(), newSlave.span(), calibration,
                        remapOptions, recipe::ViewHoldOptions{}, options);
                    const std::string label = "便捷入口 type=" +
                                              std::to_string(stitchType) +
                                              " allow=" + std::to_string(allow);
                    check(want.ok() == static_cast<bool>(got),
                          label + "：接受/拒绝的判断一致");
                    if (!allow && stitchType != 5) {
                        check(!got, label + "：未授权近似时默认拒绝");
                    }
                    if (want.ok() && got) {
                        check(sameBytes(want.value().panorama,
                                        got.value().panorama),
                              label + "：全景逐字节相同");
                        check(static_cast<std::int32_t>(want.value().resolved_type) ==
                                  static_cast<std::int32_t>(got.value().resolvedType),
                              label + "：解析出的拼接类型一致");
                    }
                }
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
