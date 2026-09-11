// 迁移等价性对照：双鱼眼拼接的**编排**。
//
// 这里对照的不是某个算法，而是**顺序**：去眩光 → 曝光增益场 → 曝光补偿 →
// alpha 覆盖扫描 → 融合。每一步的算法都已在各自的迁移对照里逐位验过；换一个
// 次序不会报错，只会让接缝挪位、过渡带变宽，所以顺序必须单独钉住。
//
// 覆盖：曝光增益场的整条链、simpleStitchSeams 的四种开关组合、从鱼眼原图走完
// 全程的便捷入口，以及它按格式分叉的两条支路。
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

#include "pano/platforms/host/image16.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/studio1211/stitch.hpp"

namespace {

namespace recipe = pano::recipes::studio1211;
namespace host = pano::platforms::host;

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 30) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

bool sameFloat(float a, float b) {
    std::uint32_t x = 0;
    std::uint32_t y = 0;
    std::memcpy(&x, &a, sizeof(x));
    std::memcpy(&y, &b, sizeof(y));
    return x == y;
}

// 标定按**源图尺寸**给：拿 1920 的工厂焦距配小图，半视场角只剩零点几度，
// 两眼压根不重叠。两眼的 yaw/roll 也故意不同，让逐列边界沿经度起伏。
void fillCalibration(double pitch, double yaw, double roll, std::size_t source,
                     panostitchkit::FactoryLensCalibration& legacy,
                     recipe::LensCalibration& migrated) {
    const double scale = static_cast<double>(source) / 1920.0;
    legacy.fx = 548.0 * scale;
    legacy.fy = 548.5 * scale;
    legacy.cx = 959.5 * scale;
    legacy.cy = 959.5 * scale;
    legacy.radial_count = 5;
    legacy.tangential_count = 2;
    legacy.image_width = static_cast<std::uint32_t>(source);
    legacy.image_height = static_cast<std::uint32_t>(source);
    legacy.pitch = pitch;
    legacy.yaw = yaw;
    legacy.roll = roll;
    const double radial[5] = {-0.021, 0.0037, -0.00042, 5.5e-5, -3.1e-6};
    const double tangential[2] = {1.2e-4, -8.0e-5};
    for (int index = 0; index < 5; ++index) legacy.radial[index] = radial[index];
    for (int index = 0; index < 2; ++index) legacy.tangential[index] = tangential[index];

    migrated.fx = legacy.fx;
    migrated.fy = legacy.fy;
    migrated.cx = legacy.cx;
    migrated.cy = legacy.cy;
    migrated.radialCount = 5;
    migrated.tangentialCount = 2;
    migrated.imageWidth = static_cast<std::uint16_t>(source);
    migrated.imageHeight = static_cast<std::uint16_t>(source);
    migrated.pitch = pitch;
    migrated.yaw = yaw;
    migrated.roll = roll;
    for (int index = 0; index < 5; ++index) migrated.radial[index] = radial[index];
    for (int index = 0; index < 2; ++index) {
        migrated.tangential[index] = tangential[index];
    }
}

bool sameBytes(const panostitchkit::Image& want, const host::ImageBuffer& got,
               std::size_t width, std::size_t height, std::size_t channels) {
    if (got.descriptor.width != width || got.descriptor.height != height) {
        return false;
    }
    for (std::size_t y = 0; y < height; ++y) {
        if (std::memcmp(want.pixels.data() + y * want.row_stride,
                        got.pixels.data() + y * got.rowStride,
                        width * channels) != 0) {
            return false;
        }
    }
    return true;
}

bool sameGainField(const panostitchkit::DjiExposureGainField& want,
                   const recipe::ExposureGainField& got) {
    if (want.upper.size() != got.upper.size() ||
        want.lower.size() != got.lower.size() ||
        want.upper_vertical_alpha.size() != got.upper_vertical_alpha.size() ||
        want.lower_vertical_alpha.size() != got.lower_vertical_alpha.size() ||
        want.device_type != got.device_type) {
        return false;
    }
    for (std::size_t index = 0; index < want.upper.size(); ++index) {
        if (!sameFloat(want.upper[index].y_gain, got.upper[index].y_gain) ||
            !sameFloat(want.upper[index].cr_gain, got.upper[index].cr_gain) ||
            !sameFloat(want.upper[index].cb_gain, got.upper[index].cb_gain) ||
            !sameFloat(want.upper[index].mean_gray, got.upper[index].mean_gray) ||
            !sameFloat(want.lower[index].y_gain, got.lower[index].y_gain) ||
            !sameFloat(want.lower[index].cr_gain, got.lower[index].cr_gain) ||
            !sameFloat(want.lower[index].cb_gain, got.lower[index].cb_gain) ||
            !sameFloat(want.lower[index].mean_gray, got.lower[index].mean_gray)) {
            return false;
        }
    }
    for (std::size_t index = 0; index < want.upper_vertical_alpha.size(); ++index) {
        if (!sameFloat(want.upper_vertical_alpha[index],
                       got.upper_vertical_alpha[index]) ||
            !sameFloat(want.lower_vertical_alpha[index],
                       got.lower_vertical_alpha[index])) {
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    std::printf("双鱼眼拼接编排的迁移对照\n");

    constexpr std::size_t kSource = 128;
    constexpr std::size_t kWidth = 128;
    constexpr std::size_t kHeight = 64;

    panostitchkit::PanoramaCalibration legacyCalibration;
    recipe::DualLensCalibration calibration;
    fillCalibration(0.0, 1.25, -0.75, kSource, legacyCalibration.master,
                    calibration.master);
    fillCalibration(180.0, -2.10, 1.60, kSource, legacyCalibration.slave,
                    calibration.slave);

    panostitchkit::RemapOptions legacyRemapOptions;
    legacyRemapOptions.output_width = kWidth;
    legacyRemapOptions.output_height = kHeight;
    // 重叠区比 [0.35H, 0.65H] 宽，否则 novelLinearShrink 退化成 novelLinear。
    legacyRemapOptions.master_overlap_begin = 0.20;
    legacyRemapOptions.master_overlap_end = 0.80;
    recipe::RemapOptions remapOptions{kWidth, kHeight, 0.20, 0.80};

    // 两眼曝光**必须不同**，否则增益场解出来全是 1，整条补偿链等于没测。
    auto masterAllocated = panostitchkit::Image::allocate(
        kSource, kSource, panostitchkit::PixelFormat::rgba8);
    auto slaveAllocated = panostitchkit::Image::allocate(
        kSource, kSource, panostitchkit::PixelFormat::rgba8);
    check(masterAllocated.ok() && slaveAllocated.ok(), "夹具：两眼源图分配成功");
    if (!masterAllocated.ok() || !slaveAllocated.ok()) {
        std::printf("\n%d 处不一致\n", failures);
        return 1;
    }
    panostitchkit::Image legacyMaster = std::move(masterAllocated).value();
    panostitchkit::Image legacySlave = std::move(slaveAllocated).value();
    // 内容必须让两眼在重叠带**看到同一处景物**，否则补偿无从对齐：第一版用的是
    // 高频花纹 `(x*23 + y*41 + …) % 230`，两个镜头在同一全景方向上取的是各自图像里
    // 不同的源坐标，取值毫无关系——128 列一共只凑出 200 对可比较像素，64 个块全部
    // 判为无效，增益场解出来全是 1。
    //
    // 换成**离轴角的函数**：两眼的光轴相差 180°，重叠带里的方向对两者都接近 90°
    // 离轴，所以同一个 r 会落在同一处景物上。方位角只用 cos(2θ)——它在 θ→−θ 与
    // θ→π−θ 下都不变，两眼的镜像关系无论是哪一种都对得上。
    const double radius = static_cast<double>(kSource) * 0.5;
    for (std::size_t y = 0; y < kSource; ++y) {
        std::uint8_t* masterRow =
            legacyMaster.pixels.data() + y * legacyMaster.row_stride;
        std::uint8_t* slaveRow =
            legacySlave.pixels.data() + y * legacySlave.row_stride;
        for (std::size_t x = 0; x < kSource; ++x) {
            const double dx = static_cast<double>(x) + 0.5 - radius;
            const double dy = static_cast<double>(y) + 0.5 - radius;
            const double normalized = std::min(std::hypot(dx, dy) / radius, 1.0);
            const double azimuth = std::atan2(dy, dx);
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const double value = std::clamp(
                    96.0 + 72.0 * normalized + 36.0 * std::cos(2.0 * azimuth) +
                        18.0 * static_cast<double>(channel),
                    0.0, 255.0);
                masterRow[x * 4U + channel] =
                    static_cast<std::uint8_t>(std::lround(value));
                // slave 整体暗 12%：这是增益场要解出来的那个差。
                //
                // **不能调得太大。** 直方图前置的可比较阈值是 0.22，两路归一化差异
                // 超过它的像素会被判为"不可比较"，块因此无效，求解退回单位增益。
                // 真实两眼的曝光差本来也是百分之几。
                slaveRow[x * 4U + channel] = static_cast<std::uint8_t>(
                    std::lround(std::clamp(value * 0.88, 0.0, 255.0)));
            }
            // alpha 是覆盖掩码，圆边**要羽化**。
            //
            // 全填 255 的话 warp 出来的 alpha 是二值的（有效区 255、无效区 0），
            // `updateWarpedMaskBoundaries` 的 0.5 与 0.99 两个阈值会落在同一行，
            // 于是"补偿后换用 0.99"这条规则在对照里完全不承重——第一版就是这样，
            // 把两个阈值对调跑出来 0 处失败。真实的镜头掩码本来也是羽化的。
            const double coverage =
                std::clamp((1.0 - normalized) / 0.12, 0.0, 1.0);
            const auto alpha =
                static_cast<std::uint8_t>(std::lround(coverage * 255.0));
            masterRow[x * 4U + 3U] = alpha;
            slaveRow[x * 4U + 3U] = alpha;
        }
    }

    // 新侧的同一块像素。
    pano::ImageDescriptor sourceDescriptor;
    sourceDescriptor.width = kSource;
    sourceDescriptor.height = kSource;
    sourceDescriptor.sample = pano::SampleType::unorm8;
    sourceDescriptor.channels = pano::ChannelOrder::rgba;
    auto newMasterAllocated = host::ImageBuffer::allocate(sourceDescriptor);
    auto newSlaveAllocated = host::ImageBuffer::allocate(sourceDescriptor);
    check(newMasterAllocated && newSlaveAllocated, "夹具：新侧源图分配成功");
    if (!newMasterAllocated || !newSlaveAllocated) {
        std::printf("\n%d 处不一致\n", failures);
        return 1;
    }
    host::ImageBuffer newMaster = std::move(newMasterAllocated).value();
    host::ImageBuffer newSlave = std::move(newSlaveAllocated).value();
    for (std::size_t y = 0; y < kSource; ++y) {
        std::memcpy(newMaster.row(y),
                    legacyMaster.pixels.data() + y * legacyMaster.row_stride,
                    kSource * 4U);
        std::memcpy(newSlave.row(y),
                    legacySlave.pixels.data() + y * legacySlave.row_stride,
                    kSource * 4U);
    }

    // ---- 曝光增益场：整条链的编排 ----
    auto legacyRemap = panostitchkit::buildPanoramaRemap(
        legacyCalibration, kSource, kSource, kSource, kSource, legacyRemapOptions,
        panostitchkit::ViewHoldOptions{});
    check(legacyRemap.ok(), "夹具：remap 表建起来了");
    if (!legacyRemap.ok()) {
        std::printf("\n%d 处不一致\n", failures);
        return 1;
    }
    auto legacyWarped = panostitchkit::renderPanoramaRemapViews(
        legacyMaster.view(), legacySlave.view(), legacyRemap.value());
    check(legacyWarped.ok(), "夹具：两眼 warp 到全景域");
    if (!legacyWarped.ok()) {
        std::printf("\n%d 处不一致\n", failures);
        return 1;
    }
    const panostitchkit::Image& warpedUpper = legacyWarped.value().upper;
    const panostitchkit::Image& warpedLower = legacyWarped.value().lower;

    pano::ImageDescriptor panoDescriptor;
    panoDescriptor.width = kWidth;
    panoDescriptor.height = kHeight;
    panoDescriptor.sample = pano::SampleType::unorm8;
    panoDescriptor.channels = pano::ChannelOrder::rgba;
    auto upperAllocated = host::ImageBuffer::allocate(panoDescriptor);
    auto lowerAllocated = host::ImageBuffer::allocate(panoDescriptor);
    check(upperAllocated && lowerAllocated, "夹具：新侧全景缓冲分配成功");
    if (!upperAllocated || !lowerAllocated) {
        std::printf("\n%d 处不一致\n", failures);
        return 1;
    }
    host::ImageBuffer newUpper = std::move(upperAllocated).value();
    host::ImageBuffer newLower = std::move(lowerAllocated).value();
    for (std::size_t y = 0; y < kHeight; ++y) {
        std::memcpy(newUpper.row(y),
                    warpedUpper.pixels.data() + y * warpedUpper.row_stride,
                    kWidth * 4U);
        std::memcpy(newLower.row(y),
                    warpedLower.pixels.data() + y * warpedLower.row_stride,
                    kWidth * 4U);
    }

    {
        auto want = panostitchkit::computeDjiExposureGainField(
            warpedUpper.view(), warpedLower.view(), {});
        auto got = recipe::computeExposureGainField(newUpper.span(),
                                                    newLower.span(), {});
        check(want.ok() == got.operator bool(), "增益场：成败判断一致");
        if (want.ok() && got) {
            check(sameGainField(want.value(), got.value()),
                  "增益场：逐位相同");
            // 非空性：增益全是 1 的话整条求解链等于没测。
            bool nonUnit = false;
            for (const auto& gain : got.value().upper) {
                if (gain.y_gain != 1.0F) nonUnit = true;
            }
            for (const auto& gain : got.value().lower) {
                if (gain.y_gain != 1.0F) nonUnit = true;
            }
            check(nonUnit, "增益场：至少一列解出了非单位增益");
        }
        // 块数改小，覆盖块划分随分辨率变化的那条路径。
        {
            panostitchkit::DjiExposurePipelineOptions legacyWide;
            legacyWide.block_analysis.block_count = 8;
            recipe::ExposurePipelineOptions wide;
            wide.block_analysis.block_count = 8;
            auto wantWide = panostitchkit::computeDjiExposureGainField(
                warpedUpper.view(), warpedLower.view(), legacyWide);
            auto gotWide = recipe::computeExposureGainField(newUpper.span(),
                                                            newLower.span(), wide);
            check(wantWide.ok() && gotWide, "增益场 8 块：两侧都跑通");
            if (wantWide.ok() && gotWide) {
                check(sameGainField(wantWide.value(), gotWide.value()),
                      "增益场 8 块：逐位相同");
            }
        }

        // device_type 要原样带到结果里。
        panostitchkit::DjiExposurePipelineOptions legacyOptions;
        legacyOptions.device_type = 1;
        recipe::ExposurePipelineOptions options;
        options.device_type = 1;
        auto wantDevice = panostitchkit::computeDjiExposureGainField(
            warpedUpper.view(), warpedLower.view(), legacyOptions);
        auto gotDevice = recipe::computeExposureGainField(
            newUpper.span(), newLower.span(), options);
        check(wantDevice.ok() && gotDevice, "增益场 device_type=1：两侧都跑通");
        if (wantDevice.ok() && gotDevice) {
            check(sameGainField(wantDevice.value(), gotDevice.value()),
                  "增益场 device_type=1：逐位相同");
            check(gotDevice.value().device_type == 1,
                  "增益场：device_type 被原样带出");
        }
    }

    // ---- 增益场：不带几何退化的合成 warp 对 ----
    //
    // 上面那组夹具的双鱼眼几何有退化列：两条接缝经度正好压在第 0 列和第 W/2 列，
    // 那里一只眼几乎没有覆盖，块因此无效。这里另建一组不带退化的：两条覆盖带都是
    // 整幅等宽的，每个块都能进入求解。增益场的入口本来就只要一对已 warp 的图。
    //
    // ## 首尾两块的 `boundary` 标记测不到，原因已查明
    //
    // `computeExposureGainField` 给第 0 块和最后一块打 `boundary`，它让
    // `adjustSolveWeights` 放宽 spread 上限（0.25 → 0.35）、并改掉 sceneAmount 与
    // globalScale。把这个标记恒置为 false 跑对照是 **0 处失败**——但按"先疑夹具、
    // 再疑覆盖、最后才说代码不承重"的次序查下去，两者都不是：
    //
    //   * 把标记挪到第 1 块与倒数第 2 块，立刻 2 处失败——这条通路是活的；
    //   * 首尾两块在实测里**总是** state 0（本夹具 8 块时 b0/b7 皆为 0，其余 6 块
    //     都是 1），求解结果随后被 `interpolateInvalidExposureGains` 用邻块锚点
    //     整个覆盖掉。
    //
    // 也就是说：这条流水线自己保证了首尾块的求解结果不会进入最终增益场，标记打不
    // 打都一样。旧实现如此，这里逐字复现，并把这条"不可观测"记下来，免得下次有人
    // 看到 0 处失败就去删那行。
    {
        auto synthUpperAllocated = host::ImageBuffer::allocate(panoDescriptor);
        auto synthLowerAllocated = host::ImageBuffer::allocate(panoDescriptor);
        auto legacySynthUpper = panostitchkit::Image::allocate(
            kWidth, kHeight, panostitchkit::PixelFormat::rgba8);
        auto legacySynthLower = panostitchkit::Image::allocate(
            kWidth, kHeight, panostitchkit::PixelFormat::rgba8);
        check(synthUpperAllocated && synthLowerAllocated &&
                  legacySynthUpper.ok() && legacySynthLower.ok(),
              "合成夹具：四块缓冲分配成功");
        if (synthUpperAllocated && synthLowerAllocated && legacySynthUpper.ok() &&
            legacySynthLower.ok()) {
            host::ImageBuffer synthUpper = std::move(synthUpperAllocated).value();
            host::ImageBuffer synthLower = std::move(synthLowerAllocated).value();
            panostitchkit::Image legacyUpper = std::move(legacySynthUpper).value();
            panostitchkit::Image legacyLower = std::move(legacySynthLower).value();
            // upper 覆盖上 2/3、lower 覆盖下 2/3，中间 1/3 是重叠带；边缘羽化，
            // 让 0.5 与 0.99 两个阈值落在不同的行上。
            const double upperEnd = static_cast<double>(kHeight) * 0.66;
            const double lowerBegin = static_cast<double>(kHeight) * 0.34;
            const double feather = static_cast<double>(kHeight) * 0.06;
            for (std::size_t y = 0; y < kHeight; ++y) {
                std::uint8_t* upperRow = synthUpper.row(y);
                std::uint8_t* lowerRow = synthLower.row(y);
                std::uint8_t* legacyUpperRow =
                    legacyUpper.pixels.data() + y * legacyUpper.row_stride;
                std::uint8_t* legacyLowerRow =
                    legacyLower.pixels.data() + y * legacyLower.row_stride;
                const double row = static_cast<double>(y) + 0.5;
                const double upperCoverage =
                    std::clamp((upperEnd - row) / feather, 0.0, 1.0);
                const double lowerCoverage =
                    std::clamp((row - lowerBegin) / feather, 0.0, 1.0);
                for (std::size_t x = 0; x < kWidth; ++x) {
                    const double longitude = 2.0 * 3.14159265358979 *
                                             static_cast<double>(x) /
                                             static_cast<double>(kWidth);
                    for (std::size_t channel = 0; channel < 3; ++channel) {
                        // 随经度平滑起伏，让每个块看到不同的景物；两路内容相同，
                        // 只差 12% 曝光——那正是增益场要解出来的量。
                        const double value = std::clamp(
                            118.0 + 52.0 * std::sin(longitude + 0.4 * row / 8.0) +
                                14.0 * static_cast<double>(channel),
                            0.0, 255.0);
                        const auto upperValue =
                            static_cast<std::uint8_t>(std::lround(value));
                        const auto lowerValue = static_cast<std::uint8_t>(
                            std::lround(value * 0.88));
                        upperRow[x * 4U + channel] = upperValue;
                        lowerRow[x * 4U + channel] = lowerValue;
                        legacyUpperRow[x * 4U + channel] = upperValue;
                        legacyLowerRow[x * 4U + channel] = lowerValue;
                    }
                    const auto upperAlpha = static_cast<std::uint8_t>(
                        std::lround(upperCoverage * 255.0));
                    const auto lowerAlpha = static_cast<std::uint8_t>(
                        std::lround(lowerCoverage * 255.0));
                    upperRow[x * 4U + 3U] = upperAlpha;
                    lowerRow[x * 4U + 3U] = lowerAlpha;
                    legacyUpperRow[x * 4U + 3U] = upperAlpha;
                    legacyLowerRow[x * 4U + 3U] = lowerAlpha;
                }
            }
            for (std::size_t blockCount : {std::size_t(64), std::size_t(8)}) {
                panostitchkit::DjiExposurePipelineOptions legacyOptions;
                legacyOptions.block_analysis.block_count = blockCount;
                recipe::ExposurePipelineOptions options;
                options.block_analysis.block_count = blockCount;
                auto want = panostitchkit::computeDjiExposureGainField(
                    legacyUpper.view(), legacyLower.view(), legacyOptions);
                auto got = recipe::computeExposureGainField(
                    synthUpper.span(), synthLower.span(), options);
                const std::string label =
                    "合成 warp 对 " + std::to_string(blockCount) + " 块";
                check(want.ok() == got.operator bool(), label + "：成败判断一致");
                if (want.ok() && got) {
                    check(sameGainField(want.value(), got.value()),
                          label + "：逐位相同");
                    bool nonUnit = false;
                    for (const auto& gain : got.value().upper) {
                        if (gain.y_gain != 1.0F) nonUnit = true;
                    }
                    check(nonUnit, label + "：解出了非单位增益");
                }
            }
            // 这组夹具也用来钉住 simpleStitchSeams 的补偿分支。
            panostitchkit::DjiSimpleStitchOptions legacyOptions;
            recipe::SimpleStitchOptions options;
            legacyOptions.compensate = true;
            options.compensate = true;
            auto want = panostitchkit::stitchDjiSimpleSeams(
                legacyUpper.view(), legacyLower.view(), legacyOptions);
            auto got = recipe::stitchSimpleSeams(synthUpper.span(),
                                                 synthLower.span(), options);
            check(want.ok() && got, "合成 warp 对：补偿拼接两侧都跑通");
            if (want.ok() && got) {
                check(sameBytes(want.value().seam, got.value().seam, kWidth,
                                kHeight, 4U),
                      "合成 warp 对：seam 逐字节相同");
            }
        }
    }

    // ---- simpleStitchSeams：四种开关组合 ----
    struct Switches {
        const char* name;
        bool runSunGlareHost;
        bool enableSunGlare;
        bool compensate;
    };
    const Switches switches[] = {
        {"无宿主前导 / 不补偿", false, false, false},
        {"有宿主前导 / 不补偿", true, false, false},
        {"有宿主前导 / 去眩光 / 不补偿", true, true, false},
        {"有宿主前导 / 补偿", true, false, true},
        {"无宿主前导 / 补偿", false, false, true},
    };
    std::vector<std::vector<std::uint8_t>> seamOutputs;
    for (const Switches& option : switches) {
        panostitchkit::DjiSimpleStitchOptions legacyOptions;
        recipe::SimpleStitchOptions options;
        legacyOptions.run_sun_glare_host = option.runSunGlareHost;
        legacyOptions.enable_sun_glare = option.enableSunGlare;
        legacyOptions.compensate = option.compensate;
        options.runSunGlareHost = option.runSunGlareHost;
        options.enableSunGlare = option.enableSunGlare;
        options.compensate = option.compensate;

        auto want = panostitchkit::stitchDjiSimpleSeams(
            warpedUpper.view(), warpedLower.view(), legacyOptions);
        auto got = recipe::stitchSimpleSeams(newUpper.span(), newLower.span(),
                                             options);
        check(want.ok() == got.operator bool(),
              std::string(option.name) + "：成败判断一致");
        if (!want.ok() || !got) continue;
        check(sameBytes(want.value().seam, got.value().seam, kWidth, kHeight, 4U),
              std::string(option.name) + "：seam 逐字节相同");
        check(want.value().compensated == got.value().compensated,
              std::string(option.name) + "：补偿标记一致");
        check(want.value().boundaries.imageL_last_valid_row ==
                      got.value().boundaries.firstImageLastValidRow &&
                  want.value().boundaries.imageR_first_valid_row ==
                      got.value().boundaries.secondImageFirstValidRow,
              std::string(option.name) + "：两条逐列边界一致");
        check(sameGainField(want.value().computed_exposure_gains,
                            got.value().computedExposureGains),
              std::string(option.name) + "：内部算出的增益场逐位相同");
        check(want.value().sun_glare_gamma.has_value() ==
                  got.value().sunGlareGamma.has_value(),
              std::string(option.name) + "：gamma 的有无一致");
        seamOutputs.push_back(got.value().seam.pixels);
    }
    // 非空性：补偿开与不开必须给出不同的图，否则整条补偿链是摆设。
    check(seamOutputs.size() == 5U, "五种开关组合都跑到了");
    if (seamOutputs.size() == 5U) {
        check(seamOutputs[1] != seamOutputs[3],
              "补偿确实改变了输出（同为有宿主前导）");
        check(seamOutputs[0] == seamOutputs[1],
              "去眩光未启用时，宿主前导对输出无影响");
    }

    // 调用方提供增益场时，不再内部计算。
    {
        auto legacyGains = panostitchkit::computeDjiExposureGainField(
            warpedUpper.view(), warpedLower.view(), {});
        auto gains = recipe::computeExposureGainField(newUpper.span(),
                                                      newLower.span(), {});
        check(legacyGains.ok() && gains, "夹具：外部增益场算出来了");
        if (legacyGains.ok() && gains) {
            panostitchkit::DjiSimpleStitchOptions legacyOptions;
            recipe::SimpleStitchOptions options;
            legacyOptions.exposure_gains = &legacyGains.value();
            options.exposureGains = &gains.value();
            auto want = panostitchkit::stitchDjiSimpleSeams(
                warpedUpper.view(), warpedLower.view(), legacyOptions);
            auto got = recipe::stitchSimpleSeams(newUpper.span(),
                                                 newLower.span(), options);
            check(want.ok() && got, "外部增益场：两侧都跑通");
            if (want.ok() && got) {
                check(sameBytes(want.value().seam, got.value().seam, kWidth,
                                kHeight, 4U),
                      "外部增益场：seam 逐字节相同");
                check(got.value().compensated, "外部增益场：补偿标记为真");
                check(got.value().computedExposureGains.upper.empty(),
                      "外部增益场：不再复制一份内部增益场");
            }
        }
    }

    // ---- 从鱼眼原图走完全程 ----
    {
        panostitchkit::DjiSimpleStitchOptions legacyOptions;
        recipe::SimpleStitchOptions options;
        legacyOptions.compensate = true;
        options.compensate = true;
        auto want = panostitchkit::stitchDualFisheyeSimpleDji(
            legacyMaster.view(), legacySlave.view(), legacyCalibration,
            legacyRemapOptions, panostitchkit::ViewHoldOptions{}, legacyOptions);
        auto got = recipe::stitchDualFisheyeSimple(
            newMaster.span(), newSlave.span(), calibration, remapOptions,
            recipe::ViewHoldOptions{}, options);
        check(want.ok() == got.operator bool(), "全程：成败判断一致");
        if (want.ok() && got) {
            check(sameBytes(want.value().panorama, got.value().panorama, kWidth,
                            kHeight, 4U),
                  "全程：全景逐字节相同");
            check(sameGainField(want.value().computed_exposure_gains,
                                got.value().computedExposureGains),
                  "全程：增益场逐位相同");
        }
    }

    // ---- 便捷入口的两条支路 ----
    {
        panostitchkit::BlendOptions legacyBlend;
        recipe::BlendOptions blend;
        auto want = panostitchkit::stitchDualFisheye(
            legacyMaster.view(), legacySlave.view(), legacyCalibration,
            legacyRemapOptions, panostitchkit::ViewHoldOptions{}, legacyBlend);
        auto got = recipe::stitchDualFisheye(
            newMaster.span(), newSlave.span(), calibration, remapOptions,
            recipe::ViewHoldOptions{}, blend);
        check(want.ok() == got.operator bool(), "便捷入口 RGBA：成败判断一致");
        if (want.ok() && got) {
            check(sameBytes(want.value(), got.value(), kWidth, kHeight, 4U),
                  "便捷入口 RGBA：逐字节相同（走 DJI 链）");
        }
    }
    {
        // RGB8：没有 alpha，退回"建表 + 直接融合"那条支路。
        auto legacyRgbAllocated = panostitchkit::Image::allocate(
            kSource, kSource, panostitchkit::PixelFormat::rgb8);
        pano::ImageDescriptor rgbDescriptor = sourceDescriptor;
        rgbDescriptor.channels = pano::ChannelOrder::rgb;
        auto newRgbAllocated = host::ImageBuffer::allocate(rgbDescriptor);
        check(legacyRgbAllocated.ok() && newRgbAllocated,
              "夹具：RGB8 源图分配成功");
        if (legacyRgbAllocated.ok() && newRgbAllocated) {
            panostitchkit::Image legacyRgb = std::move(legacyRgbAllocated).value();
            host::ImageBuffer newRgb = std::move(newRgbAllocated).value();
            for (std::size_t y = 0; y < kSource; ++y) {
                std::uint8_t* legacyRow =
                    legacyRgb.pixels.data() + y * legacyRgb.row_stride;
                std::uint8_t* newRow = newRgb.row(y);
                for (std::size_t x = 0; x < kSource * 3U; ++x) {
                    const auto value =
                        static_cast<std::uint8_t>((x * 19U + y * 37U + 5U) & 0xFFU);
                    legacyRow[x] = value;
                    newRow[x] = value;
                }
            }
            panostitchkit::BlendOptions legacyBlend;
            recipe::BlendOptions blend;
            auto want = panostitchkit::stitchDualFisheye(
                legacyRgb.view(), legacyRgb.view(), legacyCalibration,
                legacyRemapOptions, panostitchkit::ViewHoldOptions{}, legacyBlend);
            auto got = recipe::stitchDualFisheye(
                newRgb.span(), newRgb.span(), calibration, remapOptions,
                recipe::ViewHoldOptions{}, blend);
            check(want.ok() == got.operator bool(), "便捷入口 RGB：成败判断一致");
            if (want.ok() && got) {
                check(sameBytes(want.value(), got.value(), kWidth, kHeight, 3U),
                      "便捷入口 RGB：逐字节相同（走直接融合）");
            }
        }
    }

    // ---- RGBA16：永远走直接融合 ----
    {
        auto upper16Allocated = host::Rgba16Buffer::allocate(kSource, kSource);
        auto lower16Allocated = host::Rgba16Buffer::allocate(kSource, kSource);
        check(upper16Allocated && lower16Allocated, "夹具：RGBA16 源图分配成功");
        if (upper16Allocated && lower16Allocated) {
            host::Rgba16Buffer master16 = std::move(upper16Allocated).value();
            host::Rgba16Buffer slave16 = std::move(lower16Allocated).value();
            for (std::size_t y = 0; y < kSource; ++y) {
                const std::uint8_t* masterRow = newMaster.row(y);
                const std::uint8_t* slaveRow = newSlave.row(y);
                std::uint16_t* destinationMaster =
                    master16.pixels.data() + y * kSource * 4U;
                std::uint16_t* destinationSlave =
                    slave16.pixels.data() + y * kSource * 4U;
                for (std::size_t index = 0; index < kSource * 4U; ++index) {
                    destinationMaster[index] =
                        static_cast<std::uint16_t>(masterRow[index] * 257U);
                    destinationSlave[index] =
                        static_cast<std::uint16_t>(slaveRow[index] * 257U);
                }
            }
            panostitchkit::ConstRgba16ImageView legacyMaster16{
                master16.pixels.data(), kSource, kSource, kSource * 4U * 2U};
            panostitchkit::ConstRgba16ImageView legacySlave16{
                slave16.pixels.data(), kSource, kSource, kSource * 4U * 2U};
            panostitchkit::BlendOptions legacyBlend;
            recipe::BlendOptions blend;
            auto want = panostitchkit::stitchDualFisheyeRgba16(
                legacyMaster16, legacySlave16, legacyCalibration,
                legacyRemapOptions, panostitchkit::ViewHoldOptions{}, legacyBlend);
            auto got = recipe::stitchDualFisheyeRgba16(
                master16.view(), slave16.view(), calibration, remapOptions,
                recipe::ViewHoldOptions{}, blend);
            check(want.ok() == got.operator bool(), "RGBA16 全程：成败判断一致");
            if (want.ok() && got) {
                check(want.value().pixels == got.value().pixels,
                      "RGBA16 全程：逐位相同");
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
