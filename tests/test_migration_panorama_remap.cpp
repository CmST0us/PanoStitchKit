// 迁移等价性对照：全景 remap 表。
//
// 这是拼接几何的核心：每个输出像素的两眼源坐标、有效位、融合权重，以及逐列的
// 有效行边界。表错了不会报错，只会让接缝挪位或两眼错位。
//
// 用例覆盖三件必须分开的事：重叠区两条边界（只 master / 只 slave / 两者都有）、
// 逐列边界的**两个相反搜索方向**、以及两轮权重（只 master 的先填 1.0，两眼都有
// 的等整列扫完再填）。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/dng_metadata.hpp"
#include "panostitchkit/stitcher.hpp"

#include "pano/recipes/studio1211/multiband.hpp"
#include "pano/recipes/studio1211/panorama_remap.hpp"
#include "pano/platforms/host/image16.hpp"
#include "pano/platforms/host/image_view.hpp"

namespace {

namespace recipe = pano::recipes::studio1211;

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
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

// 一颗接近真实 OQ101 的鱼眼标定。两眼的 pitch 差 180 度。
void fillCalibration(double pitch, std::uint8_t radialCount,
                     panostitchkit::FactoryLensCalibration& legacy,
                     recipe::LensCalibration& migrated) {
    // f-theta 下 r = f·θ，所以 θ_max = (宽/2) / f。要覆盖约 200° 视场
    // （半角 ~1.75 rad），1920 宽的鱼眼焦距要在 550 上下。取 1180 的话半角只有
    // 0.81 rad ≈ 47°，两眼根本不重叠——第一版就是这么写的，于是"两眼都有效"
    // 的点数是 0，第二轮权重一次都没走到。
    legacy.fx = 548.0;
    legacy.fy = 548.5;
    legacy.cx = 959.5;
    legacy.cy = 959.5;
    legacy.radial_count = radialCount;
    legacy.tangential_count = 2;
    legacy.image_width = 1920;
    legacy.image_height = 1920;
    legacy.pitch = pitch;
    legacy.yaw = 1.25;
    legacy.roll = -0.75;
    const double radial[5] = {-0.021, 0.0037, -0.00042, 5.5e-5, -3.1e-6};
    const double tangential[2] = {1.2e-4, -8.0e-5};
    for (int index = 0; index < 5; ++index) legacy.radial[index] = radial[index];
    // **尾部填非零。** radialCount 说只有五项有效，后五个槽在真实记录里通常是零
    // 填充——但夹具不该依赖那一点：填零时"只取前 count 项"与"全取十项"得到同样的
    // 多项式，那条边界就测不出来了。
    for (int index = 0; index < 2; ++index) {
        legacy.tangential[index] = tangential[index];
    }
    for (int index = 5; index < 10; ++index) {
        legacy.radial[index] = 0.017 * double(index);
    }

    migrated.fx = legacy.fx;
    migrated.fy = legacy.fy;
    migrated.cx = legacy.cx;
    migrated.cy = legacy.cy;
    migrated.radialCount = radialCount;
    migrated.tangentialCount = 2;
    migrated.imageWidth = 1920;
    migrated.imageHeight = 1920;
    migrated.pitch = pitch;
    migrated.yaw = legacy.yaw;
    migrated.roll = legacy.roll;
    for (int index = 0; index < 5; ++index) migrated.radial[index] = radial[index];
    for (int index = 0; index < 2; ++index) {
        migrated.tangential[index] = tangential[index];
    }
    for (int index = 5; index < 10; ++index) {
        migrated.radial[index] = 0.017 * double(index);
    }
}

}  // namespace

int main() {
    std::printf("全景 remap 表的迁移对照\n");

    struct Case {
        const char* name;
        // 有效的径向系数个数。**必须有小于 5 的用例**：projectFTheta 自己就把
        // 系数截到前五项，所以 count == 5 时"按 count 截断"与"全取十项"结果相同，
        // 那条截断就测不出来。count == 3 才能区分。
        std::uint8_t radialCount;
        std::size_t outputWidth;
        std::size_t outputHeight;
        double overlapBegin;
        double overlapEnd;
        std::size_t viewHoldSamples;  // 0 表示不启用
    };
    const Case cases[] = {
        {"默认重叠区", 5, 128, 64, 0.35, 0.65, 0},
        {"径向系数只有三项", 3, 128, 64, 0.35, 0.65, 0},
        // 重叠区收紧到几乎没有：两眼都有效的像素极少，第二轮权重几乎不参与。
        {"极窄重叠区", 5, 128, 64, 0.49, 0.51, 0},
        // 重叠区放到全幅：每个像素都两眼有效，第二轮权重全参与。
        {"全幅重叠区", 5, 96, 48, 0.0, 1.0, 0},
        {"启用 ViewHold", 5, 128, 64, 0.35, 0.65, 9},
        // 非对称长宽比。
        {"长宽比 3:1", 5, 96, 32, 0.35, 0.65, 0},
        // 边界**恰好**落在某一行的 vertical 上：高 64 时第 31 行是 31.5/64 =
        // 0.4921875。不这么挑的话 `>=` 与 `>` 永远走同一支，那条边界就测不出来。
        {"边界恰好落在行上", 5, 64, 64, 0.4921875, 0.5078125, 0},
    };

    std::size_t pointsCompared = 0;
    std::size_t bothValid = 0;
    std::size_t masterOnly = 0;
    std::size_t slaveOnly = 0;
    std::size_t neitherValid = 0;
    std::size_t weightedPoints = 0;

    panostitchkit::PanoramaCalibration legacyCalibration;
    recipe::DualLensCalibration calibration;
    for (const Case& item : cases) {
        fillCalibration(0.0, item.radialCount, legacyCalibration.master,
                        calibration.master);
        fillCalibration(180.0, item.radialCount, legacyCalibration.slave,
                        calibration.slave);
        panostitchkit::RemapOptions legacyOptions;
        legacyOptions.output_width = item.outputWidth;
        legacyOptions.output_height = item.outputHeight;
        legacyOptions.master_overlap_begin = item.overlapBegin;
        legacyOptions.master_overlap_end = item.overlapEnd;
        recipe::RemapOptions options;
        options.outputWidth = item.outputWidth;
        options.outputHeight = item.outputHeight;
        options.masterOverlapBegin = item.overlapBegin;
        options.masterOverlapEnd = item.overlapEnd;

        panostitchkit::ViewHoldOptions legacyViewHold;
        recipe::ViewHoldOptions viewHold;
        if (item.viewHoldSamples != 0U) {
            legacyViewHold.enabled = true;
            viewHold.enabled = true;
            const auto quaternion = [](unsigned seed) {
                const auto noise = [&](unsigned salt) {
                    unsigned h = seed * 374761393U + salt * 668265263U;
                    h = (h ^ (h >> 13)) * 1274126177U;
                    return double(h % 20001U) / 10000.0 - 1.0;
                };
                return pano::Quaternion{noise(1U), noise(2U), noise(3U),
                                        noise(4U) + 1.5};
            };
            const pano::Quaternion reference = quaternion(101U);
            const pano::Quaternion panoramaToImu = quaternion(202U);
            legacyViewHold.reference_imu_to_world = {reference.x, reference.y,
                                                     reference.z, reference.w};
            legacyViewHold.panorama_to_imu = {panoramaToImu.x, panoramaToImu.y,
                                              panoramaToImu.z, panoramaToImu.w};
            viewHold.referenceImuToWorld = reference;
            viewHold.panoramaToImu = panoramaToImu;
            for (std::size_t index = 0; index < item.viewHoldSamples; ++index) {
                const pano::Quaternion sample = quaternion(300U + unsigned(index));
                legacyViewHold.current_imu_to_world.push_back(
                    {sample.x, sample.y, sample.z, sample.w});
                viewHold.currentImuToWorld.push_back(sample);
            }
        }

        auto want = panostitchkit::buildPanoramaRemap(
            legacyCalibration, 1920, 1920, 1920, 1920, legacyOptions, legacyViewHold);
        auto got = recipe::buildPanoramaRemap(calibration, 1920, 1920, 1920, 1920,
                                              options, viewHold);
        check(want.ok() == got.operator bool(),
              std::string(item.name) + "：成败判断一致");
        if (!want.ok() || !got) {
            if (!want.ok()) {
                std::printf("      旧实现：%s\n", want.status().message.c_str());
            }
            continue;
        }
        const auto& a = want.value();
        const auto& b = got.value();
        check(a.output_width == b.outputWidth && a.output_height == b.outputHeight &&
                  a.master_width == b.masterWidth && a.slave_width == b.slaveWidth,
              std::string(item.name) + "：尺寸一致");
        check(a.points.size() == b.points.size(),
              std::string(item.name) + "：点数一致");
        if (a.points.size() != b.points.size()) continue;

        bool identical = true;
        for (std::size_t index = 0; index < b.points.size(); ++index) {
            const auto& p = a.points[index];
            const auto& q = b.points[index];
            if (p.valid != q.valid || !sameFloat(p.master_x, q.masterX) ||
                !sameFloat(p.master_y, q.masterY) ||
                !sameFloat(p.slave_x, q.slaveX) ||
                !sameFloat(p.slave_y, q.slaveY) ||
                !sameFloat(p.master_weight, q.masterWeight)) {
                identical = false;
            }
            ++pointsCompared;
            if (q.valid == (recipe::kMasterValid | recipe::kSlaveValid)) {
                ++bothValid;
                if (q.masterWeight > 0.0F && q.masterWeight < 1.0F) ++weightedPoints;
            } else if (q.valid == recipe::kMasterValid) {
                ++masterOnly;
            } else if (q.valid == recipe::kSlaveValid) {
                ++slaveOnly;
            } else {
                ++neitherValid;
            }
        }
        check(identical, std::string(item.name) + "：每个点逐位相同");
        check(a.imageL_last_valid_row == b.slaveLastValidRow,
              std::string(item.name) + "：slave 的逐列末行一致");
        check(a.imageR_first_valid_row == b.masterFirstValidRow,
              std::string(item.name) + "：master 的逐列首行一致");
    }

    // 非空洞性：四种有效性组合都要出现，且第二轮权重要真的算过中间值——
    // 否则"逐位相同"可能只覆盖了权重恒为 0 或 1 的平凡情形。
    check(pointsCompared > 30000U, "比较覆盖了足够多的点");
    check(bothValid > 0U && masterOnly > 0U && slaveOnly > 0U,
          "两眼都有效、只有 master、只有 slave 三种情形都出现了");
    check(weightedPoints > 100U, "第二轮权重算出过 (0, 1) 之间的中间值");
    std::printf("    两眼都有效 %zu、只 master %zu、只 slave %zu、都无效 %zu\n",
                bothValid, masterOnly, slaveOnly, neitherValid);

    // ---- 两条 warp 入口 ----
    //
    // 用最后一组用例留下的 remap 表。源图填成有结构的图案：平坦图上双线性采样
    // 的差异无从显现。
    {
        auto lastRemap = recipe::buildPanoramaRemap(calibration, 64, 64, 64, 64,
                                                    recipe::RemapOptions{64, 32, 0.35,
                                                                         0.65},
                                                    recipe::ViewHoldOptions{});
        check(lastRemap.operator bool(), "为 warp 对照重建一张小尺寸 remap 表");
        panostitchkit::RemapOptions legacySmall;
        legacySmall.output_width = 64;
        legacySmall.output_height = 32;
        auto legacyRemap = panostitchkit::buildPanoramaRemap(
            legacyCalibration, 64, 64, 64, 64, legacySmall,
            panostitchkit::ViewHoldOptions{});
        check(legacyRemap.ok(), "旧实现也建出了同一张表");

        if (lastRemap && legacyRemap.ok()) {
            // 8 位
            pano::ImageDescriptor descriptor;
            descriptor.width = 64;
            descriptor.height = 64;
            descriptor.sample = pano::SampleType::unorm8;
            descriptor.channels = pano::ChannelOrder::rgba;
            auto masterBuffer = pano::platforms::host::ImageBuffer::allocate(descriptor);
            auto slaveBuffer = pano::platforms::host::ImageBuffer::allocate(descriptor);
            check(masterBuffer.operator bool() && slaveBuffer.operator bool(),
                  "分配 8 位两眼源图");
            if (masterBuffer && slaveBuffer) {
                auto m8 = std::move(masterBuffer).value();
                auto s8 = std::move(slaveBuffer).value();
                for (std::size_t index = 0; index < m8.pixels.size(); ++index) {
                    m8.pixels[index] = static_cast<std::uint8_t>((index * 31U + 7U) & 0xFFU);
                    s8.pixels[index] = static_cast<std::uint8_t>((index * 53U + 19U) & 0xFFU);
                }
                panostitchkit::Image legacyMaster8;
                panostitchkit::Image legacySlave8;
                auto lm = panostitchkit::Image::allocate(64, 64,
                                                         panostitchkit::PixelFormat::rgba8);
                auto ls = panostitchkit::Image::allocate(64, 64,
                                                         panostitchkit::PixelFormat::rgba8);
                if (lm.ok() && ls.ok()) {
                    legacyMaster8 = std::move(lm).value();
                    legacySlave8 = std::move(ls).value();
                    for (std::size_t y = 0; y < 64; ++y) {
                        std::memcpy(legacyMaster8.pixels.data() + y * legacyMaster8.row_stride,
                                    m8.pixels.data() + y * m8.rowStride, 64U * 4U);
                        std::memcpy(legacySlave8.pixels.data() + y * legacySlave8.row_stride,
                                    s8.pixels.data() + y * s8.rowStride, 64U * 4U);
                    }
                    auto wantWarp = panostitchkit::renderPanoramaRemapViews(
                        legacyMaster8.view(), legacySlave8.view(), legacyRemap.value());
                    auto gotWarp = recipe::renderRemapViews(m8.span(), s8.span(),
                                                            lastRemap.value());
                    check(wantWarp.ok() && gotWarp.operator bool(), "两条 8 位 warp 都成功");
                    if (wantWarp.ok() && gotWarp) {
                        bool same = true;
                        for (std::size_t y = 0; y < 32; ++y) {
                            if (std::memcmp(wantWarp.value().upper.pixels.data() +
                                                y * wantWarp.value().upper.row_stride,
                                            gotWarp.value().upper.pixels.data() +
                                                y * gotWarp.value().upper.rowStride,
                                            64U * 4U) != 0 ||
                                std::memcmp(wantWarp.value().lower.pixels.data() +
                                                y * wantWarp.value().lower.row_stride,
                                            gotWarp.value().lower.pixels.data() +
                                                y * gotWarp.value().lower.rowStride,
                                            64U * 4U) != 0) {
                                same = false;
                            }
                        }
                        check(same, "8 位 warp 的 upper/lower 逐字节相同");
                    }
                }
            }

            // 16 位
            auto m16a = pano::platforms::host::Rgba16Buffer::allocate(64, 64);
            auto s16a = pano::platforms::host::Rgba16Buffer::allocate(64, 64);
            auto lm16 = panostitchkit::Rgba16Image::allocate(64, 64);
            auto ls16 = panostitchkit::Rgba16Image::allocate(64, 64);
            if (m16a && s16a && lm16.ok() && ls16.ok()) {
                auto m16 = std::move(m16a).value();
                auto s16 = std::move(s16a).value();
                auto legacyMaster16 = std::move(lm16).value();
                auto legacySlave16 = std::move(ls16).value();
                for (std::size_t index = 0; index < m16.pixels.size(); ++index) {
                    m16.pixels[index] = static_cast<std::uint16_t>((index * 7919U + 13U) & 0xFFFFU);
                    s16.pixels[index] = static_cast<std::uint16_t>((index * 6607U + 29U) & 0xFFFFU);
                }
                std::memcpy(legacyMaster16.pixels.data(), m16.pixels.data(),
                            m16.pixels.size() * sizeof(std::uint16_t));
                std::memcpy(legacySlave16.pixels.data(), s16.pixels.data(),
                            s16.pixels.size() * sizeof(std::uint16_t));
                auto want16 = panostitchkit::renderPanoramaRemapViewsRgba16(
                    legacyMaster16.view(), legacySlave16.view(), legacyRemap.value());
                auto got16 = recipe::renderRemapViewsRgba16(m16.view(), s16.view(),
                                                            lastRemap.value());
                check(want16.ok() && got16.operator bool(), "两条 16 位 warp 都成功");
                if (want16.ok() && got16) {
                    check(want16.value().upper.pixels == got16.value().upper.pixels &&
                              want16.value().lower.pixels == got16.value().lower.pixels,
                          "16 位 warp 的 upper/lower 逐位相同");
                }
            }
        }
    }

    // ---- 16 位融合 ----
    //
    // 五种线性模式各比一遍。equalWeightsWithMask 的 alpha 规则来自 metallib 探针，
    // 与其余四种的"有效像素 alpha 固定满值"完全不同，必须单独覆盖。
    {
        auto remapResult = recipe::buildPanoramaRemap(
            calibration, 64, 64, 64, 64, recipe::RemapOptions{64, 32, 0.35, 0.65},
            recipe::ViewHoldOptions{});
        panostitchkit::RemapOptions legacySmall;
        legacySmall.output_width = 64;
        legacySmall.output_height = 32;
        auto legacyRemapResult = panostitchkit::buildPanoramaRemap(
            legacyCalibration, 64, 64, 64, 64, legacySmall,
            panostitchkit::ViewHoldOptions{});
        auto m16a = pano::platforms::host::Rgba16Buffer::allocate(64, 64);
        auto s16a = pano::platforms::host::Rgba16Buffer::allocate(64, 64);
        auto lm16 = panostitchkit::Rgba16Image::allocate(64, 64);
        auto ls16 = panostitchkit::Rgba16Image::allocate(64, 64);
        check(remapResult.operator bool() && legacyRemapResult.ok() && m16a && s16a &&
                  lm16.ok() && ls16.ok(),
              "融合对照的夹具都建起来了");
        if (remapResult && legacyRemapResult.ok() && m16a && s16a && lm16.ok() &&
            ls16.ok()) {
            auto m16 = std::move(m16a).value();
            auto s16 = std::move(s16a).value();
            auto legacyMaster = std::move(lm16).value();
            auto legacySlave = std::move(ls16).value();
            for (std::size_t index = 0; index < m16.pixels.size(); ++index) {
                // alpha 通道也要有变化：equalWeightsWithMask 拿它当权重。
                m16.pixels[index] = static_cast<std::uint16_t>((index * 7919U + 13U) & 0xFFFFU);
                s16.pixels[index] = static_cast<std::uint16_t>((index * 6607U + 29U) & 0xFFFFU);
            }
            std::memcpy(legacyMaster.pixels.data(), m16.pixels.data(),
                        m16.pixels.size() * sizeof(std::uint16_t));
            std::memcpy(legacySlave.pixels.data(), s16.pixels.data(),
                        s16.pixels.size() * sizeof(std::uint16_t));

            struct ModePair {
                const char* name;
                panostitchkit::BlendMode legacy;
                recipe::BlendMode migrated;
            };
            const ModePair modes[] = {
                {"novelLinear", panostitchkit::BlendMode::novel_linear,
                 recipe::BlendMode::novelLinear},
                {"novelLinearShrink", panostitchkit::BlendMode::novel_linear_shrink,
                 recipe::BlendMode::novelLinearShrink},
                {"seamLinear", panostitchkit::BlendMode::seam_linear,
                 recipe::BlendMode::seamLinear},
                {"equalWeights", panostitchkit::BlendMode::equal_weights,
                 recipe::BlendMode::equalWeights},
                {"equalWeightsWithMask",
                 panostitchkit::BlendMode::equal_weights_with_mask,
                 recipe::BlendMode::equalWeightsWithMask},
            };
            for (const ModePair& mode : modes) {
                panostitchkit::BlendOptions legacyBlend;
                recipe::BlendOptions blend;
                legacyBlend.mode = mode.legacy;
                blend.mode = mode.migrated;
                // 增益取非 1：恒等增益测不出它有没有被乘进去。
                legacyBlend.master_gain = 1.15;
                legacyBlend.slave_gain = 0.85;
                blend.masterGain = 1.15;
                blend.slaveGain = 0.85;
                if (mode.migrated == recipe::BlendMode::seamLinear) {
                    for (std::size_t x = 0; x < 64; ++x) {
                        const auto seam = static_cast<std::int32_t>(8 + (x % 16));
                        legacyBlend.seam_y.push_back(seam);
                        blend.seamRow.push_back(seam);
                    }
                }
                auto want = panostitchkit::applyPanoramaRemapRgba16(
                    legacyMaster.view(), legacySlave.view(), legacyRemapResult.value(),
                    legacyBlend);
                auto got = recipe::blendRemapRgba16(m16.view(), s16.view(),
                                                    remapResult.value(), blend);
                check(want.ok() == got.operator bool(),
                      std::string(mode.name) + "：成败判断一致");
                if (want.ok() && got) {
                    check(want.value().pixels == got.value().pixels,
                          std::string(mode.name) + "：融合结果逐位相同");
                }
            }

            // multiband 必须被**拒绝**，而不是悄悄退化成线性。
            {
                recipe::BlendOptions unsupported;
                unsupported.mode = recipe::BlendMode::multibandLowHigh;
                check(!recipe::blendRemapRgba16(m16.view(), s16.view(),
                                                remapResult.value(), unsupported),
                      "multiband 模式在 RGBA16 通路被拒绝");
            }
            {
                recipe::BlendOptions negative;
                negative.masterGain = -1.0;
                check(!recipe::blendRemapRgba16(m16.view(), s16.view(),
                                                remapResult.value(), negative),
                      "负增益被拒绝");
            }
            {
                recipe::BlendOptions missingSeam;
                missingSeam.mode = recipe::BlendMode::seamLinear;
                check(!recipe::blendRemapRgba16(m16.view(), s16.view(),
                                                remapResult.value(), missingSeam),
                      "seamLinear 缺 seam 行坐标被拒绝");
            }
        }
    }

    // ---- 8 位：线性融合逐位对照，multiband 证明"组合取代融合" ----
    //
    // 旧的 applyPanoramaRemap 把编排与算法缝在一个三百行的函数里。新实现把它拆成
    // 两步：renderRemapViews() warp，再交给 multiband.hpp 里**早就迁好**的融合。
    // 这里证明那条组合路径与旧的融合实现逐字节相同——与 Metal fused、DMA-BUF
    // PanoRect 是同一种验证。
    {
        auto remapResult = recipe::buildPanoramaRemap(
            calibration, 64, 64, 64, 64, recipe::RemapOptions{64, 32, 0.35, 0.65},
            recipe::ViewHoldOptions{});
        panostitchkit::RemapOptions legacySmall;
        legacySmall.output_width = 64;
        legacySmall.output_height = 32;
        auto legacyRemapResult = panostitchkit::buildPanoramaRemap(
            legacyCalibration, 64, 64, 64, 64, legacySmall,
            panostitchkit::ViewHoldOptions{});
        pano::ImageDescriptor descriptor;
        descriptor.width = 64;
        descriptor.height = 64;
        descriptor.sample = pano::SampleType::unorm8;
        descriptor.channels = pano::ChannelOrder::rgba;
        auto ma = pano::platforms::host::ImageBuffer::allocate(descriptor);
        auto sa = pano::platforms::host::ImageBuffer::allocate(descriptor);
        auto lma = panostitchkit::Image::allocate(64, 64,
                                                  panostitchkit::PixelFormat::rgba8);
        auto lsa = panostitchkit::Image::allocate(64, 64,
                                                  panostitchkit::PixelFormat::rgba8);
        check(remapResult.operator bool() && legacyRemapResult.ok() && ma && sa &&
                  lma.ok() && lsa.ok(),
              "8 位融合对照的夹具都建起来了");
        if (remapResult && legacyRemapResult.ok() && ma && sa && lma.ok() && lsa.ok()) {
            auto m8 = std::move(ma).value();
            auto s8 = std::move(sa).value();
            auto legacyMaster = std::move(lma).value();
            auto legacySlave = std::move(lsa).value();
            for (std::size_t index = 0; index < m8.pixels.size(); ++index) {
                m8.pixels[index] = static_cast<std::uint8_t>((index * 31U + 7U) & 0xFFU);
                s8.pixels[index] = static_cast<std::uint8_t>((index * 53U + 19U) & 0xFFU);
            }
            for (std::size_t y = 0; y < 64; ++y) {
                std::memcpy(legacyMaster.pixels.data() + y * legacyMaster.row_stride,
                            m8.pixels.data() + y * m8.rowStride, 64U * 4U);
                std::memcpy(legacySlave.pixels.data() + y * legacySlave.row_stride,
                            s8.pixels.data() + y * s8.rowStride, 64U * 4U);
            }

            struct ModePair {
                const char* name;
                panostitchkit::BlendMode legacy;
                recipe::BlendMode migrated;
            };
            const ModePair modes[] = {
                {"8 位 novelLinear", panostitchkit::BlendMode::novel_linear,
                 recipe::BlendMode::novelLinear},
                {"8 位 novelLinearShrink",
                 panostitchkit::BlendMode::novel_linear_shrink,
                 recipe::BlendMode::novelLinearShrink},
                {"8 位 seamLinear", panostitchkit::BlendMode::seam_linear,
                 recipe::BlendMode::seamLinear},
                {"8 位 equalWeights", panostitchkit::BlendMode::equal_weights,
                 recipe::BlendMode::equalWeights},
                {"8 位 equalWeightsWithMask",
                 panostitchkit::BlendMode::equal_weights_with_mask,
                 recipe::BlendMode::equalWeightsWithMask},
            };
            for (const ModePair& mode : modes) {
                panostitchkit::BlendOptions legacyBlend;
                recipe::BlendOptions blend;
                legacyBlend.mode = mode.legacy;
                blend.mode = mode.migrated;
                legacyBlend.master_gain = 1.15;
                legacyBlend.slave_gain = 0.85;
                blend.masterGain = 1.15;
                blend.slaveGain = 0.85;
                if (mode.migrated == recipe::BlendMode::seamLinear) {
                    for (std::size_t x = 0; x < 64; ++x) {
                        const auto seam = static_cast<std::int32_t>(8 + (x % 16));
                        legacyBlend.seam_y.push_back(seam);
                        blend.seamRow.push_back(seam);
                    }
                }
                auto want = panostitchkit::applyPanoramaRemap(
                    legacyMaster.view(), legacySlave.view(), legacyRemapResult.value(),
                    legacyBlend);
                auto got = recipe::blendRemap(m8.span(), s8.span(),
                                              remapResult.value(), blend);
                check(want.ok() == got.operator bool(),
                      std::string(mode.name) + "：成败判断一致");
                if (want.ok() && got) {
                    bool same = true;
                    for (std::size_t y = 0; y < 32; ++y) {
                        if (std::memcmp(want.value().pixels.data() +
                                            y * want.value().row_stride,
                                        got.value().pixels.data() +
                                            y * got.value().rowStride,
                                        64U * 4U) != 0) {
                            same = false;
                        }
                    }
                    check(same, std::string(mode.name) + "：融合结果逐字节相同");
                }
            }

            // —— multiband：组合 vs 旧的融合实现 ——
            {
                panostitchkit::BlendOptions legacyBlend;
                legacyBlend.mode = panostitchkit::BlendMode::multiband_low_high;
                legacyBlend.multiband_step = 2;
                auto want = panostitchkit::applyPanoramaRemap(
                    legacyMaster.view(), legacySlave.view(), legacyRemapResult.value(),
                    legacyBlend);
                check(want.ok(), "旧的 multiband 融合跑通");
                auto warped = recipe::renderRemapViews(m8.span(), s8.span(),
                                                       remapResult.value());
                check(warped.operator bool(), "组合路径的 warp 跑通");
                if (want.ok() && warped) {
                    auto blended = recipe::blendMultiBandLowHigh(
                        warped.value().upper.span(), warped.value().lower.span(),
                        remapResult.value().slaveLastValidRow,
                        remapResult.value().masterFirstValidRow);
                    check(blended.operator bool(), "组合路径的 multiband 融合跑通");
                    if (blended) {
                        bool same = true;
                        for (std::size_t y = 0; y < 32; ++y) {
                            if (std::memcmp(want.value().pixels.data() +
                                                y * want.value().row_stride,
                                            blended.value().pixels.data() +
                                                y * blended.value().rowStride,
                                            64U * 4U) != 0) {
                                same = false;
                            }
                        }
                        check(same,
                              "multiband：warp + 已迁融合的组合与旧实现逐字节相同");
                    }
                }
            }
        }
    }

    // 拒绝路径。用最后一组用例留下的标定。
    {
        recipe::RemapOptions bad;
        bad.outputWidth = 16;
        bad.outputHeight = 16;
        bad.masterOverlapBegin = 0.7;
        bad.masterOverlapEnd = 0.3;
        check(!recipe::buildPanoramaRemap(calibration, 1920, 1920, 1920, 1920, bad,
                                          recipe::ViewHoldOptions{}),
              "begin >= end 被拒绝");
    }
    {
        recipe::DualLensCalibration broken = calibration;
        broken.master.fx = 0.0;
        recipe::RemapOptions options;
        options.outputWidth = 16;
        options.outputHeight = 16;
        check(!recipe::buildPanoramaRemap(broken, 1920, 1920, 1920, 1920, options,
                                          recipe::ViewHoldOptions{}),
              "焦距为零被拒绝");
    }

    if (failures == 0) {
        std::printf("    %zu 个点逐位相同\n\n全部一致\n", pointsCompared);
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
