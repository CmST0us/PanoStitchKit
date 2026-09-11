// 迁移等价性对照：已 warp 的两张全景图之间的融合。
//
// 与 `test_migration_panorama_remap.cpp` 覆盖的是**两件不同的事**。那边的边界
// 来自建表几何；这条路上的边界来自 warp 之后实际 alpha 覆盖的扫描，两者在补偿、
// 光流对齐之后会分叉。所以夹具必须用真实 warp 出来的 alpha，而不是常数 255——
// 常数 alpha 会让每一列的边界都停在默认值，逐列分支一次都走不到。
//
// 用例覆盖：五种线性模式逐字节、两个覆盖阈值（0.5 与补偿后的 0.99）、
// 标量增益、以及 multiband 的"组合取代融合"对照。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "panostitchkit/flow.hpp"
#include "panostitchkit/stitcher.hpp"

#include "pano/platforms/host/image16.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/studio1211/multiband.hpp"
#include "pano/recipes/studio1211/panorama_remap.hpp"
#include "pano/recipes/studio1211/warped_blend.hpp"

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

// 焦距要让两眼真的重叠，否则 warp 出来的两张图各自有效区不相交，融合分支形同虚设。
//
// 参数按**源图尺寸**给，不能照抄 1920 的工厂值：f-theta 下半视场角是
// (宽/2)/f，拿 1920 的焦距配 96 的源图，半角只剩 0.09 rad，两眼各自只覆盖
// 一小块，重叠区是空的。
//
// 两眼的 yaw/roll 故意取不同值——真实的两颗镜头各有自己的外参。相同外参会让
// 有效区边界沿经度完全一致，逐列边界退化成一个常数，而融合的逐列分支正是按
// 那两条边界走的。
void fillCalibration(double pitch, double yaw, double roll, std::size_t source,
                     panostitchkit::FactoryLensCalibration& legacy) {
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
}

bool sameBytes(const panostitchkit::Image& want, const host::ImageBuffer& got,
               std::size_t width, std::size_t height) {
    for (std::size_t y = 0; y < height; ++y) {
        if (std::memcmp(want.pixels.data() + y * want.row_stride,
                        got.pixels.data() + y * got.rowStride, width * 4U) != 0) {
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    std::printf("warp 后融合的迁移对照\n");

    constexpr std::size_t kSource = 96;
    constexpr std::size_t kWidth = 96;
    constexpr std::size_t kHeight = 48;

    panostitchkit::PanoramaCalibration legacyCalibration;
    fillCalibration(0.0, 1.25, -0.75, kSource, legacyCalibration.master);
    fillCalibration(180.0, -2.10, 1.60, kSource, legacyCalibration.slave);

    panostitchkit::RemapOptions remapOptions;
    remapOptions.output_width = kWidth;
    remapOptions.output_height = kHeight;
    // **重叠区要比 [0.35H, 0.65H] 宽。** novelLinearShrink 正是把过渡带收进那个
    // 窗口，重叠区本来就在窗口内的话它是个空操作，与 novelLinear 给出同一幅图——
    // 用产品默认的 0.35/0.65 时就是这样，那条曲线等于没测。
    remapOptions.master_overlap_begin = 0.20;
    remapOptions.master_overlap_end = 0.80;
    auto remap = panostitchkit::buildPanoramaRemap(
        legacyCalibration, kSource, kSource, kSource, kSource, remapOptions,
        panostitchkit::ViewHoldOptions{});
    check(remap.ok(), "夹具：remap 表建起来了");
    if (!remap.ok()) {
        std::printf("\n%d 处不一致\n", failures);
        return 1;
    }

    // 源图填成高对比的花纹。平坦的源图会让两路融合结果趋同，权重算错也看不出来。
    auto masterAllocated =
        panostitchkit::Image::allocate(kSource, kSource, panostitchkit::PixelFormat::rgba8);
    auto slaveAllocated =
        panostitchkit::Image::allocate(kSource, kSource, panostitchkit::PixelFormat::rgba8);
    check(masterAllocated.ok() && slaveAllocated.ok(), "夹具：两眼源图分配成功");
    if (!masterAllocated.ok() || !slaveAllocated.ok()) {
        std::printf("\n%d 处不一致\n", failures);
        return 1;
    }
    panostitchkit::Image legacyMaster = std::move(masterAllocated).value();
    panostitchkit::Image legacySlave = std::move(slaveAllocated).value();
    for (std::size_t y = 0; y < kSource; ++y) {
        std::uint8_t* masterRow = legacyMaster.pixels.data() + y * legacyMaster.row_stride;
        std::uint8_t* slaveRow = legacySlave.pixels.data() + y * legacySlave.row_stride;
        for (std::size_t x = 0; x < kSource * 4U; ++x) {
            masterRow[x] = static_cast<std::uint8_t>((x * 31U + y * 17U + 7U) & 0xFFU);
            slaveRow[x] = static_cast<std::uint8_t>((x * 53U + y * 29U + 19U) & 0xFFU);
        }
        // **alpha 必须是满值。** 它在 warp 之后是覆盖掩码，扫描靠它定逐列边界；
        // 让花纹写进 alpha 的话每一列都会在第一行就撞上低 alpha，两条边界一起
        // 退化，逐列分支一次都走不到——第一版就是这么写的。
        for (std::size_t x = 0; x < kSource; ++x) {
            masterRow[x * 4U + 3U] = 255U;
            slaveRow[x * 4U + 3U] = 255U;
        }
    }

    auto warped = panostitchkit::renderPanoramaRemapViews(
        legacyMaster.view(), legacySlave.view(), remap.value());
    check(warped.ok(), "夹具：两眼 warp 到全景域");
    if (!warped.ok()) {
        std::printf("\n%d 处不一致\n", failures);
        return 1;
    }
    const panostitchkit::Image& upper = warped.value().upper;
    const panostitchkit::Image& lower = warped.value().lower;

    // 新侧的同一块像素。warp 结果直接复制过来：这个测试要对照的是**融合**，
    // warp 本身已在 remap 对照里逐字节验过。
    pano::ImageDescriptor descriptor;
    descriptor.width = kWidth;
    descriptor.height = kHeight;
    descriptor.sample = pano::SampleType::unorm8;
    descriptor.channels = pano::ChannelOrder::rgba;
    auto upperAllocated = host::ImageBuffer::allocate(descriptor);
    auto lowerAllocated = host::ImageBuffer::allocate(descriptor);
    check(upperAllocated && lowerAllocated, "夹具：新侧缓冲分配成功");
    if (!upperAllocated || !lowerAllocated) {
        std::printf("\n%d 处不一致\n", failures);
        return 1;
    }
    host::ImageBuffer newUpper = std::move(upperAllocated).value();
    host::ImageBuffer newLower = std::move(lowerAllocated).value();
    for (std::size_t y = 0; y < kHeight; ++y) {
        std::memcpy(newUpper.row(y), upper.pixels.data() + y * upper.row_stride,
                    kWidth * 4U);
        std::memcpy(newLower.row(y), lower.pixels.data() + y * lower.row_stride,
                    kWidth * 4U);
    }

    struct Threshold {
        const char* name;
        float value;
    };
    const Threshold thresholds[] = {{"未补偿 0.5", 0.5F}, {"补偿后 0.99", 0.99F}};

    for (const Threshold& threshold : thresholds) {
        auto legacyBoundaries = panostitchkit::updateDjiWarpedMaskBoundaries(
            upper.view(), lower.view(), threshold.value);
        check(legacyBoundaries.ok(),
              std::string(threshold.name) + "：旧的 alpha 扫描跑通");
        if (!legacyBoundaries.ok()) continue;

        // —— 非空性：边界必须逐列不同，否则下面的逐列分支没被测到 ——
        {
            std::set<std::int32_t> distinctUpper(
                legacyBoundaries.value().imageL_last_valid_row.begin(),
                legacyBoundaries.value().imageL_last_valid_row.end());
            std::set<std::int32_t> distinctLower(
                legacyBoundaries.value().imageR_first_valid_row.begin(),
                legacyBoundaries.value().imageR_first_valid_row.end());
            check(distinctUpper.size() >= 3U && distinctLower.size() >= 3U,
                  std::string(threshold.name) +
                      "：两条边界逐列都有至少三个不同取值");
            bool overlapping = false;
            for (std::size_t x = 0; x < kWidth; ++x) {
                if (legacyBoundaries.value().imageR_first_valid_row[x] <
                    legacyBoundaries.value().imageL_last_valid_row[x]) {
                    overlapping = true;
                }
            }
            check(overlapping,
                  std::string(threshold.name) + "：存在真正的重叠列");
        }

        host::WarpedMaskBoundaries boundaries;
        boundaries.firstImageLastValidRow =
            legacyBoundaries.value().imageL_last_valid_row;
        boundaries.secondImageFirstValidRow =
            legacyBoundaries.value().imageR_first_valid_row;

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
        // 两条不同的输出必须真的不同：所有模式都给出同一幅图的话，"逐字节相同"
        // 只证明了两边都算了同一件事，没证明模式被区分。
        std::vector<std::vector<std::uint8_t>> distinctOutputs;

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
                for (std::size_t x = 0; x < kWidth; ++x) {
                    const auto seam = static_cast<std::int32_t>(10 + (x % 20));
                    legacyBlend.seam_y.push_back(seam);
                    blend.seamRow.push_back(seam);
                }
            }
            auto want = panostitchkit::blendDjiWarpedPanorama(
                upper.view(), lower.view(), legacyBoundaries.value(), legacyBlend);
            auto got = recipe::blendWarpedPanorama(newUpper.span(), newLower.span(),
                                                   boundaries, blend);
            const std::string label =
                std::string(threshold.name) + " / " + mode.name;
            check(want.ok() == got.operator bool(), label + "：成败判断一致");
            if (want.ok() && got) {
                check(sameBytes(want.value(), got.value(), kWidth, kHeight),
                      label + "：融合结果逐字节相同");
                distinctOutputs.push_back(got.value().pixels);
            }
        }
        {
            for (std::size_t a = 0; a < distinctOutputs.size(); ++a) {
                for (std::size_t b = a + 1; b < distinctOutputs.size(); ++b) {
                    if (distinctOutputs[a] == distinctOutputs[b]) {
                        std::printf("    [DIAG] %s 与 %s 相同\n", modes[a].name,
                                    modes[b].name);
                    }
                }
            }
            std::set<std::vector<std::uint8_t>> unique(distinctOutputs.begin(),
                                                       distinctOutputs.end());
            check(unique.size() == distinctOutputs.size(),
                  std::string(threshold.name) + "：五种模式给出五幅不同的图");
        }

        // —— multiband：组合 vs 旧的融合实现 ——
        //
        // 旧实现在 multiband 之前先对两路施加标量增益。新路径把那一步显式化成
        // applyScalarGain()，算法本身仍用 multiband.hpp 里早就迁好的入口。
        //
        // 两档增益都要测：1.0 那档走的是旧实现**跳过** applyScalarColorGain 的分支，
        // 组合路径却照调不误——它证明了那个调用在 1.0 时是恒等。
        {
            const double gainPairs[][2] = {{1.0, 1.0}, {0.85, 1.15}};
            for (const auto& pair : gainPairs) {
                const std::string label = std::string(threshold.name) + " / 增益 " +
                                          std::to_string(pair[0]);
                panostitchkit::BlendOptions legacyBlend;
                legacyBlend.mode = panostitchkit::BlendMode::multiband_low_high;
                legacyBlend.multiband_step = 2;
                legacyBlend.slave_gain = pair[0];
                legacyBlend.master_gain = pair[1];
                auto want = panostitchkit::blendDjiWarpedPanorama(
                    upper.view(), lower.view(), legacyBoundaries.value(), legacyBlend);
                check(want.ok(), label + "：旧的 multiband 跑通");

                auto gainedUpper = recipe::applyScalarGain(newUpper.span(), pair[0]);
                auto gainedLower = recipe::applyScalarGain(newLower.span(), pair[1]);
                check(gainedUpper && gainedLower, label + "：两路标量增益跑通");
                if (want.ok() && gainedUpper && gainedLower) {
                    auto blended = recipe::blendMultiBandLowHigh(
                        gainedUpper.value().span(), gainedLower.value().span(),
                        boundaries.firstImageLastValidRow,
                        boundaries.secondImageFirstValidRow);
                    check(blended.operator bool(),
                          label + "：组合路径的 multiband 跑通");
                    if (blended) {
                        check(sameBytes(want.value(), blended.value(), kWidth, kHeight),
                              label + "：multiband 的组合路径与旧实现逐字节相同");
                    }
                }
            }
        }

        // —— 拒绝路径 ——
        {
            recipe::BlendOptions unsupported;
            unsupported.mode = recipe::BlendMode::multibandLowHigh;
            check(!recipe::blendWarpedPanorama(newUpper.span(), newLower.span(),
                                               boundaries, unsupported),
                  std::string(threshold.name) + "：multiband 模式被拒绝");
            recipe::BlendOptions missingSeam;
            missingSeam.mode = recipe::BlendMode::seamLinear;
            check(!recipe::blendWarpedPanorama(newUpper.span(), newLower.span(),
                                               boundaries, missingSeam),
                  std::string(threshold.name) + "：seamLinear 缺接缝行被拒绝");
            recipe::BlendOptions negative;
            negative.slaveGain = -1.0;
            check(!recipe::blendWarpedPanorama(newUpper.span(), newLower.span(),
                                               boundaries, negative),
                  std::string(threshold.name) + "：负增益被拒绝");
            host::WarpedMaskBoundaries truncated = boundaries;
            truncated.firstImageLastValidRow.pop_back();
            check(!recipe::blendWarpedPanorama(newUpper.span(), newLower.span(),
                                               truncated, recipe::BlendOptions{}),
                  std::string(threshold.name) + "：边界长度不足被拒绝");
        }
    }

    // —— 标量增益 ——
    //
    // 旧的 applyScalarColorGain 在 stitcher.cpp 的匿名命名空间里，测试够不到，
    // 所以这里**没有**直接的逐字节对照。它靠上面的 multiband 组合间接验证：那条
    // 对照的两路增益是 0.85 / 1.15，旧实现内部正是用 applyScalarColorGain 施加的。
    //
    // 唯一还需单独钉住的是 gain == 1.0 必须是**恒等**：旧实现在增益为 1 时直接跳过
    // 调用，而组合路径总是调。不恒等的话两边就在那一档分叉——上面的 1.0 档对照
    // 就是为此存在的。
    {
        check(!recipe::applyScalarGain(newUpper.span(), -1.0), "负增益被拒绝");
        auto identity = recipe::applyScalarGain(newUpper.span(), 1.0);
        check(identity.operator bool(), "增益 1.0 跑通");
        if (identity) {
            check(std::memcmp(identity.value().pixels.data(), newUpper.pixels.data(),
                              newUpper.pixels.size()) == 0,
                  "增益 1.0 是恒等");
        }
    }

    // —— RGBA16：同一条逻辑，独立的量化上限 ——
    {
        auto want16Upper = host::Rgba16Buffer::allocate(kWidth, kHeight);
        auto want16Lower = host::Rgba16Buffer::allocate(kWidth, kHeight);
        check(want16Upper && want16Lower, "夹具：RGBA16 缓冲分配成功");
        if (want16Upper && want16Lower) {
            host::Rgba16Buffer up = std::move(want16Upper).value();
            host::Rgba16Buffer low = std::move(want16Lower).value();
            // 由 8 位的 warp 结果放大，保留同样的 alpha 覆盖形状。
            for (std::size_t y = 0; y < kHeight; ++y) {
                const std::uint8_t* sourceUpper = newUpper.row(y);
                const std::uint8_t* sourceLower = newLower.row(y);
                std::uint16_t* destinationUpper =
                    up.pixels.data() + y * kWidth * 4U;
                std::uint16_t* destinationLower =
                    low.pixels.data() + y * kWidth * 4U;
                for (std::size_t index = 0; index < kWidth * 4U; ++index) {
                    destinationUpper[index] =
                        static_cast<std::uint16_t>(sourceUpper[index] * 257U);
                    destinationLower[index] =
                        static_cast<std::uint16_t>(sourceLower[index] * 257U);
                }
            }
            auto legacyBoundaries = panostitchkit::updateDjiWarpedMaskBoundaries(
                upper.view(), lower.view(), 0.99F);
            check(legacyBoundaries.ok(), "RGBA16 夹具：边界扫描跑通");
            if (legacyBoundaries.ok()) {
                host::WarpedMaskBoundaries boundaries;
                boundaries.firstImageLastValidRow =
                    legacyBoundaries.value().imageL_last_valid_row;
                boundaries.secondImageFirstValidRow =
                    legacyBoundaries.value().imageR_first_valid_row;
                panostitchkit::ConstRgba16ImageView legacyUp{
                    up.pixels.data(), kWidth, kHeight, kWidth * 4U * 2U};
                panostitchkit::ConstRgba16ImageView legacyLow{
                    low.pixels.data(), kWidth, kHeight, kWidth * 4U * 2U};
                struct ModePair {
                    const char* name;
                    panostitchkit::BlendMode legacy;
                    recipe::BlendMode migrated;
                };
                const ModePair modes[] = {
                    {"16 位 novelLinear", panostitchkit::BlendMode::novel_linear,
                     recipe::BlendMode::novelLinear},
                    {"16 位 novelLinearShrink",
                     panostitchkit::BlendMode::novel_linear_shrink,
                     recipe::BlendMode::novelLinearShrink},
                    {"16 位 seamLinear", panostitchkit::BlendMode::seam_linear,
                     recipe::BlendMode::seamLinear},
                    {"16 位 equalWeights", panostitchkit::BlendMode::equal_weights,
                     recipe::BlendMode::equalWeights},
                    {"16 位 equalWeightsWithMask",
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
                        for (std::size_t x = 0; x < kWidth; ++x) {
                            const auto seam = static_cast<std::int32_t>(10 + (x % 20));
                            legacyBlend.seam_y.push_back(seam);
                            blend.seamRow.push_back(seam);
                        }
                    }
                    auto want = panostitchkit::blendDjiWarpedPanoramaRgba16(
                        legacyUp, legacyLow, legacyBoundaries.value(), legacyBlend);
                    auto got = recipe::blendWarpedPanoramaRgba16(
                        up.view(), low.view(), boundaries, blend);
                    check(want.ok() == got.operator bool(),
                          std::string(mode.name) + "：成败判断一致");
                    if (want.ok() && got) {
                        check(want.value().pixels == got.value().pixels,
                              std::string(mode.name) + "：融合结果逐位相同");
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
