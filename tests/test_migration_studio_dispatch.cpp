// 迁移等价性对照：产品配置解析与 seam 几何。
//
// 全是确定性的纯函数，所以这里**穷举**：拼接类型扫一遍越界值、版本字符串扫
// 白名单内外、掩码扫全部 256 个取值。几何那边扫半幅尺寸与五个比例的笛卡尔积。
//
// 之所以值得穷举：seam 几何的每一步舍入方式都不同——最近偶数、远离零、向下
// 取整轮流出现，中间量还在 float 与 double 之间来回切。这类差异只在特定比例上
// 露出来，抽样测不到。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "panostitchkit/stitcher.hpp"

#include "pano/recipes/studio1211/studio_dispatch.hpp"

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

}  // namespace

int main() {
    std::printf("产品配置解析与 seam 几何的迁移对照\n");

    // ---- 两条 selector 的映射 ----
    std::set<recipe::StudioStitchType> seenSync;
    std::set<recipe::StudioStitchType> seenWhole;
    for (std::int32_t type = -3; type <= 8; ++type) {
        const auto wantSync = static_cast<std::int32_t>(
            panostitchkit::resolveDjiStudioStitchType(type));
        const auto gotSync =
            static_cast<std::int32_t>(recipe::resolveStitchType(type));
        check(wantSync == gotSync,
              "同步 selector 映射 stitchType=" + std::to_string(type));
        const auto wantWhole = static_cast<std::int32_t>(
            panostitchkit::resolveDjiStudioWholeImageStitchType(type));
        const auto gotWhole =
            static_cast<std::int32_t>(recipe::resolveWholeImageStitchType(type));
        check(wantWhole == gotWhole,
              "整图 selector 映射 stitchType=" + std::to_string(type));
        seenSync.insert(recipe::resolveStitchType(type));
        seenWhole.insert(recipe::resolveWholeImageStitchType(type));
    }
    // 非空性：两条映射的 fallback 方向不同，这正是它们不能合并的原因。
    check(recipe::resolveStitchType(5) == recipe::StudioStitchType::simple,
          "同步 selector 把 5 退到 simple");
    check(recipe::resolveWholeImageStitchType(5) == recipe::StudioStitchType::raw,
          "整图 selector 认得 5 是 raw");
    check(recipe::resolveStitchType(99) == recipe::StudioStitchType::simple &&
              recipe::resolveWholeImageStitchType(99) ==
                  recipe::StudioStitchType::dynamicFlow,
          "两条 selector 对未知值退到不同的类型");
    check(seenSync.size() == 5U && seenWhole.size() == 6U,
          "扫描覆盖到了两条映射的全部出口");

    // ---- 设备类型 ----
    const std::string_view versions[] = {"10.2.0", "53.0.0", "10.1.0", "00.1.0",
                                         "",       "10.2.1", "unknown"};
    std::set<std::int32_t> seenDevice;
    for (std::string_view version : versions) {
        const auto want = static_cast<std::int32_t>(
            panostitchkit::resolveDjiStudioDeviceType(version));
        const auto got =
            static_cast<std::int32_t>(recipe::resolveDeviceType(version));
        check(want == got,
              "设备类型映射 \"" + std::string(version) + "\"");
        seenDevice.insert(got);
    }
    check(seenDevice.size() == 3U, "设备类型的三个出口都被覆盖到");

    // ---- 并行开关：掩码穷举 ----
    std::set<bool> seenParallel;
    for (std::int32_t type = -1; type <= 6; ++type) {
        for (std::string_view version : versions) {
            for (bool highPrecision : {false, true}) {
                for (bool enable : {false, true}) {
                    for (int mask = 0; mask < 256; ++mask) {
                        const auto maskValue = static_cast<std::uint8_t>(mask);
                        const bool want =
                            panostitchkit::isDjiStudioParallelStitchingEnabled(
                                type, version, highPrecision, enable, maskValue);
                        const bool got = recipe::isParallelStitchingEnabled(
                            type, version, highPrecision, enable, maskValue);
                        if (want != got) {
                            check(false,
                                  "并行开关 type=" + std::to_string(type) +
                                      " version=" + std::string(version) +
                                      " hp=" + std::to_string(highPrecision) +
                                      " enable=" + std::to_string(enable) +
                                      " mask=" + std::to_string(mask));
                        }
                        seenParallel.insert(got);
                    }
                }
            }
        }
    }
    check(seenParallel.size() == 2U, "并行开关两个取值都出现过");

    // ---- seam 几何 ----
    //
    // 半幅尺寸要含**能命中半偶数点**的值：nearestEven 是"最近偶数尺寸、半偶数点
    // 远离零"，写成 2*lround(v/2) 会在那些点上差 2，而只扫整数尺寸是看不出来的。
    const double halfSizes[] = {1.0,    2.5,    10.0,   31.5,  64.0,
                                100.0,  512.0,  960.0,  1024.0, 1920.5,
                                2731.0, 4096.0};
    const float overlapRatios[] = {0.038F, 0.05F, 0.1F, 0.25F, 0.5F};
    const float highPrecisionRatios[] = {0.2F, 0.125F, 0.33F};
    const float innerRatios[] = {0.1F, 0.2F, 0.35F};
    struct CropPair {
        float top;
        float bottom;
    };
    const CropPair crops[] = {{1.0F, 1.0F},  {1.0F, 2.0F},  {3.0F, 1.0F},
                              {2.0F, 3.0F},  {1.5F, 1.5F},  {4.0F, 4.0F}};

    std::size_t compared = 0;
    std::set<std::size_t> distinctCoreHeights;
    bool sawAiWide = false;
    bool sawAsymmetricCore = false;
    for (double halfSize : halfSizes) {
        for (std::int32_t stitchType : {0, 1, 2, 3, 4, 5}) {
            for (bool highPrecision : {false, true}) {
                for (float overlap : overlapRatios) {
                    for (float precisionRatio : highPrecisionRatios) {
                        for (float inner : innerRatios) {
                            for (const CropPair& crop : crops) {
                                panostitchkit::DjiStudioSeamGeometryOptions
                                    legacyOptions;
                                legacyOptions.half_size = halfSize;
                                legacyOptions.stitch_type = stitchType;
                                legacyOptions.high_precision = highPrecision;
                                legacyOptions.seam_overlap_ratio = overlap;
                                legacyOptions.high_precision_ratio = precisionRatio;
                                legacyOptions.ai_crop_ratio_top = crop.top;
                                legacyOptions.ai_crop_ratio_bottom = crop.bottom;
                                legacyOptions.ai_inner_ratio = inner;

                                recipe::SeamGeometryOptions options;
                                options.halfSize = halfSize;
                                options.stitchType = stitchType;
                                options.highPrecision = highPrecision;
                                options.seamOverlapRatio = overlap;
                                options.highPrecisionRatio = precisionRatio;
                                options.aiCropRatioTop = crop.top;
                                options.aiCropRatioBottom = crop.bottom;
                                options.aiInnerRatio = inner;

                                auto want =
                                    panostitchkit::calculateDjiStudioSeamGeometry(
                                        legacyOptions);
                                auto got = recipe::calculateSeamGeometry(options);
                                ++compared;
                                if (want.ok() != static_cast<bool>(got)) {
                                    check(false,
                                          "seam 几何成败判断 halfSize=" +
                                              std::to_string(halfSize) +
                                              " type=" + std::to_string(stitchType));
                                    continue;
                                }
                                if (!want.ok()) continue;
                                if (want.value().width != got.value().width ||
                                    want.value().extracted_height !=
                                        got.value().extractedHeight ||
                                    want.value().core_height !=
                                        got.value().coreHeight ||
                                    want.value().uses_ai_wide_height !=
                                        got.value().usesAiWideHeight) {
                                    check(false,
                                          "seam 几何 halfSize=" +
                                              std::to_string(halfSize) +
                                              " type=" + std::to_string(stitchType) +
                                              " hp=" + std::to_string(highPrecision) +
                                              " crop=" + std::to_string(crop.top) +
                                              "/" + std::to_string(crop.bottom));
                                }
                                distinctCoreHeights.insert(got.value().coreHeight);
                                if (got.value().usesAiWideHeight) sawAiWide = true;
                                if (got.value().usesAiWideHeight &&
                                    got.value().coreHeight !=
                                        got.value().extractedHeight) {
                                    sawAsymmetricCore = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    check(compared > 5000U, "seam 几何扫了足够多的组合");
    check(distinctCoreHeights.size() > 20U,
          "seam 几何解出了足够多不同的高度（不是常数）");
    check(sawAiWide, "扫描走到了 AI 的 Hwide 分支");
    check(sawAsymmetricCore,
          "扫描走到了裁切不对称、内部 H 与 Hwide 不同的组合");

    // ---- 拒绝路径 ----
    {
        recipe::SeamGeometryOptions options;
        options.halfSize = 0.0;
        check(!recipe::calculateSeamGeometry(options), "半幅尺寸为零被拒绝");
        options.halfSize = 512.0;
        options.seamOverlapRatio = 0.0F;
        check(!recipe::calculateSeamGeometry(options), "重叠比例为零被拒绝");
        options.seamOverlapRatio = 0.038F;
        options.aiInnerRatio = -0.1F;
        check(!recipe::calculateSeamGeometry(options), "负的 inner 比例被拒绝");
        options.aiInnerRatio = 0.1F;
        options.stitchType = 3;
        options.aiCropRatioTop = 0.5F;
        check(!recipe::calculateSeamGeometry(options),
              "截断后小于 1 的 top 比例被拒绝");
    }

    if (failures == 0) {
        std::printf("    %zu 组几何逐位相同\n\n全部一致\n", compared);
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
