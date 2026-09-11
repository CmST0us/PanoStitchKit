// 迁移等价性对照：host provider 的 RGBA16 warp 与旧的
// panostitchkit::warpDjiFlowAlignedPairRgba16 / warpAiProxy / 边界扫描。
//
// 纯 CPU，无平台依赖，两个平台都跑。
//
// 这条覆盖三个入口：传统 warp、AI 代理 warp、以及 warp 之后的 alpha 覆盖边界
// 扫描。三者共用同一套采样与量化，但边界规则不同——AI 那条有逐列的垂直位移
// 阈值、右边界单次环绕与 Y 越界透明，混用会在接缝上错开。

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "panostitchkit/flow.hpp"

#include "pano/platforms/host/rgba16_warp.hpp"

namespace {

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

// 内容必须有结构：常量图 warp 之后仍是常量图，逐位相等会平凡成立。
std::vector<std::uint16_t> makeImage(std::size_t width, std::size_t height,
                                     std::mt19937& rng, unsigned alphaBias) {
    std::vector<std::uint16_t> pixels(width * height * 4U);
    std::uniform_int_distribution<unsigned> noise(0, 2000);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t at = (y * width + x) * 4U;
            const unsigned stripe = ((x / 3U + y / 4U) % 2U) == 0U ? 55000U : 9000U;
            pixels[at + 0U] = static_cast<std::uint16_t>(x * 65535U / width);
            pixels[at + 1U] = static_cast<std::uint16_t>(y * 65535U / height);
            pixels[at + 2U] = static_cast<std::uint16_t>(stripe + noise(rng));
            // alpha 要跨过覆盖阈值，边界扫描才不是全 0 或全 height。
            pixels[at + 3U] = static_cast<std::uint16_t>(
                ((x + y + alphaBias) % 5U == 0U) ? 1000U : 64000U);
        }
    }
    return pixels;
}

// 位移不能全零：那样 warp 就是恒等，逐位相等会平凡成立。
panostitchkit::FlowField makeFlow(std::size_t width, std::size_t height,
                                  std::mt19937& rng) {
    panostitchkit::FlowField flow;
    flow.width = width;
    flow.height = height;
    flow.row_stride = width * 2U;
    flow.values.resize(width * height * 2U);
    std::uniform_real_distribution<float> jitter(-1.5F, 1.5F);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t at = (y * width + x) * 2U;
            flow.values[at] = 2.5F * std::sin(float(x) * 0.17F) + jitter(rng);
            flow.values[at + 1U] = 1.8F * std::cos(float(y) * 0.21F) + jitter(rng);
        }
    }
    return flow;
}

bool sameBits(const std::vector<std::uint16_t>& a,
              const std::vector<std::uint16_t>& b) {
    return a == b;
}

}  // namespace

int main() {
    namespace host = pano::platforms::host;
    std::mt19937 rng(0x52474241u);  // "RGBA"

    struct Case { std::size_t w, h; float scaleW, scaleH; };
    const Case cases[] = {
        {64, 48, 1.0F, 1.0F},
        {64, 48, 0.5F, 0.5F},
        {66, 34, 1.0F, 1.0F},
        {96, 24, 2.0F, 1.0F},
        {32, 64, 1.0F, 0.25F},
    };

    unsigned warped = 0;
    unsigned changed = 0;
    unsigned aiWarped = 0;
    unsigned boundariesScanned = 0;
    unsigned nonTrivialBoundaries = 0;

    for (unsigned index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        const Case& item = cases[index];
        const std::vector<std::uint16_t> upper = makeImage(item.w, item.h, rng, 0);
        const std::vector<std::uint16_t> lower = makeImage(item.w, item.h, rng, 2);
        const panostitchkit::FlowField flow = makeFlow(item.w, item.h, rng);
        const std::string tag = "case " + std::to_string(index);
        const std::size_t stride = item.w * 4U * sizeof(std::uint16_t);

        const panostitchkit::ConstRgba16ImageView legacyUpper{
            upper.data(), item.w, item.h, stride};
        const panostitchkit::ConstRgba16ImageView legacyLower{
            lower.data(), item.w, item.h, stride};
        const pano::Rgba16Span migratedUpper{upper.data(), item.w, item.h, stride};
        const pano::Rgba16Span migratedLower{lower.data(), item.w, item.h, stride};
        const host::FlowSpan migratedFlow{flow.values.data(), flow.width,
                                          flow.height, flow.row_stride};

        // ---- 传统 warp ----
        auto legacyWarp = panostitchkit::warpDjiFlowAlignedPairRgba16(
            legacyUpper, legacyLower, flow.view(),
            {item.scaleW, item.scaleH});
        auto migratedWarp = host::warpFlowAlignedPairRgba16(
            migratedUpper, migratedLower, migratedFlow,
            {item.scaleW, item.scaleH});
        check(legacyWarp.ok() == migratedWarp.operator bool(),
              tag + "：传统 warp 的成败判断一致");
        if (legacyWarp.ok() && migratedWarp) {
            ++warped;
            const bool sameUpper = sameBits(legacyWarp.value().upper.pixels,
                                            migratedWarp.value().upper.pixels);
            check(sameUpper, tag + "：传统 warp 的 upper 逐位相同");
            if (!sameUpper) {
                const auto& a = legacyWarp.value().upper.pixels;
                const auto& b = migratedWarp.value().upper.pixels;
                std::size_t differing = 0;
                std::size_t first = 0;
                for (std::size_t at = 0; at < a.size() && at < b.size(); ++at) {
                    if (a[at] != b[at]) {
                        if (differing == 0) first = at;
                        ++differing;
                    }
                }
                const std::size_t pixel = first / 4U;
                std::printf("      %zu / %zu 不同，首个在像素 (%zu,%zu) 通道 %zu："
                            "旧=%u 新=%u\n",
                            differing, a.size(), pixel % item.w, pixel / item.w,
                            first % 4U, a[first], b[first]);
            }
            check(sameBits(legacyWarp.value().lower.pixels,
                           migratedWarp.value().lower.pixels),
                  tag + "：传统 warp 的 lower 逐位相同");
            if (legacyWarp.value().upper.pixels != upper) ++changed;

            // ---- 边界扫描（作用在 warp 结果上）----
            auto legacyBounds = panostitchkit::updateDjiWarpedMaskBoundariesRgba16(
                legacyWarp.value().upper.view(), legacyWarp.value().lower.view(),
                0.5F);
            const pano::Rgba16Span warpedUpper = migratedWarp.value().upper.view();
            const pano::Rgba16Span warpedLower = migratedWarp.value().lower.view();
            auto migratedBounds =
                host::updateWarpedMaskBoundariesRgba16(warpedUpper, warpedLower, 0.5F);
            check(legacyBounds.ok() == migratedBounds.operator bool(),
                  tag + "：边界扫描的成败判断一致");
            if (legacyBounds.ok() && migratedBounds) {
                ++boundariesScanned;
                check(legacyBounds.value().imageL_last_valid_row ==
                          migratedBounds.value().firstImageLastValidRow,
                      tag + "：第一路的最后有效行一致");
                check(legacyBounds.value().imageR_first_valid_row ==
                          migratedBounds.value().secondImageFirstValidRow,
                      tag + "：第二路的首个有效行一致");
                // 边界必须真的有变化：全 0 或全 height 时比较是平凡的。
                const auto& rows = legacyBounds.value().imageL_last_valid_row;
                for (std::size_t at = 1; at < rows.size(); ++at) {
                    if (rows[at] != rows[0]) {
                        ++nonTrivialBoundaries;
                        break;
                    }
                }
            }
        }

        // ---- AI 代理 warp ----
        std::vector<float> thresholds(item.w);
        for (std::size_t at = 0; at < thresholds.size(); ++at) {
            thresholds[at] = 1.0F + 0.05F * float(at % 17U);
        }
        panostitchkit::DjiPisFlowAiResult legacyResult;
        legacyResult.alignment = flow;
        legacyResult.flow_thresholds = thresholds;
        legacyResult.filtered_vertical_alpha_edges = (index % 2U) == 1U;
        auto legacyAi = panostitchkit::warpDjiPisFlowAiAlignedPairRgba16(
            legacyUpper, legacyLower, legacyResult);
        auto migratedAi = host::warpAiProxyRgba16(
            migratedUpper, migratedLower, migratedFlow, thresholds, {},
            legacyResult.filtered_vertical_alpha_edges);
        check(legacyAi.ok() == migratedAi.operator bool(),
              tag + "：AI 代理 warp 的成败判断一致");
        if (legacyAi.ok() && migratedAi) {
            ++aiWarped;
            check(sameBits(legacyAi.value().upper.pixels,
                           migratedAi.value().upper.pixels),
                  tag + "：AI warp 的 upper 逐位相同");
            check(sameBits(legacyAi.value().lower.pixels,
                           migratedAi.value().lower.pixels),
                  tag + "：AI warp 的 lower 逐位相同");
        }
    }

    // 三条路径都必须真的走到过，而且 warp 确实改变了图像。
    check(warped == sizeof(cases) / sizeof(cases[0]), "所有用例的传统 warp 都成功");
    check(aiWarped == sizeof(cases) / sizeof(cases[0]), "所有用例的 AI warp 都成功");
    check(boundariesScanned > 0, "边界扫描真的跑过");
    check(changed > 0, "至少一条用例的 warp 结果与输入不同");
    check(nonTrivialBoundaries > 0,
          "至少一条用例的边界逐列有变化（否则边界比较是平凡的）");

    std::printf("\n拒绝路径\n");
    {
        const pano::Rgba16Span empty;
        const host::FlowSpan noFlow;
        check(!host::warpFlowAlignedPairRgba16(empty, empty, noFlow),
              "空输入被拒绝");
        check(!host::updateWarpedMaskBoundariesRgba16(empty, empty),
              "边界扫描的空输入被拒绝");
        const std::vector<std::uint16_t> pixels(16 * 8 * 4, 1000);
        const pano::Rgba16Span span{pixels.data(), 16, 8,
                                    16 * 4U * sizeof(std::uint16_t)};
        const std::vector<float> values(16 * 8 * 2, 0.0F);
        const host::FlowSpan flow{values.data(), 16, 8, 32};
        // 阈值数量少于图像宽度：AI 路径按列取阈值，少一个就会越界读。
        check(!host::warpAiProxyRgba16(span, span, flow, std::vector<float>(4)),
              "阈值数量不足被拒绝");
    }

    if (failures == 0) {
        std::printf("\n传统 warp、AI 代理 warp 与边界扫描各 %u / %u / %u 条用例"
                    "逐位相同\n", warped, aiWarped, boundariesScanned);
    } else {
        std::printf("\n共 %d 处不一致（只打印前 20 条）\n", failures);
    }
    return failures == 0 ? 0 : 1;
}
