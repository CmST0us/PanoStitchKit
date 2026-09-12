// 一条片段的逐帧补偿驱动。
//
// 这一层只有顺序与跨帧状态，算法都在别处、也都各自逐位对照过
// （`sdk.migration_compensation_pipeline`、`sdk.migration_column_compensation`）。
// 所以这里钉的是**状态**：
//
//   * 时域滤波第二帧才生效——只跑一帧等于没测那一段；
//   * 失败的一帧不推进状态；
//   * `reset()` 等价于重建；
//   * alpha 布局是片段级的，只建一次。

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "pano/recipes/studio1211/compensation_pipeline.hpp"

namespace {

namespace recipe = pano::recipes::studio1211;
namespace host = pano::platforms::host;
using namespace pano;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

// **必须是又宽又扁的条带。** extent 要大于 1，也就是 height < width × 0.152——这条
// 几何约束本身就说明输入是 DSP 统计条带，不是整幅全景。
constexpr std::size_t kWidth = 1920;
constexpr std::size_t kHeight = 240;

ImageDescriptor rgba8() {
    ImageDescriptor descriptor;
    descriptor.width = static_cast<std::uint32_t>(kWidth);
    descriptor.height = static_cast<std::uint32_t>(kHeight);
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 8;
    // `hasAlpha` 是独立字段，`channels == rgba` 不蕴含它。直方图采集读的是它。
    descriptor.hasAlpha = true;
    return descriptor;
}

// 两路看同一处景物、只差约 9% 曝光，再加一段结构性不一致的列。
//
// 那一段是必须的：其余列上块相似度全 ≥0.99，于是 64 个块全部可信，颜色统计的掩码
// 否决分支走不到——解出来的增益处处相同，"状态没换"就不可观测。
void paint(host::ImageBuffer& first, host::ImageBuffer& second, unsigned frame) {
    for (std::size_t y = 0; y < kHeight; ++y) {
        std::uint8_t* firstRow = first.row(y);
        std::uint8_t* secondRow = second.row(y);
        for (std::size_t x = 0; x < kWidth; ++x) {
            const double longitude =
                2.0 * 3.14159265358979 * static_cast<double>(x) /
                static_cast<double>(kWidth);
            const bool disagreeing = x >= kWidth / 8U && x < kWidth / 4U;
            for (std::size_t channel = 0; channel < 3U; ++channel) {
                const double base = std::clamp(
                    118.0 +
                        54.0 * std::sin(2.0 * longitude +
                                        0.03 * static_cast<double>(y) +
                                        0.4 * frame) +
                        12.0 * static_cast<double>(channel),
                    0.0, 255.0);
                const double secondBase =
                    disagreeing
                        ? std::clamp(240.0 - base * 0.6 +
                                         30.0 * std::cos(5.0 * longitude),
                                     0.0, 255.0)
                        : std::clamp(base * 0.91, 0.0, 255.0);
                firstRow[x * 4U + channel] =
                    static_cast<std::uint8_t>(std::lround(base));
                secondRow[x * 4U + channel] =
                    static_cast<std::uint8_t>(std::lround(secondBase));
            }
            // alpha 是覆盖掩码，**重叠率要超过 0.95**：不够时块可信度那一路完全
            // 走不到。
            const double row = static_cast<double>(y);
            const double firstCoverage = std::clamp(
                static_cast<double>(kHeight) * 0.99 - row, 0.0, 1.0);
            const double secondCoverage = std::clamp(
                row - static_cast<double>(kHeight) * 0.01, 0.0, 1.0);
            firstRow[x * 4U + 3U] =
                static_cast<std::uint8_t>(std::lround(firstCoverage * 255.0));
            secondRow[x * 4U + 3U] =
                static_cast<std::uint8_t>(std::lround(secondCoverage * 255.0));
        }
    }
}

bool sameStorage(const recipe::ColumnCompensationStorage& a,
                 const recipe::ColumnCompensationStorage& b) {
    if (a.factorWidth != b.factorWidth ||
        a.extAlphaHeight != b.extAlphaHeight) {
        return false;
    }
    for (unsigned plane = 0; plane < 6U; ++plane) {
        if (a.factors[plane] != b.factors[plane]) return false;
    }
    for (unsigned eye = 0; eye < 2U; ++eye) {
        if (a.gray[eye] != b.gray[eye] || a.alphas[eye] != b.alphas[eye]) {
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    std::printf("逐帧补偿驱动\n");

    auto created = recipe::CompensationFrameDriver::create(kWidth, kHeight);
    check(created.hasValue(),
          "建驱动" + (created ? std::string() : "：" + created.error().message()));
    if (!created) return 1;
    recipe::CompensationFrameDriver driver = std::move(created).value();
    check(driver.options().extent > 1.0F, "夹具几何让 extent 大于 1");
    check(!driver.alpha().caps[0].empty(), "片段级的 alpha 帽非空");
    check(driver.frameCount() == 0U, "还没推进");

    // ---- 几何不对时拒绝 ----
    {
        // 全景尺寸会让 extent ≤ 1。
        check(!recipe::CompensationFrameDriver::create(1920U, 960U),
              "extent ≤ 1 的几何被拒绝");
        check(!recipe::CompensationFrameDriver::create(0U, kHeight),
              "零宽被拒绝");
    }

    auto firstAllocated = host::ImageBuffer::allocate(rgba8());
    auto secondAllocated = host::ImageBuffer::allocate(rgba8());
    check(firstAllocated.hasValue() && secondAllocated.hasValue(), "夹具分配");
    if (!firstAllocated || !secondAllocated) return 1;
    host::ImageBuffer first = std::move(firstAllocated).value();
    host::ImageBuffer second = std::move(secondAllocated).value();

    // ---- 跑两帧：第二帧的结果要不同（时域滤波生效） ----
    paint(first, second, 0U);
    auto frame0 = driver.advance(first.span(), second.span());
    check(frame0.hasValue(),
          "第一帧" + (frame0 ? std::string() : "：" + frame0.error().message()));
    if (!frame0) return 1;
    check(driver.frameCount() == 1U, "推进了一帧");
    check(frame0.value().storage.view().validate().operator bool(),
          "第一帧的 view 通过契约校验");
    // 非空性：因子逐列变化，否则"状态没换"不可观测。
    {
        bool varies = false;
        for (const float value : frame0.value().storage.factors[0]) {
            if (value != frame0.value().storage.factors[0][0]) varies = true;
        }
        check(varies, "第一帧的因子逐列变化");
        check(frame0.value().storage.factorWidth == kWidth, "因子宽度是渲染宽度");
        check(frame0.value().storage.extAlphaHeight != 0, "alpha 帽高度非零");
    }

    // 交错的逐列增益也要真的出来：它是 AI 融合那一路的输入，而平面导出是柱面
    // 那一路的。两者长度不同（宽×4 对宽），恒等地混用会在别处才失败。
    {
        check(frame0.value().renderFactors[0].size() == kWidth * 4U &&
                  frame0.value().renderFactors[1].size() == kWidth * 4U,
              "两只眼的交错列增益都是宽×4");
        bool varies = false;
        for (const float value : frame0.value().renderFactors[0]) {
            if (value != frame0.value().renderFactors[0][0]) varies = true;
        }
        check(varies, "交错列增益逐列变化");
        // 非空性：两只眼的那两份不能是同一串数，否则"取了 render[0..1]"与
        // "取了同一个再复制一遍"分不开。
        check(frame0.value().renderFactors[0] != frame0.value().renderFactors[1],
              "两只眼的交错列增益不同");
    }

    paint(first, second, 1U);
    auto frame1 = driver.advance(first.span(), second.span());
    check(frame1.hasValue(), "第二帧");
    if (!frame1) return 1;
    check(!sameStorage(frame0.value().storage, frame1.value().storage),
          "两帧的结果不同");

    // **同一份图再跑一遍，结果与第二帧不同**——那说明跨帧状态真的参与了。
    auto frame2 = driver.advance(first.span(), second.span());
    check(frame2.hasValue(), "第三帧（与第二帧同一份图）");
    if (frame2) {
        check(!sameStorage(frame1.value().storage, frame2.value().storage),
              "同一份输入在不同历史下给出不同结果（跨帧状态真的参与）");
    }

    // ---- reset 等价于重建 ----
    {
        driver.reset();
        check(driver.frameCount() == 0U, "reset 清掉帧计数");
        paint(first, second, 0U);
        auto again = driver.advance(first.span(), second.span());
        check(again.hasValue(), "reset 之后还能跑");
        if (again) {
            check(sameStorage(frame0.value().storage, again.value().storage),
                  "reset 之后的第一帧与最初那一帧逐位相同");
        }
    }

    // ---- extentHeight 非零：alpha 帽按**它**算，不按 renderHeight ----
    //
    // `initializeCompensation` 的抬头写着「给了非零值只改 extent，**不改 DSP 几何**」，
    // 而 alpha 帽的长度是按 extent 与**那个**高度算的。用 renderHeight 会让帽长与
    // `buildColumnCompensation` 里那条对照不符——这一段就是让那件事可观测。
    {
        constexpr std::size_t kExtentHeight = 120;
        auto sized = recipe::CompensationFrameDriver::create(kWidth, kHeight,
                                                            kExtentHeight);
        check(sized.hasValue(),
              "带 extentHeight 的驱动" +
                  (sized ? std::string() : "：" + sized.error().message()));
        if (sized) {
            recipe::CompensationFrameDriver driverWithExtent =
                std::move(sized).value();
            // 帽长 = ceil((extent-1) × extentHeight)。用 renderHeight 会算出另一个
            // 数，而那时 `buildColumnCompensation` 的帽长对照就会拒绝。
            const float extraScale = driverWithExtent.options().extent - 1.0F;
            const auto expected = static_cast<std::size_t>(std::max(
                0.0F,
                std::ceil(extraScale * static_cast<float>(kExtentHeight))));
            check(driverWithExtent.alpha().caps[0].size() == expected,
                  "帽长按 extentHeight 算（" +
                      std::to_string(driverWithExtent.alpha().caps[0].size()) +
                      " vs " + std::to_string(expected) + "）");
            // 非空性：用 renderHeight 会算出**不同**的数。
            const auto wrong = static_cast<std::size_t>(std::max(
                0.0F, std::ceil(extraScale * static_cast<float>(kHeight))));
            check(expected != wrong,
                  "两种高度给出不同的帽长（这条断言不是空的）");
            paint(first, second, 0U);
            auto frame = driverWithExtent.advance(first.span(), second.span());
            check(frame.hasValue(),
                  "带 extentHeight 也跑得出" +
                      (frame ? std::string() : "：" + frame.error().message()));
            if (frame) {
                check(frame.value().storage.extAlphaHeight ==
                          static_cast<std::int32_t>(expected),
                      "结果里的帽高也是按 extentHeight 算的");
            }
        }
    }

    // ---- 失败的一帧不推进状态 ----
    //
    // 用两台并行的驱动比：单台上"没推进"与"推进了但下一帧刚好一样"分不开。
    {
        auto cleanCreated =
            recipe::CompensationFrameDriver::create(kWidth, kHeight);
        auto pokedCreated =
            recipe::CompensationFrameDriver::create(kWidth, kHeight);
        check(cleanCreated.hasValue() && pokedCreated.hasValue(), "建两台驱动");
        if (cleanCreated && pokedCreated) {
            recipe::CompensationFrameDriver clean =
                std::move(cleanCreated).value();
            recipe::CompensationFrameDriver poked =
                std::move(pokedCreated).value();
            paint(first, second, 0U);
            check(clean.advance(first.span(), second.span()).hasValue(),
                  "干净那台跑第一帧");
            check(poked.advance(first.span(), second.span()).hasValue(),
                  "被扰动那台跑第一帧");
            // 尺寸不符的一帧：分析那一步会如实拒绝。
            auto smallAllocated = host::ImageBuffer::allocate([] {
                ImageDescriptor descriptor = rgba8();
                descriptor.width = 960;
                return descriptor;
            }());
            check(smallAllocated.hasValue(), "小图分配");
            if (smallAllocated) {
                host::ImageBuffer small = std::move(smallAllocated).value();
                check(!poked.advance(small.span(), second.span()),
                      "尺寸不符的一帧被拒绝");
                check(poked.frameCount() == 1U, "被拒的一帧不计数");
            }
            paint(first, second, 1U);
            auto cleanSecond = clean.advance(first.span(), second.span());
            auto pokedSecond = poked.advance(first.span(), second.span());
            check(cleanSecond.hasValue() && pokedSecond.hasValue(),
                  "两台都跑第二帧");
            if (cleanSecond && pokedSecond) {
                check(sameStorage(cleanSecond.value().storage, pokedSecond.value().storage),
                      "失败没有污染跨帧状态");
            }
        }
    }

    if (failures == 0) {
        std::printf("  跨帧状态、失败回滚与 reset 都对上了\n");
    }
    return failures == 0 ? 0 : 1;
}
