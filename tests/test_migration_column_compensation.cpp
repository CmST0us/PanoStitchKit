// 迁移等价性对照：一帧补偿求解结果 → 七张逐列补偿表。
//
// 这一层只有映射，没有运算，但它是整条 CPST 链上最容易错的一环：求解结果的六个
// 平面是「左 Y/Cr/Cb，右 Y/Cr/Cb」，`cylinder_cpst` 的槽位是「factor00、
// factor01、alpha、mean_gray、三张边缘」，中间还夹着一个从 extent 推出来的
// alpha 帽长度。GLES 适配那侧已经错过一次（mean_gray 绑成 edgeFactor00，板子上
// 32768 个半字里 7166 个不同），所以这里把映射钉到旧实现自己的输出上。
//
// **做法**：跑旧实现的产品入口 `DjiAiCompensationAnalyzer::processForRender`，
// 它同时给出分析结果与它自己组装的 `cylinder_cpst`。把**它自己的**分析结果喂给
// 新的 `buildColumnCompensation`，再打包成七张表、按 host 适配拆表的顺序拆回来，
// 要求与旧的 `cylinder_cpst` 逐位相同。这样比的是映射，与两边的分析是否一致无关
// ——那一段由 `sdk.migration_compensation_pipeline` 负责。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/edge_compensation.hpp"
#include "panostitchkit/image.hpp"

#include "pano/recipes/studio1211/compensation_pipeline.hpp"
#include "pano/recipes/studio1211/compensation_tables.hpp"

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

bool sameFloats(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t index = 0; index < a.size(); ++index) {
        if (!sameFloat(a[index], b[index])) return false;
    }
    return true;
}

// **扁条带。** extent 要大于 1，也就是 height < width × 0.152；这里的 height
// 是分析器的重叠高度。1920×240 → extent ≈ 1.216。拿全景尺寸来跑会在构造那一步
// 就被拒，整个对照只剩拒绝路径。
constexpr std::size_t kWidth = 1920U;
constexpr std::size_t kHeight = 240U;

// `DjiAiCompensationAnalyzer::initialize` 里那条 ROI 算式。
std::size_t roiHeight(std::size_t height) {
    return static_cast<std::size_t>(
        static_cast<std::uint32_t>(static_cast<float>(height) *
                                   0.3802083432674408F) &
        ~static_cast<std::uint32_t>(1));
}

void paint(std::uint8_t* firstRow, std::uint8_t* secondRow, std::size_t x,
           std::size_t y, unsigned frame) {
    const double longitude =
        2.0 * 3.14159265358979 * static_cast<double>(x) /
        static_cast<double>(kWidth);
    // 一段两路结构性不一致的列：否则 64 个块全部可信，颜色统计的掩码否决分支
    // 走不到，解出来的增益处处相同，"映射接错了"就不可观测。
    const bool disagreeing = x >= kWidth / 8U && x < kWidth / 4U;
    for (std::size_t channel = 0; channel < 3U; ++channel) {
        const double base = std::clamp(
            118.0 +
                54.0 * std::sin(2.0 * longitude +
                                0.03 * static_cast<double>(y) + 0.4 * frame) +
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
    // alpha 是覆盖掩码，重叠率要超过 0.95，否则块可信度那一路完全走不到。
    const double row = static_cast<double>(y);
    const double firstCoverage =
        std::clamp(static_cast<double>(kHeight) * 0.99 - row, 0.0, 1.0);
    const double secondCoverage =
        std::clamp(row - static_cast<double>(kHeight) * 0.01, 0.0, 1.0);
    firstRow[x * 4U + 3U] =
        static_cast<std::uint8_t>(std::lround(firstCoverage * 255.0));
    secondRow[x * 4U + 3U] =
        static_cast<std::uint8_t>(std::lround(secondCoverage * 255.0));
}

// `host_compute.cpp` 拆表时那张 (表, 通道) 映射，只列这条路上非空的十行。
struct Unpack {
    const std::vector<float>* legacy;
    recipe::CompensationTableSlot table;
    unsigned channel;
    const char* name;
};

}  // namespace

int main() {
    std::printf("逐列补偿表组装的迁移对照\n");

    panostitchkit::DjiAiCompensationAnalyzer analyzer;
    const panostitchkit::Status ready = analyzer.initialize(kWidth, kHeight);
    check(ready.ok(), std::string("旧分析器构造：") + ready.message);
    if (!ready.ok()) return 1;

    auto init = recipe::initializeCompensation(kWidth, roiHeight(kHeight),
                                               kHeight);
    check(init.hasValue(), "新侧构造");
    if (!init) return 1;
    const float extent = init.value().options.extent;
    check(extent > 1.0F, "夹具几何让 extent 大于 1");

    recipe::CompensationAlphaOptions alphaOptions;
    alphaOptions.height = kHeight;
    alphaOptions.extentScale = extent;
    auto alpha = recipe::createCompensationAlphaLayout(alphaOptions);
    check(alpha.hasValue(), "新侧 alpha 布局");
    if (!alpha) return 1;

    bool sawVarying = false;
    unsigned compared = 0;
    // 跑三帧：时域滤波第二帧才生效，只跑一帧等于只测了首帧那条分支。
    for (unsigned frame = 0; frame < 3U; ++frame) {
        auto firstAllocated = panostitchkit::Image::allocate(
            kWidth, kHeight, panostitchkit::PixelFormat::rgba8);
        auto secondAllocated = panostitchkit::Image::allocate(
            kWidth, kHeight, panostitchkit::PixelFormat::rgba8);
        check(firstAllocated.ok() && secondAllocated.ok(), "夹具分配");
        if (!firstAllocated.ok() || !secondAllocated.ok()) break;
        panostitchkit::Image first = std::move(firstAllocated).value();
        panostitchkit::Image second = std::move(secondAllocated).value();
        for (std::size_t y = 0; y < kHeight; ++y) {
            std::uint8_t* firstRow = first.pixels.data() + y * first.row_stride;
            std::uint8_t* secondRow =
                second.pixels.data() + y * second.row_stride;
            for (std::size_t x = 0; x < kWidth; ++x) {
                paint(firstRow, secondRow, x, y, frame);
            }
        }

        auto rendered = analyzer.processForRender(first.view(), second.view());
        const std::string label = "第 " + std::to_string(frame + 1U) + " 帧";
        check(rendered.ok(), label + "：旧实现出帧");
        if (!rendered.ok()) break;
        const auto& legacyCpst = rendered.value().cylinder_cpst;
        const auto& legacyColumns =
            rendered.value().analysis.ordinary.frame.output.columns;

        // 旧实现**自己的**分析结果，换成新的类型。这里只搬，不算。
        recipe::CompensationSmoothedColumns columns;
        for (unsigned plane = 0; plane < 6U; ++plane) {
            columns.gains[plane] = legacyColumns.gains[plane];
        }
        for (unsigned eye = 0; eye < 2U; ++eye) {
            columns.gray[eye] = legacyColumns.gray[eye];
        }

        auto built = recipe::buildColumnCompensation(
            columns, alpha.value(), kWidth, kHeight, extent);
        check(built.hasValue(),
              label + "：新侧组装" +
                  (built ? std::string() : "：" + built.error().message()));
        if (!built) break;

        // ---- 标量 ----
        check(built.value().factorWidth == legacyCpst.factor_width,
              label + "：因子宽度一致");
        check(built.value().extAlphaHeight == legacyCpst.ext_alpha_h,
              label + "：alpha 帽高度一致");
        // 这条路没有边缘表——旧实现的 getter 省略全部 edge key。**要断言**，
        // 否则哪天有人"补齐"它，两边就悄悄分叉了。
        check(legacyCpst.edge_ext_alpha_h == 0 &&
                  legacyCpst.edge_y_00.empty() &&
                  legacyCpst.edge_alpha_00.empty(),
              label + "：旧实现这条路不导出边缘表");
        check(built.value().view().edgeExtAlphaHeight == 0 &&
                  !built.value().view().hasEdge(),
              label + "：新侧也不导出边缘表");

        // ---- 打包 → 拆回来 ----
        auto packed = recipe::packCompensationTables(built.value().view());
        check(packed.hasValue(),
              label + "：打包七张表" +
                  (packed ? std::string() : "：" + packed.error().message()));
        if (!packed) break;
        check(packed.value().values.size() == 7U, label + "：七张表都在");

        using Slot = recipe::CompensationTableSlot;
        const Unpack rows[] = {
            {&legacyCpst.y00, Slot::factor00, 0U, "y00"},
            {&legacyCpst.cr00, Slot::factor00, 1U, "cr00"},
            {&legacyCpst.cb00, Slot::factor00, 2U, "cb00"},
            {&legacyCpst.y01, Slot::factor01, 0U, "y01"},
            {&legacyCpst.cr01, Slot::factor01, 1U, "cr01"},
            {&legacyCpst.cb01, Slot::factor01, 2U, "cb01"},
            {&legacyCpst.alpha00, Slot::alpha, 0U, "alpha00"},
            {&legacyCpst.alpha01, Slot::alpha, 1U, "alpha01"},
            {&legacyCpst.mean_gray00, Slot::meanGray, 0U, "mean_gray00"},
            {&legacyCpst.mean_gray01, Slot::meanGray, 1U, "mean_gray01"},
        };
        for (const Unpack& row : rows) {
            const auto index = static_cast<unsigned>(row.table);
            const unsigned channels =
                recipe::compensationTableChannels(row.table);
            const std::vector<float>& table = packed.value().values[index];
            std::vector<float> extracted(row.legacy->size());
            bool shaped = table.size() == row.legacy->size() * channels;
            if (shaped) {
                for (std::size_t column = 0; column < extracted.size();
                     ++column) {
                    extracted[column] = table[column * channels + row.channel];
                }
            }
            check(shaped, label + "：" + row.name + " 的表宽与旧实现一致");
            check(shaped && sameFloats(extracted, *row.legacy),
                  label + "：" + row.name + " 逐位一致");
            // 非空性：逐列全是同一个数时，接错通道也取得回来。
            for (float value : extracted) {
                if (!sameFloat(value, extracted[0])) sawVarying = true;
            }
            ++compared;
        }
    }

    check(compared == 30U, "三帧 × 十行全部比过");
    check(sawVarying, "至少有一行逐列变化（映射错位可观测）");

    // ---- 拒绝：两个来源分叉时不能取其中一个 ----
    {
        recipe::CompensationSmoothedColumns columns;
        for (unsigned plane = 0; plane < 6U; ++plane) {
            columns.gains[plane].assign(kWidth, 1.0F);
        }
        for (unsigned eye = 0; eye < 2U; ++eye) {
            columns.gray[eye].assign(kWidth, 0.5F);
        }
        // 正向对照：同一份输入本来是接受的。
        auto fine = recipe::buildColumnCompensation(columns, alpha.value(),
                                                    kWidth, kHeight, extent);
        check(fine.hasValue(), "常数输入被接受（拒绝对照的正向控制）");

        recipe::CompensationAlphaLayout shortened = alpha.value();
        shortened.caps[1].pop_back();
        auto mismatched = recipe::buildColumnCompensation(
            columns, shortened, kWidth, kHeight, extent);
        check(!mismatched, "alpha 帽长度与 extent 不符时被拒绝");

        auto wrongWidth = recipe::buildColumnCompensation(
            columns, alpha.value(), kWidth + 1U, kHeight, extent);
        check(!wrongWidth, "因子平面长度与因子宽度不符时被拒绝");
    }

    // ---- 帽长的取整规则 ----
    //
    // 旧实现用 ceil，不是四舍五入也不是截断。**期望值是手算的**，不是把算式再
    // 写一遍——再写一遍等于把同一个错抄两份，怎么改都对得上。
    {
        struct Rounding {
            std::size_t height;
            float extent;
            std::int32_t expected;
            const char* why;
        };
        const Rounding cases[] = {
            // 0.102×100 = 10.2：ceil 11、round 10、trunc 10。三者都能区分。
            {100U, 1.102F, 11, "10.2"},
            // 0.51×120 = 61.2：ceil 62、round 61。
            {120U, 1.510F, 62, "61.2"},
            // 0.108×100 = 10.8：ceil 与 round 同为 11，trunc 10。
            {100U, 1.108F, 11, "10.8"},
            // 恰好整数：三种取整一致，正向对照。
            {160U, 1.050F, 8, "8.0"},
            {200U, 1.013F, 3, "2.6"},
        };
        constexpr std::size_t kNarrow = 64U;
        recipe::CompensationSmoothedColumns columns;
        for (unsigned plane = 0; plane < 6U; ++plane) {
            columns.gains[plane].assign(kNarrow, 1.0F + 0.01F * plane);
        }
        for (unsigned eye = 0; eye < 2U; ++eye) {
            columns.gray[eye].assign(kNarrow, 0.5F + 0.1F * eye);
        }
        for (const Rounding& item : cases) {
            recipe::CompensationAlphaOptions options;
            options.height = item.height;
            options.extentScale = item.extent;
            auto layout = recipe::createCompensationAlphaLayout(options);
            const std::string label =
                std::string("帽长 ") + item.why + "：";
            check(layout.hasValue(), label + "alpha 布局");
            if (!layout) continue;
            auto built = recipe::buildColumnCompensation(
                columns, layout.value(), kNarrow, item.height, item.extent);
            check(built.hasValue(),
                  label + "组装" +
                      (built ? std::string() : "：" + built.error().message()));
            if (!built) continue;
            check(built.value().extAlphaHeight == item.expected,
                  label + "向上取整到 " + std::to_string(item.expected) +
                      "，实际 " +
                      std::to_string(built.value().extAlphaHeight));
        }

        // extent == 1 时帽长是 0，而这里给的是一份非空的帽——两个来源分叉。
        // **这一格是那条显式对照唯一能独立拦住的情形**：帽长为 0 时
        // `ColumnCompensationView::validate()` 会整段跳过 alpha 检查
        // （`hasAlpha()` 为假，`alphaWidth()` 退成占位的 1），所以少了那条对照，
        // 一份长度 11 的帽会被当成"不参与"悄悄接受。
        recipe::CompensationAlphaOptions nonEmpty;
        nonEmpty.height = 100U;
        nonEmpty.extentScale = 1.102F;
        auto layout = recipe::createCompensationAlphaLayout(nonEmpty);
        check(layout.hasValue() && !layout.value().caps[0].empty(),
              "取到一份非空的 alpha 帽");
        if (layout && !layout.value().caps[0].empty()) {
            auto zeroExtent = recipe::buildColumnCompensation(
                columns, layout.value(), kNarrow, 100U, 1.0F);
            check(!zeroExtent, "帽长 0 与非空帽不一致时被拒绝");
        }
    }

    if (failures == 0) {
        std::printf("  组装与打包与旧实现的 cylinder_cpst 逐位一致\n");
    }
    return failures == 0 ? 0 : 1;
}
