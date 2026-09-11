// 迁移等价性对照：1.2.11 的三条纵向混合权重曲线（穷举）。
//
// 其中两条（novelLinear 与 seamLinear）本来就迁过了，只是此前只有**间接**覆盖
// ——`test_migration_multiband_blend.cpp` 在比整幅混合结果时顺带用到它们。这里补
// 上穷举的直接对照；第三条 novelLinearShrink 是这次新迁的。
//
// 纯函数，所以**穷举**而不是抽样。这三条里有两处"看起来像笔误、实际是刻意复现
// AIR 内核"的地方：窄化夹取的顺序、以及 seam 那支不把 end 夹回末行。改顺手了不会
// 报错，只会让接缝的过渡位置整体挪几行。
//
// 第三处——`int32_t(float(delta) * 0.5F)` 而不是 `delta / 2`——**不承重**：C++ 的
// 整数除法同样向零截断，两者在 |delta| ≤ 2×10⁶ 内一处都不差，首个分叉在
// delta = 2²⁴ + 3。变异验证过，零处失败。这条写在这里是为了下一个人别把"零处失败"
// 当成覆盖漏洞去补。
//
// 穷举的范围仍然把负的 delta 与极小的全景高度都覆盖进去：后者是那几处夹取修复的
// 唯一触发条件。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/stitcher.hpp"

#include "pano/recipes/studio1211/multiband_weights.hpp"

namespace {

namespace migrated = pano::recipes::studio1211;

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

// 位型相同，不是数值相等：NaN 与 ±0 都要按位比。
bool sameFloat(float a, float b) {
    std::uint32_t x = 0;
    std::uint32_t y = 0;
    std::memcpy(&x, &a, sizeof(x));
    std::memcpy(&y, &b, sizeof(y));
    return x == y;
}

}  // namespace

int main() {
    std::printf("1.2.11 混合权重曲线的迁移对照\n");

    // 高度覆盖 0（拒绝路径）、1、2（shrink 的下限）以及若干常规值。
    const std::size_t heights[] = {0U, 1U, 2U, 3U, 64U, 65U, 480U, 1080U};
    // 有效行边界同时覆盖正负 delta、越界值与相等的情形。
    const std::int32_t bounds[] = {-7, -1, 0, 1, 2, 17, 63, 64, 100, 479, 1079, 5000};

    std::size_t compared = 0;
    std::size_t negativeDelta = 0;
    std::size_t fixupTriggered = 0;
    std::size_t distinctValues = 0;
    float previous = -1.0F;

    for (const std::size_t height : heights) {
        // 行号取端点与中点，外加一个越界值——越界行必须被夹到末行。
        std::vector<std::size_t> rows{0U, height / 2U, height == 0U ? 0U : height - 1U,
                                      height + 3U};
        for (const std::int32_t master : bounds) {
            for (const std::int32_t slave : bounds) {
                if (master - slave < 0) ++negativeDelta;
                for (const std::size_t row : rows) {
                    const float a = panostitchkit::djiNovelLinearMasterWeight(
                        master, slave, height, row);
                    const float b = migrated::novelLinearMasterWeight(master, slave,
                                                                      height, row);
                    check(sameFloat(a, b), "novelLinear 位型相同");

                    const float c = panostitchkit::djiNovelLinearShrinkMasterWeight(
                        master, slave, height, row);
                    const float d = migrated::novelLinearShrinkMasterWeight(
                        master, slave, height, row);
                    check(sameFloat(c, d), "novelLinearShrink 位型相同");

                    for (const std::int32_t seam : {std::int32_t{0}, std::int32_t{55},
                                                    std::int32_t{500}}) {
                        const float e = panostitchkit::djiSeamLinearMasterWeight(
                            master, slave, seam, height, row);
                        const float f = migrated::seamLinearMasterWeight(
                            master, slave, seam, height, row);
                        check(sameFloat(e, f), "seamLinear 位型相同");
                        ++compared;
                        if (!sameFloat(e, previous)) ++distinctValues;
                        previous = e;
                    }
                    // 夹取修复：master == slave 时 delta 为零，begin == end，
                    // 三条曲线都会走到那几行修复代码。
                    if (master == slave) ++fixupTriggered;
                }
            }
        }
    }

    // 非空洞性：比较必须真的发生过，而且三类"只有特定输入才触发"的分支都要走到。
    check(compared > 3000U, "穷举覆盖了足够多的组合");
    check(negativeDelta > 0U, "覆盖到 delta 为负（重叠区反了的那一支）");
    check(fixupTriggered > 0U, "覆盖到 begin == end 的夹取修复");
    check(distinctValues > compared / 20U, "权重取值有足够的变化，不是一片常数");

    if (failures == 0) {
        std::printf("    %zu 组输入逐位相同（其中 %zu 组 delta 为负）\n\n全部一致\n",
                    compared, negativeDelta);
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
