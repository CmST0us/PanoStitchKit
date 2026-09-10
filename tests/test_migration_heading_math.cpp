// 迁移等价性：studio1211 配方的航向三角函数与旧的 internal::eisHeading*
// 逐位相同。
//
// 这两个函数是逐位复刻系统 libm 的兼容层，整条增稳链的输出依赖它们的最低
// 位。因此这里比较的是 double 的位型，不是数值接近程度：任何"约等于"都会
// 放过一次改变最低位的重排，而那正是这些函数存在要防的事。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>

#include "../src/internal/eis_half_angle_math.hpp"
#include "../src/internal/eis_heading_atan2.hpp"
#include "pano/recipes/studio1211/heading_math.hpp"

namespace {

int failures = 0;
int reported = 0;

bool sameBits(double a, double b) {
    std::uint64_t left = 0;
    std::uint64_t right = 0;
    std::memcpy(&left, &a, sizeof(left));
    std::memcpy(&right, &b, sizeof(right));
    // NaN 的 payload 也要一致：两边都应产生同一个 quiet NaN。
    return left == right;
}

void compareSin(double input) {
    const double legacy =
        panostitchkit::internal::eisHeadingHalfAngleSin(input);
    const double migrated =
        pano::recipes::studio1211::headingHalfAngleSin(input);
    if (sameBits(legacy, migrated)) return;
    if (++reported <= 10) {
        std::cerr << "halfAngleSin(" << input << "): legacy=" << legacy
                  << " migrated=" << migrated << '\n';
    }
    ++failures;
}

void compareAtan2(double y, double x) {
    const double legacy = panostitchkit::internal::eisHeadingAtan2(y, x);
    const double migrated = pano::recipes::studio1211::headingAtan2(y, x);
    if (sameBits(legacy, migrated)) return;
    if (++reported <= 10) {
        std::cerr << "atan2(" << y << ", " << x << "): legacy=" << legacy
                  << " migrated=" << migrated << '\n';
    }
    ++failures;
}

}  // namespace

int main() {
    // 半角正弦：在有效域内密集扫描，并覆盖域边界两侧与非有限输入。
    constexpr int kSamples = 400001;
    for (int index = 0; index < kSamples; ++index) {
        const double t = -2.0 + 4.0 * index / (kSamples - 1);
        compareSin(t);
    }
    const double sinSpecials[] = {
        0.0,
        -0.0,
        2.0,
        -2.0,
        // 域边界之外必须同样返回 NaN，而不是外推。
        std::nextafter(2.0, 3.0),
        std::nextafter(-2.0, -3.0),
        // 象限约减分支的触发点。
        0x1.921fb54442d18p-1,
        std::nextafter(0x1.921fb54442d18p-1, 1.0),
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::denorm_min(),
    };
    for (double value : sinSpecials) compareSin(value);

    // atan2：覆盖四个象限、等幅、零轴，以及指数缩放与 gap 分支。
    const double magnitudes[] = {
        0.0,
        std::numeric_limits<double>::denorm_min(),
        1e-300,
        // 触发 exponent <= 511 的下缩放分支。
        1e-120,
        1e-30,
        1e-8,
        0.5,
        1.0,
        3.0,
        1e8,
        1e30,
        // 触发 exponent >= 1535 的上缩放分支。
        1e120,
        1e300,
        std::numeric_limits<double>::max(),
    };
    for (double absY : magnitudes) {
        for (double absX : magnitudes) {
            for (double signY : {1.0, -1.0}) {
                for (double signX : {1.0, -1.0}) {
                    compareAtan2(signY * absY, signX * absX);
                }
            }
        }
    }
    // 常规角度密集扫描：单位圆上取样，同时覆盖 den==n 与 den<n 两条路径。
    constexpr int kAngles = 20001;
    for (int index = 0; index < kAngles; ++index) {
        const double angle = -3.14159265358979323846 +
            2.0 * 3.14159265358979323846 * index / (kAngles - 1);
        compareAtan2(std::sin(angle), std::cos(angle));
        // 大小相差悬殊时走 gap>30 与 gap>=61 分支。
        compareAtan2(std::sin(angle) * 1e-20, std::cos(angle));
        compareAtan2(std::sin(angle), std::cos(angle) * 1e-20);
    }
    // 非有限输入是非法的 EIS 轴，两边都必须返回 NaN。
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    compareAtan2(nan, 1.0);
    compareAtan2(1.0, nan);
    compareAtan2(infinity, 1.0);
    compareAtan2(1.0, -infinity);

    if (failures != 0) {
        std::cerr << failures << " migration mismatch(es)\n";
        return 1;
    }
    std::cout << "studio1211 heading math is bit-identical to the legacy "
                 "implementation\n";
    return 0;
}
