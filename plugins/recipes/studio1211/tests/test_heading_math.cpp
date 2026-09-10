// 航向三角函数的契约测试。
//
// 这些函数的价值是逐位可复现，因此契约测试钉住的是"域之外必须拒绝"和
// "已知点必须精确"，不是"误差足够小"。误差足够小的实现有无数个，
// 能复现参考成片的只有一个。

#include <cmath>
#include <iostream>
#include <limits>

#include "pano/recipes/studio1211/heading_math.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << __FILE__ << ':' << __LINE__                         \
                      << ": CHECK failed: " #condition << '\n';             \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

using namespace pano::recipes::studio1211;

void testHalfAngleDomainIsEnforced() {
    // 超出 |x| <= 2 返回 NaN，而不是外推。外推会给出看似合理但错误的姿态，
    // 表现为画面缓慢倾斜而不是明显故障。
    CHECK(std::isnan(headingHalfAngleSin(2.5)));
    CHECK(std::isnan(headingHalfAngleSin(-2.5)));
    CHECK(std::isnan(headingHalfAngleSin(std::nextafter(2.0, 3.0))));
    CHECK(!std::isnan(headingHalfAngleSin(2.0)));

    // 非有限输入同样拒绝，不回退到平台 libm。
    CHECK(std::isnan(
        headingHalfAngleSin(std::numeric_limits<double>::infinity())));
    CHECK(std::isnan(
        headingHalfAngleSin(std::numeric_limits<double>::quiet_NaN())));
}

void testHalfAngleKnownPoints() {
    // 零保号：-0.0 必须返回 -0.0，否则下游的符号判断会翻转。
    CHECK(headingHalfAngleSin(0.0) == 0.0);
    CHECK(std::signbit(headingHalfAngleSin(-0.0)));
    CHECK(!std::signbit(headingHalfAngleSin(0.0)));

    // 与参考值的偏差应在 1 ULP 量级——这里用宽松界只做健全性检查，
    // 真正的逐位保证由迁移等价对照负责。
    CHECK(std::abs(headingHalfAngleSin(1.0) - std::sin(1.0)) < 1e-15);
    CHECK(std::abs(headingHalfAngleSin(-1.5) - std::sin(-1.5)) < 1e-15);
    CHECK(std::abs(headingHalfAngleSin(2.0) - std::sin(2.0)) < 1e-15);

    // 奇函数。
    for (double x = 0.0; x <= 2.0; x += 0.125) {
        CHECK(headingHalfAngleSin(-x) == -headingHalfAngleSin(x));
    }
}

void testAtan2Quadrants() {
    constexpr double kPi = 3.14159265358979323846;
    CHECK(std::abs(headingAtan2(0.0, 1.0)) < 1e-15);
    CHECK(std::abs(headingAtan2(1.0, 0.0) - kPi / 2) < 1e-15);
    CHECK(std::abs(headingAtan2(0.0, -1.0) - kPi) < 1e-15);
    CHECK(std::abs(headingAtan2(-1.0, 0.0) + kPi / 2) < 1e-15);
    // 等幅：四个象限的对角线。
    CHECK(std::abs(headingAtan2(1.0, 1.0) - kPi / 4) < 1e-15);
    CHECK(std::abs(headingAtan2(-1.0, -1.0) + 3 * kPi / 4) < 1e-15);

    // 零轴保号：atan2(-0, 1) 与 atan2(+0, 1) 的符号不同。
    CHECK(std::signbit(headingAtan2(-0.0, 1.0)));
    CHECK(!std::signbit(headingAtan2(0.0, 1.0)));
}

void testAtan2RejectsNonFiniteAxes() {
    // NaN 或无穷轴是非法的 EIS 输入。不回退到平台 libm——那会让不同 OS
    // 版本产生不同的成片。
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    CHECK(std::isnan(headingAtan2(nan, 1.0)));
    CHECK(std::isnan(headingAtan2(1.0, nan)));
    CHECK(std::isnan(headingAtan2(infinity, 1.0)));
    CHECK(std::isnan(headingAtan2(1.0, -infinity)));
    CHECK(std::isnan(headingAtan2(infinity, infinity)));
}

void testAtan2ExtremeExponents() {
    // 极小与极大的轴会走各自的缩放分支；结果仍须落在有效角度范围内。
    constexpr double kPi = 3.14159265358979323846;
    const double values[] = {1e-300, 1e-120, 1e120, 1e300};
    for (double y : values) {
        for (double x : values) {
            const double angle = headingAtan2(y, x);
            CHECK(std::isfinite(angle));
            CHECK(angle >= -kPi && angle <= kPi);
        }
    }
    // 极端比值走 gap 分支，结果趋近于轴向。
    CHECK(std::abs(headingAtan2(1e-300, 1.0)) < 1e-290);
    CHECK(std::abs(headingAtan2(1.0, 1e-300) - kPi / 2) < 1e-15);
}

}  // namespace

int main() {
    testHalfAngleDomainIsEnforced();
    testHalfAngleKnownPoints();
    testAtan2Quadrants();
    testAtan2RejectsNonFiniteAxes();
    testAtan2ExtremeExponents();

    if (failures != 0) {
        std::cerr << failures << " heading math assertion(s) failed\n";
        return 1;
    }
    std::cout << "studio1211 heading math contracts passed\n";
    return 0;
}
