// MediaTime 的契约：有理数精确、跨时钟拒绝、转换显式取整。

#include <cstdlib>
#include <iostream>
#include <limits>

#include "pano/core/time.hpp"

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

using namespace pano;

MediaTime pts(std::int64_t value, std::int32_t timescale = 90000) {
    return MediaTime::makeUnchecked(value, timescale, clocks::presentation);
}

void testConstruction() {
    CHECK(!MediaTime::make(0, 0, clocks::presentation));
    CHECK(!MediaTime::make(0, -1, clocks::presentation));
    auto ok = MediaTime::make(1800, 90000, clocks::presentation);
    CHECK(ok.hasValue());
    if (ok) {
        CHECK(ok.value().value() == 1800);
        CHECK(ok.value().timescale() == 90000);
        CHECK(ok.value().clock() == clocks::presentation);
    }
    // 默认构造的时间是无效的，而不是"零时刻"。缺失与零必须能区分。
    CHECK(!MediaTime{}.valid());
}

void testExactRationalArithmetic() {
    // 50 fps 在 timescale=90000 下的帧间隔精确为 1800。累加 10000 帧后
    // 仍然精确——浮点秒在这里已经漂了。
    MediaTime accumulated = pts(0);
    for (int frame = 0; frame < 10000; ++frame) {
        auto next = add(accumulated, pts(1800));
        CHECK(next.hasValue());
        if (!next) return;
        accumulated = next.value();
    }
    CHECK(accumulated.value() == 18000000);
    auto seconds = accumulated.convertedTo(1, Rounding::exact);
    CHECK(seconds.hasValue());
    if (seconds) CHECK(seconds.value().value() == 200);
}

void testMixedTimescales() {
    // 1/3 秒 + 1/2 秒 = 5/6 秒。公共 timescale 是 6，结果必须精确。
    const MediaTime third = MediaTime::makeUnchecked(1, 3, clocks::presentation);
    const MediaTime half = MediaTime::makeUnchecked(1, 2, clocks::presentation);
    auto sum = add(third, half);
    CHECK(sum.hasValue());
    if (sum) {
        CHECK(sum.value().timescale() == 6);
        CHECK(sum.value().value() == 5);
    }
}

void testCrossClockIsRejected() {
    const MediaTime presentation =
        MediaTime::makeUnchecked(1000, 90000, clocks::presentation);
    const MediaTime sensor =
        MediaTime::makeUnchecked(1000, 90000, clocks::sensor);
    // 数值完全相同，时钟不同——必须拒绝，而不是返回"相等"。
    CHECK(!compare(presentation, sensor));
    CHECK(!add(presentation, sensor));
    CHECK(!subtract(presentation, sensor));
    CHECK(!equals(presentation, sensor));
    auto rejected = compare(presentation, sensor);
    if (!rejected) {
        CHECK(rejected.error().code() == ErrorCode::invalidArgument);
    }
}

void testConversionRounding() {
    // 1/3 秒无法在 timescale=2 上精确表示。
    const MediaTime third = MediaTime::makeUnchecked(1, 3, clocks::presentation);
    CHECK(!third.convertedTo(2, Rounding::exact));
    auto toward_zero = third.convertedTo(2, Rounding::towardZero);
    CHECK(toward_zero.hasValue());
    if (toward_zero) CHECK(toward_zero.value().value() == 0);
    auto nearest = third.convertedTo(2, Rounding::toNearest);
    CHECK(nearest.hasValue());
    if (nearest) CHECK(nearest.value().value() == 1);

    // 负值的就近取整远离零，不是向零。
    const MediaTime negative =
        MediaTime::makeUnchecked(-1, 3, clocks::presentation);
    auto negative_nearest = negative.convertedTo(2, Rounding::toNearest);
    CHECK(negative_nearest.hasValue());
    if (negative_nearest) CHECK(negative_nearest.value().value() == -1);
}

void testComparisonAcrossTimescales() {
    // 同一时刻的两种表示必须相等。
    const MediaTime a = MediaTime::makeUnchecked(1, 2, clocks::presentation);
    const MediaTime b = MediaTime::makeUnchecked(45000, 90000,
                                                 clocks::presentation);
    auto same = equals(a, b);
    CHECK(same.hasValue());
    if (same) CHECK(same.value());

    auto ordering = compare(pts(1799), pts(1800));
    CHECK(ordering.hasValue());
    if (ordering) CHECK(ordering.value() == std::strong_ordering::less);
}

void testOverflowIsReported() {
    const MediaTime huge = MediaTime::makeUnchecked(
        std::numeric_limits<std::int64_t>::max(), 1, clocks::presentation);
    auto overflowed = add(huge, MediaTime::makeUnchecked(1, 1,
                                                         clocks::presentation));
    CHECK(!overflowed);
    if (!overflowed) {
        CHECK(overflowed.error().code() == ErrorCode::outOfBounds);
    }
    // 放大到更细的 timescale 同样可能溢出，必须报告而不是回绕。
    CHECK(!huge.convertedTo(90000, Rounding::towardZero));
}

void testTimeRange() {
    auto range = TimeRange::make(pts(1800), pts(1800));
    CHECK(range.hasValue());
    if (!range) return;
    auto end = range.value().end();
    CHECK(end.hasValue());
    if (end) CHECK(end.value().value() == 3600);

    // 半开区间：起点在内，终点在外。
    auto at_start = range.value().contains(pts(1800));
    CHECK(at_start.hasValue() && at_start.value());
    auto at_end = range.value().contains(pts(3600));
    CHECK(at_end.hasValue() && !at_end.value());
    auto before = range.value().contains(pts(0));
    CHECK(before.hasValue() && !before.value());

    CHECK(!TimeRange::make(pts(0), pts(-1)));
}

}  // namespace

int main() {
    testConstruction();
    testExactRationalArithmetic();
    testMixedTimescales();
    testCrossClockIsRejected();
    testConversionRounding();
    testComparisonAcrossTimescales();
    testOverflowIsReported();
    testTimeRange();

    if (failures != 0) {
        std::cerr << failures << " MediaTime assertion(s) failed\n";
        return 1;
    }
    std::cout << "MediaTime contracts passed\n";
    return 0;
}
