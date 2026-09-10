#pragma once

// 时间是有理数，不是浮点秒。50 fps 的帧间隔在 timescale=90000 下精确等于
// 1800；写成 0.02 秒就已经丢了信息，几千帧之后会漂移到肉眼可见。
//
// clock 是时间的第三个分量。PTS、DTS、IMU tick 与输出序号活在不同时钟上，
// 把它们放进同一个 int64 再相减，是这类系统最常见的静默错误来源之一，
// 因此这里的比较和加减都拒绝跨时钟操作。

#include <compare>
#include <cstdint>
#include <string>

#include "pano/core/identifiers.hpp"
#include "pano/core/result.hpp"

namespace pano {

struct ClockTag;
// 时间所属的时钟域。不同来源（容器 PTS、传感器 tick、输出帧序）必须使用
// 不同的 ClockID，即使它们碰巧使用相同的 timescale。
using ClockID = Identifier<ClockTag, std::uint32_t>;

namespace clocks {
// 容器/轨道的呈现时间轴。
inline constexpr ClockID presentation{1};
// 解码时间轴。与 presentation 数值可比，但语义不同，因此单列。
inline constexpr ClockID decode{2};
// 传感器采样时间轴。
inline constexpr ClockID sensor{3};
// 输出帧序时间轴。
inline constexpr ClockID output{4};
}  // namespace clocks

// 转换到另一个 timescale 时如何处理无法整除的余数。默认要求精确：
// 静默取整会在长序列上累积成时间漂移。
enum class Rounding : std::uint8_t {
    // 不精确即失败。
    exact,
    // 向零取整。
    towardZero,
    // 就近取整，恰好一半时远离零。
    toNearest,
};

// value / timescale 秒，位于 clock 时间轴上。
class MediaTime {
public:
    MediaTime() noexcept = default;

    // timescale 必须为正。
    static Result<MediaTime> make(std::int64_t value, std::int32_t timescale,
                                  ClockID clock) noexcept;

    // 已知合法时的简写；timescale <= 0 时是编程错误。
    static MediaTime makeUnchecked(std::int64_t value, std::int32_t timescale,
                                   ClockID clock) noexcept;

    std::int64_t value() const noexcept { return value_; }
    std::int32_t timescale() const noexcept { return timescale_; }
    ClockID clock() const noexcept { return clock_; }
    bool valid() const noexcept { return timescale_ > 0; }

    Result<MediaTime> convertedTo(std::int32_t timescale,
                                  Rounding rounding = Rounding::exact) const;

    // 仅供日志与人类阅读。不要用它做比较或推进时间。
    double approximateSeconds() const noexcept;

    std::string describe() const;

private:
    MediaTime(std::int64_t value, std::int32_t timescale, ClockID clock) noexcept
        : value_(value), timescale_(timescale), clock_(clock) {}

    std::int64_t value_ = 0;
    std::int32_t timescale_ = 0;
    ClockID clock_;
};

// 以下运算要求两个时间位于同一时钟。跨时钟返回 invalidArgument，而不是
// 悄悄把两个不相干的时间轴对齐。
Result<MediaTime> add(const MediaTime& a, const MediaTime& b);
Result<MediaTime> subtract(const MediaTime& a, const MediaTime& b);
Result<std::strong_ordering> compare(const MediaTime& a, const MediaTime& b);

// 同一时钟、同一时刻。timescale 不同但表示同一时刻时同样为真。
Result<bool> equals(const MediaTime& a, const MediaTime& b);

// 时间区间 [start, start + duration)。曝光窗口、重排窗口和 lookahead
// 都用它表达，而不是两个裸时间加一句注释。
struct TimeRange {
    MediaTime start;
    MediaTime duration;

    static Result<TimeRange> make(MediaTime start, MediaTime duration);
    Result<MediaTime> end() const;
    Result<bool> contains(const MediaTime& time) const;
};

}  // namespace pano
