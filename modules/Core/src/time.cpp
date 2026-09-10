#include "pano/core/time.hpp"

#include <cmath>
#include <cstdlib>
#include <numeric>
#include <sstream>

namespace pano {
namespace {

using Wide = __int128;

constexpr std::int64_t kInt64Min = std::numeric_limits<std::int64_t>::min();
constexpr std::int64_t kInt64Max = std::numeric_limits<std::int64_t>::max();

bool fitsInInt64(Wide value) noexcept {
    return value >= static_cast<Wide>(kInt64Min) &&
        value <= static_cast<Wide>(kInt64Max);
}

Error overflowError(const char* what) {
    return Error{domain::core, ErrorCode::outOfBounds, what};
}

Error clockMismatch(ClockID a, ClockID b) {
    return Error{domain::core, ErrorCode::invalidArgument,
                 "跨时钟的时间不能直接比较或相加"}
        .with("leftClock", std::to_string(a.value()))
        .with("rightClock", std::to_string(b.value()));
}

// value * numerator / denominator，按指定方式取整。
Result<std::int64_t> rescale(std::int64_t value, std::int32_t numerator,
                             std::int32_t denominator, Rounding rounding) {
    const Wide scaled = static_cast<Wide>(value) * numerator;
    const Wide quotient = scaled / denominator;
    const Wide remainder = scaled % denominator;
    if (remainder == 0) {
        if (!fitsInInt64(quotient)) {
            return overflowError("时间转换结果超出 int64 范围");
        }
        return static_cast<std::int64_t>(quotient);
    }

    switch (rounding) {
        case Rounding::exact:
            return Error{domain::core, ErrorCode::invalidArgument,
                         "时间无法在目标 timescale 上精确表示"}
                .with("requestedTimescale", std::to_string(numerator))
                .with("sourceTimescale", std::to_string(denominator));
        case Rounding::towardZero:
            break;
        case Rounding::toNearest: {
            // C++ 的整数除法向零取整，因此余数与被除数同号。
            const Wide twiceRemainder = (remainder < 0 ? -remainder : remainder)
                * 2;
            if (twiceRemainder >= denominator) {
                const Wide adjusted = scaled < 0 ? quotient - 1 : quotient + 1;
                if (!fitsInInt64(adjusted)) {
                    return overflowError("时间转换结果超出 int64 范围");
                }
                return static_cast<std::int64_t>(adjusted);
            }
            break;
        }
    }
    if (!fitsInInt64(quotient)) {
        return overflowError("时间转换结果超出 int64 范围");
    }
    return static_cast<std::int64_t>(quotient);
}

// 两个 timescale 的最小公倍数。放不进 int32 时返回 0：调用方据此报错，
// 而不是悄悄降低精度。
std::int32_t commonTimescale(std::int32_t a, std::int32_t b) noexcept {
    const std::int64_t divisor = std::gcd<std::int64_t, std::int64_t>(a, b);
    const std::int64_t lcm = static_cast<std::int64_t>(a) / divisor * b;
    return lcm <= std::numeric_limits<std::int32_t>::max()
        ? static_cast<std::int32_t>(lcm)
        : 0;
}

}  // namespace

Result<MediaTime> MediaTime::make(std::int64_t value, std::int32_t timescale,
                                  ClockID clock) noexcept {
    if (timescale <= 0) {
        return Error{domain::core, ErrorCode::invalidArgument,
                     "MediaTime 的 timescale 必须为正"};
    }
    return MediaTime{value, timescale, clock};
}

MediaTime MediaTime::makeUnchecked(std::int64_t value, std::int32_t timescale,
                                   ClockID clock) noexcept {
    return MediaTime{value, timescale, clock};
}

Result<MediaTime> MediaTime::convertedTo(std::int32_t timescale,
                                         Rounding rounding) const {
    if (!valid()) {
        return Error{domain::core, ErrorCode::invalidArgument,
                     "未初始化的 MediaTime 不能转换"};
    }
    if (timescale <= 0) {
        return Error{domain::core, ErrorCode::invalidArgument,
                     "目标 timescale 必须为正"};
    }
    if (timescale == timescale_) return *this;
    auto rescaled = rescale(value_, timescale, timescale_, rounding);
    if (!rescaled) return std::move(rescaled).error();
    return MediaTime{rescaled.value(), timescale, clock_};
}

double MediaTime::approximateSeconds() const noexcept {
    if (!valid()) return std::nan("");
    return static_cast<double>(value_) / static_cast<double>(timescale_);
}

std::string MediaTime::describe() const {
    std::ostringstream out;
    out << value_ << '/' << timescale_ << "@clock" << clock_.value();
    return out.str();
}

namespace {

// 把两个时间放到同一个 timescale 上，供比较与加减使用。
Result<std::pair<std::int64_t, std::int64_t>> align(const MediaTime& a,
                                                    const MediaTime& b,
                                                    std::int32_t* timescale) {
    if (!a.valid() || !b.valid()) {
        return Error{domain::core, ErrorCode::invalidArgument,
                     "未初始化的 MediaTime 不能参与运算"};
    }
    if (a.clock() != b.clock()) return clockMismatch(a.clock(), b.clock());

    if (a.timescale() == b.timescale()) {
        *timescale = a.timescale();
        return std::pair{a.value(), b.value()};
    }
    const std::int32_t common = commonTimescale(a.timescale(), b.timescale());
    if (common == 0) {
        return Error{domain::core, ErrorCode::outOfBounds,
                     "两个 timescale 的最小公倍数超出 int32 范围"}
            .with("leftTimescale", std::to_string(a.timescale()))
            .with("rightTimescale", std::to_string(b.timescale()));
    }
    auto left = a.convertedTo(common);
    if (!left) return std::move(left).error();
    auto right = b.convertedTo(common);
    if (!right) return std::move(right).error();
    *timescale = common;
    return std::pair{left.value().value(), right.value().value()};
}

}  // namespace

Result<MediaTime> add(const MediaTime& a, const MediaTime& b) {
    std::int32_t timescale = 0;
    auto aligned = align(a, b, &timescale);
    if (!aligned) return std::move(aligned).error();
    const Wide sum = static_cast<Wide>(aligned.value().first) +
        aligned.value().second;
    if (!fitsInInt64(sum)) return overflowError("时间相加溢出 int64");
    return MediaTime::makeUnchecked(static_cast<std::int64_t>(sum), timescale,
                                    a.clock());
}

Result<MediaTime> subtract(const MediaTime& a, const MediaTime& b) {
    std::int32_t timescale = 0;
    auto aligned = align(a, b, &timescale);
    if (!aligned) return std::move(aligned).error();
    const Wide difference = static_cast<Wide>(aligned.value().first) -
        aligned.value().second;
    if (!fitsInInt64(difference)) return overflowError("时间相减溢出 int64");
    return MediaTime::makeUnchecked(static_cast<std::int64_t>(difference),
                                    timescale, a.clock());
}

Result<std::strong_ordering> compare(const MediaTime& a, const MediaTime& b) {
    if (!a.valid() || !b.valid()) {
        return Error{domain::core, ErrorCode::invalidArgument,
                     "未初始化的 MediaTime 不能比较"};
    }
    if (a.clock() != b.clock()) return clockMismatch(a.clock(), b.clock());
    // 交叉相乘比转换到公共 timescale 更不容易溢出，也不需要 lcm 存在。
    const Wide left = static_cast<Wide>(a.value()) * b.timescale();
    const Wide right = static_cast<Wide>(b.value()) * a.timescale();
    return left <=> right;
}

Result<bool> equals(const MediaTime& a, const MediaTime& b) {
    auto ordering = compare(a, b);
    if (!ordering) return std::move(ordering).error();
    return ordering.value() == std::strong_ordering::equal;
}

Result<TimeRange> TimeRange::make(MediaTime start, MediaTime duration) {
    if (!start.valid() || !duration.valid()) {
        return Error{domain::core, ErrorCode::invalidArgument,
                     "TimeRange 的起点与时长都必须已初始化"};
    }
    if (start.clock() != duration.clock()) {
        return clockMismatch(start.clock(), duration.clock());
    }
    if (duration.value() < 0) {
        return Error{domain::core, ErrorCode::invalidArgument,
                     "TimeRange 的时长不能为负"};
    }
    return TimeRange{start, duration};
}

Result<MediaTime> TimeRange::end() const { return add(start, duration); }

Result<bool> TimeRange::contains(const MediaTime& time) const {
    auto lower = compare(time, start);
    if (!lower) return std::move(lower).error();
    if (lower.value() == std::strong_ordering::less) return false;
    auto limit = end();
    if (!limit) return std::move(limit).error();
    auto upper = compare(time, limit.value());
    if (!upper) return std::move(upper).error();
    return upper.value() == std::strong_ordering::less;
}

}  // namespace pano
