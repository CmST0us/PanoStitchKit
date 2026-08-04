#pragma once

#include <cstdint>
#include <limits>

namespace panostitchkit::internal {

// 私有 runtime Host 的初始化配置代际。调用方必须在 Host 自身互斥锁内推进、
// 读取和比较；本类只负责永不回绕的数值语义，不自行提供同步。
class DjiConfigurationGeneration {
public:
    explicit DjiConfigurationGeneration(
        std::uint64_t initial_value = 0U) noexcept
        : value_(initial_value) {}

    void advance() noexcept {
        if (exhausted_) {
            return;
        }
        if (value_ == std::numeric_limits<std::uint64_t>::max()) {
            // 不回绕到旧 token。达到上限后的下一次配置切换会永久关闭所有
            // at-generation 调用，但不影响调用方显式使用底层直接 stitch API。
            exhausted_ = true;
            return;
        }
        ++value_;
    }

    std::uint64_t value() const noexcept { return value_; }

    bool matches(std::uint64_t expected) const noexcept {
        return !exhausted_ && value_ == expected;
    }

private:
    std::uint64_t value_ = 0U;
    bool exhausted_ = false;
};

}  // namespace panostitchkit::internal
