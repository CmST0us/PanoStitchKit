#pragma once

// Result<T> 是本 SDK 传递失败的唯一方式。缺能力、格式不符、预算不足都是
// 正常结果，用返回值表达；异常只留给违反接口契约的编程错误。
//
// 这里不使用 std::expected：本项目的基线是 C++20。

#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "pano/core/error.hpp"

namespace pano {

template <typename T>
class [[nodiscard]] Result {
public:
    using value_type = T;

    Result(T value) : value_(std::move(value)) {}
    Result(Error error) : error_(std::move(error)) {}

    bool hasValue() const noexcept { return value_.has_value(); }
    explicit operator bool() const noexcept { return hasValue(); }

    // 前置条件：hasValue()。违反它是编程错误，不是可预期的运行时状况。
    T& value() & { return *checked(); }
    const T& value() const& { return *checked(); }
    T&& value() && { return std::move(*checked()); }

    // 前置条件：!hasValue()。
    const Error& error() const& { return *checkedError(); }
    Error&& error() && { return std::move(*checkedError()); }

    template <typename U>
    T valueOr(U&& fallback) const& {
        return value_ ? *value_ : static_cast<T>(std::forward<U>(fallback));
    }

private:
    T* checked() {
        if (!value_) throw std::logic_error(error_->describe());
        return &*value_;
    }
    const T* checked() const {
        if (!value_) throw std::logic_error(error_->describe());
        return &*value_;
    }
    Error* checkedError() {
        if (!error_) {
            throw std::logic_error("Result holds a value, not an error");
        }
        return &*error_;
    }
    const Error* checkedError() const {
        if (!error_) {
            throw std::logic_error("Result holds a value, not an error");
        }
        return &*error_;
    }

    std::optional<T> value_;
    std::optional<Error> error_;
};

// 只表达成功或失败的操作。
template <>
class [[nodiscard]] Result<void> {
public:
    Result() noexcept = default;
    Result(Error error) : error_(std::move(error)) {}

    bool hasValue() const noexcept { return !error_.has_value(); }
    explicit operator bool() const noexcept { return hasValue(); }

    const Error& error() const& { return *checkedError(); }
    Error&& error() && { return std::move(*checkedError()); }

private:
    Error* checkedError() {
        if (!error_) throw std::logic_error("Result holds success, not error");
        return &*error_;
    }
    const Error* checkedError() const {
        if (!error_) throw std::logic_error("Result holds success, not error");
        return &*error_;
    }

    std::optional<Error> error_;
};

using Status = Result<void>;

inline Status success() noexcept { return Status{}; }

// 构造一个失败结果的简写。
inline Error makeError(ErrorDomain domain, ErrorCode code,
                       std::string message) {
    return Error{domain, code, std::move(message)};
}

}  // namespace pano
