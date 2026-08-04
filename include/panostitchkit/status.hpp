#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace panostitchkit {

enum class ErrorCode {
    ok = 0,
    invalid_argument,
    invalid_format,
    out_of_bounds,
    unsupported,
    io_error,
};

struct Status {
    ErrorCode code = ErrorCode::ok;
    std::string message;

    static Status success() { return {}; }

    static Status error(ErrorCode code, std::string message) {
        return Status{code, std::move(message)};
    }

    bool ok() const noexcept { return code == ErrorCode::ok; }
    explicit operator bool() const noexcept { return ok(); }
};

template <typename T>
class Result {
public:
    Result(T value) : value_(std::move(value)), status_(Status::success()) {}
    Result(Status status) : status_(std::move(status)) {
        if (status_.ok()) {
            status_ = Status::error(ErrorCode::invalid_argument,
                                    "a failed Result must carry an error status");
        }
    }

    bool ok() const noexcept { return value_.has_value(); }
    explicit operator bool() const noexcept { return ok(); }

    const Status& status() const noexcept { return status_; }

    T& value() & {
        if (!value_) {
            throw std::logic_error(status_.message);
        }
        return *value_;
    }

    const T& value() const& {
        if (!value_) {
            throw std::logic_error(status_.message);
        }
        return *value_;
    }

    T&& value() && {
        if (!value_) {
            throw std::logic_error(status_.message);
        }
        return std::move(*value_);
    }

private:
    std::optional<T> value_;
    Status status_;
};

}  // namespace panostitchkit

