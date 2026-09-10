#include "pano/core/error.hpp"

#include <sstream>
#include <utility>

namespace pano {

std::string_view describe(ErrorCode code) noexcept {
    switch (code) {
        case ErrorCode::invalidArgument: return "invalidArgument";
        case ErrorCode::invalidFormat: return "invalidFormat";
        case ErrorCode::outOfBounds: return "outOfBounds";
        case ErrorCode::unsupported: return "unsupported";
        case ErrorCode::unsupportedCombination: return "unsupportedCombination";
        case ErrorCode::incompatibleSurface: return "incompatibleSurface";
        case ErrorCode::resourceMismatch: return "resourceMismatch";
        case ErrorCode::insufficientMemory: return "insufficientMemory";
        case ErrorCode::deviceLost: return "deviceLost";
        case ErrorCode::wouldBlock: return "wouldBlock";
        case ErrorCode::notReady: return "notReady";
        case ErrorCode::cancelled: return "cancelled";
        case ErrorCode::ioError: return "ioError";
        case ErrorCode::internalError: return "internalError";
    }
    return "unknown";
}

Error& Error::at(StageID stage) & {
    stage_ = stage;
    return *this;
}

Error&& Error::at(StageID stage) && {
    stage_ = stage;
    return std::move(*this);
}

Error& Error::at(FrameID frame) & {
    frame_ = frame;
    return *this;
}

Error&& Error::at(FrameID frame) && {
    frame_ = frame;
    return std::move(*this);
}

Error& Error::with(std::string key, std::string value) & {
    context_.push_back(ErrorContext{std::move(key), std::move(value)});
    return *this;
}

Error&& Error::with(std::string key, std::string value) && {
    context_.push_back(ErrorContext{std::move(key), std::move(value)});
    return std::move(*this);
}

Error& Error::causedBy(Error cause) & {
    cause_ = std::make_shared<const Error>(std::move(cause));
    return *this;
}

Error&& Error::causedBy(Error cause) && {
    cause_ = std::make_shared<const Error>(std::move(cause));
    return std::move(*this);
}

std::string Error::describe() const {
    std::ostringstream out;
    out << domain_.name() << '/' << pano::describe(code_) << ": " << message_;
    if (stage_) out << " [stage=" << stage_->value() << ']';
    if (frame_) out << " [frame=" << pano::describe(*frame_) << ']';
    for (const ErrorContext& entry : context_) {
        out << " [" << entry.key << '=' << entry.value << ']';
    }
    // 因果链完整展开：底层 provider 的原始失败往往才是真正有用的那条。
    for (const Error* cause = cause_.get(); cause != nullptr;
         cause = cause->cause_.get()) {
        out << "\n  caused by " << cause->domain_.name() << '/'
            << pano::describe(cause->code_) << ": " << cause->message_;
    }
    return out.str();
}

}  // namespace pano
