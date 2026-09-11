#pragma once

// CoreFoundation / CoreMedia 的共用支撑：所有权包装、OSStatus 转错误、时间换算、
// P010 的 pixel buffer 属性、颜色标签附着。
//
// 编码器与解码器都要用。放在一处不是为了少打字——这几件事各写一遍时**很容易只
// 改一边**：比如颜色标签的映射在编码侧加了 BT.2020 而解码侧没加，结果是同一条流
// 编出去和解回来的标签不一致，而那不报错。

#include <cstdint>
#include <string>
#include <vector>

#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>

#include "pano/contracts/image.hpp"
#include "pano/core/result.hpp"
#include "pano/core/time.hpp"

namespace pano::platforms::apple {

// CoreFoundation 的所有权包装。CF 的 Create/Copy 规则是"谁创建谁释放"，而这些
// 路径上有十几个中途返回——手写 CFRelease 少一处就是泄漏，而泄漏不报错。
template <typename T>
class CfRef {
public:
    CfRef() = default;
    explicit CfRef(T value) noexcept : value_(value) {}
    ~CfRef() {
        if (value_ != nullptr) CFRelease(value_);
    }
    CfRef(CfRef&& other) noexcept : value_(other.value_) { other.value_ = nullptr; }
    CfRef& operator=(CfRef&& other) noexcept {
        if (this != &other) {
            if (value_ != nullptr) CFRelease(value_);
            value_ = other.value_;
            other.value_ = nullptr;
        }
        return *this;
    }
    CfRef(const CfRef&) = delete;
    CfRef& operator=(const CfRef&) = delete;

    T get() const noexcept { return value_; }
    explicit operator bool() const noexcept { return value_ != nullptr; }

private:
    T value_ = nullptr;
};

Error osStatusError(const char* stage, OSStatus status,
                    ErrorCode code = ErrorCode::ioError);

// 只用 video-range P010。full-range 不是不能解，而是产品路径不用它——默默接受会让
// "范围标错"的码流一路走到底，颜色整体偏掉且不报错。
inline constexpr OSType kP010VideoRange =
    kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange;

CfRef<CFMutableDictionaryRef> makeP010PixelBufferAttributes(std::uint32_t width,
                                                            std::uint32_t height);

// 给 CVPixelBuffer 贴上颜色标签。**取值未指定时什么都不贴**——贴一个猜出来的值
// 会把"调用方没想清楚"变成一个看起来正常的结果。
void attachColorSpec(CVPixelBufferRef buffer, const ColorSpec& color);

MediaTime fromCmTime(CMTime value, ClockID clock);
CMTime toCmTime(const MediaTime& value);

}  // namespace pano::platforms::apple
