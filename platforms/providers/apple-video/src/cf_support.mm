#include "pano/platforms/apple/cf_support.hpp"

namespace pano::platforms::apple {
namespace {

CFStringRef primariesValue(ColorSpec::Primaries value) {
    switch (value) {
        case ColorSpec::Primaries::bt709:
            return kCMFormatDescriptionColorPrimaries_ITU_R_709_2;
        case ColorSpec::Primaries::bt2020:
            return kCMFormatDescriptionColorPrimaries_ITU_R_2020;
        case ColorSpec::Primaries::p3:
            return kCMFormatDescriptionColorPrimaries_P3_D65;
        case ColorSpec::Primaries::unspecified:
            break;
    }
    return nullptr;
}

CFStringRef transferValue(ColorSpec::Transfer value) {
    switch (value) {
        case ColorSpec::Transfer::bt709:
            return kCMFormatDescriptionTransferFunction_ITU_R_709_2;
        case ColorSpec::Transfer::pq:
            return kCMFormatDescriptionTransferFunction_SMPTE_ST_2084_PQ;
        case ColorSpec::Transfer::hlg:
            return kCMFormatDescriptionTransferFunction_ITU_R_2100_HLG;
        case ColorSpec::Transfer::sRgb:
            return kCMFormatDescriptionTransferFunction_sRGB;
        case ColorSpec::Transfer::linear:
            return kCMFormatDescriptionTransferFunction_Linear;
        case ColorSpec::Transfer::unspecified:
            break;
    }
    return nullptr;
}

CFStringRef matrixValue(ColorSpec::Matrix value) {
    switch (value) {
        case ColorSpec::Matrix::bt709:
            return kCMFormatDescriptionYCbCrMatrix_ITU_R_709_2;
        case ColorSpec::Matrix::bt2020Ncl:
            return kCMFormatDescriptionYCbCrMatrix_ITU_R_2020;
        // BT.601 在这条链上没有对应的 Apple 常量，也不该有：产品编的是
        // BT.709 / BT.2020。它存在是为了让 RGA 那条路能如实说出自己在做什么。
        case ColorSpec::Matrix::bt601:
        case ColorSpec::Matrix::identity:
        case ColorSpec::Matrix::unspecified:
            break;
    }
    return nullptr;
}

bool setDictionaryInt(CFMutableDictionaryRef dictionary, CFStringRef key,
                      std::int64_t value) {
    CfRef<CFNumberRef> number(
        CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &value));
    if (!number) return false;
    CFDictionarySetValue(dictionary, key, number.get());
    return true;
}

}  // namespace

Error osStatusError(const char* stage, OSStatus status, ErrorCode code) {
    return makeError(domain::platform, code,
                     std::string(stage) + " 失败，OSStatus " +
                         std::to_string(static_cast<long>(status)));
}

CfRef<CFMutableDictionaryRef> makeP010PixelBufferAttributes(std::uint32_t width,
                                                            std::uint32_t height) {
    CfRef<CFMutableDictionaryRef> attributes(CFDictionaryCreateMutable(
        kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks));
    if (!attributes) return {};
    if (!setDictionaryInt(attributes.get(), kCVPixelBufferPixelFormatTypeKey,
                          kP010VideoRange) ||
        !setDictionaryInt(attributes.get(), kCVPixelBufferWidthKey, width) ||
        !setDictionaryInt(attributes.get(), kCVPixelBufferHeightKey, height)) {
        return {};
    }
    // 空 IOSurface 字典表示由 CoreVideo 创建 IOSurface backing；Metal 兼容位让
    // 调用方之后能直接建两平面纹理。
    CfRef<CFMutableDictionaryRef> ioSurface(CFDictionaryCreateMutable(
        kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks));
    if (!ioSurface) return {};
    CFDictionarySetValue(attributes.get(), kCVPixelBufferIOSurfacePropertiesKey,
                         ioSurface.get());
    CFDictionarySetValue(attributes.get(), kCVPixelBufferMetalCompatibilityKey,
                         kCFBooleanTrue);
    return attributes;
}

void attachColorSpec(CVPixelBufferRef buffer, const ColorSpec& color) {
    const auto attach = [&](CFStringRef key, CFStringRef value) {
        if (value == nullptr) return;
        CVBufferSetAttachment(buffer, key, value, kCVAttachmentMode_ShouldPropagate);
    };
    attach(kCVImageBufferColorPrimariesKey, primariesValue(color.primaries));
    attach(kCVImageBufferTransferFunctionKey, transferValue(color.transfer));
    attach(kCVImageBufferYCbCrMatrixKey, matrixValue(color.matrix));
}

MediaTime fromCmTime(CMTime value, ClockID clock) {
    if (!CMTIME_IS_NUMERIC(value) || value.timescale <= 0) return {};
    return MediaTime::makeUnchecked(value.value, value.timescale, clock);
}

CMTime toCmTime(const MediaTime& value) {
    if (!value.valid()) return kCMTimeInvalid;
    return CMTimeMake(value.value(), value.timescale());
}

}  // namespace pano::platforms::apple
