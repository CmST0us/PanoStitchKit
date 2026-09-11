#include "pano/platforms/apple/hevc_decoder.hpp"

#include <array>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <VideoToolbox/VideoToolbox.h>

namespace pano::platforms::apple {
namespace {

// CoreFoundation 的所有权包装。CF 的 Create/Copy 规则是"谁创建谁释放"，而这条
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
                    ErrorCode code = ErrorCode::ioError) {
    return makeError(domain::platform, code,
                     std::string(stage) + " 失败，OSStatus " +
                         std::to_string(static_cast<long>(status)));
}

bool dimensionsAreValid(std::uint32_t width, std::uint32_t height) {
    return width != 0U && height != 0U && (width % 2U) == 0U &&
           (height % 2U) == 0U && width <= 0x7FFFFFFFU && height <= 0x7FFFFFFFU;
}

bool setDictionaryInt(CFMutableDictionaryRef dictionary, CFStringRef key,
                      std::int64_t value) {
    CfRef<CFNumberRef> number(
        CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &value));
    if (!number) return false;
    CFDictionarySetValue(dictionary, key, number.get());
    return true;
}

// 只接受 video-range P010。full-range 不是不能解，而是产品路径不用它——默默接受
// 会让"范围标错"的码流一路走到底，颜色整体偏掉且不报错。
constexpr OSType kP010VideoRange = kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange;

CfRef<CFMutableDictionaryRef> makePixelBufferAttributes(std::uint32_t width,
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
    // 调用方之后能直接建两平面纹理。本切片只读回 host，但属性照搬——改了它，
    // 原生那一路迁过来时的行为就与旧实现不同了。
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

MediaTime fromCmTime(CMTime value, ClockID clock) {
    if (!CMTIME_IS_NUMERIC(value) || value.timescale <= 0) return {};
    return MediaTime::makeUnchecked(value.value, value.timescale, clock);
}

CMTime toCmTime(const MediaTime& value) {
    if (!value.valid()) return kCMTimeInvalid;
    return CMTimeMake(value.value(), value.timescale());
}

bool sessionUsesHardware(VTDecompressionSessionRef session) {
    CFBooleanRef flag = nullptr;
    const OSStatus status = VTSessionCopyProperty(
        session, kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder,
        kCFAllocatorDefault, &flag);
    if (status != noErr || flag == nullptr) return false;
    const bool used = CFBooleanGetValue(flag) != 0;
    CFRelease(flag);
    return used;
}

// 把 CVPixelBuffer 的两个平面拷进自带存储的 P010 帧。
//
// **在回调里就拷**，而不是像旧实现那样留住 CVPixelBuffer 之后再拷。本切片只交出
// host 帧，留住那个 buffer 没有意义——而留住它就要管它的生存期，那是原生那一路
// 的事。拷贝的字节与旧实现一致，只是时机不同。
Result<P010Buffer> copyToHost(CVPixelBufferRef buffer) {
    if (CVPixelBufferGetPixelFormatType(buffer) != kP010VideoRange ||
        CVPixelBufferGetPlaneCount(buffer) != 2U) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "解码输出不是双平面 video-range P010");
    }
    const auto width = static_cast<std::uint32_t>(CVPixelBufferGetWidth(buffer));
    const auto height = static_cast<std::uint32_t>(CVPixelBufferGetHeight(buffer));
    auto allocated = P010Buffer::allocate(width, height);
    if (!allocated) return std::move(allocated).error();
    P010Buffer frame = std::move(allocated).value();

    // 锁是承重的，不是形式：去掉它之后 CVPixelBufferGetBaseAddressOfPlane 返回
    // 空指针，整条路径当场失败（变异验证过）。
    const CVReturn locked =
        CVPixelBufferLockBaseAddress(buffer, kCVPixelBufferLock_ReadOnly);
    if (locked != kCVReturnSuccess) {
        return osStatusError("锁定 P010 CVPixelBuffer", locked);
    }
    struct Unlock {
        CVPixelBufferRef buffer;
        ~Unlock() {
            CVPixelBufferUnlockBaseAddress(buffer, kCVPixelBufferLock_ReadOnly);
        }
    } unlock{buffer};

    const auto* luma = static_cast<const std::uint8_t*>(
        CVPixelBufferGetBaseAddressOfPlane(buffer, 0));
    const auto* chroma = static_cast<const std::uint8_t*>(
        CVPixelBufferGetBaseAddressOfPlane(buffer, 1));
    if (luma == nullptr || chroma == nullptr) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "P010 CVPixelBuffer 的平面地址为空");
    }
    // 两个平面各取各的跨度。
    //
    // 实测下来这两个值**相等**（320 宽时都是 640），而且对 P010 是按构造相等的：
    // 亮度一行 width 个 uint16，色度一行是 width/2 对交错 CbCr，也是 width 个
    // uint16。所以把色度写成 lumaStride 的变异一处都不失败——那不是覆盖漏洞，是
    // 这个格式的性质。仍然各取各的，因为 CVPixelBuffer 并不保证两个平面同样对齐。
    const std::size_t lumaStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0);
    const std::size_t chromaStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1);
    const std::size_t rowBytes = std::size_t(width) * sizeof(std::uint16_t);
    if (lumaStride < rowBytes || chromaStride < rowBytes) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "P010 平面的行跨度小于行长");
    }
    for (std::uint32_t y = 0; y < height; ++y) {
        std::memcpy(frame.luma.data() + std::size_t(y) * width,
                    luma + std::size_t(y) * lumaStride, rowBytes);
    }
    for (std::uint32_t y = 0; y < height / 2U; ++y) {
        std::memcpy(frame.chroma.data() + std::size_t(y) * width,
                    chroma + std::size_t(y) * chromaStride, rowBytes);
    }
    return frame;
}

}  // namespace

bool videoToolboxAvailable() noexcept { return true; }

struct HevcDecoder::State {
    explicit State(HevcDecoderConfig value) : config(std::move(value)) {}
    ~State() {
        if (session != nullptr) {
            VTDecompressionSessionFinishDelayedFrames(session);
            VTDecompressionSessionWaitForAsynchronousFrames(session);
            VTDecompressionSessionInvalidate(session);
            CFRelease(session);
        }
        if (formatDescription != nullptr) CFRelease(formatDescription);
    }

    HevcDecoderConfig config;
    VTDecompressionSessionRef session = nullptr;
    CMVideoFormatDescriptionRef formatDescription = nullptr;
    bool hardwareAccelerated = false;
    bool finished = false;

    std::mutex mutex;
    std::vector<DecodedFrame> queue;
    // 回调里发生的错误要带到下一次同步调用上。回调不能返回错误码，静默吞掉的话
    // 表现是"帧数少了"，而不是一个能查的失败。
    std::string callbackFailure;

    static void outputCallback(void* refcon, void*, OSStatus status,
                               VTDecodeInfoFlags flags, CVImageBufferRef buffer,
                               CMTime pts, CMTime duration) noexcept {
        auto* self = static_cast<State*>(refcon);
        try {
            self->handleOutput(status, flags, buffer, pts, duration);
        } catch (...) {
            std::lock_guard<std::mutex> lock(self->mutex);
            if (self->callbackFailure.empty()) {
                self->callbackFailure = "VideoToolbox 解码回调抛出了异常";
            }
        }
    }

    void fail(std::string reason) {
        std::lock_guard<std::mutex> lock(mutex);
        if (callbackFailure.empty()) callbackFailure = std::move(reason);
    }

    void handleOutput(OSStatus status, VTDecodeInfoFlags flags,
                      CVImageBufferRef buffer, CMTime pts, CMTime duration) {
        if (status != noErr) {
            fail("VideoToolbox 解码回调报错，OSStatus " +
                 std::to_string(static_cast<long>(status)));
            return;
        }
        if ((flags & kVTDecodeInfo_FrameDropped) != 0 || buffer == nullptr) {
            fail("VideoToolbox 丢弃了解码帧");
            return;
        }
        auto host = copyToHost(buffer);
        if (!host) {
            fail(std::move(host).error().message());
            return;
        }
        DecodedFrame frame;
        frame.presentationTime = fromCmTime(pts, clocks::presentation);
        frame.duration = fromCmTime(duration, clocks::presentation);
        frame.host = std::make_shared<P010Buffer>(std::move(host).value());
        std::lock_guard<std::mutex> lock(mutex);
        queue.push_back(std::move(frame));
    }

    Status drainTo(std::vector<DecodedFrame>& completed) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!callbackFailure.empty()) {
            return makeError(domain::platform, ErrorCode::ioError, callbackFailure);
        }
        completed.insert(completed.end(), std::make_move_iterator(queue.begin()),
                         std::make_move_iterator(queue.end()));
        queue.clear();
        return success();
    }
};

HevcDecoder::HevcDecoder(std::unique_ptr<State> state) : state_(std::move(state)) {}
HevcDecoder::~HevcDecoder() = default;

bool HevcDecoder::hardwareAccelerated() const noexcept {
    return state_ != nullptr && state_->hardwareAccelerated;
}

Result<std::unique_ptr<HevcDecoder>> HevcDecoder::create(
    const HevcDecoderConfig& config) {
    if (Status valid = validateDecoderConfig(config); !valid) {
        return std::move(valid).error();
    }
    auto state = std::make_unique<State>(config);
    const std::array<const std::uint8_t*, 3> pointers = {
        config.parameterSets.vps.data(), config.parameterSets.sps.data(),
        config.parameterSets.pps.data()};
    const std::array<std::size_t, 3> sizes = {config.parameterSets.vps.size(),
                                              config.parameterSets.sps.size(),
                                              config.parameterSets.pps.size()};
    OSStatus status = CMVideoFormatDescriptionCreateFromHEVCParameterSets(
        kCFAllocatorDefault, pointers.size(), pointers.data(), sizes.data(),
        config.parameterSets.nalLengthSize, nullptr, &state->formatDescription);
    if (status != noErr || state->formatDescription == nullptr) {
        return osStatusError("从 VPS/SPS/PPS 创建 HEVC 格式描述", status,
                             ErrorCode::invalidFormat);
    }

    CfRef<CFMutableDictionaryRef> specification(CFDictionaryCreateMutable(
        kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks));
    if (!specification) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "无法创建 VideoToolbox 解码器配置");
    }
    CFDictionarySetValue(
        specification.get(),
        kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder,
        kCFBooleanTrue);
    if (config.requireHardware) {
        CFDictionarySetValue(
            specification.get(),
            kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder,
            kCFBooleanTrue);
    }

    const CMVideoDimensions dimensions =
        CMVideoFormatDescriptionGetDimensions(state->formatDescription);
    if (!dimensionsAreValid(static_cast<std::uint32_t>(dimensions.width),
                            static_cast<std::uint32_t>(dimensions.height))) {
        return makeError(domain::platform, ErrorCode::invalidFormat,
                         "HEVC SPS 给出的尺寸不是有效的偶数尺寸");
    }
    auto attributes =
        makePixelBufferAttributes(static_cast<std::uint32_t>(dimensions.width),
                                  static_cast<std::uint32_t>(dimensions.height));
    if (!attributes) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "无法创建 P010 的 decode attributes");
    }

    VTDecompressionOutputCallbackRecord callback = {&State::outputCallback,
                                                    state.get()};
    status = VTDecompressionSessionCreate(
        kCFAllocatorDefault, state->formatDescription, specification.get(),
        attributes.get(), &callback, &state->session);
    if (status != noErr || state->session == nullptr) {
        return osStatusError("创建 HEVC 硬件解码器", status, ErrorCode::unsupported);
    }
    state->hardwareAccelerated = sessionUsesHardware(state->session);
    if (config.requireHardware && !state->hardwareAccelerated) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "VideoToolbox 未确认使用硬件 HEVC 解码器");
    }
    return std::unique_ptr<HevcDecoder>(new HevcDecoder(std::move(state)));
}

Status HevcDecoder::decode(std::span<const std::uint8_t> accessUnit,
                           MediaTime presentationTime, MediaTime decodeTime,
                           MediaTime duration,
                           std::vector<DecodedFrame>& completed) {
    State& state = *state_;
    if (state.session == nullptr || state.finished) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "解码器已经结束或未就绪");
    }
    if (!presentationTime.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "解码样本必须提供有效的 PTS");
    }
    // NAL 边界由容器插件校验——同一份规则，不在这里重写一遍。
    if (Status valid = containers::hevc::validateAccessUnit(
            accessUnit.data(), accessUnit.size(),
            state.config.parameterSets.nalLengthSize);
        !valid) {
        return valid;
    }

    CMBlockBufferRef rawBlock = nullptr;
    OSStatus status = CMBlockBufferCreateWithMemoryBlock(
        kCFAllocatorDefault, nullptr, accessUnit.size(), kCFAllocatorDefault,
        nullptr, 0, accessUnit.size(), 0, &rawBlock);
    CfRef<CMBlockBufferRef> block(rawBlock);
    if (status != noErr || !block) {
        return osStatusError("创建 HEVC CMBlockBuffer", status);
    }
    status = CMBlockBufferReplaceDataBytes(accessUnit.data(), block.get(), 0,
                                           accessUnit.size());
    if (status != noErr) {
        return osStatusError("复制 HEVC access unit", status);
    }

    const CMSampleTimingInfo timing = {toCmTime(duration),
                                       toCmTime(presentationTime),
                                       toCmTime(decodeTime)};
    const std::size_t sampleSize = accessUnit.size();
    CMSampleBufferRef rawSample = nullptr;
    status = CMSampleBufferCreateReady(kCFAllocatorDefault, block.get(),
                                       state.formatDescription, 1, 1, &timing, 1,
                                       &sampleSize, &rawSample);
    CfRef<CMSampleBufferRef> sampleBuffer(rawSample);
    if (status != noErr || !sampleBuffer) {
        return osStatusError("创建 HEVC CMSampleBuffer", status);
    }

    VTDecodeInfoFlags flags = 0;
    status = VTDecompressionSessionDecodeFrame(
        state.session, sampleBuffer.get(),
        kVTDecodeFrame_EnableAsynchronousDecompression, nullptr, &flags);
    if (status != noErr) {
        return osStatusError("提交 HEVC 解码样本", status);
    }
    if ((flags & kVTDecodeInfo_FrameDropped) != 0) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "VideoToolbox 同步丢弃了解码帧");
    }
    return state.drainTo(completed);
}

Status HevcDecoder::drain(std::vector<DecodedFrame>& completed) {
    return state_->drainTo(completed);
}

Status HevcDecoder::finish(std::vector<DecodedFrame>& completed) {
    State& state = *state_;
    if (state.session == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "解码器未就绪");
    }
    if (!state.finished) {
        OSStatus status = VTDecompressionSessionFinishDelayedFrames(state.session);
        if (status != noErr) return osStatusError("结束 HEVC 解码", status);
        status = VTDecompressionSessionWaitForAsynchronousFrames(state.session);
        if (status != noErr) return osStatusError("等待 HEVC 异步解码", status);
        state.finished = true;
    }
    return state.drainTo(completed);
}

}  // namespace pano::platforms::apple
