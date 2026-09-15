#include "pano/core/timeline.hpp"
#include "pano/platforms/apple/hevc_encoder.hpp"

#include <cstring>
#include <mutex>
#include <unordered_map>
#include <string>
#include <utility>

#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <VideoToolbox/VideoToolbox.h>

#include "pano/platforms/apple/cf_support.hpp"

namespace pano::platforms::apple {
namespace {

// 这三个映射只在设置**编码器属性**时用；给 CVPixelBuffer 贴标签走
// cf_support.hpp 的 attachColorSpec。两处的取值必须一致，否则同一条流编出去和
// 解回来的标签会不同，而那不报错——所以属性这一侧同样**不做兜底**：未指定的取值
// 返回 nullptr，设置属性直接失败。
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

Status setSessionProperty(VTCompressionSessionRef session, CFStringRef key,
                          CFTypeRef value, const char* stage) {
    if (value == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         std::string(stage) + "：这个取值没有对应的 VideoToolbox 常量");
    }
    const OSStatus status = VTSessionSetProperty(session, key, value);
    if (status != noErr) return osStatusError(stage, status);
    return success();
}

Status setSessionInt(VTCompressionSessionRef session, CFStringRef key,
                     std::int64_t value, const char* stage) {
    CfRef<CFNumberRef> number(
        CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &value));
    if (!number) {
        return makeError(domain::platform, ErrorCode::ioError,
                         std::string(stage) + "：无法创建 CFNumber");
    }
    return setSessionProperty(session, key, number.get(), stage);
}

Status setSessionDouble(VTCompressionSessionRef session, CFStringRef key,
                        double value, const char* stage) {
    CfRef<CFNumberRef> number(
        CFNumberCreate(kCFAllocatorDefault, kCFNumberDoubleType, &value));
    if (!number) {
        return makeError(domain::platform, ErrorCode::ioError,
                         std::string(stage) + "：无法创建 CFNumber");
    }
    return setSessionProperty(session, key, number.get(), stage);
}

bool isSyncSample(CMSampleBufferRef sampleBuffer) {
    CFArrayRef attachments =
        CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, false);
    if (attachments == nullptr || CFArrayGetCount(attachments) == 0) {
        // 没有附件数组时 VideoToolbox 的约定是"这是同步帧"。
        return true;
    }
    const auto entry = static_cast<CFDictionaryRef>(
        CFArrayGetValueAtIndex(attachments, 0));
    if (entry == nullptr) return true;
    CFBooleanRef notSync = nullptr;
    if (!CFDictionaryGetValueIfPresent(
            entry, kCMSampleAttachmentKey_NotSync,
            reinterpret_cast<const void**>(&notSync))) {
        return true;
    }
    return notSync == nullptr || CFBooleanGetValue(notSync) == 0;
}

// 从 format description 取完整 hvcC。
//
// **不从 VPS/SPS/PPS 重新组装**：那要猜 profile compatibility、constraint、level
// 与 temporal-layer 字段，猜错了要到播放端才发现。
Result<std::vector<std::uint8_t>> extractHvcC(CMFormatDescriptionRef format) {
    if (format == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "HEVC format description 为空");
    }
    const CFTypeRef extension = CMFormatDescriptionGetExtension(
        format, kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms);
    if (extension == nullptr || CFGetTypeID(extension) != CFDictionaryGetTypeID()) {
        return makeError(domain::platform, ErrorCode::invalidFormat,
                         "HEVC format description 缺少 sample-description atoms");
    }
    const CFTypeRef value =
        CFDictionaryGetValue(static_cast<CFDictionaryRef>(extension), CFSTR("hvcC"));
    if (value == nullptr || CFGetTypeID(value) != CFDataGetTypeID()) {
        return makeError(domain::platform, ErrorCode::invalidFormat,
                         "HEVC format description 缺少 hvcC atom");
    }
    const auto data = static_cast<CFDataRef>(value);
    const CFIndex size = CFDataGetLength(data);
    constexpr CFIndex kMaximumHvccBytes = 16 * 1024 * 1024;
    if (size <= 0 || size > kMaximumHvccBytes) {
        return makeError(domain::platform, ErrorCode::invalidFormat,
                         "hvcC atom 的长度不合理");
    }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    CFDataGetBytes(data, CFRangeMake(0, size), bytes.data());
    return bytes;
}

}  // namespace

bool videoToolboxEncoderAvailable() noexcept { return true; }

struct HevcEncoder::State {
    explicit State(HevcEncoderConfig value) : config(std::move(value)) {}
    ~State() {
        if (session != nullptr) {
            VTCompressionSessionCompleteFrames(session, kCMTimeInvalid);
            VTCompressionSessionInvalidate(session);
            CFRelease(session);
        }
        if (inputPool != nullptr) CFRelease(inputPool);
    }

    HevcEncoderConfig config;
    VTCompressionSessionRef session = nullptr;
    CVPixelBufferPoolRef inputPool = nullptr;
    bool hardwareAccelerated = false;
    bool finished = false;

    std::mutex mutex;
    std::vector<containers::hevc::Sample> queue;
    std::string callbackFailure;
    std::uintptr_t nextNative = 1;
    std::unordered_map<std::uintptr_t, std::shared_ptr<void>> nativeFrames;
    std::shared_ptr<void> releaseNative(void* reference) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto key = reinterpret_cast<std::uintptr_t>(reference);
        auto found = nativeFrames.find(key);
        if (found == nativeFrames.end()) return {};
        auto owner = std::move(found->second);
        nativeFrames.erase(found);
        return owner;
    }

    void fail(std::string reason) {
        std::lock_guard<std::mutex> lock(mutex);
        if (callbackFailure.empty()) callbackFailure = std::move(reason);
    }

    static void outputCallback(void* refcon, void* source, OSStatus status,
                               VTEncodeInfoFlags flags,
                               CMSampleBufferRef sampleBuffer) noexcept {
        auto* self = static_cast<State*>(refcon);
        Timeline::event("vt.encode.callback", sampleBuffer ? fromCmTime(CMSampleBufferGetPresentationTimeStamp(sampleBuffer), clocks::presentation) : MediaTime{}, reinterpret_cast<std::uintptr_t>(self), status);
        auto hold = self->releaseNative(source);
        try {
            self->handleOutput(status, flags, sampleBuffer);
        } catch (...) {
            self->fail("VideoToolbox 编码回调抛出了异常");
        }
    }

    void handleOutput(OSStatus status, VTEncodeInfoFlags flags,
                      CMSampleBufferRef sampleBuffer) {
        if (status != noErr) {
            fail("VideoToolbox 编码回调报错，OSStatus " +
                 std::to_string(static_cast<long>(status)));
            return;
        }
        if ((flags & kVTEncodeInfo_FrameDropped) != 0 || sampleBuffer == nullptr ||
            !CMSampleBufferDataIsReady(sampleBuffer)) {
            fail("VideoToolbox 丢弃了编码帧");
            return;
        }
        CMBlockBufferRef block = CMSampleBufferGetDataBuffer(sampleBuffer);
        if (block == nullptr) {
            fail("编码样本缺少 CMBlockBuffer");
            return;
        }

        containers::hevc::Sample sample;
        const std::size_t length = CMBlockBufferGetDataLength(block);
        sample.data.resize(length);
        const OSStatus copied =
            CMBlockBufferCopyDataBytes(block, 0, length, sample.data.data());
        if (copied != noErr) {
            fail("复制 HEVC 编码样本失败，OSStatus " +
                 std::to_string(static_cast<long>(copied)));
            return;
        }
        sample.presentationTime = fromCmTime(
            CMSampleBufferGetPresentationTimeStamp(sampleBuffer),
            clocks::presentation);
        sample.decodeTime =
            fromCmTime(CMSampleBufferGetDecodeTimeStamp(sampleBuffer),
                       clocks::decode);
        sample.duration = fromCmTime(CMSampleBufferGetDuration(sampleBuffer),
                                     clocks::presentation);
        if (!sample.presentationTime.valid() || !sample.duration.valid() ||
            sample.duration.value() <= 0) {
            fail("编码样本缺少有效的 PTS 或正的 duration");
            return;
        }
        if (!sample.decodeTime.valid()) {
            // 禁止帧重排时 VideoToolbox 常以 invalid 表示 DTS 与 PTS 相同。
            // **允许重排时绝不补**——那时 invalid 意味着真的缺失，猜一个值会把
            // 整条流的顺序搞错。
            if (config.allowFrameReordering) {
                fail("允许帧重排的编码样本缺少 DTS");
                return;
            }
            sample.decodeTime = MediaTime::makeUnchecked(
                sample.presentationTime.value(),
                sample.presentationTime.timescale(), clocks::decode);
        }
        sample.keyframe = isSyncSample(sampleBuffer);
        if (sample.keyframe) {
            CMFormatDescriptionRef format =
                CMSampleBufferGetFormatDescription(sampleBuffer);
            auto hvcc = extractHvcC(format);
            if (!hvcc) {
                fail(std::move(hvcc).error().message());
                return;
            }
            auto record = containers::hevc::parseConfigurationRecord(hvcc.value());
            if (!record) {
                fail(std::move(record).error().message());
                return;
            }
            auto sets = containers::hevc::extractParameterSets(record.value());
            if (!sets) {
                fail(std::move(sets).error().message());
                return;
            }
            sample.parameterSets = std::move(sets).value();
            sample.decoderConfigurationRecord = std::move(hvcc).value();
        }
        // 边界校验用容器插件那一份，不在这里重写。
        if (Status valid = containers::hevc::validateAccessUnit(sample.data, 4U);
            !valid) {
            fail(std::move(valid).error().message());
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        queue.push_back(std::move(sample));
    }

    Status drainTo(std::vector<containers::hevc::Sample>& completed) {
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

HevcEncoder::HevcEncoder(std::unique_ptr<State> state) : state_(std::move(state)) {}
HevcEncoder::~HevcEncoder() = default;

bool HevcEncoder::hardwareAccelerated() const noexcept {
    return state_ != nullptr && state_->hardwareAccelerated;
}

Result<std::unique_ptr<HevcEncoder>> HevcEncoder::create(
    const HevcEncoderConfig& config) {
    if (Status valid = validateEncoderConfig(config); !valid) {
        return std::move(valid).error();
    }
    auto state = std::make_unique<State>(config);
    CfRef<CFMutableDictionaryRef> specification(CFDictionaryCreateMutable(
        kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks));
    if (!specification) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "无法创建 VideoToolbox 编码器配置");
    }
    CFDictionarySetValue(
        specification.get(),
        kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder,
        kCFBooleanTrue);
    if (config.requireHardware) {
        CFDictionarySetValue(
            specification.get(),
            kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder,
            kCFBooleanTrue);
    }
    auto attributes = makeP010PixelBufferAttributes(config.width, config.height);
    if (!attributes) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "无法创建 P010 的 source attributes");
    }

    OSStatus status = VTCompressionSessionCreate(
        kCFAllocatorDefault, static_cast<std::int32_t>(config.width),
        static_cast<std::int32_t>(config.height), kCMVideoCodecType_HEVC,
        specification.get(), attributes.get(), nullptr, &State::outputCallback,
        state.get(), &state->session);
    if (status != noErr || state->session == nullptr) {
        return osStatusError("创建 HEVC 硬件编码器", status, ErrorCode::unsupported);
    }

    // 属性逐条设置，任何一条失败就整体失败——静默忽略一条属性的后果是码流的某个
    // 性质与配置不符，而那只有在下游解出来之后才看得见。
    //
    // **顺序与旧实现逐条一致，而且这不是洁癖**：第一版按"同类归拢"排过一次，
    // 结果第 0 个样本的码流与旧实现不同（其余七个相同）。VideoToolbox 会在设置
    // 属性的过程中逐步确定码率控制的初始状态，顺序一变，第一帧的决策就变。
    // 详见 ROADMAP 里这一节。
    const auto set = [&](CFStringRef key, CFTypeRef value, const char* stage) {
        return setSessionProperty(state->session, key, value, stage);
    };
    if (Status ok = set(kVTCompressionPropertyKey_ProfileLevel,
                        kVTProfileLevel_HEVC_Main10_AutoLevel,
                        "设置 HEVC Main10 profile");
        !ok) {
        return std::move(ok).error();
    }
    if (Status ok = set(kVTCompressionPropertyKey_RealTime,
                        config.realTime ? kCFBooleanTrue : kCFBooleanFalse,
                        "设置编码实时模式");
        !ok) {
        return std::move(ok).error();
    }
    if (config.prioritizeSpeedOverQuality) {
        if (Status ok = set(
                kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality,
                kCFBooleanTrue, "设置编码速度优先模式");
            !ok) {
            return std::move(ok).error();
        }
    }
    if (config.quality.has_value()) {
        if (Status ok = setSessionDouble(state->session,
                                         kVTCompressionPropertyKey_Quality,
                                         *config.quality, "设置编码质量");
            !ok) {
            return std::move(ok).error();
        }
    }
    if (Status ok = set(kVTCompressionPropertyKey_AllowFrameReordering,
                        config.allowFrameReordering ? kCFBooleanTrue
                                                    : kCFBooleanFalse,
                        "设置编码帧重排");
        !ok) {
        return std::move(ok).error();
    }
    if (Status ok = setSessionInt(state->session,
                                  kVTCompressionPropertyKey_AverageBitRate,
                                  config.averageBitrate, "设置平均码率");
        !ok) {
        return std::move(ok).error();
    }
    if (Status ok = setSessionInt(state->session,
                                  kVTCompressionPropertyKey_MaxKeyFrameInterval,
                                  config.keyframeInterval, "设置关键帧间隔");
        !ok) {
        return std::move(ok).error();
    }
    {
        const double frameRate = double(config.frameRateNumerator) /
                                 double(config.frameRateDenominator);
        if (Status ok = setSessionDouble(state->session,
                                         kVTCompressionPropertyKey_ExpectedFrameRate,
                                         frameRate, "设置期望帧率");
            !ok) {
            return std::move(ok).error();
        }
    }
    if (Status ok = set(kVTCompressionPropertyKey_ColorPrimaries,
                        primariesValue(config.color.primaries), "设置色彩原色");
        !ok) {
        return std::move(ok).error();
    }
    if (Status ok = set(kVTCompressionPropertyKey_TransferFunction,
                        transferValue(config.color.transfer), "设置传递函数");
        !ok) {
        return std::move(ok).error();
    }
    if (Status ok = set(kVTCompressionPropertyKey_YCbCrMatrix,
                        matrixValue(config.color.matrix), "设置 YCbCr 矩阵");
        !ok) {
        return std::move(ok).error();
    }

    status = VTCompressionSessionPrepareToEncodeFrames(state->session);
    if (status != noErr) {
        return osStatusError("准备 HEVC Main10 编码器", status,
                             ErrorCode::unsupported);
    }
    CFBooleanRef usingHardware = nullptr;
    if (VTSessionCopyProperty(
            state->session,
            kVTCompressionPropertyKey_UsingHardwareAcceleratedVideoEncoder,
            kCFAllocatorDefault, &usingHardware) == noErr &&
        usingHardware != nullptr) {
        state->hardwareAccelerated = CFBooleanGetValue(usingHardware) != 0;
        CFRelease(usingHardware);
    }
    if (config.requireHardware && !state->hardwareAccelerated) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "VideoToolbox 未确认使用硬件 HEVC 编码器");
    }
    CVPixelBufferPoolRef pool = VTCompressionSessionGetPixelBufferPool(state->session);
    if (pool == nullptr) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "prepare 之后 VideoToolbox 没有给出 P010 pixel buffer pool");
    }
    CFRetain(pool);
    state->inputPool = pool;
    return std::unique_ptr<HevcEncoder>(new HevcEncoder(std::move(state)));
}

Status HevcEncoder::encode(const ConstP010Image& frame, MediaTime presentationTime,
                           MediaTime duration,
                           std::vector<containers::hevc::Sample>& completed) {
    State& state = *state_;
    if (state.session == nullptr || state.finished) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "编码器已经结束或未就绪");
    }
    if (Status valid = frame.validate(); !valid) return valid;
    if (frame.width != state.config.width || frame.height != state.config.height) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "P010 尺寸与编码器配置不一致");
    }
    if (!presentationTime.valid() || !duration.valid() || duration.value() <= 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "编码需要有效的 PTS 与正的 duration");
    }

    CVPixelBufferRef raw = nullptr;
    const CVReturn created =
        CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, state.inputPool, &raw);
    CfRef<CVPixelBufferRef> pixelBuffer(raw);
    if (created != kCVReturnSuccess || !pixelBuffer) {
        return osStatusError("从编码器池取 P010 CVPixelBuffer", created);
    }
    const CVReturn locked = CVPixelBufferLockBaseAddress(pixelBuffer.get(), 0);
    if (locked != kCVReturnSuccess) {
        return osStatusError("锁定编码输入 CVPixelBuffer", locked);
    }
    {
        struct Unlock {
            CVPixelBufferRef buffer;
            ~Unlock() { CVPixelBufferUnlockBaseAddress(buffer, 0); }
        } unlock{pixelBuffer.get()};

        auto* luma = static_cast<std::uint8_t*>(
            CVPixelBufferGetBaseAddressOfPlane(pixelBuffer.get(), 0));
        auto* chroma = static_cast<std::uint8_t*>(
            CVPixelBufferGetBaseAddressOfPlane(pixelBuffer.get(), 1));
        const std::size_t lumaStride =
            CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer.get(), 0);
        const std::size_t chromaStride =
            CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer.get(), 1);
        const std::size_t rowBytes = std::size_t(frame.width) * sizeof(std::uint16_t);
        if (luma == nullptr || chroma == nullptr || lumaStride < rowBytes ||
            chromaStride < rowBytes) {
            return makeError(domain::platform, ErrorCode::invalidFormat,
                             "编码器的 P010 池给出了非法的平面布局");
        }
        const auto* sourceLuma =
            reinterpret_cast<const std::uint8_t*>(frame.luma.data.data());
        const auto* sourceChroma =
            reinterpret_cast<const std::uint8_t*>(frame.chroma.data.data());
        for (std::uint32_t row = 0; row < frame.height; ++row) {
            std::memcpy(luma + row * lumaStride,
                        sourceLuma + row * frame.luma.rowStrideBytes, rowBytes);
        }
        for (std::uint32_t row = 0; row < frame.height / 2U; ++row) {
            std::memcpy(chroma + row * chromaStride,
                        sourceChroma + row * frame.chroma.rowStrideBytes, rowBytes);
        }
    }
    attachColorSpec(pixelBuffer.get(), state.config.color);

    VTEncodeInfoFlags flags = 0;
    const OSStatus status = VTCompressionSessionEncodeFrame(
        state.session, pixelBuffer.get(), toCmTime(presentationTime),
        toCmTime(duration), nullptr, nullptr, &flags);
    if (status != noErr) {
        return osStatusError("提交 HEVC Main10 编码帧", status);
    }
    if ((flags & kVTEncodeInfo_FrameDropped) != 0) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "VideoToolbox 同步丢弃了编码帧");
    }
    return state.drainTo(completed);
}

Status HevcEncoder::encodeNative(std::shared_ptr<void> frame, MediaTime pts,
                                 MediaTime duration, std::vector<containers::hevc::Sample>& completed) {
    State& state = *state_;
    if (!state.session || state.finished || !frame || !pts.valid() ||
        !duration.valid() || duration.value() <= 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument, "Invalid native encoding state/frame/time");
    }
    auto buffer = static_cast<CVPixelBufferRef>(frame.get());
    if (CVPixelBufferGetPixelFormatType(buffer) != kP010VideoRange ||
        CVPixelBufferGetPlaneCount(buffer) != 2 ||
        CVPixelBufferGetWidth(buffer) != state.config.width || CVPixelBufferGetHeight(buffer) != state.config.height) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface, "Native encoder requires matching P010");
    }
    attachColorSpec(buffer, state.config.color);
    void* reference;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        const auto id = state.nextNative++;
        state.nativeFrames.emplace(id, std::move(frame));
        reference = reinterpret_cast<void*>(id);
    }
    VTEncodeInfoFlags flags = 0;
    TimelineScope submitted("vt.encode.call", pts, reinterpret_cast<std::uintptr_t>(&state));
    const OSStatus status = VTCompressionSessionEncodeFrame(state.session, buffer,
        toCmTime(pts), toCmTime(duration), nullptr, reference, &flags);
    submitted.finish();
    if (status != noErr) {
        state.releaseNative(reference);
        return osStatusError("Submit native HEVC frame", status);
    }
    if (flags & kVTEncodeInfo_FrameDropped) {
        state.releaseNative(reference);
        return makeError(domain::platform, ErrorCode::ioError, "VideoToolbox dropped native frame");
    }
    return state.drainTo(completed);
}

Status HevcEncoder::drain(std::vector<containers::hevc::Sample>& completed) {
    return state_->drainTo(completed);
}

Status HevcEncoder::finish(std::vector<containers::hevc::Sample>& completed) {
    State& state = *state_;
    if (state.session == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument, "编码器未就绪");
    }
    if (!state.finished) {
        const OSStatus status =
            VTCompressionSessionCompleteFrames(state.session, kCMTimeInvalid);
        if (status != noErr) return osStatusError("结束 HEVC 编码", status);
        state.finished = true;
        std::lock_guard<std::mutex> lock(state.mutex);
        state.nativeFrames.clear();
    }
    return state.drainTo(completed);
}

}  // namespace pano::platforms::apple
