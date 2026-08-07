#include "panostitchkit/video_toolbox_codec.hpp"

#include "panostitchkit/hevc_configuration.hpp"

#include <CoreFoundation/CoreFoundation.h>
#include <CoreMedia/CoreMedia.h>
#include <CoreVideo/CoreVideo.h>
#include <VideoToolbox/VideoToolbox.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>
#include <utility>

namespace panostitchkit {
namespace {

template <typename T>
class CfRef {
public:
    CfRef() = default;
    explicit CfRef(T value) : value_(value) {}
    ~CfRef() { reset(); }

    CfRef(const CfRef&) = delete;
    CfRef& operator=(const CfRef&) = delete;

    CfRef(CfRef&& other) noexcept : value_(other.release()) {}
    CfRef& operator=(CfRef&& other) noexcept {
        if (this != &other) {
            reset(other.release());
        }
        return *this;
    }

    T get() const noexcept { return value_; }
    explicit operator bool() const noexcept { return value_ != nullptr; }

    T release() noexcept {
        T result = value_;
        value_ = nullptr;
        return result;
    }

    void reset(T value = nullptr) noexcept {
        if (value_ != nullptr) {
            CFRelease(value_);
        }
        value_ = value;
    }

private:
    T value_ = nullptr;
};

Status statusFromOSStatus(const char* operation, OSStatus code,
                          ErrorCode error_code = ErrorCode::io_error) {
    std::ostringstream message;
    message << operation << " 失败，OSStatus=" << static_cast<long long>(code);
    return Status::error(error_code, message.str());
}

bool dimensionsAreValid(std::uint32_t width, std::uint32_t height) {
    return width != 0 && height != 0 && (width % 2U) == 0 &&
           (height % 2U) == 0 &&
           width <= static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) &&
           height <= static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max());
}

OSType cvPixelFormat(VideoToolboxPixelFormat format) {
    switch (format) {
        case VideoToolboxPixelFormat::p010_video_range:
            return kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange;
        case VideoToolboxPixelFormat::p010_full_range:
            return kCVPixelFormatType_420YpCbCr10BiPlanarFullRange;
    }
    return 0;
}

std::optional<VideoToolboxPixelFormat> sdkPixelFormat(OSType format) {
    if (format == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange) {
        return VideoToolboxPixelFormat::p010_video_range;
    }
    if (format == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange) {
        return VideoToolboxPixelFormat::p010_full_range;
    }
    return std::nullopt;
}

CFStringRef colorPrimariesValue(VideoColorPrimaries value) {
    switch (value) {
        case VideoColorPrimaries::bt709:
            return kCMFormatDescriptionColorPrimaries_ITU_R_709_2;
        case VideoColorPrimaries::bt2020:
            return kCMFormatDescriptionColorPrimaries_ITU_R_2020;
    }
    return nullptr;
}

CFStringRef transferFunctionValue(VideoTransferFunction value) {
    switch (value) {
        case VideoTransferFunction::bt709:
            return kCMFormatDescriptionTransferFunction_ITU_R_709_2;
        case VideoTransferFunction::pq:
            return kCMFormatDescriptionTransferFunction_SMPTE_ST_2084_PQ;
        case VideoTransferFunction::hlg:
            return kCMFormatDescriptionTransferFunction_ITU_R_2100_HLG;
    }
    return nullptr;
}

CFStringRef yCbCrMatrixValue(VideoYCbCrMatrix value) {
    switch (value) {
        case VideoYCbCrMatrix::bt709:
            return kCMFormatDescriptionYCbCrMatrix_ITU_R_709_2;
        case VideoYCbCrMatrix::bt2020:
            return kCMFormatDescriptionYCbCrMatrix_ITU_R_2020;
    }
    return nullptr;
}

bool sameColorInfo(const VideoColorInfo& left, const VideoColorInfo& right) {
    return left.primaries == right.primaries &&
           left.transfer == right.transfer && left.matrix == right.matrix;
}

void attachColorInfo(CVPixelBufferRef pixel_buffer,
                     const VideoColorInfo& color) {
    CVBufferSetAttachment(pixel_buffer, kCVImageBufferColorPrimariesKey,
                          colorPrimariesValue(color.primaries),
                          kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pixel_buffer, kCVImageBufferTransferFunctionKey,
                          transferFunctionValue(color.transfer),
                          kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pixel_buffer, kCVImageBufferYCbCrMatrixKey,
                          yCbCrMatrixValue(color.matrix),
                          kCVAttachmentMode_ShouldPropagate);
}

CMTime cmTime(VideoCodecTime value) {
    if (!value.valid()) {
        return kCMTimeInvalid;
    }
    return CMTimeMake(value.value, value.timescale);
}

VideoCodecTime codecTime(CMTime value) {
    if (!CMTIME_IS_NUMERIC(value) || value.timescale <= 0) {
        return {};
    }
    return VideoCodecTime{value.value, value.timescale};
}

bool setDictionaryInt(CFMutableDictionaryRef dictionary,
                      CFStringRef key,
                      std::int64_t value) {
    CfRef<CFNumberRef> number(CFNumberCreate(
        kCFAllocatorDefault, kCFNumberSInt64Type, &value));
    if (!number) {
        return false;
    }
    CFDictionarySetValue(dictionary, key, number.get());
    return true;
}

CfRef<CFMutableDictionaryRef> makePixelBufferAttributes(
    std::uint32_t width,
    std::uint32_t height,
    VideoToolboxPixelFormat format) {
    CfRef<CFMutableDictionaryRef> attributes(CFDictionaryCreateMutable(
        kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks));
    if (!attributes) {
        return {};
    }

    if (!setDictionaryInt(attributes.get(), kCVPixelBufferPixelFormatTypeKey,
                          cvPixelFormat(format)) ||
        !setDictionaryInt(attributes.get(), kCVPixelBufferWidthKey, width) ||
        !setDictionaryInt(attributes.get(), kCVPixelBufferHeightKey, height)) {
        return {};
    }

    // 空 IOSurface 字典表示由 CoreVideo 创建 IOSurface backing；Metal compatibility
    // 允许调用方直接通过 CVMetalTextureCache 建立两平面纹理。
    CfRef<CFMutableDictionaryRef> io_surface(CFDictionaryCreateMutable(
        kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks));
    if (!io_surface) {
        return {};
    }
    CFDictionarySetValue(attributes.get(),
                         kCVPixelBufferIOSurfacePropertiesKey,
                         io_surface.get());
    CFDictionarySetValue(attributes.get(),
                         kCVPixelBufferMetalCompatibilityKey,
                         kCFBooleanTrue);
    return attributes;
}

Status setSessionProperty(VTSessionRef session,
                          CFStringRef key,
                          CFTypeRef value,
                          const char* label) {
    const OSStatus result = VTSessionSetProperty(session, key, value);
    if (result != noErr) {
        return statusFromOSStatus(label, result, ErrorCode::unsupported);
    }
    return Status::success();
}

Status setSessionInt(VTSessionRef session,
                     CFStringRef key,
                     std::int64_t value,
                     const char* label) {
    CfRef<CFNumberRef> number(CFNumberCreate(
        kCFAllocatorDefault, kCFNumberSInt64Type, &value));
    if (!number) {
        return Status::error(ErrorCode::io_error,
                             std::string(label) + " 无法创建 CFNumber");
    }
    return setSessionProperty(session, key, number.get(), label);
}

Status setSessionDouble(VTSessionRef session,
                        CFStringRef key,
                        double value,
                        const char* label) {
    CfRef<CFNumberRef> number(CFNumberCreate(
        kCFAllocatorDefault, kCFNumberDoubleType, &value));
    if (!number) {
        return Status::error(ErrorCode::io_error,
                             std::string(label) + " 无法创建 CFNumber");
    }
    return setSessionProperty(session, key, number.get(), label);
}

bool sessionUsesHardware(VTSessionRef session, CFStringRef property) {
    CFTypeRef raw = nullptr;
    const OSStatus result =
        VTSessionCopyProperty(session, property, kCFAllocatorDefault, &raw);
    CfRef<CFTypeRef> value(raw);
    return result == noErr && value &&
           CFGetTypeID(value.get()) == CFBooleanGetTypeID() &&
           CFBooleanGetValue(static_cast<CFBooleanRef>(value.get()));
}

Status validateP010View(const P010FrameView& frame) {
    if (!dimensionsAreValid(frame.width, frame.height)) {
        return Status::error(ErrorCode::invalid_argument,
                             "P010 宽高必须为非零偶数并落在 int32 范围内");
    }
    if (frame.y_plane == nullptr || frame.uv_plane == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "P010 Y/UV 平面不能为空");
    }
    const std::size_t minimum_stride =
        static_cast<std::size_t>(frame.width) * sizeof(std::uint16_t);
    if (frame.y_stride_bytes < minimum_stride ||
        frame.uv_stride_bytes < minimum_stride) {
        return Status::error(ErrorCode::invalid_argument,
                             "P010 Y/UV stride 小于一行有效字节数");
    }
    if (!frame.pts.valid() || !frame.duration.valid() ||
        frame.duration.value <= 0) {
        return Status::error(ErrorCode::invalid_argument,
                             "编码输入必须提供有效 PTS 与正 duration");
    }
    return Status::success();
}

Status validateParameterSets(const HevcParameterSets& sets) {
    if (sets.nal_length_size != 4) {
        return Status::error(ErrorCode::unsupported,
                             "当前只支持 4 字节 HEVC NAL 长度前缀");
    }
    if (sets.vps.size() < 2 || sets.sps.size() < 2 || sets.pps.size() < 2) {
        return Status::error(ErrorCode::invalid_format,
                             "HEVC VPS/SPS/PPS 缺失或过短");
    }
    const auto nal_type = [](const std::vector<std::uint8_t>& nal) {
        return static_cast<unsigned>((nal[0] >> 1U) & 0x3fU);
    };
    if (nal_type(sets.vps) != 32U || nal_type(sets.sps) != 33U ||
        nal_type(sets.pps) != 34U) {
        return Status::error(ErrorCode::invalid_format,
                             "HEVC 参数集 NAL 类型不是 VPS/SPS/PPS");
    }
    return Status::success();
}

Status validateLengthPrefixedSample(const std::vector<std::uint8_t>& data,
                                    std::uint8_t length_size) {
    if (length_size != 4) {
        return Status::error(ErrorCode::unsupported,
                             "当前只支持 4 字节 HEVC NAL 长度前缀");
    }
    if (data.empty()) {
        return Status::error(ErrorCode::invalid_argument,
                             "HEVC access unit 不能为空");
    }

    std::size_t offset = 0;
    while (offset < data.size()) {
        if (data.size() - offset < 4) {
            return Status::error(ErrorCode::invalid_format,
                                 "HEVC NAL 长度字段被截断");
        }
        const std::uint32_t size =
            (static_cast<std::uint32_t>(data[offset]) << 24U) |
            (static_cast<std::uint32_t>(data[offset + 1]) << 16U) |
            (static_cast<std::uint32_t>(data[offset + 2]) << 8U) |
            static_cast<std::uint32_t>(data[offset + 3]);
        offset += 4;
        if (size == 0 || static_cast<std::size_t>(size) > data.size() - offset) {
            return Status::error(ErrorCode::invalid_format,
                                 "HEVC NAL 长度越界或为零");
        }
        offset += size;
    }
    return Status::success();
}

bool isSyncSample(CMSampleBufferRef sample_buffer) {
    CFArrayRef attachments =
        CMSampleBufferGetSampleAttachmentsArray(sample_buffer, false);
    if (attachments == nullptr || CFArrayGetCount(attachments) == 0) {
        return true;
    }
    const auto* dictionary = static_cast<CFDictionaryRef>(
        CFArrayGetValueAtIndex(attachments, 0));
    const auto* not_sync = static_cast<CFBooleanRef>(
        CFDictionaryGetValue(dictionary, kCMSampleAttachmentKey_NotSync));
    return not_sync == nullptr || !CFBooleanGetValue(not_sync);
}

Result<HevcParameterSets> extractParameterSets(
    CMFormatDescriptionRef format_description) {
    HevcParameterSets result;
    size_t count = 0;
    int nal_length = 0;
    OSStatus status = CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
        format_description, 0, nullptr, nullptr, &count, &nal_length);
    if (status != noErr) {
        return statusFromOSStatus(
            "读取 HEVC 参数集数量", status, ErrorCode::invalid_format);
    }
    if (nal_length != 4 || count < 3) {
        return Status::error(ErrorCode::unsupported,
                             "编码器没有返回 4-byte VPS/SPS/PPS");
    }

    for (size_t index = 0; index < count; ++index) {
        const std::uint8_t* pointer = nullptr;
        size_t size = 0;
        status = CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
            format_description, index, &pointer, &size, nullptr, nullptr);
        if (status != noErr || pointer == nullptr || size < 2) {
            return statusFromOSStatus(
                "读取 HEVC 参数集", status, ErrorCode::invalid_format);
        }
        const unsigned type = (pointer[0] >> 1U) & 0x3fU;
        auto assign = [&](std::vector<std::uint8_t>* destination) {
            if (destination->empty()) {
                destination->assign(pointer, pointer + size);
            }
        };
        if (type == 32U) {
            assign(&result.vps);
        } else if (type == 33U) {
            assign(&result.sps);
        } else if (type == 34U) {
            assign(&result.pps);
        }
    }
    result.nal_length_size = static_cast<std::uint8_t>(nal_length);
    const Status validation = validateParameterSets(result);
    if (!validation) {
        return validation;
    }
    return result;
}

Result<std::vector<std::uint8_t>> extractDecoderConfigurationRecord(
    CMFormatDescriptionRef format_description) {
    if (format_description == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "HEVC format description 为空");
    }
    const CFTypeRef extension = CMFormatDescriptionGetExtension(
        format_description,
        kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms);
    if (extension == nullptr ||
        CFGetTypeID(extension) != CFDictionaryGetTypeID()) {
        return Status::error(
            ErrorCode::invalid_format,
            "HEVC format description 缺少 sample-description atoms");
    }
    const auto atoms = static_cast<CFDictionaryRef>(extension);
    const CFTypeRef hvcc_value = CFDictionaryGetValue(atoms, CFSTR("hvcC"));
    if (hvcc_value == nullptr ||
        CFGetTypeID(hvcc_value) != CFDataGetTypeID()) {
        return Status::error(ErrorCode::invalid_format,
                             "HEVC format description 缺少 hvcC atom");
    }
    const auto hvcc_data = static_cast<CFDataRef>(hvcc_value);
    const CFIndex size = CFDataGetLength(hvcc_data);
    constexpr CFIndex kMaximumHvccBytes = 16 * 1024 * 1024;
    if (size <= 0 || size > kMaximumHvccBytes) {
        return Status::error(ErrorCode::out_of_bounds,
                             "VideoToolbox hvcC 长度为空或超过安全上限");
    }
    const UInt8* bytes = CFDataGetBytePtr(hvcc_data);
    if (bytes == nullptr) {
        return Status::error(ErrorCode::invalid_format,
                             "VideoToolbox hvcC 数据指针为空");
    }
    std::vector<std::uint8_t> result(
        bytes, bytes + static_cast<std::size_t>(size));
    auto parsed = parseHevcDecoderConfigurationRecord(result);
    if (!parsed) {
        return Status::error(
            parsed.status().code,
            "VideoToolbox 返回的 hvcC 无效：" + parsed.status().message);
    }
    if (parsed.value().nal_length_size != 4U) {
        return Status::error(ErrorCode::unsupported,
                             "VideoToolbox hvcC 不是 4-byte NAL length");
    }
    return result;
}

template <typename T>
void appendCompleted(std::vector<T>* destination, std::vector<T>* queue) {
    if (destination == nullptr || queue->empty()) {
        return;
    }
    destination->reserve(destination->size() + queue->size());
    std::move(queue->begin(), queue->end(), std::back_inserter(*destination));
    queue->clear();
}

}  // namespace

struct VideoToolboxPixelBuffer::Impl {
    Impl(CVPixelBufferRef value, VideoColorInfo color_value)
        : pixel_buffer(value), color(color_value) {
        CVPixelBufferRetain(pixel_buffer);
    }

    ~Impl() {
        if (pixel_buffer != nullptr) {
            CVPixelBufferRelease(pixel_buffer);
        }
    }

    CVPixelBufferRef pixel_buffer = nullptr;
    VideoColorInfo color;
};

VideoToolboxPixelBuffer::VideoToolboxPixelBuffer() = default;
VideoToolboxPixelBuffer::~VideoToolboxPixelBuffer() = default;
VideoToolboxPixelBuffer::VideoToolboxPixelBuffer(
    const VideoToolboxPixelBuffer&) = default;
VideoToolboxPixelBuffer& VideoToolboxPixelBuffer::operator=(
    const VideoToolboxPixelBuffer&) = default;
VideoToolboxPixelBuffer::VideoToolboxPixelBuffer(
    VideoToolboxPixelBuffer&&) noexcept = default;
VideoToolboxPixelBuffer& VideoToolboxPixelBuffer::operator=(
    VideoToolboxPixelBuffer&&) noexcept = default;
VideoToolboxPixelBuffer::VideoToolboxPixelBuffer(std::shared_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

Result<VideoToolboxPixelBuffer>
VideoToolboxPixelBuffer::retainApplePixelBuffer(
    void* native_cv_pixel_buffer) {
    if (native_cv_pixel_buffer == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "CVPixelBufferRef 不能为空");
    }
    auto pixel_buffer = static_cast<CVPixelBufferRef>(native_cv_pixel_buffer);
    const auto format = sdkPixelFormat(CVPixelBufferGetPixelFormatType(pixel_buffer));
    if (!format.has_value() || CVPixelBufferGetPlaneCount(pixel_buffer) != 2 ||
        !dimensionsAreValid(
            static_cast<std::uint32_t>(CVPixelBufferGetWidth(pixel_buffer)),
            static_cast<std::uint32_t>(CVPixelBufferGetHeight(pixel_buffer)))) {
        return Status::error(
            ErrorCode::unsupported,
            "原生缓冲必须是偶数尺寸的双平面 P010 CVPixelBuffer");
    }
    return VideoToolboxPixelBuffer(
        std::make_shared<Impl>(pixel_buffer, VideoColorInfo{}));
}

bool VideoToolboxPixelBuffer::valid() const noexcept {
    return impl_ != nullptr && impl_->pixel_buffer != nullptr;
}

void* VideoToolboxPixelBuffer::nativeHandle() const noexcept {
    return valid() ? static_cast<void*>(impl_->pixel_buffer) : nullptr;
}

std::uint32_t VideoToolboxPixelBuffer::width() const noexcept {
    return valid() ? static_cast<std::uint32_t>(
                         CVPixelBufferGetWidth(impl_->pixel_buffer))
                   : 0;
}

std::uint32_t VideoToolboxPixelBuffer::height() const noexcept {
    return valid() ? static_cast<std::uint32_t>(
                         CVPixelBufferGetHeight(impl_->pixel_buffer))
                   : 0;
}

VideoToolboxPixelFormat VideoToolboxPixelBuffer::pixelFormat() const noexcept {
    if (!valid()) {
        return VideoToolboxPixelFormat::p010_video_range;
    }
    return sdkPixelFormat(CVPixelBufferGetPixelFormatType(impl_->pixel_buffer))
        .value_or(VideoToolboxPixelFormat::p010_video_range);
}

Result<P010Frame> VideoToolboxPixelBuffer::copyToP010() const {
    if (!valid()) {
        return Status::error(ErrorCode::invalid_argument,
                             "不能读取空 VideoToolboxPixelBuffer");
    }
    const auto format = sdkPixelFormat(
        CVPixelBufferGetPixelFormatType(impl_->pixel_buffer));
    if (!format.has_value() || CVPixelBufferGetPlaneCount(impl_->pixel_buffer) != 2) {
        return Status::error(ErrorCode::unsupported,
                             "CVPixelBuffer 不是双平面 P010");
    }

    const CVReturn lock_result =
        CVPixelBufferLockBaseAddress(impl_->pixel_buffer,
                                     kCVPixelBufferLock_ReadOnly);
    if (lock_result != kCVReturnSuccess) {
        return statusFromOSStatus("锁定 P010 CVPixelBuffer", lock_result);
    }

    P010Frame result;
    result.width = width();
    result.height = height();
    result.pixel_format = *format;
    result.color = impl_->color;

    try {
        result.y_plane.resize(static_cast<std::size_t>(result.width) *
                              result.height);
        result.uv_plane.resize(static_cast<std::size_t>(result.width) *
                               (result.height / 2U));

        const auto* source_y = static_cast<const std::uint8_t*>(
            CVPixelBufferGetBaseAddressOfPlane(impl_->pixel_buffer, 0));
        const auto* source_uv = static_cast<const std::uint8_t*>(
            CVPixelBufferGetBaseAddressOfPlane(impl_->pixel_buffer, 1));
        const std::size_t source_y_stride =
            CVPixelBufferGetBytesPerRowOfPlane(impl_->pixel_buffer, 0);
        const std::size_t source_uv_stride =
            CVPixelBufferGetBytesPerRowOfPlane(impl_->pixel_buffer, 1);
        const std::size_t row_bytes =
            static_cast<std::size_t>(result.width) * sizeof(std::uint16_t);
        if (source_y == nullptr || source_uv == nullptr ||
            source_y_stride < row_bytes || source_uv_stride < row_bytes) {
            CVPixelBufferUnlockBaseAddress(impl_->pixel_buffer,
                                           kCVPixelBufferLock_ReadOnly);
            return Status::error(ErrorCode::invalid_format,
                                 "P010 CVPixelBuffer 平面布局非法");
        }

        auto* destination_y = reinterpret_cast<std::uint8_t*>(
            result.y_plane.data());
        auto* destination_uv = reinterpret_cast<std::uint8_t*>(
            result.uv_plane.data());
        for (std::uint32_t row = 0; row < result.height; ++row) {
            std::memcpy(destination_y + row * row_bytes,
                        source_y + row * source_y_stride, row_bytes);
        }
        for (std::uint32_t row = 0; row < result.height / 2U; ++row) {
            std::memcpy(destination_uv + row * row_bytes,
                        source_uv + row * source_uv_stride, row_bytes);
        }
    } catch (...) {
        CVPixelBufferUnlockBaseAddress(impl_->pixel_buffer,
                                       kCVPixelBufferLock_ReadOnly);
        return Status::error(ErrorCode::io_error,
                             "复制 P010 CVPixelBuffer 时内存分配失败");
    }

    CVPixelBufferUnlockBaseAddress(impl_->pixel_buffer,
                                   kCVPixelBufferLock_ReadOnly);
    return result;
}

struct VideoToolboxHevcEncoder::Impl {
    explicit Impl(VideoToolboxEncoderConfig value) : config(value) {}

    ~Impl() {
        if (session != nullptr) {
            VTCompressionSessionCompleteFrames(session, kCMTimeInvalid);
            VTCompressionSessionInvalidate(session);
            CFRelease(session);
        }
        if (input_pool != nullptr) {
            CFRelease(input_pool);
            input_pool = nullptr;
        }
    }

    static void outputCallback(void* output_refcon,
                               void*,
                               OSStatus status,
                               VTEncodeInfoFlags flags,
                               CMSampleBufferRef sample_buffer) noexcept {
        auto* self = static_cast<Impl*>(output_refcon);
        try {
            self->handleOutput(status, flags, sample_buffer);
        } catch (...) {
            std::lock_guard<std::mutex> lock(self->mutex);
            self->callback_error = Status::error(
                ErrorCode::io_error,
                "VideoToolbox 编码回调发生内存或 C++ 异常");
        }
    }

    void handleOutput(OSStatus status,
                      VTEncodeInfoFlags flags,
                      CMSampleBufferRef sample_buffer) {
        if (status != noErr) {
            std::lock_guard<std::mutex> lock(mutex);
            callback_error = statusFromOSStatus("HEVC 编码回调", status);
            return;
        }
        if ((flags & kVTEncodeInfo_FrameDropped) != 0 ||
            sample_buffer == nullptr ||
            !CMSampleBufferDataIsReady(sample_buffer)) {
            std::lock_guard<std::mutex> lock(mutex);
            callback_error = Status::error(ErrorCode::io_error,
                                           "VideoToolbox 丢弃了编码帧");
            return;
        }

        CMBlockBufferRef block = CMSampleBufferGetDataBuffer(sample_buffer);
        if (block == nullptr) {
            std::lock_guard<std::mutex> lock(mutex);
            callback_error = Status::error(ErrorCode::invalid_format,
                                           "编码样本缺少 CMBlockBuffer");
            return;
        }

        EncodedVideoSample sample;
        const size_t length = CMBlockBufferGetDataLength(block);
        sample.data.resize(length);
        const OSStatus copy_status = CMBlockBufferCopyDataBytes(
            block, 0, length, sample.data.data());
        if (copy_status != noErr) {
            std::lock_guard<std::mutex> lock(mutex);
            callback_error =
                statusFromOSStatus("复制 HEVC 编码样本", copy_status);
            return;
        }
        sample.pts = codecTime(CMSampleBufferGetPresentationTimeStamp(
            sample_buffer));
        sample.dts = codecTime(CMSampleBufferGetDecodeTimeStamp(sample_buffer));
        sample.duration = codecTime(CMSampleBufferGetDuration(sample_buffer));
        if (!sample.pts.valid() || !sample.duration.valid() ||
            sample.duration.value <= 0) {
            std::lock_guard<std::mutex> lock(mutex);
            callback_error = Status::error(
                ErrorCode::invalid_format,
                "VideoToolbox 编码样本缺少有效 PTS 或正 duration");
            return;
        }
        if (!sample.dts.valid()) {
            // 禁止帧重排时 VideoToolbox 常以 invalid 表示 DTS 与 PTS 相同。
            // 这里只在该配置已明确保证无重排时补齐；允许重排时绝不能猜 DTS。
            if (config.allow_frame_reordering) {
                std::lock_guard<std::mutex> lock(mutex);
                callback_error = Status::error(
                    ErrorCode::invalid_format,
                    "允许帧重排的 VideoToolbox 样本缺少 DTS");
                return;
            }
            sample.dts = sample.pts;
        }
        sample.keyframe = isSyncSample(sample_buffer);
        if (sample.keyframe) {
            CMFormatDescriptionRef format =
                CMSampleBufferGetFormatDescription(sample_buffer);
            if (format == nullptr) {
                std::lock_guard<std::mutex> lock(mutex);
                callback_error = Status::error(
                    ErrorCode::invalid_format,
                    "同步帧缺少 HEVC format description");
                return;
            }
            auto parameter_sets = extractParameterSets(format);
            if (!parameter_sets) {
                std::lock_guard<std::mutex> lock(mutex);
                callback_error = parameter_sets.status();
                return;
            }
            auto decoder_configuration =
                extractDecoderConfigurationRecord(format);
            if (!decoder_configuration) {
                std::lock_guard<std::mutex> lock(mutex);
                callback_error = decoder_configuration.status();
                return;
            }
            sample.parameter_sets = std::move(parameter_sets).value();
            sample.decoder_configuration_record =
                std::move(decoder_configuration).value();
        }

        const Status validation = validateLengthPrefixedSample(sample.data, 4);
        if (!validation) {
            std::lock_guard<std::mutex> lock(mutex);
            callback_error = validation;
            return;
        }

        std::lock_guard<std::mutex> lock(mutex);
        queue.push_back(std::move(sample));
    }

    Status submit(CVPixelBufferRef pixel_buffer,
                  VideoCodecTime pts,
                  VideoCodecTime duration) {
        VTEncodeInfoFlags flags = 0;
        const OSStatus status = VTCompressionSessionEncodeFrame(
            session, pixel_buffer, cmTime(pts), cmTime(duration), nullptr,
            nullptr, &flags);
        if (status != noErr) {
            return statusFromOSStatus("提交 HEVC Main10 编码帧", status);
        }
        if ((flags & kVTEncodeInfo_FrameDropped) != 0) {
            return Status::error(ErrorCode::io_error,
                                 "VideoToolbox 同步丢弃了编码帧");
        }
        return Status::success();
    }

    Status drainTo(std::vector<EncodedVideoSample>* completed) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!callback_error.ok()) {
            return callback_error;
        }
        appendCompleted(completed, &queue);
        return Status::success();
    }

    VTCompressionSessionRef session = nullptr;
    CVPixelBufferPoolRef input_pool = nullptr;
    VideoToolboxEncoderConfig config;
    bool hardware_accelerated = false;
    bool finished = false;
    std::mutex mutex;
    std::vector<EncodedVideoSample> queue;
    Status callback_error = Status::success();
};

VideoToolboxHevcEncoder::VideoToolboxHevcEncoder(
    std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
VideoToolboxHevcEncoder::~VideoToolboxHevcEncoder() = default;
VideoToolboxHevcEncoder::VideoToolboxHevcEncoder(
    VideoToolboxHevcEncoder&&) noexcept = default;
VideoToolboxHevcEncoder& VideoToolboxHevcEncoder::operator=(
    VideoToolboxHevcEncoder&&) noexcept = default;

Result<std::unique_ptr<VideoToolboxHevcEncoder>>
VideoToolboxHevcEncoder::create(const VideoToolboxEncoderConfig& config) {
    if (!dimensionsAreValid(config.width, config.height)) {
        return Status::error(ErrorCode::invalid_argument,
                             "编码宽高必须为非零偶数并落在 int32 范围内");
    }
    if (config.average_bitrate == 0 || config.keyframe_interval == 0 ||
        config.frame_rate_numerator == 0 ||
        config.frame_rate_denominator == 0) {
        return Status::error(
            ErrorCode::invalid_argument,
            "bitrate、关键帧间隔与帧率分子分母必须大于零");
    }
    if (config.quality.has_value() &&
        (!std::isfinite(*config.quality) || *config.quality < 0.0 ||
         *config.quality > 1.0)) {
        return Status::error(ErrorCode::invalid_argument,
                             "编码质量必须位于 0..1");
    }

    auto impl = std::make_unique<Impl>(config);
    CfRef<CFMutableDictionaryRef> specification(CFDictionaryCreateMutable(
        kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks));
    if (!specification) {
        return Status::error(ErrorCode::io_error,
                             "无法创建 VideoToolbox 编码器配置");
    }
    CFDictionarySetValue(
        specification.get(),
        kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder,
        kCFBooleanTrue);
    if (config.require_hardware) {
        CFDictionarySetValue(
            specification.get(),
            kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder,
            kCFBooleanTrue);
    }
    auto attributes = makePixelBufferAttributes(
        config.width, config.height, config.input_format);
    if (!attributes) {
        return Status::error(ErrorCode::io_error,
                             "无法创建 P010 source attributes");
    }

    OSStatus status = VTCompressionSessionCreate(
        kCFAllocatorDefault, static_cast<std::int32_t>(config.width),
        static_cast<std::int32_t>(config.height), kCMVideoCodecType_HEVC,
        specification.get(), attributes.get(), nullptr,
        &Impl::outputCallback, impl.get(), &impl->session);
    if (status != noErr || impl->session == nullptr) {
        return statusFromOSStatus("创建 HEVC 硬件编码器", status,
                                  ErrorCode::unsupported);
    }

    const auto set_required = [&](Status property_status)
        -> std::optional<Status> {
        if (!property_status) {
            return property_status;
        }
        return std::nullopt;
    };

    std::optional<Status> property_error;
    property_error = set_required(setSessionProperty(
        impl->session, kVTCompressionPropertyKey_ProfileLevel,
        kVTProfileLevel_HEVC_Main10_AutoLevel,
        "设置 HEVC Main10 profile"));
    if (!property_error) {
        property_error = set_required(setSessionProperty(
            impl->session, kVTCompressionPropertyKey_RealTime,
            config.real_time ? kCFBooleanTrue : kCFBooleanFalse,
            "设置编码实时模式"));
    }
    if (!property_error &&
        config.prioritize_encoding_speed_over_quality) {
        property_error = set_required(setSessionProperty(
            impl->session,
            kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality,
            kCFBooleanTrue,
            "设置编码速度优先模式"));
    }
    if (!property_error && config.quality.has_value()) {
        property_error = set_required(setSessionDouble(
            impl->session, kVTCompressionPropertyKey_Quality,
            *config.quality, "设置编码质量"));
    }
    if (!property_error) {
        property_error = set_required(setSessionProperty(
            impl->session, kVTCompressionPropertyKey_AllowFrameReordering,
            config.allow_frame_reordering ? kCFBooleanTrue : kCFBooleanFalse,
            "设置编码帧重排"));
    }
    if (!property_error) {
        property_error = set_required(setSessionInt(
            impl->session, kVTCompressionPropertyKey_AverageBitRate,
            config.average_bitrate, "设置平均码率"));
    }
    if (!property_error) {
        property_error = set_required(setSessionInt(
            impl->session, kVTCompressionPropertyKey_MaxKeyFrameInterval,
            config.keyframe_interval, "设置关键帧间隔"));
    }
    if (!property_error) {
        const double frame_rate =
            static_cast<double>(config.frame_rate_numerator) /
            static_cast<double>(config.frame_rate_denominator);
        property_error = set_required(setSessionDouble(
            impl->session, kVTCompressionPropertyKey_ExpectedFrameRate,
            frame_rate, "设置期望帧率"));
    }
    if (!property_error) {
        property_error = set_required(setSessionProperty(
            impl->session, kVTCompressionPropertyKey_ColorPrimaries,
            colorPrimariesValue(config.color.primaries), "设置色彩原色"));
    }
    if (!property_error) {
        property_error = set_required(setSessionProperty(
            impl->session, kVTCompressionPropertyKey_TransferFunction,
            transferFunctionValue(config.color.transfer), "设置传递函数"));
    }
    if (!property_error) {
        property_error = set_required(setSessionProperty(
            impl->session, kVTCompressionPropertyKey_YCbCrMatrix,
            yCbCrMatrixValue(config.color.matrix), "设置 YCbCr 矩阵"));
    }
    if (property_error.has_value()) {
        return *property_error;
    }

    status = VTCompressionSessionPrepareToEncodeFrames(impl->session);
    if (status != noErr) {
        return statusFromOSStatus("准备 HEVC Main10 编码器", status,
                                  ErrorCode::unsupported);
    }
    impl->hardware_accelerated = sessionUsesHardware(
        impl->session,
        kVTCompressionPropertyKey_UsingHardwareAcceleratedVideoEncoder);
    if (config.require_hardware && !impl->hardware_accelerated) {
        return Status::error(ErrorCode::unsupported,
                             "VideoToolbox 未确认使用硬件 HEVC 编码器");
    }
    CVPixelBufferPoolRef input_pool =
        VTCompressionSessionGetPixelBufferPool(impl->session);
    if (input_pool == nullptr) {
        return Status::error(
            ErrorCode::unsupported,
            "VideoToolbox prepare 后没有提供 P010 pixel buffer pool");
    }
    CFRetain(input_pool);
    impl->input_pool = input_pool;
    return std::unique_ptr<VideoToolboxHevcEncoder>(
        new VideoToolboxHevcEncoder(std::move(impl)));
}

bool VideoToolboxHevcEncoder::hardwareAccelerated() const noexcept {
    return impl_ != nullptr && impl_->hardware_accelerated;
}

Result<VideoToolboxPixelBuffer>
VideoToolboxHevcEncoder::allocateInputPixelBuffer() const {
    if (impl_ == nullptr || impl_->session == nullptr || impl_->finished) {
        return Status::error(ErrorCode::invalid_argument,
                             "编码器为空或已经 finish，不能再分配输入缓冲");
    }
    CVPixelBufferPoolRef pool = impl_->input_pool;
    if (pool == nullptr) {
        return Status::error(ErrorCode::io_error,
                             "VideoToolbox 没有提供 P010 pixel buffer pool");
    }
    CVPixelBufferRef raw_buffer = nullptr;
    const CVReturn create_result = CVPixelBufferPoolCreatePixelBuffer(
        kCFAllocatorDefault, pool, &raw_buffer);
    CfRef<CVPixelBufferRef> pixel_buffer(raw_buffer);
    if (create_result != kCVReturnSuccess || !pixel_buffer) {
        return statusFromOSStatus("从编码器池创建 P010 CVPixelBuffer",
                                  create_result);
    }
    const auto actual_format = sdkPixelFormat(
        CVPixelBufferGetPixelFormatType(pixel_buffer.get()));
    if (!actual_format.has_value() ||
        *actual_format != impl_->config.input_format ||
        CVPixelBufferGetPlaneCount(pixel_buffer.get()) != 2 ||
        CVPixelBufferGetWidth(pixel_buffer.get()) != impl_->config.width ||
        CVPixelBufferGetHeight(pixel_buffer.get()) != impl_->config.height) {
        return Status::error(
            ErrorCode::invalid_format,
            "编码器 pool 返回的尺寸、range 或 P010 平面布局不符合配置");
    }
    attachColorInfo(pixel_buffer.get(), impl_->config.color);
    return VideoToolboxPixelBuffer(
        std::make_shared<VideoToolboxPixelBuffer::Impl>(
            pixel_buffer.get(), impl_->config.color));
}

Status VideoToolboxHevcEncoder::encode(
    const P010FrameView& frame,
    std::vector<EncodedVideoSample>* completed) {
    if (impl_ == nullptr || impl_->session == nullptr || impl_->finished) {
        return Status::error(ErrorCode::invalid_argument,
                             "编码器为空或已经 finish");
    }
    Status validation = validateP010View(frame);
    if (!validation) {
        return validation;
    }
    if (frame.width != impl_->config.width ||
        frame.height != impl_->config.height ||
        frame.pixel_format != impl_->config.input_format ||
        !sameColorInfo(frame.color, impl_->config.color)) {
        return Status::error(ErrorCode::invalid_argument,
                             "P010 尺寸、range 或色彩标签与编码器配置不一致");
    }

    CVPixelBufferPoolRef pool = impl_->input_pool;
    if (pool == nullptr) {
        return Status::error(ErrorCode::io_error,
                             "VideoToolbox 没有提供 P010 pixel buffer pool");
    }
    CVPixelBufferRef raw_buffer = nullptr;
    const CVReturn create_result = CVPixelBufferPoolCreatePixelBuffer(
        kCFAllocatorDefault, pool, &raw_buffer);
    CfRef<CVPixelBufferRef> pixel_buffer(raw_buffer);
    if (create_result != kCVReturnSuccess || !pixel_buffer) {
        return statusFromOSStatus("从编码器池创建 P010 CVPixelBuffer",
                                  create_result);
    }

    const CVReturn lock_result =
        CVPixelBufferLockBaseAddress(pixel_buffer.get(), 0);
    if (lock_result != kCVReturnSuccess) {
        return statusFromOSStatus("锁定编码输入 CVPixelBuffer", lock_result);
    }
    auto* destination_y = static_cast<std::uint8_t*>(
        CVPixelBufferGetBaseAddressOfPlane(pixel_buffer.get(), 0));
    auto* destination_uv = static_cast<std::uint8_t*>(
        CVPixelBufferGetBaseAddressOfPlane(pixel_buffer.get(), 1));
    const std::size_t destination_y_stride =
        CVPixelBufferGetBytesPerRowOfPlane(pixel_buffer.get(), 0);
    const std::size_t destination_uv_stride =
        CVPixelBufferGetBytesPerRowOfPlane(pixel_buffer.get(), 1);
    const std::size_t row_bytes =
        static_cast<std::size_t>(frame.width) * sizeof(std::uint16_t);
    if (destination_y == nullptr || destination_uv == nullptr ||
        destination_y_stride < row_bytes ||
        destination_uv_stride < row_bytes) {
        CVPixelBufferUnlockBaseAddress(pixel_buffer.get(), 0);
        return Status::error(ErrorCode::invalid_format,
                             "编码器 P010 pool 返回了非法平面布局");
    }
    const auto* source_y = reinterpret_cast<const std::uint8_t*>(
        frame.y_plane);
    const auto* source_uv = reinterpret_cast<const std::uint8_t*>(
        frame.uv_plane);
    for (std::uint32_t row = 0; row < frame.height; ++row) {
        std::memcpy(destination_y + row * destination_y_stride,
                    source_y + row * frame.y_stride_bytes, row_bytes);
    }
    for (std::uint32_t row = 0; row < frame.height / 2U; ++row) {
        std::memcpy(destination_uv + row * destination_uv_stride,
                    source_uv + row * frame.uv_stride_bytes, row_bytes);
    }
    CVPixelBufferUnlockBaseAddress(pixel_buffer.get(), 0);
    attachColorInfo(pixel_buffer.get(), frame.color);

    Status submit_status =
        impl_->submit(pixel_buffer.get(), frame.pts, frame.duration);
    if (!submit_status) {
        return submit_status;
    }
    return impl_->drainTo(completed);
}

Status VideoToolboxHevcEncoder::encode(
    const VideoToolboxPixelBuffer& frame,
    VideoCodecTime pts,
    VideoCodecTime duration,
    std::vector<EncodedVideoSample>* completed) {
    if (impl_ == nullptr || impl_->session == nullptr || impl_->finished) {
        return Status::error(ErrorCode::invalid_argument,
                             "编码器为空或已经 finish");
    }
    if (!frame.valid() || !pts.valid() || !duration.valid() ||
        duration.value <= 0) {
        return Status::error(ErrorCode::invalid_argument,
                             "原生 P010 缓冲、PTS 与正 duration 必须有效");
    }
    if (frame.width() != impl_->config.width ||
        frame.height() != impl_->config.height ||
        frame.pixelFormat() != impl_->config.input_format) {
        return Status::error(ErrorCode::invalid_argument,
                             "原生 P010 尺寸或 range 与编码器配置不一致");
    }
    auto pixel_buffer =
        static_cast<CVPixelBufferRef>(frame.nativeHandle());
    attachColorInfo(pixel_buffer, impl_->config.color);
    Status submit_status = impl_->submit(pixel_buffer, pts, duration);
    if (!submit_status) {
        return submit_status;
    }
    return impl_->drainTo(completed);
}

Status VideoToolboxHevcEncoder::drain(
    std::vector<EncodedVideoSample>* completed) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument, "编码器为空");
    }
    return impl_->drainTo(completed);
}

Status VideoToolboxHevcEncoder::finish(
    std::vector<EncodedVideoSample>* completed) {
    if (impl_ == nullptr || impl_->session == nullptr) {
        return Status::error(ErrorCode::invalid_argument, "编码器为空");
    }
    if (!impl_->finished) {
        const OSStatus status =
            VTCompressionSessionCompleteFrames(impl_->session, kCMTimeInvalid);
        if (status != noErr) {
            return statusFromOSStatus("结束 HEVC Main10 编码", status);
        }
        impl_->finished = true;
    }
    return impl_->drainTo(completed);
}

struct VideoToolboxHevcDecoder::Impl {
    explicit Impl(VideoToolboxDecoderConfig value) : config(std::move(value)) {}

    ~Impl() {
        if (session != nullptr) {
            VTDecompressionSessionFinishDelayedFrames(session);
            VTDecompressionSessionWaitForAsynchronousFrames(session);
            VTDecompressionSessionInvalidate(session);
            CFRelease(session);
        }
        if (format_description != nullptr) {
            CFRelease(format_description);
        }
    }

    static void outputCallback(void* output_refcon,
                               void*,
                               OSStatus status,
                               VTDecodeInfoFlags flags,
                               CVImageBufferRef image_buffer,
                               CMTime pts,
                               CMTime duration) noexcept {
        auto* self = static_cast<Impl*>(output_refcon);
        try {
            self->handleOutput(status, flags, image_buffer, pts, duration);
        } catch (...) {
            std::lock_guard<std::mutex> lock(self->mutex);
            self->callback_error = Status::error(
                ErrorCode::io_error,
                "VideoToolbox 解码回调发生内存或 C++ 异常");
        }
    }

    void handleOutput(OSStatus status,
                      VTDecodeInfoFlags flags,
                      CVImageBufferRef image_buffer,
                      CMTime pts,
                      CMTime duration) {
        if (status != noErr) {
            std::lock_guard<std::mutex> lock(mutex);
            callback_error = statusFromOSStatus("HEVC 解码回调", status);
            return;
        }
        if ((flags & kVTDecodeInfo_FrameDropped) != 0 ||
            image_buffer == nullptr) {
            std::lock_guard<std::mutex> lock(mutex);
            callback_error = Status::error(ErrorCode::io_error,
                                           "VideoToolbox 丢弃了解码帧");
            return;
        }
        const auto format =
            sdkPixelFormat(CVPixelBufferGetPixelFormatType(image_buffer));
        if (!format.has_value() || *format != config.output_format ||
            CVPixelBufferGetPlaneCount(image_buffer) != 2) {
            std::lock_guard<std::mutex> lock(mutex);
            callback_error = Status::error(
                ErrorCode::unsupported,
                "VideoToolbox 没有输出请求的双平面 P010 格式");
            return;
        }

        // 解码输出的附件在不同 macOS/码流 VUI 组合上不总是完整。这里用已经
        // fail-closed 校验过的 decoder config 补齐，使后续 Metal P010 路径能
        // 严格验证 BT.709/BT.2020，而不是把“缺失标签”静默当作 BT.709。
        attachColorInfo(image_buffer, config.color);

        DecodedVideoFrame frame;
        frame.pixel_buffer = VideoToolboxPixelBuffer(
            std::make_shared<VideoToolboxPixelBuffer::Impl>(
                image_buffer, config.color));
        frame.pts = codecTime(pts);
        frame.duration = codecTime(duration);
        frame.color = config.color;
        std::lock_guard<std::mutex> lock(mutex);
        queue.push_back(std::move(frame));
    }

    Status drainTo(std::vector<DecodedVideoFrame>* completed) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!callback_error.ok()) {
            return callback_error;
        }
        appendCompleted(completed, &queue);
        return Status::success();
    }

    VTDecompressionSessionRef session = nullptr;
    CMVideoFormatDescriptionRef format_description = nullptr;
    VideoToolboxDecoderConfig config;
    bool hardware_accelerated = false;
    bool finished = false;
    std::mutex mutex;
    std::vector<DecodedVideoFrame> queue;
    Status callback_error = Status::success();
};

VideoToolboxHevcDecoder::VideoToolboxHevcDecoder(
    std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
VideoToolboxHevcDecoder::~VideoToolboxHevcDecoder() = default;
VideoToolboxHevcDecoder::VideoToolboxHevcDecoder(
    VideoToolboxHevcDecoder&&) noexcept = default;
VideoToolboxHevcDecoder& VideoToolboxHevcDecoder::operator=(
    VideoToolboxHevcDecoder&&) noexcept = default;

Result<std::unique_ptr<VideoToolboxHevcDecoder>>
VideoToolboxHevcDecoder::create(const VideoToolboxDecoderConfig& config) {
    Status validation = validateParameterSets(config.parameter_sets);
    if (!validation) {
        return validation;
    }

    auto impl = std::make_unique<Impl>(config);
    const std::array<const std::uint8_t*, 3> pointers = {
        config.parameter_sets.vps.data(), config.parameter_sets.sps.data(),
        config.parameter_sets.pps.data()};
    const std::array<size_t, 3> sizes = {
        config.parameter_sets.vps.size(), config.parameter_sets.sps.size(),
        config.parameter_sets.pps.size()};
    OSStatus status = CMVideoFormatDescriptionCreateFromHEVCParameterSets(
        kCFAllocatorDefault, pointers.size(), pointers.data(), sizes.data(),
        config.parameter_sets.nal_length_size, nullptr,
        &impl->format_description);
    if (status != noErr || impl->format_description == nullptr) {
        return statusFromOSStatus("从 VPS/SPS/PPS 创建 HEVC 格式描述", status,
                                  ErrorCode::invalid_format);
    }

    CfRef<CFMutableDictionaryRef> specification(CFDictionaryCreateMutable(
        kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks));
    if (!specification) {
        return Status::error(ErrorCode::io_error,
                             "无法创建 VideoToolbox 解码器配置");
    }
    CFDictionarySetValue(
        specification.get(),
        kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder,
        kCFBooleanTrue);
    if (config.require_hardware) {
        CFDictionarySetValue(
            specification.get(),
            kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder,
            kCFBooleanTrue);
    }

    const CMVideoDimensions dimensions =
        CMVideoFormatDescriptionGetDimensions(impl->format_description);
    if (!dimensionsAreValid(static_cast<std::uint32_t>(dimensions.width),
                            static_cast<std::uint32_t>(dimensions.height))) {
        return Status::error(ErrorCode::invalid_format,
                             "HEVC SPS 给出的尺寸不是有效偶数尺寸");
    }
    auto attributes = makePixelBufferAttributes(
        static_cast<std::uint32_t>(dimensions.width),
        static_cast<std::uint32_t>(dimensions.height), config.output_format);
    if (!attributes) {
        return Status::error(ErrorCode::io_error,
                             "无法创建 P010 decode attributes");
    }

    VTDecompressionOutputCallbackRecord callback = {
        &Impl::outputCallback,
        impl.get(),
    };
    status = VTDecompressionSessionCreate(
        kCFAllocatorDefault, impl->format_description, specification.get(),
        attributes.get(), &callback, &impl->session);
    if (status != noErr || impl->session == nullptr) {
        return statusFromOSStatus("创建 HEVC 硬件解码器", status,
                                  ErrorCode::unsupported);
    }
    impl->hardware_accelerated = sessionUsesHardware(
        impl->session,
        kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder);
    if (config.require_hardware && !impl->hardware_accelerated) {
        return Status::error(ErrorCode::unsupported,
                             "VideoToolbox 未确认使用硬件 HEVC 解码器");
    }
    return std::unique_ptr<VideoToolboxHevcDecoder>(
        new VideoToolboxHevcDecoder(std::move(impl)));
}

bool VideoToolboxHevcDecoder::hardwareAccelerated() const noexcept {
    return impl_ != nullptr && impl_->hardware_accelerated;
}

Status VideoToolboxHevcDecoder::decode(
    const EncodedVideoSample& sample,
    std::vector<DecodedVideoFrame>* completed) {
    if (impl_ == nullptr || impl_->session == nullptr || impl_->finished) {
        return Status::error(ErrorCode::invalid_argument,
                             "解码器为空或已经 finish");
    }
    if (!sample.pts.valid()) {
        return Status::error(ErrorCode::invalid_argument,
                             "解码样本必须提供有效 PTS");
    }
    Status validation = validateLengthPrefixedSample(
        sample.data, impl_->config.parameter_sets.nal_length_size);
    if (!validation) {
        return validation;
    }

    CMBlockBufferRef raw_block = nullptr;
    OSStatus status = CMBlockBufferCreateWithMemoryBlock(
        kCFAllocatorDefault, nullptr, sample.data.size(), kCFAllocatorDefault,
        nullptr, 0, sample.data.size(), 0, &raw_block);
    CfRef<CMBlockBufferRef> block(raw_block);
    if (status != noErr || !block) {
        return statusFromOSStatus("创建 HEVC CMBlockBuffer", status);
    }
    status = CMBlockBufferReplaceDataBytes(
        sample.data.data(), block.get(), 0, sample.data.size());
    if (status != noErr) {
        return statusFromOSStatus("复制 HEVC access unit", status);
    }

    const CMSampleTimingInfo timing = {
        cmTime(sample.duration), cmTime(sample.pts), cmTime(sample.dts)};
    const size_t sample_size = sample.data.size();
    CMSampleBufferRef raw_sample_buffer = nullptr;
    status = CMSampleBufferCreateReady(
        kCFAllocatorDefault, block.get(), impl_->format_description, 1, 1,
        &timing, 1, &sample_size, &raw_sample_buffer);
    CfRef<CMSampleBufferRef> sample_buffer(raw_sample_buffer);
    if (status != noErr || !sample_buffer) {
        return statusFromOSStatus("创建 HEVC CMSampleBuffer", status);
    }

    VTDecodeInfoFlags flags = 0;
    status = VTDecompressionSessionDecodeFrame(
        impl_->session, sample_buffer.get(),
        kVTDecodeFrame_EnableAsynchronousDecompression, nullptr, &flags);
    if (status != noErr) {
        return statusFromOSStatus("提交 HEVC 解码样本", status);
    }
    if ((flags & kVTDecodeInfo_FrameDropped) != 0) {
        return Status::error(ErrorCode::io_error,
                             "VideoToolbox 同步丢弃了解码帧");
    }
    return impl_->drainTo(completed);
}

Status VideoToolboxHevcDecoder::drain(
    std::vector<DecodedVideoFrame>* completed) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument, "解码器为空");
    }
    return impl_->drainTo(completed);
}

Status VideoToolboxHevcDecoder::finish(
    std::vector<DecodedVideoFrame>* completed) {
    if (impl_ == nullptr || impl_->session == nullptr) {
        return Status::error(ErrorCode::invalid_argument, "解码器为空");
    }
    if (!impl_->finished) {
        OSStatus status =
            VTDecompressionSessionFinishDelayedFrames(impl_->session);
        if (status != noErr) {
            return statusFromOSStatus("结束 HEVC 解码", status);
        }
        status =
            VTDecompressionSessionWaitForAsynchronousFrames(impl_->session);
        if (status != noErr) {
            return statusFromOSStatus("等待 HEVC 异步解码", status);
        }
        impl_->finished = true;
    }
    return impl_->drainTo(completed);
}

Result<VideoToolboxCapabilities> queryVideoToolboxCapabilities() {
    VideoToolboxCapabilities capabilities;
    capabilities.hevc_hardware_decode =
        VTIsHardwareDecodeSupported(kCMVideoCodecType_HEVC);

    VideoToolboxEncoderConfig config;
    config.width = 640;
    config.height = 360;
    config.average_bitrate = 1'000'000;
    config.keyframe_interval = 30;
    config.require_hardware = true;
    auto encoder = VideoToolboxHevcEncoder::create(config);
    if (encoder) {
        capabilities.hevc_main10_hardware_encode =
            encoder.value()->hardwareAccelerated();
        capabilities.p010_video_range =
            capabilities.hevc_main10_hardware_encode;
        capabilities.detail = "HEVC Main10/P010 硬件编码 session 创建成功";
    } else {
        capabilities.detail = encoder.status().message;
    }
    return capabilities;
}

}  // namespace panostitchkit
