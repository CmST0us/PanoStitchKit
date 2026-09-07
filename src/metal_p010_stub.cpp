#include "panostitchkit/metal_p010.hpp"

#include <new>
#include <utility>

namespace panostitchkit {

struct MetalRgba16FloatFrame::Impl {};

MetalRgba16FloatFrame::MetalRgba16FloatFrame() noexcept = default;
MetalRgba16FloatFrame::~MetalRgba16FloatFrame() = default;
MetalRgba16FloatFrame::MetalRgba16FloatFrame(
    MetalRgba16FloatFrame&&) noexcept = default;
MetalRgba16FloatFrame& MetalRgba16FloatFrame::operator=(
    MetalRgba16FloatFrame&&) noexcept = default;
MetalRgba16FloatFrame::MetalRgba16FloatFrame(
    std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

bool MetalRgba16FloatFrame::valid() const noexcept { return false; }
std::size_t MetalRgba16FloatFrame::width() const noexcept { return 0U; }
std::size_t MetalRgba16FloatFrame::height() const noexcept { return 0U; }
MetalRgba16FloatPixelFormat
MetalRgba16FloatFrame::pixelFormat() const noexcept {
    return MetalRgba16FloatPixelFormat::rgba16_float;
}
MetalRgba16FloatTextureUsage
MetalRgba16FloatFrame::usage() const noexcept {
    return MetalRgba16FloatTextureUsage::none;
}
std::uint64_t MetalRgba16FloatFrame::deviceIdentity() const noexcept {
    return 0U;
}
Result<Rgba16FloatImage> MetalRgba16FloatFrame::copyToCpu() const {
    return Status::error(
        ErrorCode::unsupported,
        "GPU RGBA16Float frame 只支持 Apple Metal 平台");
}

Result<MetalRgba16FloatFrame>
MetalRgba16FloatFrameAppleBridge::retainAppleTexture(
    void*, std::shared_ptr<void>) {
    return Status::error(
        ErrorCode::unsupported,
        "GPU RGBA16Float Apple bridge 只支持 Apple Metal 平台");
}
void* MetalRgba16FloatFrameAppleBridge::borrowedAppleTexture(
    const MetalRgba16FloatFrame&) noexcept {
    return nullptr;
}
void* MetalRgba16FloatFrameAppleBridge::borrowedAppleDevice(
    const MetalRgba16FloatFrame&) noexcept {
    return nullptr;
}

struct MetalP010Session::Impl {
    MetalP010SessionState state = MetalP010SessionState::uninitialized;
};

MetalP010Session::MetalP010Session()
    : impl_(new Impl) {}

MetalP010Session::~MetalP010Session() = default;
MetalP010Session::MetalP010Session(MetalP010Session&&) noexcept = default;
MetalP010Session& MetalP010Session::operator=(MetalP010Session&&) noexcept =
    default;

Status MetalP010Session::initialize() {
    if (impl_ == nullptr) impl_.reset(new (std::nothrow) Impl);
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::io_error,
                             "无法分配 Metal P010 会话状态");
    }
    impl_->state = MetalP010SessionState::initialization_failed;
    return Status::error(
        ErrorCode::unsupported,
        "Metal P010 原生转换只支持 Apple 平台");
}

Status MetalP010Session::setGpuDecodePoolCapacity(std::size_t capacity) {
    if(capacity<4||capacity>8||(capacity&1))return Status::error(ErrorCode::invalid_argument,"GPU decode pool capacity must be 4, 6 or 8");
    return Status::error(ErrorCode::unsupported,"GPU decode pool requires Apple Metal");
}

void MetalP010Session::reset() noexcept {
    if (impl_ != nullptr) {
        impl_->state = MetalP010SessionState::uninitialized;
    }
}

MetalP010SessionState MetalP010Session::state() const noexcept {
    return impl_ == nullptr
        ? MetalP010SessionState::uninitialized
        : impl_->state;
}

std::string MetalP010Session::deviceName() const { return {}; }

MetalP010StagingCacheInfo MetalP010Session::stagingCacheInfo() const {
    return {};
}

MetalP010GpuInteropInfo MetalP010Session::gpuInteropInfo() const {
    return {};
}

Result<MetalRgba16FloatFrame>
MetalP010Session::convertP010Bt709LimitedToGpuRgba16Float(
    const VideoToolboxPixelBuffer&) {
    return Status::error(
        ErrorCode::unsupported,
        "Metal P010 GPU-native 转换只支持 Apple 平台");
}

Result<VideoToolboxPixelBuffer>
MetalP010Session::convertGpuRgba16FloatToEncoderP010(
    const MetalRgba16FloatFrame&,
    const VideoToolboxHevcEncoder&) {
    return Status::error(
        ErrorCode::unsupported,
        "Metal P010 GPU-native 转换只支持 Apple 平台");
}

Result<VideoToolboxPixelBuffer>
MetalP010Session::convertGlobalRotationGpuRgba16FloatToEncoderP010(
    const MetalRgba16FloatFrame&,
    const DjiEisGlobalRotation3&,
    std::size_t,
    std::size_t,
    const VideoToolboxHevcEncoder&) {
    return Status::error(
        ErrorCode::unsupported,
        "Metal Global→P010 融合转换只支持 Apple 平台");
}

Result<Rgba16FloatImage>
MetalP010Session::readP010Bt709LimitedToRgba16Float(
    const VideoToolboxPixelBuffer&) {
    return Status::error(
        ErrorCode::unsupported,
        "Metal P010 原生转换只支持 Apple 平台");
}

Result<VideoToolboxPixelBuffer>
MetalP010Session::convertRgba16FloatToEncoderP010(
    ConstRgba16FloatImageView,
    const VideoToolboxHevcEncoder&) {
    return Status::error(
        ErrorCode::unsupported,
        "Metal P010 原生转换只支持 Apple 平台");
}

}  // namespace panostitchkit
