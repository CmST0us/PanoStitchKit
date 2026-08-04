#include "panostitchkit/video_toolbox_codec.hpp"

#include <utility>

namespace panostitchkit {
namespace {

Status unsupportedStatus() {
    return Status::error(
        ErrorCode::unsupported,
        "VideoToolbox HEVC Main10 编解码仅支持 Apple 平台");
}

}  // namespace

struct VideoToolboxPixelBuffer::Impl {};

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
VideoToolboxPixelBuffer::VideoToolboxPixelBuffer(
    std::shared_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

Result<VideoToolboxPixelBuffer>
VideoToolboxPixelBuffer::retainApplePixelBuffer(void*) {
    return unsupportedStatus();
}

bool VideoToolboxPixelBuffer::valid() const noexcept { return false; }
void* VideoToolboxPixelBuffer::nativeHandle() const noexcept { return nullptr; }
std::uint32_t VideoToolboxPixelBuffer::width() const noexcept { return 0; }
std::uint32_t VideoToolboxPixelBuffer::height() const noexcept { return 0; }
VideoToolboxPixelFormat VideoToolboxPixelBuffer::pixelFormat() const noexcept {
    return VideoToolboxPixelFormat::p010_video_range;
}

Result<P010Frame> VideoToolboxPixelBuffer::copyToP010() const {
    return unsupportedStatus();
}

Result<VideoToolboxCapabilities> queryVideoToolboxCapabilities() {
    return unsupportedStatus();
}

struct VideoToolboxHevcEncoder::Impl {};

VideoToolboxHevcEncoder::VideoToolboxHevcEncoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
VideoToolboxHevcEncoder::~VideoToolboxHevcEncoder() = default;
VideoToolboxHevcEncoder::VideoToolboxHevcEncoder(
    VideoToolboxHevcEncoder&&) noexcept = default;
VideoToolboxHevcEncoder& VideoToolboxHevcEncoder::operator=(
    VideoToolboxHevcEncoder&&) noexcept = default;

Result<std::unique_ptr<VideoToolboxHevcEncoder>>
VideoToolboxHevcEncoder::create(const VideoToolboxEncoderConfig&) {
    return unsupportedStatus();
}

bool VideoToolboxHevcEncoder::hardwareAccelerated() const noexcept {
    return false;
}

Result<VideoToolboxPixelBuffer>
VideoToolboxHevcEncoder::allocateInputPixelBuffer() const {
    return unsupportedStatus();
}

Status VideoToolboxHevcEncoder::encode(
    const P010FrameView&,
    std::vector<EncodedVideoSample>*) {
    return unsupportedStatus();
}

Status VideoToolboxHevcEncoder::encode(
    const VideoToolboxPixelBuffer&,
    VideoCodecTime,
    VideoCodecTime,
    std::vector<EncodedVideoSample>*) {
    return unsupportedStatus();
}

Status VideoToolboxHevcEncoder::drain(
    std::vector<EncodedVideoSample>*) {
    return unsupportedStatus();
}

Status VideoToolboxHevcEncoder::finish(
    std::vector<EncodedVideoSample>*) {
    return unsupportedStatus();
}

struct VideoToolboxHevcDecoder::Impl {};

VideoToolboxHevcDecoder::VideoToolboxHevcDecoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
VideoToolboxHevcDecoder::~VideoToolboxHevcDecoder() = default;
VideoToolboxHevcDecoder::VideoToolboxHevcDecoder(
    VideoToolboxHevcDecoder&&) noexcept = default;
VideoToolboxHevcDecoder& VideoToolboxHevcDecoder::operator=(
    VideoToolboxHevcDecoder&&) noexcept = default;

Result<std::unique_ptr<VideoToolboxHevcDecoder>>
VideoToolboxHevcDecoder::create(const VideoToolboxDecoderConfig&) {
    return unsupportedStatus();
}

bool VideoToolboxHevcDecoder::hardwareAccelerated() const noexcept {
    return false;
}

Status VideoToolboxHevcDecoder::decode(
    const EncodedVideoSample&,
    std::vector<DecodedVideoFrame>*) {
    return unsupportedStatus();
}

Status VideoToolboxHevcDecoder::drain(
    std::vector<DecodedVideoFrame>*) {
    return unsupportedStatus();
}

Status VideoToolboxHevcDecoder::finish(
    std::vector<DecodedVideoFrame>*) {
    return unsupportedStatus();
}

}  // namespace panostitchkit
