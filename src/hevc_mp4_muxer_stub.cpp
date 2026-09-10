#include "panostitchkit/hevc_mp4_muxer.hpp"

#include <utility>

namespace panostitchkit {

struct HevcMp4Muxer::Impl {};

bool ffmpegHevcMp4MuxAvailable() noexcept { return false; }

HevcMp4Muxer::HevcMp4Muxer(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
HevcMp4Muxer::~HevcMp4Muxer() = default;
HevcMp4Muxer::HevcMp4Muxer(HevcMp4Muxer&&) noexcept = default;
HevcMp4Muxer& HevcMp4Muxer::operator=(HevcMp4Muxer&&) noexcept = default;

Result<std::unique_ptr<HevcMp4Muxer>> HevcMp4Muxer::create(
    const HevcMp4MuxerConfig&) {
    return Status::error(
        ErrorCode::unsupported,
        "当前构建未启用 FFmpeg HEVC MP4 mux 支持");
}

Status HevcMp4Muxer::writeSample(const EncodedVideoSample&) {
    return Status::error(
        ErrorCode::unsupported,
        "当前构建未启用 FFmpeg HEVC MP4 mux 支持");
}

Result<std::unique_ptr<HevcMp4Muxer>> HevcMp4Muxer::create(
    const HevcMp4MuxerConfig& config, const std::vector<OsvOpaqueStreamInfo>&) {
    return create(config);
}

Status HevcMp4Muxer::writeAudioPacket(const OsvOpaquePacket&) {
    return Status::error(ErrorCode::unsupported,
                         "当前构建未启用 FFmpeg HEVC MP4 mux 支持");
}

Status HevcMp4Muxer::finish() {
    return Status::error(
        ErrorCode::unsupported,
        "当前构建未启用 FFmpeg HEVC MP4 mux 支持");
}

std::size_t HevcMp4Muxer::sampleCount() const noexcept { return 0U; }
std::size_t HevcMp4Muxer::audioSampleCount() const noexcept { return 0U; }
bool HevcMp4Muxer::finished() const noexcept { return false; }

}  // namespace panostitchkit
