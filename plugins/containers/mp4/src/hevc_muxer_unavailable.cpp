#include "pano/containers/mp4/hevc_muxer.hpp"

#include <utility>

// 构建时没有 FFmpeg 时的实现。`available()` 诚实返回 false，`create()` 返回明确
// 的 unsupported——让"这个构建不能封装 MP4"成为可以查询、可以返回的结果，
// 而不是链接期缺符号。

namespace pano::containers::mp4 {
namespace {

Error unavailable() {
    return makeError(domain::contracts, ErrorCode::unsupported,
                     "MP4 封装需要构建时可用的 FFmpeg "
                     "libavformat/libavcodec/libavutil");
}

}  // namespace

struct HevcMuxer::Impl {};

bool available() noexcept { return false; }

HevcMuxer::HevcMuxer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
HevcMuxer::~HevcMuxer() = default;
HevcMuxer::HevcMuxer(HevcMuxer&&) noexcept = default;
HevcMuxer& HevcMuxer::operator=(HevcMuxer&&) noexcept = default;

Result<std::unique_ptr<HevcMuxer>> HevcMuxer::create(const MuxerConfig&) {
    return unavailable();
}

Result<std::unique_ptr<HevcMuxer>> HevcMuxer::create(
    const MuxerConfig&, const std::vector<osv::OpaqueStreamInfo>&) {
    return unavailable();
}

Status HevcMuxer::writeSample(const VideoSample&) { return unavailable(); }
Status HevcMuxer::writeAudioPacket(const osv::OpaquePacket&) {
    return unavailable();
}
Status HevcMuxer::finish() { return unavailable(); }
std::size_t HevcMuxer::sampleCount() const noexcept { return 0; }
std::size_t HevcMuxer::audioSampleCount() const noexcept { return 0; }
bool HevcMuxer::finished() const noexcept { return false; }

}  // namespace pano::containers::mp4
