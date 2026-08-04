#include "panostitchkit/osv_demuxer.hpp"

#include <utility>

namespace panostitchkit {
namespace {

Status unsupportedStatus() {
    return Status::error(
        ErrorCode::unsupported,
        "OSV demux 需要构建时可用的 FFmpeg libavformat/libavcodec/libavutil");
}

}  // namespace

struct OsvDemuxer::Impl {};

bool ffmpegOsvDemuxAvailable() noexcept { return false; }

OsvDemuxer::OsvDemuxer(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
OsvDemuxer::~OsvDemuxer() = default;
OsvDemuxer::OsvDemuxer(OsvDemuxer&&) noexcept = default;
OsvDemuxer& OsvDemuxer::operator=(OsvDemuxer&&) noexcept = default;

Result<std::unique_ptr<OsvDemuxer>> OsvDemuxer::open(const std::string&) {
    return unsupportedStatus();
}

const OsvDemuxInfo& OsvDemuxer::info() const noexcept {
    static const OsvDemuxInfo empty;
    return empty;
}

Result<std::optional<OsvDemuxedPacket>> OsvDemuxer::readPacket() {
    return unsupportedStatus();
}

}  // namespace panostitchkit
