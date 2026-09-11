#include "pano/containers/osv/demuxer.hpp"

#include <utility>

// 构建时没有 FFmpeg 时的实现。
//
// 它不是"空壳"：`available()` 诚实地返回 false，`open()` 返回一个明确的
// unsupported 错误。让"这个构建没有 OSV 解复用能力"成为一个可以查询、可以
// 返回的结果，而不是链接期缺符号——后者会让整个库无法加载。

namespace pano::containers::osv {
namespace {

Error unavailable() {
    return makeError(domain::contracts, ErrorCode::unsupported,
                     "OSV 解复用需要构建时可用的 FFmpeg "
                     "libavformat/libavcodec/libavutil");
}

}  // namespace

struct Demuxer::Impl {};

bool available() noexcept { return false; }

Demuxer::Demuxer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Demuxer::~Demuxer() = default;
Demuxer::Demuxer(Demuxer&&) noexcept = default;
Demuxer& Demuxer::operator=(Demuxer&&) noexcept = default;

Result<std::unique_ptr<Demuxer>> Demuxer::open(const std::string&) {
    return unavailable();
}

const DemuxInfo& Demuxer::info() const noexcept {
    // 永远不会被合法调用：没有实例就没有 info()。返回一个静态空值而不是
    // 解引用空 impl_，这样误用是空数据而不是崩溃。
    static const DemuxInfo empty;
    return empty;
}

Result<std::optional<DemuxedPacket>> Demuxer::readPacket() {
    return unavailable();
}

}  // namespace pano::containers::osv
