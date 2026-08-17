#include "panostitchkit/osv_frame_scheduler.hpp"

#include <array>
#include <deque>
#include <map>
#include <set>
#include <utility>

#include "int128.hpp"

namespace panostitchkit {
namespace {

struct PtsKey {
    std::int64_t value = 0;
    std::int32_t timescale = 0;
};

struct PtsLess {
    bool operator()(const PtsKey& left, const PtsKey& right) const noexcept {
        return static_cast<PanoStitchKitInt128>(left.value) * right.timescale <
               static_cast<PanoStitchKitInt128>(right.value) * left.timescale;
    }
};

bool samePts(const PtsKey& left, const PtsKey& right) noexcept {
    const PtsLess less;
    return !less(left, right) && !less(right, left);
}

Result<PtsKey> ptsKey(VideoCodecTime pts) {
    if (!pts.valid()) {
        return Status::error(ErrorCode::invalid_argument,
                             "双路调度器要求有效 PTS");
    }
    return PtsKey{pts.value, pts.timescale};
}

std::size_t cameraSlot(OsvCamera camera) noexcept {
    return camera == OsvCamera::camera01_slave ? 0U : 1U;
}

bool validCamera(OsvCamera camera) noexcept {
    return camera == OsvCamera::camera01_slave ||
           camera == OsvCamera::camera00_master;
}

const char* cameraName(std::size_t slot) noexcept {
    return slot == 0U ? "Camera01/slave" : "Camera00/master";
}

}  // namespace

struct OsvDualCameraFrameScheduler::Impl {
    Status fail(Status status) {
        if (!is_failed) {
            failure_status = std::move(status);
            is_failed = true;
        }
        return failure_status;
    }

    Status reconcileSubmitted() {
        const PtsLess less;
        while (!unpaired_submitted[0].empty() &&
               !unpaired_submitted[1].empty()) {
            const PtsKey left = unpaired_submitted[0].front();
            const PtsKey right = unpaired_submitted[1].front();
            if (!samePts(left, right)) {
                const std::size_t missing_slot = less(left, right) ? 1U : 0U;
                return fail(Status::error(
                    ErrorCode::invalid_format,
                    std::string(cameraName(missing_slot)) +
                        " 缺少与另一眼相同的已提交 PTS"));
            }
            expected_pairs.push_back(left);
            unpaired_submitted[0].pop_front();
            unpaired_submitted[1].pop_front();
        }
        for (std::size_t slot = 0; slot < 2U; ++slot) {
            const std::size_t other = 1U - slot;
            if (input_ended[other] && !unpaired_submitted[slot].empty()) {
                return fail(Status::error(
                    ErrorCode::invalid_format,
                    std::string(cameraName(other)) +
                        " 已 EOF，缺少与另一眼相同的已提交 PTS"));
            }
        }
        return Status::success();
    }

    std::array<std::deque<PtsKey>, 2> unpaired_submitted;
    std::deque<PtsKey> expected_pairs;
    std::array<std::set<PtsKey, PtsLess>, 2> submitted_pts;
    std::array<std::set<PtsKey, PtsLess>, 2> decoded_pts;
    std::array<std::map<PtsKey, DecodedVideoFrame, PtsLess>, 2>
        decoded_frames;
    std::array<std::optional<PtsKey>, 2> last_submitted;
    std::array<bool, 2> input_ended{false, false};
    std::optional<PtsKey> last_emitted;
    std::size_t emitted_pair_count = 0U;
    bool is_failed = false;
    bool is_finished = false;
    Status failure_status = Status::success();
};

OsvDualCameraFrameScheduler::OsvDualCameraFrameScheduler()
    : impl_(std::make_unique<Impl>()) {}
OsvDualCameraFrameScheduler::~OsvDualCameraFrameScheduler() = default;
OsvDualCameraFrameScheduler::OsvDualCameraFrameScheduler(
    OsvDualCameraFrameScheduler&&) noexcept = default;
OsvDualCameraFrameScheduler& OsvDualCameraFrameScheduler::operator=(
    OsvDualCameraFrameScheduler&&) noexcept = default;

Status OsvDualCameraFrameScheduler::registerSubmittedFrame(
    OsvCamera camera, VideoCodecTime pts) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "双路调度器为空");
    }
    if (impl_->is_failed) return impl_->failure_status;
    if (impl_->is_finished) {
        return Status::error(ErrorCode::invalid_argument,
                             "双路调度器已经 finish");
    }
    if (!validCamera(camera)) {
        return impl_->fail(Status::error(ErrorCode::invalid_argument,
                                         "双路调度器收到非法 camera 枚举"));
    }
    const std::size_t slot = cameraSlot(camera);
    if (impl_->input_ended[slot]) {
        return impl_->fail(Status::error(
            ErrorCode::invalid_argument,
            std::string(cameraName(slot)) + " 已 EOF，不能再登记输入"));
    }
    auto key = ptsKey(pts);
    if (!key) return impl_->fail(key.status());
    const PtsLess less;
    if (impl_->last_submitted[slot].has_value() &&
        !less(*impl_->last_submitted[slot], key.value())) {
        const bool duplicate =
            samePts(*impl_->last_submitted[slot], key.value());
        return impl_->fail(Status::error(
            ErrorCode::invalid_format,
            std::string(cameraName(slot)) +
                (duplicate ? " 提交了重复 PTS" : " 提交 PTS 不是严格递增")));
    }
    if (!impl_->submitted_pts[slot].insert(key.value()).second) {
        return impl_->fail(Status::error(
            ErrorCode::invalid_format,
            std::string(cameraName(slot)) + " 提交了重复 PTS"));
    }
    impl_->last_submitted[slot] = key.value();
    impl_->unpaired_submitted[slot].push_back(key.value());
    return impl_->reconcileSubmitted();
}

Status OsvDualCameraFrameScheduler::pushDecodedFrame(
    OsvCamera camera, DecodedVideoFrame frame) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "双路调度器为空");
    }
    if (impl_->is_failed) return impl_->failure_status;
    if (impl_->is_finished) {
        return Status::error(ErrorCode::invalid_argument,
                             "双路调度器已经 finish");
    }
    if (!validCamera(camera)) {
        return impl_->fail(Status::error(ErrorCode::invalid_argument,
                                         "双路调度器收到非法 camera 枚举"));
    }
    const std::size_t slot = cameraSlot(camera);
    auto key = ptsKey(frame.pts);
    if (!key) return impl_->fail(key.status());
    if (impl_->submitted_pts[slot].count(key.value()) == 0U) {
        return impl_->fail(Status::error(
            ErrorCode::invalid_format,
            std::string(cameraName(slot)) +
                " 解码输出 PTS 未在 demux 输入中登记"));
    }
    if (!impl_->decoded_pts[slot].insert(key.value()).second) {
        return impl_->fail(Status::error(
            ErrorCode::invalid_format,
            std::string(cameraName(slot)) + " 解码输出出现重复 PTS"));
    }
    const auto inserted = impl_->decoded_frames[slot].emplace(
        key.value(), std::move(frame));
    if (!inserted.second) {
        return impl_->fail(Status::error(
            ErrorCode::invalid_format,
            std::string(cameraName(slot)) + " 解码输出出现重复 PTS"));
    }
    return Status::success();
}

Result<std::optional<OsvDecodedFramePair>>
OsvDualCameraFrameScheduler::popReady() {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "双路调度器为空");
    }
    if (impl_->is_failed) return impl_->failure_status;
    if (impl_->expected_pairs.empty()) {
        return std::optional<OsvDecodedFramePair>{};
    }
    const PtsKey expected = impl_->expected_pairs.front();
    auto slave = impl_->decoded_frames[0].find(expected);
    auto master = impl_->decoded_frames[1].find(expected);
    if (slave == impl_->decoded_frames[0].end() ||
        master == impl_->decoded_frames[1].end()) {
        return std::optional<OsvDecodedFramePair>{};
    }
    const PtsLess less;
    if (impl_->last_emitted.has_value() &&
        !less(*impl_->last_emitted, expected)) {
        return impl_->fail(Status::error(
            ErrorCode::invalid_format,
            "双路调度器输出 PTS 不是严格递增"));
    }

    OsvDecodedFramePair pair;
    pair.pts = VideoCodecTime{expected.value, expected.timescale};
    pair.camera01_slave = std::move(slave->second);
    pair.camera00_master = std::move(master->second);
    impl_->decoded_frames[0].erase(slave);
    impl_->decoded_frames[1].erase(master);
    impl_->expected_pairs.pop_front();
    impl_->last_emitted = expected;
    ++impl_->emitted_pair_count;
    return std::optional<OsvDecodedFramePair>(std::move(pair));
}

Status OsvDualCameraFrameScheduler::endInput(OsvCamera camera) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "双路调度器为空");
    }
    if (impl_->is_failed) return impl_->failure_status;
    if (impl_->is_finished) return Status::success();
    if (!validCamera(camera)) {
        return impl_->fail(Status::error(ErrorCode::invalid_argument,
                                         "双路调度器收到非法 camera 枚举"));
    }
    const std::size_t slot = cameraSlot(camera);
    if (impl_->input_ended[slot]) {
        return impl_->fail(Status::error(
            ErrorCode::invalid_argument,
            std::string(cameraName(slot)) + " 被重复标记 EOF"));
    }
    impl_->input_ended[slot] = true;
    return impl_->reconcileSubmitted();
}

Status OsvDualCameraFrameScheduler::finish() {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "双路调度器为空");
    }
    if (impl_->is_failed) return impl_->failure_status;
    if (impl_->is_finished) return Status::success();
    if (!impl_->input_ended[0] || !impl_->input_ended[1]) {
        return impl_->fail(Status::error(
            ErrorCode::invalid_argument,
            "双路调度器 finish 前必须收到两眼 EOF"));
    }
    Status status = impl_->reconcileSubmitted();
    if (!status) return status;
    if (!impl_->unpaired_submitted[0].empty() ||
        !impl_->unpaired_submitted[1].empty()) {
        return impl_->fail(Status::error(ErrorCode::invalid_format,
                                         "EOF 时两眼提交 PTS 集合不一致"));
    }
    if (!impl_->expected_pairs.empty()) {
        return impl_->fail(Status::error(
            ErrorCode::invalid_format,
            "EOF 时仍有缺眼解码帧或尚未消费的完整帧对"));
    }
    if (!impl_->decoded_frames[0].empty() ||
        !impl_->decoded_frames[1].empty()) {
        return impl_->fail(Status::error(
            ErrorCode::invalid_format,
            "EOF 时存在未匹配的解码输出"));
    }
    impl_->is_finished = true;
    return Status::success();
}

std::size_t OsvDualCameraFrameScheduler::emittedPairCount() const noexcept {
    return impl_ != nullptr ? impl_->emitted_pair_count : 0U;
}

std::size_t
OsvDualCameraFrameScheduler::pendingDecodedFrameCount() const noexcept {
    return impl_ != nullptr ? impl_->decoded_frames[0].size() +
                                impl_->decoded_frames[1].size()
                          : 0U;
}

bool OsvDualCameraFrameScheduler::failed() const noexcept {
    return impl_ != nullptr && impl_->is_failed;
}

bool OsvDualCameraFrameScheduler::finished() const noexcept {
    return impl_ != nullptr && impl_->is_finished;
}

}  // namespace panostitchkit
