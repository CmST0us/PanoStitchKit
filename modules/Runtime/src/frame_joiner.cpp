#include "pano/runtime/frame_joiner.hpp"

#include <algorithm>
#include <sstream>

namespace pano {

const CameraObservation* FrameSet::observation(
    CameraID camera) const noexcept {
    for (const CameraObservation& observation : observations_) {
        if (observation.camera == camera) return &observation;
    }
    return nullptr;
}

FrameJoiner::FrameJoiner(ClipID clip, Epoch epoch,
                         std::vector<CameraID> expectedCameras,
                         JoinPolicy policy)
    : clip_(clip), epoch_(epoch), policy_(policy) {
    queues_.reserve(expectedCameras.size());
    for (CameraID camera : expectedCameras) {
        queues_.push_back(Queue{camera, {}});
    }
}

FrameJoiner::Queue* FrameJoiner::queueFor(CameraID camera) noexcept {
    for (Queue& queue : queues_) {
        if (queue.camera == camera) return &queue;
    }
    return nullptr;
}

const FrameJoiner::Queue* FrameJoiner::queueFor(
    CameraID camera) const noexcept {
    for (const Queue& queue : queues_) {
        if (queue.camera == camera) return &queue;
    }
    return nullptr;
}

Status FrameJoiner::submit(CameraObservation observation) {
    if (endOfStream_) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "EOS 之后不能再提交观测");
    }
    Queue* queue = queueFor(observation.camera);
    if (queue == nullptr) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "该 rig 不包含这一路相机")
            .with("camera", std::to_string(observation.camera.value()));
    }
    if (!observation.presentationTime.valid()) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "观测缺少有效的呈现时间");
    }
    // 同一路的同一时刻出现两次意味着上游重排或去重出了问题。静默覆盖
    // 会把问题推迟到某一帧内容错乱时才暴露。
    for (const CameraObservation& pending : queue->observations) {
        auto same = equals(pending.presentationTime,
                           observation.presentationTime);
        if (!same) return std::move(same).error();
        if (same.value()) {
            return makeError(domain::runtime, ErrorCode::invalidFormat,
                             "同一路相机出现重复的呈现时间")
                .with("camera", std::to_string(observation.camera.value()))
                .with("time", observation.presentationTime.describe());
        }
    }
    if (queue->observations.size() >= policy_.maxPending) {
        return makeError(domain::runtime, ErrorCode::wouldBlock,
                         "该路观测积压已达上限，另一路落后太多")
            .with("camera", std::to_string(observation.camera.value()))
            .with("maxPending", std::to_string(policy_.maxPending));
    }
    queue->observations.push_back(std::move(observation));
    return success();
}

Result<bool> FrameJoiner::withinTolerance(const MediaTime& a,
                                          const MediaTime& b) const {
    if (!policy_.tolerance) return equals(a, b);
    auto difference = subtract(a, b);
    if (!difference) return std::move(difference).error();
    // |a - b| <= tolerance
    const MediaTime magnitude = MediaTime::makeUnchecked(
        difference.value().value() < 0 ? -difference.value().value()
                                       : difference.value().value(),
        difference.value().timescale(), difference.value().clock());
    auto ordering = compare(magnitude, *policy_.tolerance);
    if (!ordering) return std::move(ordering).error();
    return ordering.value() != std::strong_ordering::greater;
}

Result<std::optional<FrameSet>> FrameJoiner::tryJoin() {
    if (queues_.empty()) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "FrameJoiner 没有配置任何相机");
    }
    for (const Queue& queue : queues_) {
        if (queue.observations.empty()) return std::optional<FrameSet>{};
    }

    // 以各路队首中最早的呈现时间作为本次配对的目标时刻。解码乱序时，
    // 落后的那一路会先补齐，而不是让先到的那一路自己凑一帧。
    const MediaTime* earliest = &queues_.front().observations.front()
                                     .presentationTime;
    for (const Queue& queue : queues_) {
        const MediaTime& candidate = queue.observations.front()
                                          .presentationTime;
        auto ordering = compare(candidate, *earliest);
        if (!ordering) return std::move(ordering).error();
        if (ordering.value() == std::strong_ordering::less) {
            earliest = &candidate;
        }
    }
    const MediaTime target = *earliest;

    for (const Queue& queue : queues_) {
        auto matched = withinTolerance(queue.observations.front()
                                           .presentationTime,
                                       target);
        if (!matched) return std::move(matched).error();
        if (!matched.value()) {
            // 有一路的队首晚于目标时刻，说明目标时刻那一帧在这一路缺失。
            // 严格配对下这是错误，不是"跳过这一帧继续"。
            return makeError(domain::runtime, ErrorCode::invalidFormat,
                             "该呈现时刻缺少某一路观测")
                .with("camera", std::to_string(queue.camera.value()))
                .with("expectedTime", target.describe())
                .with("actualTime", queue.observations.front()
                                        .presentationTime.describe());
        }
    }

    std::vector<CameraObservation> observations;
    observations.reserve(queues_.size());
    for (Queue& queue : queues_) {
        observations.push_back(std::move(queue.observations.front()));
        queue.observations.pop_front();
    }
    const FrameID id{clip_, epoch_, nextSequence_};
    ++nextSequence_;
    return std::optional<FrameSet>{FrameSet{id, std::move(observations)}};
}

Status FrameJoiner::endOfStream() {
    endOfStream_ = true;
    std::ostringstream leftovers;
    std::size_t total = 0;
    for (const Queue& queue : queues_) {
        if (queue.observations.empty()) continue;
        if (total != 0) leftovers << ", ";
        leftovers << "camera" << queue.camera.value() << '='
                  << queue.observations.size();
        total += queue.observations.size();
    }
    if (total != 0) {
        // 两路都 drain 完之后仍有残留，只能说明某些时刻缺眼。
        return makeError(domain::runtime, ErrorCode::invalidFormat,
                         "EOS 后仍有未配对的观测，输入缺眼")
            .with("leftover", leftovers.str());
    }
    return success();
}

std::size_t FrameJoiner::pendingCount(CameraID camera) const noexcept {
    const Queue* queue = queueFor(camera);
    return queue == nullptr ? 0 : queue->observations.size();
}

}  // namespace pano
