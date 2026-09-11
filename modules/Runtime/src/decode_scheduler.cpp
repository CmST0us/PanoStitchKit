#include "pano/runtime/decode_scheduler.hpp"

#include <algorithm>
#include <string>
#include <utility>

namespace pano {
namespace {

// 交叉相乘的比较，用于 std::map 的键。`MediaTime::compare()` 做的是同一件事，
// 但它返回 Result——放在比较器里每次都要解包。这里先把时钟与有效性在入口
// 检查过，之后就能直接比。
struct TimeLess {
    bool operator()(const MediaTime& left, const MediaTime& right) const noexcept {
        const auto a = static_cast<__int128>(left.value()) * right.timescale();
        const auto b = static_cast<__int128>(right.value()) * left.timescale();
        return a < b;
    }
};

bool sameTime(const MediaTime& left, const MediaTime& right) noexcept {
    const TimeLess less;
    return !less(left, right) && !less(right, left);
}

}  // namespace

struct DecodeScheduler::Impl {
    struct Lane {
        CameraID camera;
        // 已登记但还没配上对的 PTS，按登记顺序。
        std::deque<MediaTime> unpairedSubmitted;
        // 已登记的全部 PTS，用来验证解码输出确实来自 demux。
        std::map<MediaTime, bool, TimeLess> submitted;
        // 已经到达的解码输出。
        std::map<MediaTime, CameraObservation, TimeLess> decoded;
        std::optional<MediaTime> lastSubmitted;
        bool inputEnded = false;
    };

    Status fail(Error error) {
        if (!isFailed) {
            failure = std::move(error);
            isFailed = true;
        }
        return Status{*failure};
    }

    Lane* laneFor(CameraID camera) noexcept {
        for (Lane& lane : lanes) {
            if (lane.camera == camera) return &lane;
        }
        return nullptr;
    }

    // CameraID 是标签不是下标，所以错误消息里给出它的数值而不是序号——
    // 序号会让读日志的人以为"第 0 路"有语义。
    std::string nameOf(const Lane& lane) const {
        return "camera " + std::to_string(lane.camera.value());
    }

    // 各路队头的 PTS 一致时就确定一对；不一致时，队头**更早**的那些路说明
    // 另外那些路缺了这个时刻的包。
    Status reconcile() {
        const TimeLess less;
        for (;;) {
            bool allHaveFront = true;
            for (const Lane& lane : lanes) {
                if (lane.unpairedSubmitted.empty()) allHaveFront = false;
            }
            if (!allHaveFront) break;
            const MediaTime* earliest = &lanes.front().unpairedSubmitted.front();
            bool identical = true;
            for (const Lane& lane : lanes) {
                const MediaTime& front = lane.unpairedSubmitted.front();
                if (!sameTime(front, *earliest)) identical = false;
                if (less(front, *earliest)) earliest = &front;
            }
            if (!identical) {
                // 报的是**没有**这个最早时刻的那些路：它们的队头更晚，说明这一
                // 刻的包没送到它们那里。
                std::string missing;
                for (const Lane& lane : lanes) {
                    if (sameTime(lane.unpairedSubmitted.front(), *earliest)) continue;
                    if (!missing.empty()) missing += "、";
                    missing += nameOf(lane);
                }
                return fail(makeError(domain::runtime, ErrorCode::invalidFormat,
                                      missing + " 缺少与其余路相同的已登记 PTS"));
            }
            expectedPairs.push_back(*earliest);
            for (Lane& lane : lanes) lane.unpairedSubmitted.pop_front();
        }
        // 某一路已经 EOF 却还有别的路留着未配对的登记，那些登记永远等不到对。
        const bool anyEnded =
            std::any_of(lanes.begin(), lanes.end(),
                        [](const Lane& lane) { return lane.inputEnded; });
        if (anyEnded) {
            for (const Lane& lane : lanes) {
                if (lane.unpairedSubmitted.empty()) continue;
                return fail(makeError(
                    domain::runtime, ErrorCode::invalidFormat,
                    "已有路 EOF，" + nameOf(lane) + " 的已登记 PTS 配不上对"));
            }
        }
        return success();
    }

    std::vector<Lane> lanes;
    std::deque<MediaTime> expectedPairs;
    std::optional<MediaTime> lastEmitted;
    ClipID clip;
    Epoch epoch;
    std::uint64_t nextSequence = 0;
    std::size_t emitted = 0;
    bool isFailed = false;
    bool isFinished = false;
    std::optional<Error> failure;
};

DecodeScheduler::DecodeScheduler(ClipID clip, Epoch epoch,
                                 std::vector<CameraID> cameras)
    : impl_(std::make_unique<Impl>()) {
    impl_->clip = clip;
    impl_->epoch = epoch;
    for (const CameraID& camera : cameras) {
        impl_->lanes.push_back(Impl::Lane{camera, {}, {}, {}, std::nullopt, false});
    }
    if (impl_->lanes.empty()) {
        static_cast<void>(impl_->fail(makeError(
            domain::runtime, ErrorCode::invalidArgument, "调度器至少要有一路")));
        return;
    }
    for (std::size_t a = 0; a < impl_->lanes.size(); ++a) {
        for (std::size_t b = a + 1; b < impl_->lanes.size(); ++b) {
            if (impl_->lanes[a].camera == impl_->lanes[b].camera) {
                static_cast<void>(impl_->fail(
                    makeError(domain::runtime, ErrorCode::invalidArgument,
                              "调度器的相机列表里有重复项")));
                return;
            }
        }
    }
}

DecodeScheduler::~DecodeScheduler() = default;
DecodeScheduler::DecodeScheduler(DecodeScheduler&&) noexcept = default;
DecodeScheduler& DecodeScheduler::operator=(DecodeScheduler&&) noexcept = default;

Status DecodeScheduler::registerSubmitted(CameraID camera,
                                          const MediaTime& presentationTime) {
    if (impl_->isFailed) return Status{*impl_->failure};
    if (impl_->isFinished) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "调度器已经 finish");
    }
    Impl::Lane* lane = impl_->laneFor(camera);
    if (lane == nullptr) {
        return impl_->fail(makeError(domain::runtime, ErrorCode::invalidArgument,
                                     "调度器收到不属于这个 rig 的相机"));
    }
    if (!presentationTime.valid()) {
        return impl_->fail(makeError(domain::runtime, ErrorCode::invalidArgument,
                                     "调度器要求有效的 PTS"));
    }
    if (presentationTime.clock() != clocks::presentation) {
        return impl_->fail(makeError(domain::runtime, ErrorCode::invalidArgument,
                                     "调度器只接受呈现时钟上的 PTS"));
    }
    if (lane->inputEnded) {
        return impl_->fail(makeError(
            domain::runtime, ErrorCode::invalidArgument,
            impl_->nameOf(*lane) + " 已 EOF，不能再登记输入"));
    }
    const TimeLess less;
    if (lane->lastSubmitted.has_value() &&
        !less(*lane->lastSubmitted, presentationTime)) {
        const bool duplicate = sameTime(*lane->lastSubmitted, presentationTime);
        return impl_->fail(makeError(
            domain::runtime, ErrorCode::invalidFormat,
            impl_->nameOf(*lane) +
                (duplicate ? " 登记了重复 PTS" : " 登记的 PTS 不是严格递增")));
    }
    if (!lane->submitted.emplace(presentationTime, true).second) {
        return impl_->fail(makeError(domain::runtime, ErrorCode::invalidFormat,
                                     impl_->nameOf(*lane) + " 登记了重复 PTS"));
    }
    lane->lastSubmitted = presentationTime;
    lane->unpairedSubmitted.push_back(presentationTime);
    return impl_->reconcile();
}

Status DecodeScheduler::pushDecoded(CameraID camera,
                                    CameraObservation observation) {
    if (impl_->isFailed) return Status{*impl_->failure};
    if (impl_->isFinished) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "调度器已经 finish");
    }
    Impl::Lane* lane = impl_->laneFor(camera);
    if (lane == nullptr) {
        return impl_->fail(makeError(domain::runtime, ErrorCode::invalidArgument,
                                     "调度器收到不属于这个 rig 的相机"));
    }
    if (observation.camera != camera) {
        return impl_->fail(makeError(domain::runtime, ErrorCode::invalidArgument,
                                     "观测里的 CameraID 与参数不一致"));
    }
    const MediaTime& time = observation.presentationTime;
    if (!time.valid() || time.clock() != clocks::presentation) {
        return impl_->fail(makeError(domain::runtime, ErrorCode::invalidArgument,
                                     "调度器要求呈现时钟上的有效 PTS"));
    }
    if (lane->submitted.find(time) == lane->submitted.end()) {
        return impl_->fail(makeError(
            domain::runtime, ErrorCode::invalidFormat,
            impl_->nameOf(*lane) + " 的解码输出 PTS 没有在 demux 登记过"));
    }
    if (!lane->decoded.emplace(time, std::move(observation)).second) {
        return impl_->fail(makeError(
            domain::runtime, ErrorCode::invalidFormat,
            impl_->nameOf(*lane) + " 的解码输出出现重复 PTS"));
    }
    return success();
}

Result<std::optional<FrameSet>> DecodeScheduler::popReady() {
    if (impl_->isFailed) return Status{*impl_->failure}.error();
    if (impl_->expectedPairs.empty()) return std::optional<FrameSet>{};
    const MediaTime expected = impl_->expectedPairs.front();
    for (const Impl::Lane& lane : impl_->lanes) {
        if (lane.decoded.find(expected) == lane.decoded.end()) {
            // **不跳过它去看更晚的。** 跳过就等于允许一路缺帧后整段错位。
            return std::optional<FrameSet>{};
        }
    }
    const TimeLess less;
    if (impl_->lastEmitted.has_value() && !less(*impl_->lastEmitted, expected)) {
        return impl_->fail(makeError(domain::runtime, ErrorCode::invalidFormat,
                                     "调度器输出的 PTS 不是严格递增"))
            .error();
    }

    std::vector<CameraObservation> observations;
    observations.reserve(impl_->lanes.size());
    for (Impl::Lane& lane : impl_->lanes) {
        auto found = lane.decoded.find(expected);
        observations.push_back(std::move(found->second));
        lane.decoded.erase(found);
    }
    const FrameID id{impl_->clip, impl_->epoch, impl_->nextSequence};
    ++impl_->nextSequence;
    impl_->expectedPairs.pop_front();
    impl_->lastEmitted = expected;
    ++impl_->emitted;
    return std::optional<FrameSet>(FrameSet{id, std::move(observations)});
}

Status DecodeScheduler::endInput(CameraID camera) {
    if (impl_->isFailed) return Status{*impl_->failure};
    if (impl_->isFinished) return success();
    Impl::Lane* lane = impl_->laneFor(camera);
    if (lane == nullptr) {
        return impl_->fail(makeError(domain::runtime, ErrorCode::invalidArgument,
                                     "调度器收到不属于这个 rig 的相机"));
    }
    if (lane->inputEnded) {
        return impl_->fail(makeError(domain::runtime, ErrorCode::invalidArgument,
                                     impl_->nameOf(*lane) + " 被重复标记 EOF"));
    }
    lane->inputEnded = true;
    return impl_->reconcile();
}

Status DecodeScheduler::finish() {
    if (impl_->isFailed) return Status{*impl_->failure};
    if (impl_->isFinished) return success();
    for (const Impl::Lane& lane : impl_->lanes) {
        if (!lane.inputEnded) {
            return impl_->fail(makeError(domain::runtime, ErrorCode::invalidArgument,
                                         "finish 前每一路都要先 EOF"));
        }
    }
    if (Status status = impl_->reconcile(); !status) return status;
    for (const Impl::Lane& lane : impl_->lanes) {
        if (!lane.unpairedSubmitted.empty()) {
            return impl_->fail(makeError(domain::runtime, ErrorCode::invalidFormat,
                                         "EOF 时各路登记的 PTS 集合不一致"));
        }
    }
    if (!impl_->expectedPairs.empty()) {
        return impl_->fail(makeError(
            domain::runtime, ErrorCode::invalidFormat,
            "EOF 时仍有缺路的解码帧，或有已配好但没取走的帧"));
    }
    // 这一条在当前的不变量下**不可达**，保留它是为了让不变量一旦被改动就当场
    // 暴露，而不是靠读代码发现：
    //
    //   decoded ⊆ submitted；每个 submitted 都进 unpairedSubmitted；上面两条
    //   已经确认 unpairedSubmitted 与 expectedPairs 都空，于是每个 submitted
    //   都配成过对并被取走；而取走会从每一路擦掉对应的 decoded 条目。
    //
    // 迁移对照里把它删掉跑出来是 0 处失败——不是它不承重，是到不了。
    for (const Impl::Lane& lane : impl_->lanes) {
        if (!lane.decoded.empty()) {
            return impl_->fail(makeError(domain::runtime, ErrorCode::invalidFormat,
                                         "EOF 时存在没配上对的解码输出"));
        }
    }
    impl_->isFinished = true;
    return success();
}

std::size_t DecodeScheduler::emittedCount() const noexcept {
    return impl_ != nullptr ? impl_->emitted : 0U;
}

std::size_t DecodeScheduler::pendingDecodedCount() const noexcept {
    if (impl_ == nullptr) return 0U;
    std::size_t total = 0;
    for (const Impl::Lane& lane : impl_->lanes) total += lane.decoded.size();
    return total;
}

bool DecodeScheduler::failed() const noexcept {
    return impl_ != nullptr && impl_->isFailed;
}

bool DecodeScheduler::finished() const noexcept {
    return impl_ != nullptr && impl_->isFinished;
}

}  // namespace pano
